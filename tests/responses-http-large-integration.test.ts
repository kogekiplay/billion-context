import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test, { after } from "node:test";
import zlib from "node:zlib";
import { defaultConfig } from "acp-kernel";

const MiB = 1024 * 1024;
const SIMULATED_MAX_STRING_BYTES = MiB;
const ORIGINAL_BUFFER_TO_STRING = Buffer.prototype.toString;
const ORIGINAL_JSON_PARSE = JSON.parse;
const ORIGINAL_JSON_STRINGIFY = JSON.stringify;

const TMP_ROOT = fs.mkdtempSync(path.join(os.tmpdir(), "bili-resp-http-large-"));
const SAVED_ENV = new Map<string, string | undefined>();
const ISOLATED_ENV: Record<string, string | undefined> = {
    NODE_ENV: "test",
    HOME: TMP_ROOT,
    XDG_CONFIG_HOME: path.join(TMP_ROOT, "config"),
    XDG_DATA_HOME: path.join(TMP_ROOT, "data"),
    XDG_STATE_HOME: path.join(TMP_ROOT, "state"),
    XDG_CACHE_HOME: path.join(TMP_ROOT, "cache"),
    BILI_PERSIST: "0",
    BILI_CONFIG_FILE: undefined,
    BILI_SESSIONS_DIR: undefined,
    BILI_STORAGE_UNIFIED: undefined,
    BILI_RECEIVE_BODY_BYTES: undefined,
    BILI_DECODED_BODY_BYTES: undefined,
    BILI_OUTBOUND_BODY_BYTES: undefined,
    BILI_UPDATE_CHECK_INTERVAL_MS: undefined,
};
for (const [k, v] of Object.entries(ISOLATED_ENV)) {
    SAVED_ENV.set(k, process.env[k]);
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
}

const { startServer, BILI_HOP_HEADER } = await import("../src/server.ts");
const { SessionStore, _setStoreForTest } = await import("../src/persist.ts");
const { _setForTest: setRegistryForTest } = await import("../src/registry.ts");
const { peekSession } = await import("../src/session.ts");
const { closeLogger } = await import("../src/logger.ts");

after(async () => {
    Buffer.prototype.toString = ORIGINAL_BUFFER_TO_STRING;
    JSON.parse = ORIGINAL_JSON_PARSE;
    JSON.stringify = ORIGINAL_JSON_STRINGIFY;
    await closeLogger().catch(() => {});
    for (const [k, v] of SAVED_ENV) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
    }
    fs.rmSync(TMP_ROOT, { recursive: true, force: true });
});

type Item = Record<string, unknown>;
type UpstreamReq = { url: string; headers: http.IncomingHttpHeaders; rawBuffer: Buffer; bodyText: string; parsed: Item | null; parseError?: string };

const WHOLE_START = Buffer.from("TEXT_ITEM_00_START", "utf8");
const WHOLE_END = Buffer.from("FINAL_USER_TURN_SENTINEL", "utf8");
const ITEM_OVERFLOW_MARKER = Buffer.from("SINGLE_ITEM_OVERFLOW_SENTINEL", "utf8");
const ACP_TAG_RE = /\x3cacp\b[^>]*\x3e(m[0-9]{1,8})\x3c\/acp\x3e/;
const MODEL = "synthetic-http-large-model";
const COMPRESS_SUMMARY =
    "SYNTHETIC HTTP RESPONSES FOLD SUMMARY: archived early Unicode text items while keeping image payloads, tool call arguments, and recent turns intact for deterministic regression checks.";

function makePngDataUrl(index: number, rawBytes = 96 * 1024): string {
    const buf = Buffer.alloc(rawBytes);
    const pngSig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    pngSig.copy(buf, 0);
    const tag = Buffer.from(`IMG-${index}-`, "ascii");
    for (let i = pngSig.length; i < buf.length; i++) buf[i] = (tag[(i - pngSig.length) % tag.length] + index + (i & 0x1f)) & 0xff;
    return `data:image/png;base64,${ORIGINAL_BUFFER_TO_STRING.call(buf, "base64")}`;
}

function makeUnicodeBlock(seed: string, targetBytes: number): string {
    const unit = ` ${seed} 界中文テスト한국어 🧪📦 e\u0301 "quoted" \\\\path a,b]}: end\n`;
    return unit.repeat(Math.ceil(targetBytes / Buffer.byteLength(unit, "utf8")));
}

function buildFixture(sessionId: string, extraText?: string) {
    const instructions = "You are a synthetic Codex HTTP test agent. 规则说明 🚀";
    const input: Item[] = [];
    const textItems: Array<{ index: number; start: string; end: string }> = [];
    const images: Array<{ sentinel: string; url: string }> = [];
    const toolPairs: Array<{ callId: string; argumentsText: string; outputSentinel: string }> = [];

    for (let i = 0; i < 24; i++) {
        const role = i % 2 === 0 ? "user" : "assistant";
        const start = `TEXT_ITEM_${String(i).padStart(2, "0")}_START`;
        const end = `TEXT_ITEM_${String(i).padStart(2, "0")}_END`;
        const marker = i === 3 && extraText ? ` ${extraText} ` : " ";
        textItems.push({ index: i, start, end });
        input.push({
            type: "message",
            role,
            content: [{ type: role === "user" ? "input_text" : "output_text", text: `${start}${marker}${makeUnicodeBlock(`U${i}`, 128 * 1024)} ${end}` }],
        });
        if (i >= 12) {
            const idx = i - 12;
            const sentinel = `IMAGE_ITEM_${String(idx).padStart(2, "0")}_SENTINEL`;
            const url = makePngDataUrl(idx);
            images.push({ sentinel, url });
            input.push({
                type: "message",
                role: "user",
                content: [{ type: "input_text", text: `${sentinel} 图像说明 🖼` }, { type: "input_image", image_url: url }],
            });
        }
        if (i >= 18) {
            const pair = i - 18;
            const callId = `call_synth_${pair}`;
            const argumentsText = ORIGINAL_JSON_STRINGIFY({
                marker: `TOOL_CALL_${pair}_ARG_SENTINEL`,
                note: makeUnicodeBlock(`ARG${pair}`, 24 * 1024),
                nested: ["a,b]}", 'quote"here', "slash\\here"],
            });
            const outputSentinel = `TOOL_OUT_${pair}_SENTINEL`;
            toolPairs.push({ callId, argumentsText, outputSentinel });
            input.push({ type: "function_call", id: `fc_synth_${pair}`, call_id: callId, name: "synthetic_tool", arguments: argumentsText, status: "completed" });
            input.push({ type: "function_call_output", call_id: callId, output: `${outputSentinel} ${makeUnicodeBlock(`OUT${pair}`, 24 * 1024)}` });
        }
    }
    input.push({ type: "message", role: "user", content: [{ type: "input_text", text: "FINAL_USER_TURN_SENTINEL 继续处理" }] });

    const body: Item = {
        model: MODEL,
        instructions,
        store: false,
        stream: true,
        prompt_cache_key: sessionId,
        tools: [{ type: "function", name: "synthetic_tool", description: "Synthetic fixture tool", parameters: { type: "object", properties: { marker: { type: "string" } } } }],
        input,
        client_metadata: { session_id: sessionId, thread_id: sessionId },
    };
    const rawBuffer = Buffer.from(ORIGINAL_JSON_STRINGIFY(body), "utf8");
    assert.ok(rawBuffer.byteLength >= 4 * MiB && rawBuffer.byteLength <= 32 * MiB, `fixture size out of range: ${rawBuffer.byteLength}`);
    for (const item of input) assert.ok(Buffer.byteLength(ORIGINAL_JSON_STRINGIFY(item), "utf8") < 512 * 1024, "single item must stay < 512 KiB");
    return { sessionId, instructions, rawBuffer, textItems, images, toolPairs };
}

function makeStringLimitError(): RangeError & { code: string } {
    return Object.assign(new RangeError(`Cannot create a string longer than 0x${SIMULATED_MAX_STRING_BYTES.toString(16)} characters`), { code: "ERR_STRING_TOO_LONG" });
}

async function withByteGuard<T>(opts: { failOnMarker?: Buffer }, run: () => Promise<T>): Promise<{ result: T; wholeHits: number; markerHits: number }> {
    let wholeHits = 0;
    let markerHits = 0;
    Buffer.prototype.toString = function patchedToString(this: Buffer, encoding?: BufferEncoding, start?: number, end?: number): string {
        const s = start === undefined ? 0 : Math.max(0, Number(start));
        const e = end === undefined ? this.length : Math.min(this.length, Number(end));
        const slice = this.subarray(s, e);
        if (slice.length >= SIMULATED_MAX_STRING_BYTES && slice.includes(WHOLE_START) && slice.includes(WHOLE_END)) {
            wholeHits++;
            throw makeStringLimitError();
        }
        if (opts.failOnMarker && slice.length < SIMULATED_MAX_STRING_BYTES && slice.includes(opts.failOnMarker)) {
            markerHits++;
            throw makeStringLimitError();
        }
        return ORIGINAL_BUFFER_TO_STRING.call(this, encoding, start, end);
    };
    try {
        return { result: await run(), wholeHits, markerHits };
    } finally {
        Buffer.prototype.toString = ORIGINAL_BUFFER_TO_STRING;
    }
}

const sse = (type: string, data: unknown) => `event: ${type}\ndata: ${ORIGINAL_JSON_STRINGIFY(data)}\n\n`;
const completed = (id: string, inputTokens: number) => sse("response.completed", {
    response: { id, object: "response", status: "completed", output: [], usage: { input_tokens: inputTokens, output_tokens: 10, total_tokens: inputTokens + 10 } },
});
const fcEvents = (callId: string, args: string) => [
    sse("response.output_item.added", { item: { type: "function_call", id: `fc_${callId}`, call_id: callId, name: "compress" }, output_index: 0 }),
    sse("response.function_call_arguments.delta", { item_id: `fc_${callId}`, delta: args }),
    sse("response.output_item.done", { item: { type: "function_call", id: `fc_${callId}`, call_id: callId, name: "compress", arguments: args }, output_index: 0 }),
].join("");

const itemText = (item: Item): string =>
    typeof item.content === "string"
        ? item.content
        : Array.isArray(item.content)
            ? item.content.map((p) => (p && typeof p === "object" && typeof (p as Item).text === "string" ? String((p as Item).text) : "")).join("\n")
            : "";

function assertIntact(upstream: UpstreamReq, fixture: ReturnType<typeof buildFixture>, excluded = new Set<string>()): void {
    assert.ok(upstream.parsed, `upstream body must be valid JSON (${upstream.parseError ?? "none"})`);
    const tools = Array.isArray(upstream.parsed.tools) ? (upstream.parsed.tools as Item[]) : [];
    assert.ok(tools.some((t) => t.name === "synthetic_tool"), "client tool missing");
    assert.ok(tools.some((t) => t.name === "compress" || t.name === "acp_status"), "ACP tools missing (bypassed normal ACP)");
    const input = Array.isArray(upstream.parsed.input) ? (upstream.parsed.input as Item[]) : [];
    const sysDev = input.filter((i) => i.type === "message" && (i.role === "developer" || i.role === "system")).map(itemText).join("\n");
    assert.ok(`${typeof upstream.parsed.instructions === "string" ? upstream.parsed.instructions : ""}\n${sysDev}`.includes(fixture.instructions), "instructions altered or missing");

    const textBlob = input.filter((i) => i.type === "message").map(itemText).join("\n");
    for (const t of fixture.textItems) {
        if (excluded.has(t.start)) {
            assert.ok(!textBlob.includes(t.start), `folded item ${t.start} remained raw`);
            continue;
        }
        assert.ok(textBlob.includes(t.start) && textBlob.includes(t.end), `missing text markers for item ${t.index}`);
    }
    assert.ok(textBlob.includes("FINAL_USER_TURN_SENTINEL 继续处理"), "final user turn missing");

    const seenUrls = new Set<string>();
    const calls = new Map<string, Item>();
    const outputs = new Map<string, Item>();
    for (const item of input) {
        if (item.type === "message" && Array.isArray(item.content)) {
            for (const p of item.content) if (p && typeof p === "object" && (p as Item).type === "input_image" && typeof (p as Item).image_url === "string") seenUrls.add(String((p as Item).image_url));
        } else if (item.type === "function_call" && typeof item.call_id === "string") calls.set(item.call_id, item);
        else if (item.type === "function_call_output" && typeof item.call_id === "string") outputs.set(item.call_id, item);
    }
    for (const img of fixture.images) {
        assert.ok(textBlob.includes(img.sentinel) && seenUrls.has(img.url), `image altered or dropped: ${img.sentinel}`);
    }
    for (const pair of fixture.toolPairs) {
        assert.equal(calls.get(pair.callId)?.arguments, pair.argumentsText, `tool arguments must stay byte-exact: ${pair.callId}`);
        assert.ok(String(outputs.get(pair.callId)?.output ?? "").includes(pair.outputSentinel), `missing tool output: ${pair.outputSentinel}`);
    }
}

function assertStringLimit413(res: { status: number; headers: http.IncomingHttpHeaders; bodyText: string }, stage: "parse" | "prepare"): void {
    assert.equal(res.status, 413, `expected 413 (${stage}), got ${res.status}: ${res.bodyText}`);
    assert.equal(res.headers["x-bili-retryable"], "false");
    const err = (ORIGINAL_JSON_PARSE(res.bodyText) as { error?: { type?: string; code?: string; stage?: string; retryable?: boolean } }).error;
    assert.equal(err?.type, "request_too_large");
    assert.equal(err?.code, "responses_string_too_long");
    assert.equal(err?.stage, stage);
    assert.equal(err?.retryable, false);
}

async function createHarness(opts?: {
    preserveRecentTokens?: number;
    injectNudge?: boolean;
    onRequest?: (req: UpstreamReq, callIndex: number, res: http.ServerResponse) => void;
}) {
    const tmpDir = fs.mkdtempSync(path.join(TMP_ROOT, "case-"));
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const modelContextLimit = 5_000_000;
    const kernelConfig = defaultConfig(modelContextLimit);
    if (opts?.preserveRecentTokens !== undefined) kernelConfig.preserveRecentTokens = opts.preserveRecentTokens;

    const requests: UpstreamReq[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const rawBuffer = Buffer.concat(chunks);
            const bodyText = ORIGINAL_BUFFER_TO_STRING.call(rawBuffer, "utf8");
            let parsed: Item | null = null;
            let parseError: string | undefined;
            try { parsed = ORIGINAL_JSON_PARSE(bodyText) as Item; } catch (err) { parseError = err instanceof Error ? err.message : String(err); }
            const recorded: UpstreamReq = { url: req.url ?? "", headers: req.headers, rawBuffer, bodyText, parsed, parseError };
            requests.push(recorded);
            if (opts?.onRequest) return opts.onRequest(recorded, requests.length - 1, res);
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            res.end(completed(`resp_ok_${requests.length}`, 2000));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;

    const proxy = await startServer({
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { [MODEL]: { context: modelContextLimit } } } },
        modelContextLimit,
        kernelConfig,
        compress: { injectTool: true, injectNudge: opts?.injectNudge ?? false, modelContextLimit },
        promptCache: { routing: "auto" },
        sessionHeader: "x-acp-session",
        log: false,
        logFile: path.join(tmpDir, "bili.log"),
        debug: false,
        passthrough: false,
        autoUpdate: false,
        advisoryCheck: false,
        releaseNotesCheck: false,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        passthroughSource: null,
        autoRestartOnUpdate: false,
        updateTag: "latest",
        mitm: { enabled: false, domains: [] },
    });
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const targetUrl = `http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}/backend-api/codex/responses`;

    const post = (body: Buffer, extraHeaders: Record<string, string> = {}) =>
        new Promise<{ status: number; headers: http.IncomingHttpHeaders; bodyText: string }>((resolve, reject) => {
            const req = http.request(targetUrl, {
                method: "POST",
                headers: {
                    "content-type": "application/json",
                    "content-length": String(body.byteLength),
                    authorization: "Bearer synthetic-only",
                    "user-agent": "codex_exec/0.147.0 (synthetic-http-test)",
                    originator: "codex_exec",
                    ...extraHeaders,
                },
            }, (res) => {
                const chunks: Buffer[] = [];
                res.on("data", (c: Buffer) => chunks.push(c));
                res.on("end", () => resolve({ status: res.statusCode ?? 0, headers: res.headers, bodyText: ORIGINAL_BUFFER_TO_STRING.call(Buffer.concat(chunks), "utf8") }));
            });
            req.on("error", reject);
            req.end(body);
        });

    const close = async () => {
        proxy.close();
        proxy.closeIdleConnections?.();
        proxy.closeAllConnections?.();
        upstream.close();
        upstream.closeIdleConnections?.();
        upstream.closeAllConnections?.();
        await Promise.all([once(proxy, "close"), once(upstream, "close")]);
    };

    return { requests, post, close };
}

test("large uncompressed HTTP /backend-api/codex/responses passes ACP without whole-body decode (with positive control)", { timeout: 60000 }, async () => {
    const sid = `http-plain-${randomUUID()}`;
    const fixture = buildFixture(sid);
    const control = await withByteGuard({ failOnMarker: ITEM_OVERFLOW_MARKER }, async () => {
        assert.throws(() => fixture.rawBuffer.toString("utf8"), { code: "ERR_STRING_TOO_LONG" });
        const single = Buffer.from(ORIGINAL_JSON_STRINGIFY({ text: "SINGLE_ITEM_OVERFLOW_SENTINEL" }), "utf8");
        assert.throws(() => single.toString("utf8"), { code: "ERR_STRING_TOO_LONG" });
    });
    assert.equal(control.wholeHits, 1, "positive control must catch whole-body decode");
    assert.equal(control.markerHits, 1, "positive control must catch single-item marker decode");

    const harness = await createHarness();
    try {
        const { result, wholeHits } = await withByteGuard({}, () => harness.post(fixture.rawBuffer, { "session-id": sid, "thread-id": sid }));
        assert.equal(wholeHits, 0, "inbound path must not decode the entire request buffer");
        assert.equal(result.status, 200, `expected 200, got ${result.status}: ${result.bodyText}`);
        assert.equal(harness.requests.length, 1);

        const upstream = harness.requests[0];
        assert.equal(upstream.url, "/backend-api/codex/responses");
        assert.equal(upstream.headers.authorization, "Bearer synthetic-only");
        assert.equal(upstream.headers["session-id"], sid);
        assert.ok(typeof upstream.headers[BILI_HOP_HEADER] === "string", "missing bili hop header");
        assert.equal(upstream.parsed?.prompt_cache_key, sid);
        assertIntact(upstream, fixture);

        const session = peekSession(sid);
        assert.ok(session && session.stats.requests === 1 && session.stats.lastInputTokens === 2000);
        const indexedImages = session.incomingImageIndex ? [...session.incomingImageIndex.values()].reduce((n, list) => n + list.length, 0) : 0;
        assert.equal(indexedImages, fixture.images.length);
    } finally {
        await harness.close();
    }
});

test("large gzip HTTP /backend-api/codex/responses decodes safely and respects decode limits", { timeout: 60000 }, async () => {
    const sid = `http-gzip-${randomUUID()}`;
    const fixture = buildFixture(sid);
    const compressed = zlib.gzipSync(fixture.rawBuffer);
    assert.ok(compressed.byteLength < fixture.rawBuffer.byteLength);
    const harness = await createHarness();
    const prevCap = process.env.BILI_DECODED_BODY_BYTES;
    try {
        process.env.BILI_DECODED_BODY_BYTES = String(MiB);
        const overCap = await harness.post(compressed, { "session-id": `${sid}-over`, "thread-id": `${sid}-over`, "content-encoding": "gzip" });
        assert.equal(overCap.status, 413, `expected 413 over decode cap, got ${overCap.status}: ${overCap.bodyText}`);
        assert.equal((ORIGINAL_JSON_PARSE(overCap.bodyText) as { error?: { stage?: string } }).error?.stage, "decode");
        assert.equal(harness.requests.length, 0, "over-cap gzip request must not reach upstream");

        process.env.BILI_DECODED_BODY_BYTES = String(fixture.rawBuffer.byteLength);
        const { result, wholeHits } = await withByteGuard({}, () =>
            harness.post(compressed, { "session-id": sid, "thread-id": sid, "content-encoding": "gzip" }),
        );
        assert.equal(wholeHits, 0, "gzip inbound path must not decode the entire buffer");
        assert.equal(result.status, 200, `expected 200 at exact decode cap, got ${result.status}: ${result.bodyText}`);
        assert.equal(harness.requests.length, 1);
        assert.equal(harness.requests[0].headers["content-encoding"], undefined);
        assert.equal(harness.requests[0].parsed?.prompt_cache_key, sid);
        assertIntact(harness.requests[0], fixture);
        assert.equal(peekSession(sid)?.stats.requests, 1);
    } finally {
        if (prevCap === undefined) delete process.env.BILI_DECODED_BODY_BYTES;
        else process.env.BILI_DECODED_BODY_BYTES = prevCap;
        await harness.close();
    }
});

test("large HTTP /backend-api/codex/responses executes ACP compression without dropping non-folded items or images", { timeout: 60000 }, async () => {
    const sid = `http-compress-${randomUUID()}`;
    const fixture = buildFixture(sid);
    let foldedSentinels = new Set<string>();
    const harness = await createHarness({
        preserveRecentTokens: 0,
        injectNudge: true,
        onRequest: (recorded, callIndex, res) => {
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            if (callIndex === 0) {
                const input = Array.isArray(recorded.parsed?.input) ? (recorded.parsed.input as Item[]) : [];
                const tagged = input
                    .filter((item) => item.type === "message")
                    .map((item) => ({ text: itemText(item), ref: ACP_TAG_RE.exec(itemText(item))?.[1] }))
                    .flatMap(({ text, ref }) => {
                        const hit = ref && fixture.textItems.find((t) => t.index >= 1 && t.index <= 6 && text.includes(t.start));
                        return ref && hit ? [{ ref, sentinel: hit.start }] : [];
                    });
                assert.ok(tagged.length >= 4, `expected >=4 tagged early text items, got ${tagged.length}`);
                const slice = tagged.slice(0, 4);
                foldedSentinels = new Set(slice.map((c) => c.sentinel));
                const args = ORIGINAL_JSON_STRINGIFY({ content: [{ startId: slice[0].ref, endId: slice[3].ref, topic: "early synthetic unicode history", summary: COMPRESS_SUMMARY }] });
                res.write(fcEvents("call_http_fold", args));
                res.end(completed("resp_fold_1", 4000));
                return;
            }
            res.end(completed("resp_fold_2", 1000));
        },
    });
    try {
        const { result, wholeHits } = await withByteGuard({}, () => harness.post(fixture.rawBuffer, { "session-id": sid, "thread-id": sid }));
        assert.equal(wholeHits, 0, "compression turn must not decode the entire inbound buffer");
        assert.equal(result.status, 200, `expected 200, got ${result.status}: ${result.bodyText}`);
        assert.equal(harness.requests.length, 2);
        assertIntact(harness.requests[0], fixture);
        assert.equal(foldedSentinels.size, 4);
        assertIntact(harness.requests[1], fixture, foldedSentinels);
        assert.ok(harness.requests[1].bodyText.includes(COMPRESS_SUMMARY));
        assert.ok(harness.requests[1].rawBuffer.byteLength < harness.requests[0].rawBuffer.byteLength);
        const session = peekSession(sid);
        assert.ok(session?.state.blocks.some((b) => b.active));
        assert.equal(session?.stats.lastInputTokens, 1000);
    } finally {
        await harness.close();
    }
});

test("single-item parse and prepare ERR_STRING_TOO_LONG return non-retryable 413 without forwarding", { timeout: 60000 }, async () => {
    const sid = `http-limit-${randomUUID()}`;
    const itemFixture = buildFixture(sid, "SINGLE_ITEM_OVERFLOW_SENTINEL");
    const normalFixture = buildFixture(`${sid}-prep`);
    const harness = await createHarness();
    try {
        const parseRun = await withByteGuard({ failOnMarker: ITEM_OVERFLOW_MARKER }, () =>
            harness.post(itemFixture.rawBuffer, { "session-id": sid, "thread-id": sid }),
        );
        assert.equal(parseRun.wholeHits, 0, "single-item overflow must not trigger whole-body decode");
        assert.equal(parseRun.markerHits, 1, "single-item overflow hook must fire once");
        assertStringLimit413(parseRun.result, "parse");
        assert.equal(harness.requests.length, 0, "parse-stage overflow must not reach upstream");

        let injected = false;
        JSON.stringify = function patchedStringify(value: unknown, replacer?: unknown, space?: unknown): string {
            if (!injected && value && typeof value === "object" && !Array.isArray(value)) {
                const tools = (value as Item).tools;
                if (Array.isArray((value as Item).input) && Array.isArray(tools) && tools.some((t) => (t as Item)?.name === "compress" || (t as Item)?.name === "acp_status")) {
                    injected = true;
                    throw new RangeError("Invalid string length");
                }
            }
            return ORIGINAL_JSON_STRINGIFY(value, replacer as ((this: unknown, key: string, value: unknown) => unknown) | undefined, space as string | number | undefined);
        } as typeof JSON.stringify;
        try {
            const prepRes = await harness.post(normalFixture.rawBuffer, { "session-id": `${sid}-prep`, "thread-id": `${sid}-prep` });
            assert.equal(injected, true, "prepare-stage overflow hook must fire");
            assertStringLimit413(prepRes, "prepare");
            assert.equal(harness.requests.length, 0, "prepare-stage overflow must not reach upstream");
        } finally {
            JSON.stringify = ORIGINAL_JSON_STRINGIFY;
        }
    } finally {
        await harness.close();
    }
});

test("ordinary malformed large Responses JSON under MAX_STRING_LENGTH preserves #806 verbatim relay", { timeout: 60000 }, async () => {
    const sid = `http-malformed-${randomUUID()}`;
    const fixture = buildFixture(sid);
    const truncated = fixture.rawBuffer.subarray(0, fixture.rawBuffer.byteLength - 64);
    const harness = await createHarness();
    try {
        const res = await harness.post(truncated, { "session-id": sid, "thread-id": sid });
        assert.equal(res.status, 200);
        assert.equal(harness.requests.length, 1);
        assert.ok(harness.requests[0].parseError, "truncated fixture must remain invalid JSON");
        assert.ok(harness.requests[0].rawBuffer.equals(truncated), "ordinary malformed JSON must stay byte-identical per #806");
    } finally {
        await harness.close();
    }
});
