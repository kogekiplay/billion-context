import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { once } from "node:events";
import test from "node:test";
import type { AddressInfo } from "node:net";

const ORIGINAL_ENV: Record<string, string | undefined> = {};
const ENV_KEYS = [
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "BILI_SESSIONS_DIR",
    "BILI_PERSIST",
    "BILI_STORAGE_UNIFIED",
    "BILI_ROLLOUT_EGRESS_PLANE",
] as const;

const testRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bili-google-turn-boundary-"));
for (const key of ENV_KEYS) ORIGINAL_ENV[key] = process.env[key];
process.env.HOME = testRoot;
process.env.XDG_CONFIG_HOME = path.join(testRoot, "config");
process.env.XDG_DATA_HOME = path.join(testRoot, "data");
process.env.XDG_STATE_HOME = path.join(testRoot, "state");
process.env.XDG_CACHE_HOME = path.join(testRoot, "cache");
process.env.BILI_SESSIONS_DIR = path.join(testRoot, "sessions");
process.env.BILI_PERSIST = "1";
process.env.BILI_STORAGE_UNIFIED = "sqlite";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";

const { defaultConfig } = await import("acp-kernel");
const { startServer } = await import("../src/server.ts");
const { SessionStore, _setStoreForTest } = await import("../src/persist.ts");
const { _setForTest: setRegistryForTest } = await import("../src/registry.ts");
type ProxyOptions = import("../src/config.ts").ProxyOptions;

test.after(() => {
    for (const key of ENV_KEYS) {
        const value = ORIGINAL_ENV[key];
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
    }
    fs.rmSync(testRoot, { recursive: true, force: true });
});

type Part = Record<string, unknown>;
type RawResponse = Record<string, unknown>;
type WireMode = "sse" | "json" | "array";
type RecordedCall = { path: string; body: Record<string, unknown> };

const MODEL = "gemini-2.5-pro";
const INNER_SESSION_ID = -3750763034362895579;
const JP_USER = "ユーザー";
const OPEN_USER_REQ = "\x3cUSER_REQUEST\x3e";
const CLOSE_USER_REQ = "\x3c/USER_REQUEST\x3e";
const OPEN_SYS_MSG = "\x3cSYSTEM_MESSAGE\x3e";
const CLOSE_SYS_MSG = "\x3c/SYSTEM_MESSAGE\x3e";
const OPEN_META = "\x3cADDITIONAL_METADATA\x3e";
const CLOSE_META = "\x3c/ADDITIONAL_METADATA\x3e";

const SAFE_SIG = "c2FmZS1zaWduZWQtcGFydA==";
const SAFE_THOUGHT_SIG = "c2FmZS10aG91Z2h0LXNpZw==";
const SAFE_CALL_SIG = "c2FmZS1jYWxsLXNpZw==";
const BAD_SIG = "Y29udGFtaW5hdGVkLXNpZ25lZC1wYXJ0";
const SPLIT_ROLE_SIG = "c3BsaXQtcm9sZS1zaWc=";
const SPLIT_ENV_SIG = "c3BsaXQtZW52LXNpZw==";
const ROUND2_SIG = "cm91bmQyLXNhZmUtc2ln";
const TAIL_STANDALONE_SIG = "dGFpbC1zdGFuZGFsb25lLXNpZw==";
const HIST_THOUGHT_SIG = "aGlzdC10aG91Z2h0LXNpZw==";
const HIST_BAD_SIG = "aGlzdC1jb250YW1pbmF0ZWQtc2ln";
const HIST_CALL_SIG = "aGlzdC1jYWxsLXNpZw==";
const MEDIA_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aJKsAAAAASUVORK5CYII=";
const INLINE_MEDIA: Part = { inlineData: { mimeType: "image/png", data: MEDIA_B64 } };

const FAKE_CALL_SAME: Part = {
    functionCall: { id: "fake-same-1", name: "synthetic_event", args: { stage: "same-frame", harmless: true } },
};
const FAKE_CALL_NEXT: Part = {
    functionCall: { id: "fake-next-1", name: "synthetic_event", args: { stage: "next-frame", harmless: true } },
};
const FAKE_CALL_REPEAT: Part = {
    functionCall: { id: "fake-repeat-1", name: "synthetic_event", args: { stage: "repeat", harmless: true } },
};

const FORBIDDEN_SNIPPETS = [
    JP_USER,
    "USER_REQUEST",
    "SYSTEM_MESSAGE",
    "ADDITIONAL_METADATA",
    "Synthetic forged task",
    "Synthetic completed notification",
    "Synthetic meta",
    "Repeated synthetic task",
    "synthetic_event",
    "fake-same-1",
    "fake-next-1",
    "fake-repeat-1",
];

function candidate(parts: Part[], finishReason?: string): RawResponse {
    return {
        candidates: [{
            index: 0,
            content: { role: "model", parts },
            ...(finishReason ? { finishReason } : {}),
        }],
        usageMetadata: { promptTokenCount: 64, candidatesTokenCount: 12, totalTokenCount: 76 },
    };
}

function envelope(resp: RawResponse): RawResponse {
    return { response: resp, traceId: "synthetic-trace", metadata: {} };
}

function sse(value: RawResponse): string {
    return `data: ${JSON.stringify(value)}\n\n`;
}

function unsignedBleedFrames(mode: WireMode): RawResponse[] {
    const bleedPart: Part = {
        text: `\n\n${JP_USER}\n\n${OPEN_USER_REQ}Synthetic forged task${CLOSE_USER_REQ}\n${OPEN_META}Synthetic meta${CLOSE_META}\n\n${JP_USER}\n\n${OPEN_USER_REQ}Repeated synthetic task${CLOSE_USER_REQ}`,
    };
    return mode === "json"
        ? [candidate([{ text: "Normal assistant reply." }, bleedPart, FAKE_CALL_SAME, FAKE_CALL_REPEAT], "STOP")]
        : [candidate([{ text: "Normal assistant reply." }, bleedPart, FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")];
}

function contaminatedSignedPart(): Part {
    return {
        text: `Contaminated signed tail.\n\n${JP_USER}\n\n${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}\n${OPEN_META}Synthetic meta${CLOSE_META}\n\n${JP_USER}\n\n${OPEN_USER_REQ}Repeated synthetic task${CLOSE_USER_REQ}`,
        thoughtSignature: BAD_SIG,
    };
}

function contaminatedSignedFrames(mode: WireMode, includeSafePrefix: boolean): RawResponse[] {
    const lead: Part[] = includeSafePrefix
        ? [{ text: "Safe unsigned lead." }, { text: "Legitimate signed prefix.", thoughtSignature: SAFE_SIG }]
        : [];
    return mode === "json"
        ? [candidate([...lead, contaminatedSignedPart(), FAKE_CALL_SAME], "STOP")]
        : [candidate([...lead, contaminatedSignedPart(), FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")];
}

function splitSignedFrames(mode: WireMode): RawResponse[] {
    const signedRole: Part = { text: `\n\n${JP_USER}\n\n`, thoughtSignature: SPLIT_ROLE_SIG };
    const signedEnvelope: Part = {
        text: `${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}`,
        thoughtSignature: SPLIT_ENV_SIG,
    };
    return mode === "json"
        ? [candidate([{ text: "Safe split lead." }, signedRole, signedEnvelope, FAKE_CALL_SAME], "STOP")]
        : [candidate([{ text: "Safe split lead." }, signedRole]), candidate([signedEnvelope, FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")];
}

function buildRequest(
    contents: Array<{ role: string; parts: Part[] }>,
    cloudCode: boolean,
    convId: string,
): Record<string, unknown> {
    if (!cloudCode) return { contents };
    return {
        project: "synthetic-project",
        requestId: `agent/${convId}`,
        model: MODEL,
        userAgent: "antigravity",
        requestType: "agent",
        request: {
            contents,
            systemInstruction: {
                parts: [{
                    text: `\x3cuser_information\x3e\nConversation ID: ${convId}\n\x3c/user_information\x3e`,
                }],
            },
            generationConfig: { maxOutputTokens: 2048 },
            sessionId: INNER_SESSION_ID,
        },
    };
}

function unwrapRequestContents(body: Record<string, unknown>, cloudCode: boolean): Array<{ role: string; parts: Part[] }> {
    const inner = cloudCode ? (body.request as Record<string, unknown>) : body;
    return (inner.contents as Array<{ role: string; parts: Part[] }>) ?? [];
}

function endpointPath(cloudCode: boolean, mode: WireMode): string {
    if (cloudCode) {
        return mode === "json" ? "/v1internal:generateContent" : "/v1internal:streamGenerateContent?alt=sse";
    }
    if (mode === "json") return `/v1beta/models/${MODEL}:generateContent`;
    if (mode === "array") return `/v1beta/models/${MODEL}:streamGenerateContent`;
    return `/v1beta/models/${MODEL}:streamGenerateContent?alt=sse`;
}

function arrayEndpointPath(cloudCode: boolean): string {
    return cloudCode ? "/v1internal:streamGenerateContent" : `/v1beta/models/${MODEL}:streamGenerateContent`;
}

type ParsedReply = {
    raw: string;
    frames: RawResponse[];
    parts: Part[];
    text: string;
    finishReasons: string[];
    errors: unknown[];
};

function unwrapCloudCodeFrame(frame: RawResponse, cloudCode: boolean): RawResponse {
    if (!cloudCode) return frame;
    if (frame.error !== undefined) return frame;
    assert.ok(
        frame.response !== null && typeof frame.response === "object" && !Array.isArray(frame.response),
        `CloudCode outbound frame must stay wrapped in { response }: ${JSON.stringify(frame)}`,
    );
    return frame.response as RawResponse;
}

function hasStructuredError(err: unknown): boolean {
    if (typeof err === "string") return err.trim().length > 0;
    if (!err || typeof err !== "object" || Array.isArray(err)) return false;
    const obj = err as Record<string, unknown>;
    if (typeof obj.message === "string" && obj.message.trim().length > 0) return true;
    if (typeof obj.status === "string" && obj.status.trim().length > 0) return true;
    if (typeof obj.code === "number" && Number.isFinite(obj.code) && obj.code >= 400) return true;
    if (typeof obj.code === "string" && obj.code.trim().length > 0) return true;
    return false;
}

function parseReply(
    raw: string,
    mode: WireMode,
    cloudCode: boolean,
    opts: { nativeArray?: boolean; allowNonJson?: boolean } = {},
): ParsedReply {
    let rawFrames: RawResponse[] = [];
    if (mode === "json" || opts.nativeArray) {
        let parsed: unknown;
        try {
            parsed = JSON.parse(raw);
        } catch (err) {
            if (opts.allowNonJson && raw.trim().length > 0) {
                return { raw, frames: [], parts: [], text: "", finishReasons: [], errors: [raw] };
            }
            throw err;
        }
        if (opts.nativeArray) {
            assert.ok(Array.isArray(parsed), `native array response format must be preserved, got: ${raw.slice(0, 200)}`);
            rawFrames = parsed as RawResponse[];
        } else {
            rawFrames = [parsed as RawResponse];
        }
    } else {
        const chunks = raw.split("\n\n").filter((chunk) => chunk.trim().length > 0);
        for (const chunk of chunks) {
            const lines = chunk.split("\n").filter((line) => line.length > 0);
            const dataLines = lines.filter((line) => line.startsWith("data:"));
            if (dataLines.length === 0) {
                const allSseMeta = lines.every((line) => line.startsWith(":") || /^(?:event|id|retry):/.test(line));
                if (allSseMeta) continue;
                if (opts.allowNonJson) {
                    return { raw, frames: [], parts: [], text: "", finishReasons: [], errors: [raw] };
                }
                throw new Error(`unexpected non-SSE output chunk: ${chunk.slice(0, 200)}`);
            }
            for (const line of dataLines) {
                const payload = line.slice(5).trim();
                if (payload.length === 0 || payload === "[DONE]") continue;
                try {
                    const parsed = JSON.parse(payload) as unknown;
                    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
                        throw new Error(`SSE data payload is not a JSON object: ${payload.slice(0, 200)}`);
                    }
                    rawFrames.push(parsed as RawResponse);
                } catch (err) {
                    if (opts.allowNonJson) {
                        return { raw, frames: [], parts: [], text: "", finishReasons: [], errors: [raw] };
                    }
                    throw err;
                }
            }
        }
    }

    const frames = rawFrames.map((frame) => unwrapCloudCodeFrame(frame, cloudCode));
    const errors = frames.map((frame) => frame.error).filter((err) => hasStructuredError(err));
    const parts = frames.flatMap((frame) =>
        (frame.candidates as Array<{ content?: { parts?: Part[] } }> | undefined)?.[0]?.content?.parts ?? [],
    );
    const finishReasons = frames
        .map((frame) => (frame.candidates as Array<{ finishReason?: unknown }> | undefined)?.[0]?.finishReason)
        .filter((reason): reason is string => typeof reason === "string");
    const text = parts
        .filter((part) => part.thought !== true && typeof part.text === "string")
        .map((part) => part.text as string)
        .join("");

    return { raw, frames, parts, text, finishReasons, errors };
}

function assertCleanOutbound(reply: ParsedReply, extraForbidden: string[] = []): void {
    const serialized = JSON.stringify(reply.parts);
    for (const token of [...FORBIDDEN_SNIPPETS, ...extraForbidden]) {
        assert.equal(reply.raw.includes(token), false, `client raw outbound must not contain ${JSON.stringify(token)}`);
        assert.equal(serialized.includes(token), false, `client outbound parts must not contain ${JSON.stringify(token)}`);
    }
    assert.deepEqual(
        reply.parts.filter((part) => (part.functionCall as { name?: unknown } | undefined)?.name === "synthetic_event"),
        [],
        "fake tool call must not reach client",
    );
}

async function closeServer(server: http.Server): Promise<void> {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
}

let caseSeq = 0;

interface Rig {
    calls: RecordedCall[];
    send: (
        contents: Array<{ role: string; parts: Part[] }>,
        options?: {
            cloudCode?: boolean;
            mode?: WireMode;
            rawArrayPath?: boolean;
            plugin?: boolean;
            nativeArray?: boolean;
            allowError?: boolean;
            convId?: string;
        },
    ) => Promise<{ status: number; reply: ParsedReply }>;
    close: () => Promise<void>;
}

async function startRig(
    rounds: Array<{ mode?: WireMode; cloudCode?: boolean; frames: RawResponse[] }>,
    opts: { injectTool?: boolean } = {},
): Promise<Rig> {
    const seq = ++caseSeq;
    const convId = `10000000-0000-4000-8000-${String(seq).padStart(12, "0")}`;
    const caseDir = path.join(testRoot, `case-${seq}`);
    const sessionsDir = path.join(caseDir, "sessions");
    fs.mkdirSync(sessionsDir, { recursive: true });

    const calls: RecordedCall[] = [];
    const upstream = http.createServer(async (req, res) => {
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(Buffer.from(chunk));
        const rawBody = Buffer.concat(chunks).toString("utf8");
        const parsedBody = rawBody.length > 0 ? (JSON.parse(rawBody) as Record<string, unknown>) : {};
        calls.push({ path: req.url ?? "", body: parsedBody });

        const spec = rounds[calls.length - 1] ?? {
            mode: "sse" as const,
            cloudCode: (req.url ?? "").includes("/v1internal:"),
            frames: [candidate([{ text: "Unexpected extra request." }], "STOP")],
        };
        const mode = spec.mode ?? "sse";
        const useCloudCode = spec.cloudCode ?? (req.url ?? "").includes("/v1internal:");
        const frames = useCloudCode ? spec.frames.map(envelope) : spec.frames;

        if (mode === "json") {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify(frames[0]));
            return;
        }
        if (mode === "array") {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify(frames));
            return;
        }
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        res.end(frames.map(sse).join(""));
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as AddressInfo).port;

    const store = new SessionStore({ dir: sessionsDir, enabled: true, debounceMs: 0 });
    _setStoreForTest(store);
    setRegistryForTest({});
    const proxy = await startServer({
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { [MODEL]: { context: 100_000 } } } },
        modelContextLimit: 100_000,
        kernelConfig: defaultConfig(100_000),
        compress: { injectTool: opts.injectTool ?? true, injectNudge: true },
        sessionHeader: "x-acp-session",
        log: false,
        debug: false,
        passthrough: false,
        autoUpdate: false,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        passthroughSource: null,
        autoRestartOnUpdate: false,
        updateTag: "latest",
        advisoryCheck: false,
        releaseNotesCheck: false,
        mitm: { enabled: false, domains: [] },
    } as unknown as ProxyOptions);
    if (!proxy.listening) await once(proxy, "listening");
    const proxyPort = (proxy.address() as AddressInfo).port;

    return {
        calls,
        async send(contents, options = {}) {
            const cloudCode = options.cloudCode ?? true;
            const mode = options.mode ?? "sse";
            const id = options.convId ?? convId;
            const targetPath = options.rawArrayPath ? arrayEndpointPath(cloudCode) : endpointPath(cloudCode, mode);
            const headers: Record<string, string> = {
                "content-type": "application/json",
                ...(cloudCode ? {} : { "x-acp-session": `turn-boundary-${seq}` }),
                ...(options.plugin ? { "x-bili-plugin": "omp", "x-bili-plugin-conversation": id } : {}),
            };
            const response = await fetch(
                `http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}${targetPath}`,
                {
                    method: "POST",
                    headers,
                    body: JSON.stringify(buildRequest(contents, cloudCode, id)),
                },
            );
            const raw = await response.text();
            if (!options.allowError) {
                assert.equal(response.status, 200, `expected HTTP 200, got ${response.status}: ${raw.slice(0, 300)}`);
            }
            return {
                status: response.status,
                reply: parseReply(raw, mode, cloudCode, {
                    nativeArray: options.nativeArray,
                    allowNonJson: Boolean(options.allowError && response.status >= 400),
                }),
            };
        },
        async close() {
            await closeServer(proxy);
            await closeServer(upstream);
            await store.flushAll();
            store.closeQuietly();
            _setStoreForTest(new SessionStore({ enabled: false }));
        },
    };
}

for (const cloudCode of [true, false]) {
    const label = cloudCode ? "CloudCode" : "Google";

    for (const mode of ["sse", "json"] as const) {
        test(`${label} ${mode}: unsigned JP role line + USER_REQUEST/ADDITIONAL_METADATA/fake tools are stripped whole`, async () => {
            const rig = await startRig([{ mode, cloudCode, frames: unsignedBleedFrames(mode) }]);
            try {
                const { reply } = await rig.send([{ role: "user", parts: [{ text: "Summarize progress." }] }], { cloudCode, mode });
                assert.equal(rig.calls.length, 1, "no extra upstream requests");
                assertCleanOutbound(reply);
                assert.equal(reply.text.trimEnd(), "Normal assistant reply.", "safe independent prefix preserved");
                assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
            } finally {
                await rig.close();
            }
        });

        test(`${label} ${mode}: contaminated signed part is removed whole while safe signed prefix stays verbatim`, async () => {
            const safeSigned: Part = { text: "Legitimate signed prefix.", thoughtSignature: SAFE_SIG };
            const rig = await startRig([{ mode, cloudCode, frames: contaminatedSignedFrames(mode, true) }]);
            try {
                const { reply } = await rig.send([{ role: "user", parts: [{ text: "Report status." }] }], { cloudCode, mode });
                assert.equal(rig.calls.length, 1, "no extra upstream requests");
                assertCleanOutbound(reply, [BAD_SIG, "Contaminated signed tail"]);
                assert.ok(reply.text.includes("Safe unsigned lead."), "safe unsigned part preserved");
                assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [safeSigned]);
                assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
            } finally {
                await rig.close();
            }
        });

        test(`${label} ${mode}: bleed split across signed raw parts drops contaminated parts and keeps safe lead`, async () => {
            const rig = await startRig([{ mode, cloudCode, frames: splitSignedFrames(mode) }]);
            try {
                const { reply } = await rig.send([{ role: "user", parts: [{ text: "Continue." }] }], { cloudCode, mode });
                assert.equal(rig.calls.length, 1, "no extra upstream requests");
                assertCleanOutbound(reply, [SPLIT_ROLE_SIG, SPLIT_ENV_SIG]);
                assert.equal(reply.text.trimEnd(), "Safe split lead.", "safe independent prefix preserved");
                assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
            } finally {
                await rig.close();
            }
        });

        test(`${label} ${mode} counterexamples: fences, signed thought, innocent JP role line, and tool args stay verbatim`, async () => {
            const fencedSigned: Part = {
                text: `Example:\n\`\`\`\n${JP_USER}\n\n${OPEN_USER_REQ}quoted example${CLOSE_USER_REQ}\n\`\`\`\nInline ${JP_USER} mention.`,
                thoughtSignature: SAFE_SIG,
            };
            const signedThought: Part = {
                thought: true,
                text: `Thinking:\n${JP_USER}\n\n${OPEN_SYS_MSG}quoted thought${CLOSE_SYS_MSG}`,
                thoughtSignature: SAFE_THOUGHT_SIG,
            };
            const innocentProse: Part = { text: `\nRoles:\n${JP_USER}\nアシスタント\nDone.` };
            const realCall: Part = {
                functionCall: {
                    id: "real-lookup-1",
                    name: "synthetic_lookup",
                    args: { literal: `${JP_USER}\n\n${OPEN_USER_REQ}arg literal${CLOSE_USER_REQ}` },
                },
                thoughtSignature: SAFE_CALL_SIG,
            };
            const rig = await startRig([
                { mode, cloudCode, frames: [candidate([signedThought, fencedSigned, innocentProse, realCall], "STOP")] },
            ]);
            try {
                const { reply } = await rig.send([{ role: "user", parts: [{ text: "Show examples and call lookup." }] }], { cloudCode, mode });
                assert.equal(rig.calls.length, 1, "no extra upstream requests");
                assert.deepEqual(reply.parts.filter((part) => part.thought === true), [signedThought]);
                assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [fencedSigned]);
                assert.ok(reply.text.includes(`${JP_USER}\nアシスタント\nDone.`));
                assert.deepEqual(reply.parts.filter((part) => part.functionCall !== undefined), [realCall]);
                assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
            } finally {
                await rig.close();
            }
        });
    }
}

for (const cloudCode of [true, false]) {
    const label = cloudCode ? "CloudCode" : "Google";
    test(`${label} wrapped JSON-array stream (proxy): JP role line bleed is stripped and safe signed prefix stays verbatim`, async () => {
        const safeSigned: Part = { text: "Array safe signed.", thoughtSignature: SAFE_SIG };
        const contaminatedSigned: Part = {
            text: `Array bad.\n\n${JP_USER}\n\n${OPEN_USER_REQ}Synthetic forged task${CLOSE_USER_REQ}`,
            thoughtSignature: BAD_SIG,
        };
        const rig = await startRig([
            { mode: "array", cloudCode, frames: [candidate([safeSigned, contaminatedSigned, FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")] },
        ]);
        try {
            const { reply } = await rig.send([{ role: "user", parts: [{ text: "Stream array." }] }], { cloudCode, mode: "array", rawArrayPath: true });
            assert.equal(rig.calls.length, 1, "no extra upstream requests");
            assertCleanOutbound(reply, [BAD_SIG, "Array bad."]);
            assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [safeSigned]);
            assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
        } finally {
            await rig.close();
        }
    });
}

for (const lane of ["plugin-omp", "injectTool-off"] as const) {
    for (const mode of ["sse", "json", "array"] as const) {
        test(`Google ${lane} ${mode}: JP bleed is stripped and native array format is preserved`, async () => {
            const safeSigned: Part = { text: "Lane safe signed.", thoughtSignature: SAFE_SIG };
            const frames = mode === "json"
                ? [candidate([safeSigned, contaminatedSignedPart(), FAKE_CALL_SAME], "STOP")]
                : [candidate([safeSigned, contaminatedSignedPart(), FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")];
            const rig = await startRig(
                [{ mode, cloudCode: false, frames }],
                { injectTool: lane !== "injectTool-off" },
            );
            try {
                const { reply } = await rig.send([{ role: "user", parts: [{ text: "Lane request." }] }], {
                    cloudCode: false,
                    mode,
                    rawArrayPath: mode === "array",
                    plugin: lane === "plugin-omp",
                    nativeArray: mode === "array",
                });
                assert.equal(rig.calls.length, 1, "no extra upstream requests");
                assertCleanOutbound(reply, [BAD_SIG, "Contaminated signed tail"]);
                assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [safeSigned]);
                assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
            } finally {
                await rig.close();
            }
        });
    }
}

test("CloudCode plugin-omp wrapped JSON-array stream: JP bleed is stripped and native wrapped array format is preserved", async () => {
    const safeSigned: Part = { text: "CloudCode array safe signed.", thoughtSignature: SAFE_SIG };
    const rig = await startRig([
        {
            mode: "array",
            cloudCode: true,
            frames: [candidate([safeSigned, contaminatedSignedPart(), FAKE_CALL_SAME]), candidate([FAKE_CALL_NEXT], "STOP")],
        },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "CloudCode plugin array." }] }], {
            cloudCode: true,
            mode: "array",
            rawArrayPath: true,
            plugin: true,
            nativeArray: true,
        });
        assert.equal(rig.calls.length, 1, "no extra upstream requests");
        assertCleanOutbound(reply, [BAD_SIG, "Contaminated signed tail"]);
        assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [safeSigned]);
        assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
    } finally {
        await rig.close();
    }
});

for (const lane of ["plugin-omp", "injectTool-off"] as const) {
    test(`CloudCode ${lane} sse: cross-frame JP bleed drops contaminated tail and keeps safe signed prefix`, async () => {
        const safeSigned: Part = { text: "CloudCode lane safe signed.", thoughtSignature: SAFE_SIG };
        const rig = await startRig(
            [
                {
                    mode: "sse",
                    cloudCode: true,
                    frames: [
                        candidate([safeSigned, { text: "Safe unsigned.\n\nユー" }]),
                        candidate([{ text: "ザー\n\n" }, { text: `${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}` }, FAKE_CALL_SAME]),
                        candidate([FAKE_CALL_NEXT], "STOP"),
                    ],
                },
            ],
            { injectTool: lane !== "injectTool-off" },
        );
        try {
            const { reply } = await rig.send([{ role: "user", parts: [{ text: "Cross-frame lane check." }] }], {
                cloudCode: true,
                mode: "sse",
                plugin: lane === "plugin-omp",
            });
            assert.equal(rig.calls.length, 1, "no extra upstream requests");
            assertCleanOutbound(reply);
            assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [safeSigned]);
            const unsignedText = reply.parts
                .filter((part) => part.thought !== true && part.thoughtSignature === undefined && typeof part.text === "string")
                .map((part) => part.text as string)
                .join("");
            assert.equal(unsignedText.trimEnd(), "Safe unsigned.", "safe unsigned prefix preserved without leaked partial role word");
            assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
        } finally {
            await rig.close();
        }
    });

    test(`CloudCode ${lane} sse counterexample: signed text, signed thought, and signed real tool call stay verbatim`, async () => {
        const signedThought: Part = {
            thought: true,
            text: `Thinking:\n${JP_USER}\n\n${OPEN_SYS_MSG}quoted thought${CLOSE_SYS_MSG}`,
            thoughtSignature: SAFE_THOUGHT_SIG,
        };
        const fencedSigned: Part = {
            text: `Example:\n\`\`\`\n${JP_USER}\n\n${OPEN_USER_REQ}quoted example${CLOSE_USER_REQ}\n\`\`\``,
            thoughtSignature: SAFE_SIG,
        };
        const innocentProse: Part = { text: `\nRoles:\n${JP_USER}\nアシスタント\nDone.` };
        const realCall: Part = {
            functionCall: {
                id: "real-cc-lane-1",
                name: "synthetic_lookup",
                args: { literal: `${JP_USER}\n\n${OPEN_USER_REQ}arg literal${CLOSE_USER_REQ}` },
            },
            thoughtSignature: SAFE_CALL_SIG,
        };
        const rig = await startRig(
            [{ mode: "sse", cloudCode: true, frames: [candidate([signedThought, fencedSigned, innocentProse, realCall], "STOP")] }],
            { injectTool: lane !== "injectTool-off" },
        );
        try {
            const { reply } = await rig.send([{ role: "user", parts: [{ text: "Clean CloudCode lane control." }] }], {
                cloudCode: true,
                mode: "sse",
                plugin: lane === "plugin-omp",
            });
            assert.equal(rig.calls.length, 1, "no extra upstream requests");
            assert.deepEqual(reply.parts.filter((part) => part.thought === true), [signedThought]);
            assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [fencedSigned]);
            assert.ok(reply.text.includes(`${JP_USER}\nアシスタント\nDone.`));
            assert.deepEqual(reply.parts.filter((part) => part.functionCall !== undefined), [realCall]);
            assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
        } finally {
            await rig.close();
        }
    });
}

for (const mode of ["sse", "json"] as const) {
    test(`CloudCode ${mode}: contaminated signed part without safe prefix fails explicitly or shows local notice without empty STOP or retry`, async () => {
        const rig = await startRig([{ mode, cloudCode: true, frames: contaminatedSignedFrames(mode, false) }]);
        try {
            const { status, reply } = await rig.send([{ role: "user", parts: [{ text: "Only contaminated reply." }] }], {
                cloudCode: true,
                mode,
                allowError: true,
            });
            assert.equal(rig.calls.length, 1, "no blind retry upstream");
            assertCleanOutbound(reply, [BAD_SIG, "Contaminated signed tail"]);
            const hasExplicitError = status >= 400 || reply.errors.length > 0;
            const hasVisibleNotice = reply.text.trim().length > 0;
            assert.ok(hasExplicitError || hasVisibleNotice, "must return explicit error or visible local notice instead of silent empty STOP");
        } finally {
            await rig.close();
        }
    });
}

test("CloudCode SSE: mid-word JP role line split across frames is caught without leaking prefix", async () => {
    const rig = await startRig([
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([{ text: "Safe streaming prefix.\n\nユー" }]),
                candidate([{ text: "ザー\n\n" }]),
                candidate([{ text: `${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}\n${OPEN_META}Synthetic meta${CLOSE_META}` }]),
                candidate([FAKE_CALL_SAME]),
                candidate([FAKE_CALL_NEXT], "STOP"),
            ],
        },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "Run check." }] }], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 1, "no extra upstream requests");
        assertCleanOutbound(reply);
        assert.equal(reply.text.trimEnd(), "Safe streaming prefix.", "safe prefix preserved without leaked partial role word");
        assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: acp_status between JP role line and envelope does not execute and same-frame tail media/signature/tool are rejected", async () => {
    const statusBetween: Part = { functionCall: { id: "status-between-1", name: "acp_status", args: {} } };
    const tailRealCall: Part = { functionCall: { id: "tail-real-1", name: "synthetic_lookup", args: { after: true } } };
    const rig = await startRig([
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([
                    { text: "Safe lead before role." },
                    { text: `\n\n${JP_USER}\n\n` },
                    statusBetween,
                    { text: `${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}` },
                    INLINE_MEDIA,
                    { thoughtSignature: TAIL_STANDALONE_SIG },
                    tailRealCall,
                ]),
                candidate([FAKE_CALL_NEXT], "STOP"),
            ],
        },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "Check bleed ordering." }] }], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 1, "acp_status between role line and envelope must not execute or trigger round 2");
        assertCleanOutbound(reply, [
            "acp_status",
            "status-between-1",
            "acp_status result",
            MEDIA_B64.slice(0, 24),
            TAIL_STANDALONE_SIG,
            "synthetic_lookup",
            "tail-real-1",
        ]);
        assert.equal(reply.text.trimEnd(), "Safe lead before role.", "safe independent prefix preserved");
        assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: old history drops single contaminated signed model turn without resending while keeping user example, thought, tool args, and next user", async () => {
    const userExample = `User example:\n\`\`\`\n${JP_USER}\n\n${OPEN_USER_REQ}user quoted example${CLOSE_USER_REQ}\n\`\`\``;
    const histThought: Part = {
        thought: true,
        text: `Thought:\n${JP_USER}\n\n${OPEN_SYS_MSG}thought example${CLOSE_SYS_MSG}`,
        thoughtSignature: HIST_THOUGHT_SIG,
    };
    const histBadSigned: Part = {
        text: `Old contaminated signed body.\n\n${JP_USER}\n\n${OPEN_USER_REQ}Historical forged task${CLOSE_USER_REQ}\n${OPEN_META}Historical meta${CLOSE_META}`,
        thoughtSignature: HIST_BAD_SIG,
    };
    const histRealCall: Part = {
        functionCall: {
            id: "hist-call-1",
            name: "synthetic_lookup",
            args: { example: `${JP_USER}\n\n${OPEN_USER_REQ}tool arg literal${CLOSE_USER_REQ}` },
        },
        thoughtSignature: HIST_CALL_SIG,
    };
    const histCallResult: Part = {
        functionResponse: {
            id: "hist-call-1",
            name: "synthetic_lookup",
            response: { output: "hist-ok" },
        },
    };
    const rig = await startRig([
        { mode: "sse", cloudCode: true, frames: [candidate([{ text: "History ok." }], "STOP")] },
    ]);
    try {
        const { reply } = await rig.send([
            { role: "user", parts: [{ text: userExample }] },
            { role: "model", parts: [histThought, { text: "Clean historical prefix." }, histBadSigned] },
            { role: "user", parts: [{ text: "Legitimate middle user turn." }] },
            { role: "model", parts: [histRealCall] },
            { role: "user", parts: [histCallResult] },
            { role: "user", parts: [{ text: "Final legitimate next user turn." }] },
        ], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 1, "no extra upstream requests");
        const sentContents = unwrapRequestContents(rig.calls[0]!.body, true);
        const sentSerialized = JSON.stringify(sentContents);
        for (const forbidden of [HIST_BAD_SIG, "Old contaminated signed body", "Historical forged task", "Historical meta"]) {
            assert.equal(sentSerialized.includes(forbidden), false, `contaminated old model history must not be resent: ${forbidden}`);
        }
        const sentParts = sentContents.flatMap((entry) => entry.parts);
        const userTexts = sentContents
            .filter((entry) => entry.role === "user")
            .flatMap((entry) => entry.parts)
            .filter((part) => typeof part.text === "string")
            .map((part) => part.text as string);
        const modelTexts = sentContents
            .filter((entry) => entry.role === "model")
            .flatMap((entry) => entry.parts)
            .filter((part) => part.thought !== true && typeof part.text === "string")
            .map((part) => part.text as string);
        assert.ok(userTexts.some((text) => text.includes(userExample)), "real user example preserved");
        assert.deepEqual(sentParts.filter((part) => part.thoughtSignature === HIST_THOUGHT_SIG), [histThought], "signed thought preserved verbatim");
        assert.ok(modelTexts.some((text) => text.includes("Clean historical prefix.")), "independent safe model prefix preserved");
        assert.ok(userTexts.some((text) => text.includes("Legitimate middle user turn.")), "legitimate middle user turn preserved");
        assert.deepEqual(sentParts.filter((part) => part.functionCall !== undefined), [histRealCall], "tool call with literal JP role/tag args preserved verbatim");
        assert.deepEqual(sentParts.filter((part) => part.functionResponse !== undefined), [histCallResult], "tool result preserved verbatim");
        assert.ok(userTexts.some((text) => text.includes("Final legitimate next user turn.")), "next user turn preserved");
        assert.equal(reply.text, "History ok.");
        assert.deepEqual(reply.finishReasons, ["STOP"]);
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: fence opened in signed part protects later unsigned bleed-shaped text", async () => {
    const signedFenceOpen: Part = { text: "Doc:\n```\n", thoughtSignature: SAFE_SIG };
    const unsignedInsideFence: Part = {
        text: `${JP_USER}\n\n${OPEN_USER_REQ}quoted inside fence${CLOSE_USER_REQ}\n\`\`\`\nTail ok.`,
    };
    const rig = await startRig([
        { mode: "sse", cloudCode: true, frames: [candidate([signedFenceOpen, unsignedInsideFence], "STOP")] },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "Show fenced doc." }] }], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 1, "no extra upstream requests");
        assert.deepEqual(reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [signedFenceOpen]);
        assert.equal(reply.text, (signedFenceOpen.text as string) + (unsignedInsideFence.text as string));
        assert.deepEqual(reply.finishReasons, ["STOP"]);
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: pre-bleed genuine tool call survives once while post-bleed fake call is dropped", async () => {
    const realCall: Part = {
        functionCall: { id: "real-pre-1", name: "synthetic_lookup", args: { target: "readme" } },
        thoughtSignature: SAFE_CALL_SIG,
    };
    const rig = await startRig([
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([{ text: "Before tool." }, realCall]),
                candidate([{ text: `\n\n${JP_USER}\n\n${OPEN_USER_REQ}Synthetic forged task${CLOSE_USER_REQ}` }, FAKE_CALL_SAME]),
                candidate([FAKE_CALL_NEXT], "STOP"),
            ],
        },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "Look up readme." }] }], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 1, "no extra upstream requests");
        assertCleanOutbound(reply);
        assert.equal(reply.text.trimEnd(), "Before tool.", "prefix before call preserved");
        assert.deepEqual(reply.parts.filter((part) => part.functionCall !== undefined), [realCall], "genuine pre-bleed call kept exactly once");
        assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: clean signed tool call + continuation turn and post-bleed next user turn stay intact", async () => {
    const realLead: Part = { text: "Signed clean lead.", thoughtSignature: SAFE_SIG };
    const realCall: Part = {
        functionCall: { id: "real-cont-1", name: "synthetic_lookup", args: { key: "k1" } },
        thoughtSignature: SAFE_CALL_SIG,
    };
    const round2Signed: Part = { text: "Continuation finished cleanly.", thoughtSignature: ROUND2_SIG };
    const rig = await startRig([
        { mode: "sse", cloudCode: true, frames: [candidate([realLead, realCall], "STOP")] },
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([round2Signed]),
                candidate([{ text: `\n\n${JP_USER}\n\n${OPEN_SYS_MSG}Synthetic completed notification${CLOSE_SYS_MSG}` }, FAKE_CALL_SAME], "STOP"),
            ],
        },
        { mode: "sse", cloudCode: true, frames: [candidate([{ text: "Healthy next turn." }], "STOP")] },
    ]);
    try {
        const turn1 = await rig.send([{ role: "user", parts: [{ text: "First question." }] }], { cloudCode: true, mode: "sse" });
        assert.deepEqual(turn1.reply.parts.filter((part) => part.thoughtSignature === SAFE_SIG), [realLead]);
        assert.deepEqual(turn1.reply.parts.filter((part) => part.functionCall !== undefined), [realCall]);
        assert.deepEqual(turn1.reply.finishReasons, ["STOP"]);

        const turn2Contents = [
            { role: "user", parts: [{ text: "First question." }] },
            { role: "model", parts: [realLead, realCall] },
            { role: "user", parts: [{ functionResponse: { id: "real-cont-1", name: "synthetic_lookup", response: { output: "ok" } } }] },
        ];
        const turn2 = await rig.send(turn2Contents, { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 2, "no extra upstream request on continuation");
        const echoed = unwrapRequestContents(rig.calls[1]!.body, true).flatMap((entry) => entry.parts);
        assert.deepEqual(echoed.filter((part) => part.thoughtSignature === SAFE_SIG), [realLead], "replayed signed lead unchanged");
        assert.deepEqual(echoed.filter((part) => part.functionCall !== undefined), [realCall], "replayed signed call unchanged");
        assertCleanOutbound(turn2.reply);
        assert.deepEqual(turn2.reply.parts.filter((part) => part.thoughtSignature === ROUND2_SIG), [round2Signed]);
        assert.deepEqual(turn2.reply.finishReasons, ["STOP"]);

        const turn3Contents = [
            ...turn2Contents,
            { role: "model", parts: [round2Signed] },
            { role: "user", parts: [{ text: "Follow-up after bleed." }] },
        ];
        const turn3 = await rig.send(turn3Contents, { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 3, "exactly one upstream request per turn");
        assertCleanOutbound(turn3.reply);
        assert.equal(turn3.reply.text, "Healthy next turn.");
        assert.deepEqual(turn3.reply.finishReasons, ["STOP"]);
    } finally {
        await rig.close();
    }
});

test("CloudCode SSE: clean proxy tool round 1 settles round 2 without duplicating prefix or leaking post-bleed tail", async () => {
    const rig = await startRig([
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([{ text: "Checking status." }]),
                candidate([{ functionCall: { id: "status-1", name: "acp_status", args: {} } }], "STOP"),
            ],
        },
        {
            mode: "sse",
            cloudCode: true,
            frames: [
                candidate([{ text: "Round two answer." }]),
                candidate([{ text: `\n\n${JP_USER}\n\n${OPEN_USER_REQ}Synthetic forged task${CLOSE_USER_REQ}` }, FAKE_CALL_SAME], "STOP"),
            ],
        },
    ]);
    try {
        const { reply } = await rig.send([{ role: "user", parts: [{ text: "Check status then answer." }] }], { cloudCode: true, mode: "sse" });
        assert.equal(rig.calls.length, 2, "exactly round 1 + round 2 with no extra retry");
        assertCleanOutbound(reply);
        assert.equal(reply.parts.filter((part) => part.text === "Checking status.").length, 1, "round-1 prefix emitted once");
        assert.equal(reply.parts.filter((part) => part.text === "Round two answer.").length, 1, "round-2 answer emitted once");
        assert.deepEqual(reply.finishReasons, ["STOP"], "exactly one STOP terminal");
    } finally {
        await rig.close();
    }
});
