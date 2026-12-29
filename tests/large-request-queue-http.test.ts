import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { once } from "node:events";
import test from "node:test";
import { gzipSync } from "node:zlib";
import type { ProxyOptions } from "../src/config.ts";
import type { DecodedRequestAdmission as AdmissionInstance } from "../src/request-body-budget.ts";

const ENV_KEYS = [
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "BILI_SESSIONS_DIR",
    "BILI_PERSIST",
    "BILI_RECEIVE_BODY_BYTES",
    "BILI_DECODED_BODY_BYTES",
    "BILI_OUTBOUND_BODY_BYTES",
] as const;
const ORIGINAL_ENV: Record<string, string | undefined> = {};
for (const key of ENV_KEYS) ORIGINAL_ENV[key] = process.env[key];

// Set temp HOME / XDG / persist env BEFORE dynamically importing server modules.
const isolation = fs.mkdtempSync(path.join(os.tmpdir(), "bili-large-queue-"));
process.env.HOME = isolation;
process.env.XDG_CONFIG_HOME = path.join(isolation, "config");
process.env.XDG_DATA_HOME = path.join(isolation, "data");
process.env.XDG_STATE_HOME = path.join(isolation, "state");
process.env.XDG_CACHE_HOME = path.join(isolation, "cache");
process.env.BILI_SESSIONS_DIR = path.join(isolation, "sessions");
process.env.BILI_PERSIST = "0";
delete process.env.BILI_RECEIVE_BODY_BYTES;
delete process.env.BILI_DECODED_BODY_BYTES;
delete process.env.BILI_OUTBOUND_BODY_BYTES;
test.after(() => {
    for (const key of ENV_KEYS) {
        const value = ORIGINAL_ENV[key];
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
    }
    fs.rmSync(isolation, { recursive: true, force: true });
});

const { defaultConfig } = await import("acp-kernel");
const { _setStoreForTest, SessionStore } = await import("../src/persist.ts");
const { _setForTest: setRegistryForTest } = await import("../src/registry.ts");
const { DecodedRequestAdmission, LARGE_DECODED_ADMISSION_BYTES } = await import("../src/request-body-budget.ts");
const { startServer } = await import("../src/server.ts");

const MODEL = "gemini-2.5-pro";
const V1INTERNAL_PATH = "/v1internal:generateContent";
const MIB = 1024 * 1024;
const LOW_LIMITS = { receive: 128 * 1024, decoded: 512 * 1024, outbound: 512 * 1024 };
const MAX_WAITING_RAW_BYTES = 256 * MIB;

type Deferred = { promise: Promise<void>; resolve: () => void };
type UpstreamCall = { id: string; isLarge: boolean; thoughtSignature: string | null };
type PendingReq = { response: Promise<Response>; written: Promise<void>; abort: () => void };
type SettledState = { settled: boolean; status: number | null };

function deferred(): Deferred {
    let resolve: () => void = () => {};
    return { promise: new Promise<void>(r => { resolve = r; }), resolve };
}

function trackSettled(promise: Promise<Response>): SettledState {
    const state: SettledState = { settled: false, status: null };
    promise.then(
        res => { state.settled = true; state.status = res.status; },
        () => { state.settled = true; },
    );
    return state;
}

async function withEnvLimits<T>(
    limits: { receive?: number; decoded?: number; outbound?: number },
    run: () => Promise<T>,
): Promise<T> {
    const entries = [
        ["BILI_RECEIVE_BODY_BYTES", limits.receive],
        ["BILI_DECODED_BODY_BYTES", limits.decoded],
        ["BILI_OUTBOUND_BODY_BYTES", limits.outbound],
    ] as const;
    const saved = entries.map(([key]) => [key, process.env[key]] as const);
    for (const [key, value] of entries) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = String(value);
    }
    try { return await run(); }
    finally {
        for (const [key, value] of saved) {
            if (value === undefined) delete process.env[key];
            else process.env[key] = value;
        }
    }
}

function createAdmissionTracker(threshold: number) {
    const origObserve = DecodedRequestAdmission.prototype.observe;
    const origRelease = DecodedRequestAdmission.prototype.release;
    const seen = new Set<AdmissionInstance>();
    let released = 0;
    let obsTarget = 0;
    let relTarget = 0;
    let obsNotify: (() => void) | undefined;
    let relNotify: (() => void) | undefined;

    DecodedRequestAdmission.prototype.observe = function(bytes: number) {
        if (bytes > threshold && !seen.has(this)) {
            seen.add(this);
            if (seen.size >= obsTarget && obsNotify) {
                const fn = obsNotify;
                obsNotify = undefined;
                fn();
            }
        }
        return origObserve.call(this, bytes);
    };
    DecodedRequestAdmission.prototype.release = function() {
        try { return origRelease.call(this); }
        finally {
            released += 1;
            if (released >= relTarget && relNotify) {
                const fn = relNotify;
                relNotify = undefined;
                fn();
            }
        }
    };

    const waitFor = (kind: string, current: () => number, target: number, setWaiter: (fn?: () => void) => void, timeoutMs = 5000) =>
        current() >= target
            ? Promise.resolve()
            : new Promise<void>((resolve, reject) => {
                const timer = setTimeout(() => {
                    setWaiter(undefined);
                    reject(new Error(`timed out waiting for ${target} ${kind} calls (got ${current()})`));
                }, timeoutMs);
                timer.unref();
                setWaiter(() => { clearTimeout(timer); resolve(); });
            });

    return {
        observes: () => seen.size,
        releases: () => released,
        waitObserve: (target: number, ms?: number) => { obsTarget = target; return waitFor("observe", () => seen.size, target, fn => { obsNotify = fn; }, ms); },
        waitRelease: (target: number, ms?: number) => { relTarget = target; return waitFor("release", () => released, target, fn => { relNotify = fn; }, ms); },
        restore: () => {
            DecodedRequestAdmission.prototype.observe = origObserve;
            DecodedRequestAdmission.prototype.release = origRelease;
        },
    };
}

async function withProxyFixture(
    run: (ctx: {
        proxyOrigin: string;
        base: string;
        upstream: {
            calls: UpstreamCall[];
            largeIds: () => string[];
            countOf: (id: string) => number;
            waitLarge: (count: number, timeoutMs?: number) => Promise<void>;
            release: (id: string) => void;
            releaseAll: () => void;
        };
    }) => Promise<void>,
): Promise<void> {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const calls: UpstreamCall[] = [];
    const gates = new Map<string, Deferred>();
    const waiters: Array<{ count: number; resolve: () => void }> = [];
    const getGate = (id: string) => {
        let gate = gates.get(id);
        if (!gate) { gate = deferred(); gates.set(id, gate); }
        return gate;
    };

    const server = http.createServer((req, res) => {
        const headChunks: Buffer[] = [];
        let headBytes = 0;
        req.on("data", (chunk: Buffer) => {
            if (headBytes < 65536) {
                const slice = chunk.subarray(0, 65536 - headBytes);
                headChunks.push(slice);
                headBytes += slice.length;
            }
        });
        req.on("end", async () => {
            const head = Buffer.concat(headChunks).toString("utf8");
            const id = /"requestId":"agent\/([^"]+)"/.exec(head)?.[1] ?? `unknown-${calls.length}`;
            const isLarge = id.startsWith("large-") || id.startsWith("cancel-") || id.startsWith("wait-");
            calls.push({ id, isLarge, thoughtSignature: /"thoughtSignature":"([^"]+)"/.exec(head)?.[1] ?? null });
            const largeCount = calls.filter(c => c.isLarge).length;
            for (let i = waiters.length - 1; i >= 0; i--) {
                if (largeCount >= waiters[i].count) waiters.splice(i, 1)[0].resolve();
            }
            if (isLarge) await getGate(id).promise;
            if (res.destroyed || res.writableEnded) return;
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({
                response: {
                    candidates: [{ index: 0, content: { role: "model", parts: [{ text: `ok:${id}` }] }, finishReason: "STOP" }],
                    usageMetadata: { promptTokenCount: 16, candidatesTokenCount: 4, totalTokenCount: 20 },
                },
                traceId: `trace-${id}`,
                metadata: {},
            }));
        });
    });

    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const upstreamPort = (server.address() as { port: number }).port;
    const opts: ProxyOptions = {
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { [MODEL]: { context: 1_000_000 } } } },
        modelContextLimit: 1_000_000,
        kernelConfig: defaultConfig(1_000_000),
        compress: { injectTool: true, injectNudge: true },
        promptCache: { routing: "auto" },
        sessionHeader: "x-acp-session",
        log: false,
        debug: false,
        passthrough: false,
        passthroughSource: null,
        autoUpdate: false,
        autoRestartOnUpdate: false,
        updateTag: "latest",
        advisoryCheck: true,
        releaseNotesCheck: true,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        mitm: { enabled: false, domains: [] },
    };
    const proxy = await startServer(opts);
    if (!proxy.listening) await once(proxy, "listening");
    const proxyOrigin = `http://127.0.0.1:${(proxy.address() as { port: number }).port}`;
    const base = `${proxyOrigin}/bili/http://127.0.0.1:${upstreamPort}`;
    const upstream = {
        calls,
        largeIds: () => calls.filter(c => c.isLarge).map(c => c.id),
        countOf: (id: string) => calls.filter(c => c.id === id).length,
        waitLarge: (count: number, timeoutMs = 15_000) =>
            calls.filter(c => c.isLarge).length >= count
                ? Promise.resolve()
                : new Promise<void>((resolve, reject) => {
                    const timer = setTimeout(() => reject(new Error(`timed out waiting for ${count} large upstream calls (got ${calls.filter(c => c.isLarge).length})`)), timeoutMs);
                    timer.unref();
                    waiters.push({ count, resolve: () => { clearTimeout(timer); resolve(); } });
                }),
        release: (id: string) => getGate(id).resolve(),
        releaseAll: () => { for (const gate of gates.values()) gate.resolve(); },
    };
    try { await run({ proxyOrigin, base, upstream }); }
    finally {
        upstream.releaseAll();
        proxy.closeAllConnections();
        server.closeAllConnections();
        await Promise.all([new Promise<void>(r => proxy.close(() => r())), new Promise<void>(r => server.close(() => r()))]);
    }
}

function buildGooglePayload(id: string, sessionNum: number, filler: Buffer): Buffer {
    const prefix = Buffer.from(
        `{"project":"synthetic-project","requestId":"agent/${id}","model":"${MODEL}","userAgent":"antigravity","requestType":"agent","request":{"sessionId":"${-sessionNum}","systemInstruction":{"parts":[{"text":"\x3cuser_information\x3e\\nConversation ID: conv-${id}\\n\x3c/user_information\x3e"}]},"contents":[{"role":"user","parts":[{"text":"seed-${id}"}]},{"role":"model","parts":[{"text":"signed","thoughtSignature":"sig-${id}"}]},{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"`,
    );
    const suffix = Buffer.from(`"}}]}],"generationConfig":{"maxOutputTokens":1024}}}`);
    return Buffer.concat([prefix, filler, suffix]);
}

function sendGoogle(base: string, body: Buffer, options: { gzip?: boolean; label?: string; timeoutMs?: number } = {}): PendingReq {
    const label = options.label ?? "request";
    let resolveWritten: () => void = () => {};
    const written = new Promise<void>(r => { resolveWritten = r; });
    let req: http.ClientRequest | undefined;
    const response = new Promise<Response>((resolve, reject) => {
        const fail = (err: unknown) => reject(err instanceof Error ? new Error(`${label}: ${err.message}`, { cause: err }) : err);
        const headers: Record<string, string | number> = { "content-type": "application/json", "content-length": body.byteLength };
        if (options.gzip) headers["content-encoding"] = "gzip";
        req = http.request(new URL(`${base}${V1INTERNAL_PATH}`), { method: "POST", headers, signal: options.timeoutMs ? AbortSignal.timeout(options.timeoutMs) : undefined }, (res) => {
            const chunks: Buffer[] = [];
            res.on("data", (chunk: Buffer) => chunks.push(chunk));
            res.on("end", () => {
                const rawHeaders = new Headers();
                for (const [k, v] of Object.entries(res.headers)) if (v !== undefined) rawHeaders.set(k, Array.isArray(v) ? v.join(", ") : v);
                resolve(new Response(Buffer.concat(chunks), { status: res.statusCode ?? 0, headers: rawHeaders }));
            });
            res.on("error", fail);
        });
        req.on("error", fail);
        req.end(body, () => resolveWritten());
    });
    return { response, written, abort: () => req?.destroy(new Error("aborted")) };
}

function assertBothSlotsFree(): void {
    const a = new DecodedRequestAdmission();
    const b = new DecodedRequestAdmission();
    try {
        a.observe(LARGE_DECODED_ADMISSION_BYTES + 1);
        b.observe(LARGE_DECODED_ADMISSION_BYTES + 1);
    } finally { a.release(); b.release(); }
}

async function assertSmallAndHealth(proxyOrigin: string, base: string, id: string): Promise<void> {
    const health = await fetch(`${proxyOrigin}/__bili/health`, { signal: AbortSignal.timeout(5000) });
    assert.equal(health.status, 200);
    const small = await sendGoogle(base, buildGooglePayload(`small-${id}`, 9000 + id.length, Buffer.from("hi")), { label: `small-${id}`, timeoutMs: 5000 }).response;
    assert.equal(small.status, 200, await small.clone().text());
    assert.match(await small.text(), new RegExp(`ok:small-${id}`));
}

async function assertBusy503(res: Response): Promise<void> {
    assert.equal(res.status, 503);
    assert.equal(res.headers.get("retry-after"), "1");
    const json = await res.json() as { error: { type: string; stage: string; message: string } };
    assert.equal(json.error.type, "request_body_busy");
    assert.equal(json.error.stage, "decode");
    assert.ok(typeof json.error.message === "string" && json.error.message.length > 0);
}

function parkVirtualWaiter(rawBytes: number, observeBytes: number, signal: AbortSignal) {
    const admission = new DecodedRequestAdmission();
    const promise = admission.decode(rawBytes, signal, () => {}, async (onBytes) => {
        onBytes(observeBytes);
        return { body: Buffer.alloc(0) };
    });
    return { admission, promise };
}

async function runFifoCase(opts: {
    proxyOrigin: string;
    base: string;
    upstream: Parameters<Parameters<typeof withProxyFixture>[0]>[0]["upstream"];
    tracker: ReturnType<typeof createAdmissionTracker>;
    pending: PendingReq[];
    tag: string;
    baseSession: number;
    gzip?: boolean;
    bodyFor: (id: string, sessionNum: number) => Buffer;
    checkLineJumping?: boolean;
}): Promise<void> {
    const { proxyOrigin, base, upstream, tracker, pending, tag, baseSession, gzip, bodyFor, checkLineJumping } = opts;
    const id1 = `large-${tag}1`, id2 = `large-${tag}2`, idCancel = `cancel-${tag}`, id3 = `large-${tag}3`, id4 = `large-${tag}4`, id5 = `large-${tag}5`;
    const send = (id: string, offset: number) => {
        const req = sendGoogle(base, bodyFor(id, baseSession + offset), { gzip, label: id, timeoutMs: 20_000 });
        pending.push(req);
        return req;
    };
    const r1 = send(id1, 1), r2 = send(id2, 2);
    await upstream.waitLarge(2);
    assert.deepEqual([...upstream.largeIds()].sort(), [id1, id2]);

    const queueWaiter = async (id: string, offset: number) => {
        const before = tracker.observes();
        const req = send(id, offset);
        const state = trackSettled(req.response);
        await req.written;
        await tracker.waitObserve(before + 1);
        return { req, state };
    };
    const wCancel = await queueWaiter(idCancel, 3);
    const w3 = await queueWaiter(id3, 4);
    const w4 = await queueWaiter(id4, 5);
    assert.equal(wCancel.state.settled, false, `${idCancel} must wait (status=${wCancel.state.status})`);
    assert.equal(w3.state.settled, false, `${id3} must wait (status=${w3.state.status})`);
    assert.equal(w4.state.settled, false, `${id4} must wait (status=${w4.state.status})`);
    assert.deepEqual([...upstream.largeIds()].sort(), [id1, id2]);
    await assertSmallAndHealth(proxyOrigin, base, `${tag}-busy`);

    const relCancel = tracker.releases();
    const cancelSettled = wCancel.req.response.catch(() => null);
    wCancel.req.abort();
    await cancelSettled;
    await tracker.waitRelease(relCancel + 1);

    const relBeforeDrain = tracker.releases();
    const tailReqs: PendingReq[] = [w3.req, w4.req];
    const tailIds = [id3, id4];

    upstream.release(id1);
    assert.equal((await r1.response).status, 200);
    await upstream.waitLarge(3);
    assert.deepEqual(upstream.largeIds().slice(2), [id3]);

    if (checkLineJumping) {
        tailReqs.push((await queueWaiter(id5, 6)).req);
        tailIds.push(id5);
    }

    upstream.release(id2);
    assert.equal((await r2.response).status, 200);
    await upstream.waitLarge(4);
    assert.deepEqual(upstream.largeIds().slice(2), [id3, id4]);

    if (checkLineJumping) {
        upstream.release(id3);
        assert.equal((await w3.req.response).status, 200);
        await upstream.waitLarge(5);
        assert.deepEqual(upstream.largeIds().slice(2), [id3, id4, id5]);
    }

    for (const id of tailIds) upstream.release(id);
    for (const req of tailReqs) assert.equal((await req.response).status, 200);
    await tracker.waitRelease(relBeforeDrain + 2 + tailIds.length);

    assert.equal(upstream.countOf(idCancel), 0);
    for (const id of [id1, id2, ...tailIds]) {
        assert.equal(upstream.countOf(id), 1, `${id} must hit upstream exactly once`);
        assert.equal(upstream.calls.find(c => c.id === id)?.thoughtSignature, `sig-${id}`);
    }
}

test("real >32MiB identity Google v1internal requests queue FIFO, bypass small/health, cancel cleanly, and preserve signatures", { timeout: 30_000 }, async () => {
    await withEnvLimits({}, () => withProxyFixture(async ({ proxyOrigin, base, upstream }) => {
        const filler = Buffer.alloc(33 * MIB, 0x41);
        const tracker = createAdmissionTracker(LARGE_DECODED_ADMISSION_BYTES);
        const pending: PendingReq[] = [];
        try {
            await runFifoCase({ proxyOrigin, base, upstream, tracker, pending, tag: "id-", baseSession: 100, bodyFor: (id, s) => buildGooglePayload(id, s, filler) });
            assertBothSlotsFree();
        } finally {
            tracker.restore();
            upstream.releaseAll();
            for (const req of pending) req.abort();
            await Promise.allSettled(pending.map(req => req.response));
        }
    }));
});

test("low-receive gzip bodies queue FIFO without line-jumping, cap queue at 8, and keep receive/decode protections", { timeout: 30_000 }, async () => {
    await withEnvLimits(LOW_LIMITS, () => withProxyFixture(async ({ proxyOrigin, base, upstream }) => {
        const filler = Buffer.alloc(200 * 1024, 0x62);
        const gz = (id: string, sessionNum: number) => gzipSync(buildGooglePayload(id, sessionNum, filler));
        const tracker = createAdmissionTracker(LOW_LIMITS.receive);
        const pending: PendingReq[] = [];
        try {
            await runFifoCase({ proxyOrigin, base, upstream, tracker, pending, tag: "g-", baseSession: 200, gzip: true, bodyFor: gz, checkLineJumping: true });

            // Queue capacity cap: 2 active + 8 real gzip waiters allowed, 9th returns 503 Retry-After: 1.
            const baseCount = upstream.largeIds().length;
            const f1 = sendGoogle(base, gz("large-f1", 301), { gzip: true, label: "large-f1", timeoutMs: 20_000 });
            const f2 = sendGoogle(base, gz("large-f2", 302), { gzip: true, label: "large-f2", timeoutMs: 20_000 });
            pending.push(f1, f2);
            await upstream.waitLarge(baseCount + 2);
            assert.deepEqual(upstream.largeIds().slice(baseCount).sort(), ["large-f1", "large-f2"]);

            const waitReqs: PendingReq[] = [];
            for (let i = 0; i < 8; i++) {
                const before = tracker.observes();
                const w = sendGoogle(base, gz(`wait-${i}`, 310 + i), { gzip: true, label: `wait-${i}`, timeoutMs: 20_000 });
                waitReqs.push(w);
                pending.push(w);
                await w.written;
                await tracker.waitObserve(before + 1);
            }
            const overflow = await sendGoogle(base, gz("wait-overflow", 320), { gzip: true, label: "wait-overflow", timeoutMs: 5000 }).response;
            await assertBusy503(overflow);
            assert.equal(upstream.countOf("wait-overflow"), 0);
            assert.equal(upstream.largeIds().length, baseCount + 2);

            const relDrain = tracker.releases();
            const order = ["large-f1", "large-f2", ...Array.from({ length: 8 }, (_, i) => `wait-${i}`)];
            for (let i = 0; i < order.length; i++) {
                upstream.release(order[i]);
                if (i + 2 < order.length) {
                    await upstream.waitLarge(baseCount + i + 3);
                    assert.equal(upstream.largeIds()[baseCount + i + 2], order[i + 2]);
                }
            }
            for (const res of await Promise.all([f1.response, f2.response, ...waitReqs.map(w => w.response)])) assert.equal(res.status, 200);
            await tracker.waitRelease(relDrain + 10);

            // readBody destroys sockets on chunk overflow (tests/proxy-readbody.test.ts), so oversized raw
            // input either returns 413 stage=receive or resets with ECONNRESET without reaching upstream.
            const tooBigRaw = await sendGoogle(base, buildGooglePayload("recv-413", 401, Buffer.alloc(LOW_LIMITS.receive + 1024, 0x63)), { label: "recv-413", timeoutMs: 5000 }).response.catch((err: unknown) => err);
            if (tooBigRaw instanceof Response) {
                assert.equal(tooBigRaw.status, 413);
                assert.equal((await tooBigRaw.json() as { error: { stage: string } }).error.stage, "receive");
            } else {
                const cause = tooBigRaw instanceof Error ? tooBigRaw.cause : undefined;
                const code = cause instanceof Error && "code" in cause ? (cause as { code?: unknown }).code : undefined;
                assert.equal(code, "ECONNRESET", `unexpected recv-413 failure: ${String(tooBigRaw)}`);
            }
            const bomb = await sendGoogle(base, gzipSync(Buffer.alloc(LOW_LIMITS.decoded + 1024, 0x41)), { gzip: true, label: "decode-413", timeoutMs: 5000 }).response;
            assert.equal(bomb.status, 413);
            assert.equal((await bomb.json() as { error: { stage: string } }).error.stage, "decode");
            assert.equal(upstream.countOf("recv-413"), 0);
            await assertSmallAndHealth(proxyOrigin, base, "after-413");
            assertBothSlotsFree();
        } finally {
            tracker.restore();
            upstream.releaseAll();
            for (const req of pending) req.abort();
            await Promise.allSettled(pending.map(req => req.response));
        }
    }));
});

test("real gzip wire byteLength accounts against the 256MiB wait budget alongside a zero-copy virtual reservation", { timeout: 30_000 }, async () => {
    await withEnvLimits(LOW_LIMITS, () => withProxyFixture(async ({ proxyOrigin, base, upstream }) => {
        const gzBody = gzipSync(buildGooglePayload("wait-gz-cap", 501, Buffer.alloc(200 * 1024, 0x64)));
        const a = new DecodedRequestAdmission();
        const b = new DecodedRequestAdmission();
        const tracker = createAdmissionTracker(LOW_LIMITS.receive);
        a.observe(LARGE_DECODED_ADMISSION_BYTES + 1);
        b.observe(LARGE_DECODED_ADMISSION_BYTES + 1);
        const ctrlOver = new AbortController();
        const ctrlFit = new AbortController();
        let overResv: ReturnType<typeof parkVirtualWaiter> | undefined;
        let fitResv: ReturnType<typeof parkVirtualWaiter> | undefined;
        let fitReq: PendingReq | undefined;
        try {
            // Reserve 256 MiB - gzBody.byteLength + 1 with a 0-byte Buffer so real gzip overflows by exactly 1 byte.
            overResv = parkVirtualWaiter(MAX_WAITING_RAW_BYTES - gzBody.byteLength + 1, LOW_LIMITS.receive + 1, ctrlOver.signal);
            await Promise.resolve();
            await assertBusy503(await sendGoogle(base, gzBody, { gzip: true, label: "gz-over-256m", timeoutMs: 5000 }).response);
            assert.equal(upstream.largeIds().length, 0);
            await assertSmallAndHealth(proxyOrigin, base, "bytes-cap");

            // Release the +1 reservation and verify exact 256 MiB fit actually queues, gets admitted once a slot opens, and delivers to upstream exactly once.
            ctrlOver.abort();
            await Promise.allSettled([overResv.promise]);
            overResv.admission.release();

            fitResv = parkVirtualWaiter(MAX_WAITING_RAW_BYTES - gzBody.byteLength, LOW_LIMITS.receive + 1, ctrlFit.signal);
            await Promise.resolve();
            const obsBefore = tracker.observes();
            fitReq = sendGoogle(base, gzBody, { gzip: true, label: "gz-exact-256m", timeoutMs: 10_000 });
            const fitState = trackSettled(fitReq.response);
            await fitReq.written;
            await tracker.waitObserve(obsBefore + 1);
            await assertSmallAndHealth(proxyOrigin, base, "exact-fit-queued");
            assert.equal(fitState.settled, false, `exact 256MiB real gzip must queue (status=${fitState.status})`);
            assert.equal(upstream.largeIds().length, 0);

            ctrlFit.abort();
            await Promise.allSettled([fitResv.promise]);
            fitResv.admission.release();

            const relBeforeReleaseA = tracker.releases();
            a.release();
            await upstream.waitLarge(1);
            assert.deepEqual(upstream.largeIds(), ["wait-gz-cap"]);
            upstream.release("wait-gz-cap");
            const fitRes = await fitReq.response;
            assert.equal(fitRes.status, 200, await fitRes.clone().text());
            assert.equal(upstream.countOf("wait-gz-cap"), 1);
            await tracker.waitRelease(relBeforeReleaseA + 2);
            b.release();
            assertBothSlotsFree();
        } finally {
            tracker.restore();
            upstream.releaseAll();
            fitReq?.abort();
            await fitReq?.response.catch(() => null);
            ctrlOver.abort();
            ctrlFit.abort();
            await Promise.allSettled([overResv?.promise, fitResv?.promise].filter(Boolean));
            overResv?.admission.release();
            fitResv?.admission.release();
            a.release();
            b.release();
        }
    }));
});
