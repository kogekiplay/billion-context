import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { gzipSync, deflateRawSync, brotliCompressSync } from "node:zlib";
import { decodeRequestBody, DecompressedTooLargeError } from "../src/content-encoding.ts";
import { checkOutboundBody, DecodedRequestAdmission, DecodedRequestBusyError, LARGE_DECODED_ADMISSION_BYTES, MAX_REQUEST_BYTES, MAX_DECODED_REQUEST_BYTES, OutboundBodyTooLargeError } from "../src/request-body-budget.ts";
import { fetchWithTimeout, _liveUpstreamTimersForTest } from "../src/fetch-util.ts";

// #3128: assert the LEGACY byte-budget behavior at the old 100/200/100 MiB caps. Pin the
// knobs to those exact values so these stay independent of the new 5 GiB shipped defaults
// (the defaults themselves are covered by knobs-config-precedence). node --test isolates
// each file's process, so this cannot leak into other suites.
process.env.BILI_RECEIVE_BODY_BYTES = "104857600";
process.env.BILI_DECODED_BODY_BYTES = "209715200";
process.env.BILI_OUTBOUND_BODY_BYTES = "104857600";

test("large decoded admission: normal requests free, two large slots, third busy — at both the receive cap and the #5794 32MiB cost band", () => {
    // Phase 1 — legacy receive-cap shape (pinned 100MiB above). Under the
    // #5794 cost band the 100MiB-class body is itself LARGE (the band is
    // below it), so "normal requests stay free" is pinned at a genuinely
    // normal size and the two-slot/behind-it semantics keep their shape.
    const a = new DecodedRequestAdmission(), b = new DecodedRequestAdmission(), c = new DecodedRequestAdmission();
    try {
        // Normal-sized requests stay free regardless of the large budget.
        c.observe(1_000_000);
        // Two large slots, third busy.
        a.observe(MAX_REQUEST_BYTES + 1);
        b.observe(MAX_DECODED_REQUEST_BYTES);
        assert.throws(() => c.observe(MAX_REQUEST_BYTES + 1), DecodedRequestBusyError);
        a.release(); a.release();
        c.observe(MAX_REQUEST_BYTES + 1);
        assert.throws(() => a.observe(MAX_REQUEST_BYTES + 1), DecodedRequestBusyError);
    } finally { a.release(); b.release(); c.release(); }

    // Phase 2 — #5794 cost band: the 51.2 MiB incident body (29,619 messages,
    // ~6s of event loop per round, 747s FATAL → self-restart → every session's
    // cache cold) sits BELOW the 100MiB receive cap pinned above — the old
    // threshold let it through the slot budget entirely. The cost band closes
    // that gap without touching the operator's receive limit:
    // min(receive cap, 32MiB) is monotonic, so a smaller operator cap still
    // binds (the same expression the legacy phase already exercises at
    // 100MiB > 32MiB — here the band itself is the binding side).
    const band = LARGE_DECODED_ADMISSION_BYTES;
    assert.ok(band < MAX_REQUEST_BYTES, "the band sits below the pinned 100MiB receive cap");
    const f = new DecodedRequestAdmission(), g = new DecodedRequestAdmission(), h = new DecodedRequestAdmission();
    try {
        // Exactly at the band: free (same >-not-≥ convention as the receive cap).
        f.observe(band);
        // Just over: two slots, third busy.
        f.observe(band + 1);  // f.admitted is still false (band was free) → takes slot 1
        g.observe(band + 1);  // slot 2
        assert.throws(() => h.observe(band + 1), DecodedRequestBusyError);
        f.release();
        f.observe(band + 1);  // re-admit after release (idempotent within a request)
    } finally { f.release(); g.release(); h.release(); }
});

const large = LARGE_DECODED_ADMISSION_BYTES + 1;
const rawLimit = 256 * 1024 * 1024;

function admission(t: TestContext): DecodedRequestAdmission {
    const slot = new DecodedRequestAdmission();
    t.after(() => slot.release());
    return slot;
}

function saturate(t: TestContext) {
    const a = admission(t), b = admission(t);
    a.observe(large);
    b.observe(large);
    return [a, b];
}

function queueLarge(t: TestContext, rawBytes = 1, controller = new AbortController()) {
    const slot = admission(t);
    const decode = t.mock.fn(async (onBytes: (bytes: number) => void) => {
        onBytes(large);
        return { body: Buffer.alloc(0) };
    });
    const pending = slot.decode(rawBytes, controller.signal, () => {}, decode);
    return { slot, controller, pending, decode };
}

test("FIFO is fixed at threshold crossing even while a codec is tearing down, with no gap for a new arrival", async (t) => {
    const [active] = saturate(t);
    const first = admission(t);
    let finishTeardown!: () => void;
    const teardown = new Promise<void>((resolve) => { finishTeardown = resolve; });
    const slow = first.decode(10, new AbortController().signal, () => {}, async (onBytes) => {
        try {
            onBytes(large);
        } catch (err) {
            await teardown;
            throw err;
        }
        return { body: Buffer.alloc(0) };
    });
    const raw = Buffer.alloc(large);
    const second = admission(t);
    const identity = second.decode(raw.length, new AbortController().signal, () => {},
        (onBytes) => decodeRequestBody("identity", raw, raw.length, { onBytes }));
    const small = admission(t);
    await small.decode(1, new AbortController().signal, () => {}, async (onBytes) => {
        onBytes(LARGE_DECODED_ADMISSION_BYTES);
        return { body: Buffer.alloc(1) };
    });
    active.release();
    active.release();
    assert.throws(() => active.observe(large), DecodedRequestBusyError);
    assert.throws(() => second.observe(large), DecodedRequestBusyError);
    first.observe(large);
    finishTeardown();
    await slow;
    first.release();
    assert.throws(() => active.observe(large), DecodedRequestBusyError);
    assert.equal((await identity).body, raw);
    second.release();
    active.observe(large);
});

test("exactly eight waiters fit and a cancelled middle entry frees its position immediately", async (t) => {
    const [active] = saturate(t);
    const requests = Array.from({ length: 8 }, () => queueLarge(t));
    await assert.rejects(queueLarge(t).pending, { name: "DecodedRequestBusyError", reason: "full" });
    const [removed] = requests.splice(3, 1);
    removed.controller.abort();
    requests.push(queueLarge(t));
    await assert.rejects(removed.pending, { name: "AbortError" });
    active.release();
    for (const { slot, pending, controller, decode } of requests) {
        await pending;
        assert.equal(decode.mock.callCount(), 2);
        assert.equal(getEventListeners(controller.signal, "abort").length, 0);
        slot.release();
        slot.release();
    }
    active.observe(large);
    assert.throws(() => removed.slot.observe(large), DecodedRequestBusyError);
});

test("only waiting wire bytes count toward 256 MiB, including exact fit, overflow, abort and grant", async (t) => {
    const [active] = saturate(t);
    const first = queueLarge(t, rawLimit - 1);
    const second = queueLarge(t, 1);
    await assert.rejects(queueLarge(t, 1).pending, { name: "DecodedRequestBusyError", reason: "full" });
    first.controller.abort();
    await assert.rejects(first.pending, { name: "AbortError" });
    const replacement = queueLarge(t, rawLimit - 1);
    active.release();
    await second.pending;
    second.slot.release();
    await replacement.pending;
    await assert.rejects(queueLarge(t, rawLimit + 1).pending, { name: "DecodedRequestBusyError", reason: "full" });
    const exact = queueLarge(t, rawLimit);
    replacement.slot.release();
    await exact.pending;
});

test("90 second timeout removes listener and raw bytes even if neither active slot finishes", async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const [active] = saturate(t);
    const expired = queueLarge(t, rawLimit);
    t.mock.timers.tick(89_999);
    assert.equal(getEventListeners(expired.controller.signal, "abort").length, 1);
    t.mock.timers.tick(1);
    await assert.rejects(expired.pending, { name: "DecodedRequestBusyError", reason: "timeout" });
    assert.equal(getEventListeners(expired.controller.signal, "abort").length, 0);
    const next = queueLarge(t, rawLimit);
    active.release();
    await next.pending;
    assert.equal(expired.decode.mock.callCount(), 1);
});

test("grant, abort and explicit release each clear their wait timer once", async (t) => {
    const [active] = saturate(t);
    const clear = t.mock.method(globalThis, "clearTimeout");
    const granted = queueLarge(t);
    const aborted = queueLarge(t);
    const released = queueLarge(t);
    active.release();
    aborted.controller.abort();
    released.slot.release();
    released.slot.release();
    await granted.pending;
    await assert.rejects(aborted.pending, { name: "AbortError" });
    await assert.rejects(released.pending, { name: "DecodedRequestBusyError", reason: "cancelled" });
    assert.equal(clear.mock.callCount(), 3);
    assert.equal(new Set(clear.mock.calls.map((call) => call.arguments[0])).size, 3);
    assert.equal(getEventListeners(released.controller.signal, "abort").length, 0);
});

test("release skips an expired head before its delayed timer runs and hands off to a live waiter", async (t) => {
    let now = 0;
    t.mock.method(performance, "now", () => now);
    const [active] = saturate(t);
    const expired = queueLarge(t);
    now = 1;
    const live = queueLarge(t);
    now = 90_000;
    active.release();
    await assert.rejects(expired.pending, { name: "DecodedRequestBusyError", reason: "timeout" });
    await live.pending;
    assert.equal(expired.decode.mock.callCount(), 1);
    assert.equal(live.decode.mock.callCount(), 2);
});

test("abort before enqueue, during handoff and after grant prevents re-decoding and frees both slots", async (t) => {
    const [a, b] = saturate(t);
    const controller = new AbortController();
    controller.abort();
    const cancelled = queueLarge(t, 1, controller);
    await assert.rejects(cancelled.pending, { name: "AbortError" });
    assert.equal(cancelled.decode.mock.callCount(), 0);

    const during = new AbortController();
    during.signal.addEventListener("abort", () => a.release(), { once: true });
    const head = queueLarge(t, 1, during);
    const granted = queueLarge(t);
    const next = queueLarge(t);
    during.abort();
    assert.equal(getEventListeners(granted.controller.signal, "abort").length, 0);
    granted.controller.abort();
    await assert.rejects(head.pending, { name: "AbortError" });
    await assert.rejects(granted.pending.finally(() => granted.slot.release()), { name: "AbortError" });
    assert.equal(head.decode.mock.callCount(), 1);
    assert.equal(granted.decode.mock.callCount(), 1);
    await next.pending;
    next.slot.release();
    b.release();
    a.observe(large);
    b.observe(large);
});

test("a smaller receive cap triggers waiting on gzip output and the restarted decode still obeys its own hard cap", async (t) => {
    const [active] = saturate(t);
    process.env.BILI_RECEIVE_BODY_BYTES = "1024";
    t.after(() => { process.env.BILI_RECEIVE_BODY_BYTES = String(MAX_REQUEST_BYTES); });
    const slot = admission(t);
    slot.observe(1024);
    const input = gzipSync(Buffer.alloc(65_536, 65));
    const controller = new AbortController();
    const observed: number[][] = [];
    let queued!: () => void;
    const waiting = new Promise<void>((resolve) => { queued = resolve; });
    const pending = slot.decode(input.length, controller.signal, () => queued(), (onBytes) => {
        const counts: number[] = [];
        observed.push(counts);
        return decodeRequestBody("gzip", input, 49_152, {
            signal: controller.signal,
            onBytes(bytes) { counts.push(bytes); onBytes(bytes); },
        });
    });
    await waiting;
    active.release();
    await assert.rejects(pending, DecompressedTooLargeError);
    assert.equal(observed.length, 2);
    assert.equal(observed[0].length, 1);
    assert.ok(observed[1].length > 1);
    assert.throws(() => active.observe(large), DecodedRequestBusyError);
    slot.release();
    active.observe(large);
});

test("every stacked decode retains its hard cap and resource failures do not fall back to raw deflate", async () => {
    const raw = Buffer.alloc(8192, 65);
    for (const [encoding, input] of [["gzip", gzipSync(raw)], ["gzip, br", brotliCompressSync(gzipSync(raw))], ["deflate", deflateRawSync(raw)]] as const) {
        await assert.rejects(decodeRequestBody(encoding, input, 4096), DecompressedTooLargeError);
        await assert.rejects(decodeRequestBody(encoding, input, 16_384, { onBytes: () => { throw new DecodedRequestBusyError(); } }), DecodedRequestBusyError);
    }
});

test("decoding stops on client cancellation, including a pre-aborted signal", async () => {
    const ac = new AbortController();
    const input = gzipSync(Buffer.alloc(100_000, 65));
    let chunks = 0;
    await assert.rejects(decodeRequestBody("gzip", input, 200_000, { signal: ac.signal, onBytes: () => { chunks++; ac.abort(); } }), { name: "AbortError" });
    assert.equal(chunks, 1);
    await assert.rejects(decodeRequestBody("gzip", input, 200_000, { signal: ac.signal }), { name: "AbortError" });
});

test("outbound budget counts UTF-8 bytes and refuses before fetch or upstream watchdog allocation", async () => {
    const unicode = "界".repeat(Math.floor(MAX_REQUEST_BYTES / 3) + 1);
    assert.throws(() => checkOutboundBody(unicode), OutboundBodyTooLargeError);
    const timers = _liveUpstreamTimersForTest();
    await assert.rejects(fetchWithTimeout("http://127.0.0.1:1", { method: "POST", body: unicode }), OutboundBodyTooLargeError);
    assert.equal(_liveUpstreamTimersForTest(), timers);
    checkOutboundBody(Buffer.alloc(1));
});
