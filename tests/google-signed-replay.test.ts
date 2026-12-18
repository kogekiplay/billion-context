import assert from "node:assert/strict";
import { IncomingMessage, ServerResponse } from "node:http";
import { Socket } from "node:net";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, type CompressionBlock } from "acp-kernel";
import { coreToGoogle, googleToCore, type BiliMessage, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { withFetchTransport } from "../src/fetch-transport.ts";
import { forward } from "../src/server/relay.ts";
import { createGoogleAdapter } from "../src/loop/adapter-google.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { GoogleSignedBatchError, planGoogleSignedReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createSession } from "../src/session.ts";

process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";
process.env.BILI_SNAPSHOT_SHADOW = "0";
_setStoreForTest(new SessionStore({ enabled: false }));

const model = "antigravity/gemini-3.8-flash";
const config = defaultConfig(150_000);
const core = createCore();
const quiet = () => {};
const req = { headers: {} } as IncomingMessage;

function request(n = 2, size = 16): GoogleRequestBody {
    const calls: GooglePart[] = [], results: GooglePart[] = [];
    for (let i = 0; i < n; i++) {
        calls.push({ functionCall: { name: "read", args: { z: i, a: [1, "x"] }, id: "id-" + i }, ...(i === 0 ? { thoughtSignature: "sig+/=A" } : {}) });
        results.push({ functionResponse: { name: "read", id: "id-" + i, response: { output: i === 0 ? "y".repeat(size) : "value-" + i } } });
    }
    return { contents: [
        { role: "user", parts: [{ text: "begin" }] },
        { role: "model", parts: [{ text: "unrelated covered content" }] },
        { role: "user", parts: [{ text: "read" }] },
        { role: "model", parts: calls },
        { role: "user", parts: results },
        { role: "user", parts: [{ text: "continue" }] },
    ] };
}

function oldBlock(ids: string[]): CompressionBlock {
    return { blockId: "b1", runId: "r1", tier: 1, generation: "young", active: true, createdAt: 1,
        directMessageIds: ids, effectiveMessageIds: ids, directBlockIds: [], compressedTokens: 300, survivedCount: 1, summary: "prior summary" };
}

function fixture(body = request()) {
    const { msgs } = googleToCore(body);
    const session = createSession("anonymous-google");
    session.inFlight = 1;
    const state = core.processTurn({ messages: msgs, state: createInitialState(), config, tokenCount: 0 }).state;
    session.state = state;
    const calls = msgs.filter(m => m.contentType === "tool-call");
    const results = msgs.filter(m => m.contentType === "tool-result");
    const block = oldBlock([msgs[1].id, calls[0].id, results[0].id]);
    state.blocks.push(block);
    const folded = core.processTurn({ messages: msgs, state, config, tokenCount: 0, renderTags: "text-only" }).messages as BiliMessage[];
    const plan = (target = model) => planGoogleSignedReplay(target, body.contents, msgs, msgs, state, session.id);
    return { body, msgs, state, block, session, calls, results, folded, plan };
}

function tools(body: GoogleRequestBody): GooglePart[] {
    return body.contents.flatMap(c => c.parts.filter(p => p.functionCall || p.functionResponse));
}

function generate(f: ReturnType<typeof fixture>) {
    return prepareGoogle(f.body, loadOptions(), core, config, defaultPrompts, {}, quiet, f.session,
        false, 150_000, model, true, false, "https://example.invalid", req);
}

async function assertRejected(f: ReturnType<typeof fixture>, mode: string) {
    const original = JSON.stringify(f.body);
    const metadata = structuredClone(f.session.metadata);
    const store = f.session.contentStore;
    const blocks = structuredClone(f.session.state.blocks);
    const check = (err: unknown) => {
        assert.ok(err instanceof GoogleSignedBatchError);
        assert.match(err.message, /GOOGLE_SIGNED_BATCH_SPLIT.*retry/);
        assert.doesNotMatch(err.message, /sig\+|id-0|value-1|anonymous-google|prior summary/);
        return true;
    };
    assert.throws(() => prepareGoogleCountTokens(f.body, core, config, quiet, f.session, model), check, mode);
    assert.deepEqual(f.session.metadata, metadata);
    assert.equal(f.session.contentStore, store);
    assert.deepEqual(f.session.state.blocks, blocks);
    await assert.rejects(generate(f), check, mode);
    assert.equal(JSON.stringify(f.body), original);
    assert.deepEqual(f.session.state.blocks.map(b => b.effectiveMessageIds), blocks.map(b => b.effectiveMessageIds));
}

function assertBatch(body: GoogleRequestBody, source: GoogleRequestBody) {
    assert.equal(JSON.stringify(tools(body)), JSON.stringify(tools(source)));
    const index = body.contents.findIndex(c => c.parts.some(p => p.functionCall));
    assert.equal(body.contents[index].role, "model");
    assert.equal(body.contents[index + 1].role, "user");
    assert.deepEqual(body.contents[index + 1].parts.filter(p => p.functionResponse), source.contents[4].parts);
    assert.ok(JSON.stringify(body.contents).includes("prior summary"));
    assert.ok(!JSON.stringify(body.contents).includes("unrelated covered content"));
}

for (const n of [2, 3]) {
    test(`native agy x${n}: prepare, count and post-fold rebuild restore only the missing pair`, async () => {
        const f = fixture(request(n, 20 * 1024));
        const before = JSON.stringify(f.body);
        assert.equal(tools({ contents: coreToGoogle(f.folded) }).length, 2 * (n - 1));
        const counted = prepareGoogleCountTokens(f.body, core, config, quiet, f.session, model);
        assertBatch(JSON.parse(String(counted.body)), f.body);
        const prepared = await prepareGoogle(f.body, loadOptions(), core, config, defaultPrompts, {}, quiet, f.session,
            false, 150_000, model, true, false, "https://example.invalid", req);
        assertBatch(JSON.parse(String(prepared.body)), f.body);
        assert.equal(JSON.stringify(f.body), before);
        assert.deepEqual(f.session.lastMessages, f.msgs);
        assert.deepEqual(f.session.state.blocks[0].effectiveMessageIds, f.block.effectiveMessageIds);
        assert.equal(prepared.processedMessages.length, f.folded.length + 2);
        const replay = (prepared.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
        assert.ok(replay);
        const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        const extra: BiliMessage = { id: "acp_loop_1", role: "assistant", contentType: "text", text: "in flight" };
        const refreshed = replay.apply([...turn.messages, extra], turn.state);
        assert.equal(refreshed.at(-1), extra);
        const adapter = createGoogleAdapter({}, undefined, undefined, model);
        assertBatch(adapter.buildRequest(refreshed, "", {}) as GoogleRequestBody, f.body);
        assert.equal(replay.apply(refreshed, turn.state), refreshed);
    });
}

test("retains each signature on its original part and never changes surviving rows", () => {
    const body = request(3);
    body.contents[3].parts[2].thoughtSignature = "sig-B";
    const f = fixture(body);
    const prior = JSON.stringify(f.folded);
    const repaired = f.plan()!.apply(f.folded, f.state);
    assertBatch({ contents: coreToGoogle(repaired) }, body);
    assert.equal(JSON.stringify(f.folded), prior);
    assert.ok(f.folded.every(m => repaired.includes(m)));
    assert.equal(f.plan()!.apply(f.msgs, f.state), f.msgs);
});

test("no replay for unknown models, unsigned, fully folded, retired, overlapping or incomplete coverage", () => {
    const f = fixture();
    for (const target of ["", "claude-sonnet", "other/gemini-3", "gemini-claude", "gpt"]) assert.equal(f.plan(target), undefined);
    assert.equal(planGoogleSignedReplay(undefined, f.body.contents, f.msgs, f.msgs, f.state, "x"), undefined);
    const body = request();
    delete body.contents[3].parts[0].thoughtSignature;
    assert.equal(fixture(body).plan(), undefined);
    const replay = f.plan()!;
    f.state.absorbed = [{ toolCallId: "id-0", callMessageId: f.calls[0].id, resultMessageId: f.results[0].id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
    assert.equal(replay.apply(f.folded, f.state), f.folded);
    f.state.absorbed = [];
    for (const block of [
        { ...f.block, active: false }, { ...f.block, retired: true },
        oldBlock([...f.calls, ...f.results].map(m => m.id)), oldBlock([f.calls[0].id]), oldBlock([f.results[0].id]),
        oldBlock([f.calls[1].id, f.results[1].id]),
    ]) {
        f.state.blocks = [block];
        assert.equal(f.plan(), undefined);
        assert.equal(replay.apply(f.folded, f.state), f.folded);
    }
    f.state.blocks = [f.block, { ...f.block, blockId: "b2" }];
    assert.equal(f.plan(), undefined);
});

test("requires explicit unique matching transport ids, intact wire groups and original result order", () => {
    for (const mutate of [
        (c: GooglePart[], r: GooglePart[]) => { for (const p of c) delete p.functionCall!.id; for (const p of r) delete p.functionResponse!.id; },
        (c: GooglePart[], r: GooglePart[]) => { c[1].functionCall!.id = r[1].functionResponse!.id = "id-0"; },
        (_: GooglePart[], r: GooglePart[]) => { delete r[1].functionResponse!.id; },
        (_: GooglePart[], r: GooglePart[]) => { r[0].functionResponse!.name = "other"; },
        (_: GooglePart[], r: GooglePart[]) => { r.reverse(); },
        (_: GooglePart[], r: GooglePart[]) => { r.pop(); },
        (_: GooglePart[], r: GooglePart[]) => { r.push(r[0]); },
    ]) {
        const body = request();
        mutate(body.contents[3].parts, body.contents[4].parts);
        assert.equal(fixture(body).plan(), undefined);
    }
    const split = request();
    split.contents.splice(4, 0, { role: "user", parts: [{ text: "gap" }] });
    assert.equal(fixture(split).plan(), undefined);
    const reused = request();
    reused.contents.push(...reused.contents.slice(3, 5));
    assert.equal(fixture(reused).plan(), undefined);
});

test("ambiguous, stale, missing, reordered and cross-batch survivors leave the view untouched", () => {
    const f = fixture(request(3));
    const replay = f.plan()!;
    const at = f.folded.findIndex(m => m.id === f.calls[1].id);
    const prefix = f.folded.slice(0, at);
    const [a, b, x, y] = f.folded.slice(at);
    for (const survivors of [
        [], [a, b, x], [a, x], [a, a, x, y], [a, b, y, x], [b, a, x, y], [a, b, x, y, f.results[0]],
        [a, b, x, y, { ...a, id: "new", wireIndex: 91 }], [a, { ...b, wireIndex: 1 }, x, y],
        [a, b, { ...x, toolCallId: "different" }, y], [a, b, x, { ...y, rawGoogleParts: [] }],
        [{ ...a, rawGoogleParts: [{ functionCall: { id: a.toolCallId, name: "read", args: {} } }] }, b, x, y],
    ]) {
        const view = [...prefix, ...survivors];
        assert.equal(replay.apply(view, f.state), view);
    }
    const withdrawn = request(3);
    withdrawn.contents[3].parts.shift();
    withdrawn.contents[4].parts.shift();
    const { msgs } = googleToCore(withdrawn);
    assert.equal(planGoogleSignedReplay(model, withdrawn.contents, msgs, msgs, f.state, "x"), undefined);
});

test("budget is all-or-nothing and checked before looking up any snapshot bodies", () => {
    const f = fixture(request(2, 300_000));
    let reads = 0;
    assert.equal(planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.state, "x", {
        unifiedTailSeqs() { reads++; return null; }, unifiedMessageIdRows: () => null, unifiedMessageContentByIds: () => null,
    }), undefined);
    assert.equal(reads, 0);
});

test("base ids and real ledger stamps veto cross-block replay both before and after planning", () => {
    for (const retired of [false, true]) {
        for (const kind of ["projection", "interval", "sibling"]) {
            const f = fixture();
            const before = f.plan()!;
            const other = oldBlock([kind === "projection" ? f.calls[0].id + "#0" : "other"]);
            if (kind !== "projection") {
                other.startSeq = 3;
                other.endSeq = 4;
                f.calls[kind === "interval" ? 0 : 1].ledgerSeq = 4;
            }
            f.state.blocks.push({ ...other, blockId: "b2", retired });
            assert.equal(f.plan(), undefined, kind);
            assert.equal(before.apply(f.folded, f.state), f.folded, kind);
        }
    }
    const f = fixture();
    f.state.blocks.push({ ...oldBlock(["other"]), blockId: "b2", retired: true, startSeq: 3, endSeq: 4 });
    assertBatch({ contents: coreToGoogle(f.plan()!.apply(f.folded, f.state)) }, f.body);
    f.calls[0].ledgerSeq = 0;
    f.state.blocks[1].startSeq = f.state.blocks[1].endSeq = -1;
    assert.ok(f.plan());
    f.state.blocks[1].startSeq = f.state.blocks[1].endSeq = 0;
    assert.equal(f.plan(), undefined);
});

test("confirmed unrepairable splits stop both paths without a full-body fallback", async () => {
    await assertRejected(fixture(request(2, 300_000)), "byte budget");
    await assertRejected(fixture(request(17)), "call budget");
    const mixed = request();
    mixed.contents[3].parts.unshift({ thought: true, text: "private reasoning", thoughtSignature: "separate" });
    await assertRejected(fixture(mixed), "a separate thought must never supply the call signature");
    const retiredOnly = fixture();
    retiredOnly.block.retired = true;
    await assertRejected(retiredOnly, "retired owner");
    const callOnly = fixture();
    callOnly.block.effectiveMessageIds.pop();
    await assertRejected(callOnly, "only signed call folded");
    const partial = fixture(request(3));
    partial.block.effectiveMessageIds.push(partial.calls[1].id, partial.results[1].id);
    await assertRejected(partial, "two pairs folded");
    const retired = fixture();
    retired.state.blocks.push({ ...oldBlock([retired.calls[0].id + "#0"]), blockId: "b2", retired: true });
    await assertRejected(retired, "retired projection");
    const split = fixture();
    split.block.effectiveMessageIds.pop();
    split.state.blocks.push({ ...oldBlock([split.results[0].id]), blockId: "b2" });
    await assertRejected(split, "different owners");
});

test("unsigned originals, missing transport evidence, intact and fully folded batches are never blocked", async () => {
    for (const mode of ["unsigned", "unproven", "sentinel", "intact", "folded", "signed sibling"]) {
        const body = request(2, 300_000);
        if (mode === "unsigned") delete body.contents[3].parts[0].thoughtSignature;
        if (mode === "sentinel") body.contents[3].parts[0].thoughtSignature = "skip_thought_signature_validator";
        if (mode === "unproven") delete body.contents[4].parts[1].functionResponse!.id;
        if (mode === "signed sibling") body.contents[3].parts[1].thoughtSignature = "independent";
        const f = fixture(body);
        if (mode === "intact") f.state.blocks = [oldBlock([f.msgs[1].id])];
        if (mode === "folded") f.state.blocks = [oldBlock([...f.calls, ...f.results].map(m => m.id))];
        for (const p of [prepareGoogleCountTokens(f.body, core, config, quiet, f.session, model), await generate(f)]) {
            assert.equal(tools(JSON.parse(String(p.body))).length, mode === "intact" ? 4 : mode === "folded" ? 0 : 2, mode);
        }
    }
});

test("snapshot requires pre-existing live originals, exact raw bytes and unambiguous order", async t => {
    process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "1";
    t.after(() => {
        process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
        _setStoreForTest(new SessionStore({ enabled: false }));
    });
    for (const mode of ["valid", "missing", "duplicate", "rewound", "conflict", "malformed", "read failure", "unavailable", "degraded", "retired interval"]) {
        const f = fixture();
        if (mode === "retired interval") f.state.blocks.push({ ...oldBlock([f.msgs[2].id]), blockId: "b2", retired: true, startSeq: 4, endSeq: 4 });
        const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const hidden = f.calls[0].id;
        const probes: string[][] = [];
        const store = new SessionStore({ enabled: false });
        Object.assign(store, {
            unifiedTailSeqs: () => rows.filter(r => mode !== "rewound" || r.msgId !== hidden).map(r => r.seq),
            unifiedMessageIdRows: () => mode === "duplicate" ? [...rows, { msgId: hidden, seq: 99 }] : rows,
            unifiedUncoveredRows: (_id: string, intervals: [number, number][]) =>
                mode === "degraded" ? [] : rows.filter(r => !intervals.some(([lo, hi]) => lo <= r.seq && r.seq <= hi)),
            unifiedMessageContentByIds(_id: string, ids: string[]) {
                probes.push(ids);
                if (mode === "read failure") throw new Error("unreadable");
                if (mode === "unavailable") return null;
                return rows.filter(r => ids.includes(r.msgId) && !(mode === "missing" && r.msgId === hidden)).map(r => {
                    if (r.msgId !== hidden) return r;
                    if (mode === "conflict") return { ...r, content: r.content.replaceAll("sig+/=A", "other signature") };
                    if (mode === "malformed") return { ...r, content: "{" };
                    return r;
                });
            },
        });
        _setStoreForTest(store);
        if (mode !== "valid") {
            await assertRejected(f, mode);
            if (mode === "degraded") assert.equal(probes.length, 0);
            continue;
        }
        const metadata = structuredClone(f.session.metadata);
        const count = prepareGoogleCountTokens(f.body, core, config, quiet, f.session, model);
        assert.deepEqual(f.session.metadata, metadata);
        const prepared = await generate(f);
        assert.ok(prepared.judgeBaseline, mode);
        for (const body of [count.body, prepared.body]) assertBatch(JSON.parse(String(body)), f.body);
        assert.deepEqual(probes, Array(2).fill([...f.calls, ...f.results].map(m => m.id)));
        const replay = (prepared.google as { signedReplay?: GoogleSignedReplay }).signedReplay!;
        assert.equal(replay.base, prepared.judgeBaseline);
        const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        assertBatch({ contents: coreToGoogle(replay.apply(turn.messages, turn.state)) }, f.body);
        turn.state.blocks.push({ ...oldBlock(["other"]), blockId: "b2", retired: true, startSeq: 4, endSeq: 4 });
        assert.throws(() => replay.apply(turn.messages, turn.state), GoogleSignedBatchError);
        assert.equal(probes.length, 2, "no re-read after ingest");
    }
});

test("plugin, authority and non-Gemini paths stay folded", async () => {
    for (const mode of ["plugin", "latched", "other", "unknown"]) {
        const f = fixture();
        if (mode === "plugin") f.session.metadata.pluginAgent = "example";
        if (mode === "latched") f.session.metadata.egressAuthority = true;
        const target = mode === "other" ? "claude-test" : mode === "unknown" ? undefined : model;
        const count = prepareGoogleCountTokens(f.body, core, config, quiet, f.session, target);
        const prepared = await prepareGoogle(f.body, loadOptions(), core, config, defaultPrompts, {}, quiet, f.session,
            mode === "plugin", 150_000, target, true, false, "https://example.invalid", req);
        for (const body of [prepared.body, count.body]) assert.equal(tools(JSON.parse(String(body))).length, 2, mode);
    }
});

for (const conflict of [false, true]) test(conflict
    ? "relay rejects the next round if the signed lead gained a retired owner"
    : "relay keeps the original signed batch when compress causes a real second round", async () => {
    const body = request();
    body.contents.push(...Array.from({ length: 20 }, (_, i) => ({
        role: i % 2 ? "user" : "model", parts: [{ text: "turn " + i + " repeat".repeat(2000) }],
    })));
    const f = fixture(body);
    f.state.nextBlockId = 2;
    const opts = loadOptions();
    opts.compress.injectTool = true;
    const inbound = new IncomingMessage(new Socket());
    inbound.method = "POST";
    inbound.url = "https://example.invalid/v1beta/models/gemini-test:streamGenerateContent";
    inbound.headers = { "content-type": "application/json" };
    const response = new ServerResponse(inbound);
    const prepared = await prepareGoogle(body, opts, core, config, defaultPrompts, {}, quiet, f.session,
        false, 150_000, "gemini-test", true, false, "https://example.invalid", inbound);
    const sent: GoogleRequestBody[] = [];
    const errors: string[] = [];
    const frame = (parts: GooglePart[], finishReason?: string) =>
        "data: " + JSON.stringify({ candidates: [{ content: { role: "model", parts }, index: 0, finishReason }] }) + "\n\n";
    const fold = { functionCall: { name: "compress", id: "new-fold", args: { content: [
        { startId: "m00010", endId: "m00020", topic: "later", summary: "synthetic summary ".repeat(16) },
    ] } } };
    await withFetchTransport(async (_url, options) => {
        sent.push(JSON.parse(String(options.body)));
        if (conflict && sent.length === 1) f.session.state.blocks.push({
            ...oldBlock([f.calls[0].id + "#0"]), blockId: "b99", retired: true,
        });
        const event = sent.length === 1 ? fold : { text: "done" };
        return new Response(frame([event]) + frame([], "STOP"), { headers: { "content-type": "text/event-stream" } });
    }, () => forward(inbound, response, opts, prepared.body, prepared, core, config,
        (level, message) => { if (level === "error") errors.push(message); }, undefined, "test"));
    if (conflict) {
        assert.equal(sent.length, 1);
        assert.match(errors.join(" "), /GOOGLE_SIGNED_BATCH_SPLIT/);
        assert.doesNotMatch(errors.join(" "), /sig\+|id-0|value-1|prior summary/);
        return;
    }
    assert.equal(sent.length, 2);
    assert.equal(f.session.state.blocks.filter(b => b.active).length, 2);
    assert.equal(JSON.stringify(tools(sent[1]).slice(0, 4)), JSON.stringify(tools(body)));
    assert.ok(!JSON.stringify(sent[1]).includes("turn 4 repeat"));
});

test("a summary immediately preceding the split stays put, and no full turn is replayed twice", () => {
    const f = fixture();
    f.state.blocks = [oldBlock([f.calls[0].id, f.results[0].id])];
    const turn = core.processTurn({ messages: f.msgs, state: f.state, config, tokenCount: 0, renderTags: "text-only" });
    const index = turn.messages.findIndex(m => m.id === f.calls[1].id);
    assert.equal(turn.messages[index - 1].id, "acp_summary_b1");
    const repaired = f.plan("gemini-3-pro")!.apply(turn.messages, turn.state);
    assert.equal(repaired[index - 1], turn.messages[index - 1]);
    assert.equal(repaired[index], f.calls[0]);
    assert.deepEqual(tools({ contents: coreToGoogle(repaired) }), tools(f.body));
    assert.equal(f.plan()!.apply(repaired, turn.state), repaired);
});
