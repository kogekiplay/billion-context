import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer, type IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, summaryMessageId, type CompressionBlock } from "acp-kernel";
import { googleToCore, type BiliMessage, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { startServer } from "../src/server.ts";
import { checkedGoogleReplay, GoogleSignedBatchError, planGoogleSignedReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createSession, getSession } from "../src/session.ts";

process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";
process.env.BILI_SNAPSHOT_SHADOW = "0";
_setStoreForTest(new SessionStore({ enabled: false }));
setRegistryForTest({});

const model = "gemini-test";
const config = defaultConfig(150_000);
const core = createCore();

function exchange(id: string, input = id, output = id) {
    const name = "lookup";
    return {
        call: { functionCall: { name, id, args: { input } } },
        result: { functionResponse: { name, id, response: { output } } },
    };
}

function fixture(active = false, padding = 0) {
    const body: GoogleRequestBody = { contents: [] };
    const user = (text: string) => body.contents.push({ role: "user", parts: [{ text }] });
    for (let i = 0; i < 6; i++) user(`intro-${i}`);
    for (const [i, n] of [3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 8, 6].entries()) {
        if (i < 12) user(`phase-${i}`);
        const pairs = Array.from({ length: n }, (_, j) => exchange(`new-${i}-${j}`));
        if (i === 11 && padding) pairs[2] = exchange(`new-${i}-2`, "x".repeat(padding));
        const calls: GooglePart[] = pairs.map(p => p.call);
        calls[0].thoughtSignature = `synthetic-${i}`;
        body.contents.push({ role: "model", parts: calls }, { role: "model", parts: pairs.map(p => p.result) });
    }
    const { msgs } = googleToCore(body);
    const session = createSession("synthetic-reactivation");
    session.inFlight = 1;
    const state = core.processTurn({ messages: msgs, state: createInitialState(), config, tokenCount: 0 }).state;
    session.state = state;
    const blocks = [
        [exchange("old-a", "new-11-4", "new-0-0"), exchange("old-b", "new-11-6", "new-1-0"), exchange("old-c", undefined, "new-2-0")],
        [exchange("old-d", undefined, "new-11-0")],
        [exchange("old-e")], [exchange("old-f")],
    ].map((pairs, i): CompressionBlock => {
        // Only content-derived IDs collide. The old exchanges used other transport IDs.
        const ids = googleToCore({ contents: [
            { role: "model", parts: pairs.map(p => p.call) }, { role: "model", parts: pairs.map(p => p.result) },
        ] }).msgs.map(m => m.id);
        return { blockId: `b${i + 1}`, runId: `r${i + 1}`, tier: 1, generation: "young", active: i === 0 || i === 1 && active,
            createdAt: i + 1, directMessageIds: [...ids], effectiveMessageIds: ids, directBlockIds: [],
            compressedTokens: 300, survivedCount: 1, summary: `prior summary ${i + 1}` };
    });
    state.blocks.push(...blocks);
    state.nextBlockId = state.nextRunId = 5;
    const plan = () => planGoogleSignedReplay(model, body.contents, msgs, msgs, state, session.id, undefined, "native", true);
    const fold = () => core.processTurn({ messages: msgs, state, config, tokenCount: 45_000, renderTags: "text-only" });
    const lines: string[] = [];
    const log = (_: string, line: string) => { if (line.startsWith("[google-signed-replay]")) lines.push(line); };
    const count = () => prepareGoogleCountTokens(body, core, config, log, session, model, true);
    const generate = () => prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, log, session,
        false, 150_000, model, true, false, "http://127.0.0.1", { headers: {} } as IncomingMessage, undefined, true);
    return { body, msgs, session, state, blocks, plan, fold, count, generate, log, lines };
}

function groups(body: GoogleRequestBody) {
    return body.contents.map(c => c.parts.filter(p => p.functionCall || p.functionResponse)).filter(parts => parts.length);
}

function intact(f: ReturnType<typeof fixture>, body: GoogleRequestBody) {
    const expected = groups(f.body);
    assert.ok(JSON.stringify(groups(body).slice(0, expected.length)) === JSON.stringify(expected));
    for (const b of f.blocks.slice(0, 2)) assert.ok(JSON.stringify(body.contents).includes(b.summary));
}

for (const active of [false, true]) test(`mixed call/result collisions preserve all 13 groups (initially active=${active})`, async () => {
    const f = fixture(active);
    const positions = f.blocks.map(b => f.msgs.flatMap((m, i) => b.effectiveMessageIds.includes(m.id) ? [i] : []));
    assert.equal(f.msgs.length, 136);
    assert.equal(f.msgs.filter(m => m.contentType === "tool-call").length, 59);
    assert.deepEqual(positions, [[10, 17, 24, 112, 114], [116], [], []]);
    const before = JSON.stringify([f.body, f.state, f.session.metadata]);
    const plan = f.plan()!;
    const turn = f.fold();
    assert.deepEqual(turn.state.blocks.map(b => b.active), [true, true, false, false]);
    assert.equal(plan.planned, 4);
    assert.equal(plan.expectedPairs, 6);
    const repaired = plan.apply(turn.messages, turn.state);
    assert.equal(repaired.length, turn.messages.length + 12);
    assert.ok(turn.messages.every(m => repaired.includes(m)));
    assert.ok(repaired.indexOf(f.msgs[108]) >= 0);
    assert.ok(repaired.findIndex(m => m.id === summaryMessageId(f.blocks[1].blockId)) > repaired.indexOf(f.msgs[123]));
    assert.equal(plan.apply(repaired, turn.state), repaired);
    intact(f, JSON.parse(String(f.count().body)));
    assert.ok(JSON.stringify([f.body, f.state, f.session.metadata]) === before);
    intact(f, JSON.parse(String((await f.generate()).body)));
    assert.equal(f.lines.length, 2);
    assert.ok(f.lines.every(line => line.includes("candidates=13 restoredPairs=6 unsignedFirst=0 unsignedGroups=0")));
});

test("only an unwrapped native request can use a retained result owner", () => {
    const f = fixture();
    for (const [mode, cloud] of [["paired", true], ["native", false]] as const) {
        const plan = planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.state, f.session.id, undefined, mode, cloud);
        assert.equal(plan, undefined);
    }
    for (const reason of ["previous", "implicit", "result role", "order", "split", "other signature", "duplicate", "extra"]) {
        const body = structuredClone(f.body);
        const [before, calls, results, next] = body.contents.slice(-5);
        if (reason === "previous") before.role = "model";
        if (reason === "implicit") delete calls.role;
        if (reason === "result role") results.role = "user";
        if (reason === "order") results.parts.reverse();
        if (reason === "split") body.contents.splice(-3, 0, { role: "model", parts: calls.parts.splice(5) });
        if (reason === "other signature") calls.parts[4].thoughtSignature = "synthetic";
        if (reason === "duplicate") next.parts[1].functionCall!.id = calls.parts[0].functionCall!.id;
        if (reason === "extra") Object.assign(calls.parts[2].functionCall!, { other: true });
        const { msgs } = googleToCore(body);
        const plan = planGoogleSignedReplay(model, body.contents, msgs, msgs, f.state, f.session.id, undefined, "native", true);
        assert.equal(plan?.expectedPairs, 3, reason);
    }
});

test("a newly created, merged, stale or ambiguous owner cannot substitute for the retained block", () => {
    const f = fixture();
    const turn = f.fold();
    const pre = structuredClone(f.state);
    pre.blocks.splice(1, 1);
    const old = planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, pre, f.session.id, undefined, "native", true);
    assert.equal(old?.expectedPairs, 3);
    assert.throws(() => checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, old).apply(turn.messages, turn.state), GoogleSignedBatchError);
    for (const reason of ["retired", "expanded", "merged", "consumed", "interval", "other hit", "duplicate", "shadow"]) {
        const g = fixture();
        const [, b, c] = g.blocks;
        if (reason === "retired") b.retired = true;
        if (reason === "expanded") b.expanded = true;
        if (reason === "merged") b.directBlockIds.push(c.blockId);
        if (reason === "consumed") c.directBlockIds.push(b.blockId);
        if (reason === "interval") [b.startSeq, b.endSeq] = [1, 6];
        if (reason === "other hit") b.effectiveMessageIds.push(g.msgs[0].id);
        if (reason === "duplicate") c.blockId = b.blockId;
        if (reason === "shadow") c.effectiveMessageIds.push(g.msgs[116].id + "#1");
        assert.equal(g.plan()?.expectedPairs, 3, reason);
    }
    const plan = f.plan()!;
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan, f.log);
    assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 12);
    for (const reason of ["inactive", "retired", "expanded", "consumed", "merged", "replacement", "run", "sibling", "absorbed",
        "rekey", "anchor", "interposed", "reordered", "residue", "bytes", "stamp"]) {
        const state = structuredClone(turn.state);
        const [a, b, c] = state.blocks;
        const view: BiliMessage[] = turn.messages.slice();
        const anchor = view.findIndex(m => m.id === summaryMessageId(b.blockId));
        const at = view.findIndex(m => m.id === f.msgs[117].id);
        if (reason === "inactive") b.active = false;
        if (reason === "retired") b.retired = true;
        if (reason === "expanded") b.expanded = true;
        if (reason === "consumed") c.directBlockIds.push(b.blockId);
        if (reason === "merged") b.directBlockIds.push(c.blockId);
        if (reason === "replacement") b.createdAt++;
        if (reason === "run") a.runId = "other";
        if (reason === "sibling") b.effectiveMessageIds.push(f.msgs[110].id);
        if (reason === "absorbed") state.absorbed = [{ toolCallId: f.msgs[108].toolCallId!,
            callMessageId: f.msgs[108].id, resultMessageId: f.msgs[116].id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
        if (reason === "rekey") b.effectiveMessageIds.push("other");
        if (reason === "anchor") view.splice(anchor, 1);
        if (reason === "interposed") view.splice(at, 0, ...view.splice(anchor, 1));
        if (reason === "reordered") [view[at], view[at + 1]] = [view[at + 1], view[at]];
        if (reason === "residue") view.push(f.msgs[116]);
        if (reason === "bytes") view[at] = { ...view[at], rawGoogleParts: [] };
        if (reason === "stamp") view[at] = { ...view[at], ledgerSeq: 2 };
        assert.equal(plan.apply(view, state).length, view.length + 6, reason);
        assert.throws(() => replay.apply(view, state), GoogleSignedBatchError, reason);
        assert.ok(f.lines.at(-1)?.includes('"insertedPairs":3'), reason);
        if (reason === "interposed") assert.ok(f.lines.at(-1)?.includes('"viewOrder":1'));
    }
});

test("late activation and mutation of the missing raw part cannot authorize replay", () => {
    const f = fixture();
    const turn = f.fold();
    const late = f.plan()!;
    assert.equal(late.apply(f.msgs, f.state), f.msgs);
    assert.equal(late.apply(turn.messages, turn.state).length, turn.messages.length + 6);
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, f.plan());
    assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 12);
    f.body.contents.at(-4)!.parts[0].functionCall!.args = { changed: true };
    assert.throws(() => replay.apply(turn.messages, turn.state), GoogleSignedBatchError);
});

test("the optional batch shares the byte budget and cannot invalidate ordinary repairs", () => {
    const f = fixture(false, 260_000);
    assert.equal(f.plan()?.expectedPairs, 3);
    assert.throws(f.count, GoogleSignedBatchError);
    assert.ok(f.lines[0].includes('"byteBudget":1'));
});

test("snapshot proof is request-local and must precede the turn and any ledger writes", async t => {
    process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "1";
    t.after(() => {
        process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
        _setStoreForTest(new SessionStore({ enabled: false }));
    });
    for (const mode of ["valid", "active", "missing", "duplicate", "stale", "interval", "read failure", "degraded"]) {
        const f = fixture(mode === "active");
        const rows = f.msgs.map((m, seq) => ({
            seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m),
        }));
        const hidden = f.msgs[116].id;
        if (mode === "interval") {
            Object.assign(f.blocks[2], { active: true, startSeq: 117, endSeq: 117, effectiveMessageIds: [f.msgs[0].id] });
        }
        let reads = 0, late = 0;
        const store = new SessionStore({ enabled: false });
        Object.assign(store, {
            unifiedTailSeqs: () => rows.map(r => r.seq),
            unifiedMessageIdRows: () => mode === "duplicate" ? [...rows, { msgId: hidden, seq: 999 }] : rows,
            unifiedUncoveredRows: (_: string, intervals: [number, number][]) =>
                mode === "degraded" ? [] : rows.filter(r => !intervals.some(([lo, hi]) => r.seq >= lo && r.seq <= hi)),
            unifiedMessageContentByIds(_: string, ids: string[]) {
                if (f.session.state !== f.state) late++;
                if (ids.includes(hidden)) {
                    reads++;
                    if (mode === "read failure") throw new Error("offline");
                }
                return rows.filter(r => ids.includes(r.msgId) && (mode !== "missing" || r.msgId !== hidden))
                    .map(r => mode === "stale" && r.msgId === hidden ? { ...r, content: rows[117].content } : r);
            },
        });
        _setStoreForTest(store);
        if (mode === "valid" || mode === "active") {
            intact(f, JSON.parse(String(f.count().body)));
            const generated = await f.generate();
            intact(f, JSON.parse(String(generated.body)));
            const replay = (generated.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
            assert.ok(replay);
            const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
            assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 12);
            assert.equal(reads, 2);
        } else {
            assert.throws(f.count, GoogleSignedBatchError, mode);
            await assert.rejects(f.generate, GoogleSignedBatchError, mode);
            if (mode === "degraded") assert.equal(reads, 0);
            else assert.ok(f.lines.every(line => line.includes('"insertedPairs":3')), mode);
        }
        assert.equal(late, 0);
    }
});

test("CloudCode loopback counts, generates and resends, while an ineligible owner stops at 400", async t => {
    const f = fixture();
    const sent: GoogleRequestBody[] = [];
    let rounds = 0;
    const upstream = createServer(async (req, res) => {
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(chunk);
        sent.push(JSON.parse(Buffer.concat(chunks).toString()).request);
        if (req.url?.includes(":countTokens")) {
            res.writeHead(200, { "content-type": "application/json" }).end('{"totalTokens":123}');
            return;
        }
        const part = ++rounds === 1 ? { functionCall: { name: "acp_status", args: {} } } : { text: "finished" };
        const response = { candidates: [{ index: 0, content: { role: "model", parts: [part] }, finishReason: "STOP" }] };
        res.writeHead(200, { "content-type": "text/event-stream" }).end(`data: ${JSON.stringify({ response })}\n\n`);
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    t.after(() => upstream.close());
    const origin = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;
    const proxy = await startServer({
        ...loadOptions(), host: "127.0.0.1", port: 0, sessionHeader: "x-acp-session", upstream: origin,
        routes: { [origin]: { models: { [model]: { context: 150_000 } } } },
        kernelConfig: config, modelContextLimit: 150_000, autoUpdate: false, autoRestartOnUpdate: false,
        advisoryCheck: false, releaseNotesCheck: false, log: false, mitm: { enabled: false, domains: [] },
    });
    if (!proxy.listening) await once(proxy, "listening");
    t.after(() => proxy.close());
    const url = `http://127.0.0.1:${(proxy.address() as { port: number }).port}/bili/${origin}/v1internal:`;
    for (const invalid of [true, false]) {
        const session = getSession(`synthetic-activate-${invalid}`, { protocol: "google", upstreamOrigin: origin });
        session.state = structuredClone(f.state);
        if (invalid) session.state.blocks[1].retired = true;
        for (const method of ["countTokens", "streamGenerateContent?alt=sse"]) {
            const response = await fetch(url + method, {
                method: "POST", headers: { "content-type": "application/json", "x-acp-session": session.id },
                body: JSON.stringify({ model, requestType: "agent", request: f.body }),
            });
            const text = await response.text();
            assert.equal(response.status, invalid ? 400 : 200);
            if (invalid) {
                assert.equal(response.headers.get("x-bili-retryable"), "false");
                assert.equal(sent.length, 0);
            } else if (method === "countTokens") {
                assert.equal(session.state.blocks[1].active, false);
            } else assert.ok(text.includes("finished"));
        }
    }
    assert.equal(rounds, 2);
    assert.equal(sent.length, 3);
    for (const body of sent) intact(f, body);
});
