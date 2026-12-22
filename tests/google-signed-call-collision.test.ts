import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, summaryMessageId, type CompressionBlock } from "acp-kernel";
import { googleToCore, type BiliMessage, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { startServer } from "../src/server.ts";
import { checkedGoogleReplay, GoogleSignedBatchError, planGoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createSession, getSession } from "../src/session.ts";

process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";
process.env.BILI_SNAPSHOT_SHADOW = "0";
_setStoreForTest(new SessionStore({ enabled: false }));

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

function fixture(full = false, space = false) {
    const body: GoogleRequestBody = { contents: [{ role: "user", parts: [{ text: "start" }] }] };
    const parallel = full ? 30 : 1;
    const singles = full ? 49 : 0;
    for (let i = 0; i < parallel + singles; i++) {
        const pairs = Array.from({ length: i < parallel ? 3 : 1 }, (_, j) => exchange(`new-${i}-${j}`));
        const calls: GooglePart[] = pairs.map(p => p.call);
        const results: GooglePart[] = pairs.map(p => p.result);
        calls[0].thoughtSignature = `synthetic-${i}`;
        if (space && i === parallel - 1) {
            if (full) body.contents.push({ role: "user", parts: [{ text: "last parallel lookup" }] });
            calls.unshift({ text: " " });
        } else if (full && i >= parallel - 3 && i < parallel) {
            results[0].functionResponse!.parts = [{ inlineData: { mimeType: "image/png", data: "QQ==" } }];
        }
        body.contents.push({ role: "model", parts: calls }, { role: "model", parts: results });
    }
    const anchors = Array.from({ length: 8 }, (_, i) => ({ role: "user", parts: [{ text: `folded text ${i}` }] }));
    body.contents.push(...anchors, { role: "user", parts: [{ text: "next" }] });
    const { msgs } = googleToCore(body);
    const session = createSession("synthetic-call-collision");
    session.inFlight = 1;
    const state = core.processTurn({ messages: msgs, state: createInitialState(), config, tokenCount: 0 }).state;
    session.state = state;
    // Previously folded exchanges have distinct transport IDs. Only the
    // first two leads' calls and the first group's last response repeat
    // in the full baseline. The prefix case also collides on space and lead.
    const blocks = Array.from({ length: 8 }, (_, i): CompressionBlock => {
        const pairs = i === 4 ? [exchange("old-a", "new-0-0"), exchange("old-b", "new-1-0")]
            : [exchange(`old-${i}`, space && full && i === 1 ? "new-29-0" : undefined,
                i === 2 && (!space || full) ? "new-0-2" : undefined)];
        const old = googleToCore({ contents: [
            ...(space && i === 0 ? [{ role: "model", parts: [{ text: " " }] }] : []),
            { role: "model", parts: pairs.map(p => p.call) }, { role: "model", parts: pairs.map(p => p.result) },
        ] }).msgs;
        const ids = [...old.map(m => m.id), msgs[msgs.length - 1 - anchors.length + i].id];
        return { blockId: `b${i + 1}`, runId: `r${i + 1}`, tier: 1, generation: "young", active: true,
            createdAt: i + 1, directMessageIds: ids, effectiveMessageIds: ids, directBlockIds: [],
            compressedTokens: 300, survivedCount: 1, summary: `prior summary ${i + 1}` };
    });
    state.blocks.push(...blocks);
    const plan = (cloud = true, mode: "paired" | "native" = "native") =>
        planGoogleSignedReplay(model, body.contents, msgs, msgs, state, session.id, undefined, mode, cloud);
    const fold = () => core.processTurn({ messages: msgs, state, config, tokenCount: 0, renderTags: "text-only" }).messages as BiliMessage[];
    return { body, msgs, session, state, blocks, plan, fold };
}

function toolGroups(body: GoogleRequestBody) {
    return body.contents.map(c => c.parts.filter(p => p.functionCall || p.functionResponse)).filter(parts => parts.length);
}

test("the two call collisions restore three pairs without changing summaries, survivors or source", () => {
    const f = fixture(true);
    const before = JSON.stringify([f.body, f.msgs, f.state]);
    assert.equal(f.msgs.filter(m => m.contentType === "tool-call").length, 139);
    assert.deepEqual(f.msgs.slice(1, 13).map(m => f.blocks.findIndex(b => b.effectiveMessageIds.includes(m.id))),
        [4, -1, -1, -1, -1, 2, 4, -1, -1, -1, -1, -1]);
    const view = f.fold();
    assert.equal(view.filter(m => m.contentType === "tool-call").length, 136);
    assert.equal(view.filter(m => m.contentType === "tool-result").length, 136);
    const lines: string[] = [];
    const plan = f.plan();
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan, (_, line) => lines.push(line));
    const restored = replay.apply(view, f.state);
    assert.equal(plan?.planned, 2);
    assert.equal(plan?.expectedPairs, 3);
    assert.ok(lines[0].includes("candidates=30 restoredPairs=3 unsignedFirst=0 unsignedGroups=0"));
    assert.equal(restored.length, view.length + 6);
    assert.ok(view.every(m => restored.includes(m)));
    assert.ok(f.blocks.every(b => restored.some(m => m.id === summaryMessageId(b.blockId))));
    assert.equal(replay.apply(restored, f.state), restored);
    assert.ok(JSON.stringify([f.body, f.msgs, f.state]) === before);
});

for (const space of [false, true]) test(`unwrapped CloudCode preserves batches on count, generation and the next round (space=${space})`, async t => {
    const f = fixture(true, space);
    const expected = toolGroups(f.body);
    const sent: GoogleRequestBody[] = [];
    let rounds = 0;
    setRegistryForTest({});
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
    for (const [method, retired] of [
        ["countTokens", true], ["streamGenerateContent?alt=sse", true],
        ["countTokens", false], ["streamGenerateContent?alt=sse", false],
    ] as const) {
        const session = getSession(`collision-${method}-${retired}`, { protocol: "google", upstreamOrigin: origin });
        session.state = structuredClone(f.state);
        if (retired) session.state.blocks[space ? 0 : 4].retired = true;
        const response = await fetch(url + method, {
            method: "POST", headers: { "content-type": "application/json", "x-acp-session": session.id },
            body: JSON.stringify({ model, requestType: "agent", request: f.body }),
        });
        const text = await response.text();
        if (retired) {
            assert.equal(response.status, 400);
            assert.equal(response.headers.get("x-bili-retryable"), "false");
            assert.equal(sent.length, 0);
            continue;
        }
        assert.equal(response.status, 200);
        if (method.startsWith("stream")) assert.ok(text.includes("finished"));
    }
    assert.equal(rounds, 2);
    assert.equal(sent.length, 3);
    for (const request of sent) {
        assert.ok(JSON.stringify(toolGroups(request).slice(0, expected.length)) === JSON.stringify(expected));
        const wire = JSON.stringify(request.contents);
        if (space) assert.ok(!request.contents.some(c => c.parts.some(p => p.text === " ")));
        assert.ok(f.blocks.every(b => wire.includes(b.summary)));
        assert.ok(!wire.includes("folded text"));
    }
});

test("a covered CloudCode space is evidence only, never reinserted with the current signed pair", () => {
    const f = fixture(false, true);
    const [, space, a, b, c, ra, rb, rc] = f.msgs;
    assert.deepEqual(f.msgs.slice(1, 8).map(m => f.blocks.findIndex(owner => owner.effectiveMessageIds.includes(m.id))),
        [0, 4, -1, -1, -1, -1, -1]);
    assert.equal(space.wireIndex, a.wireIndex);
    assert.equal(space.rawGoogleParts?.[0], f.body.contents[1].parts[0]);
    const view = f.fold();
    assert.deepEqual(view.filter(m => m.toolCallId), [b, c, rb, rc]);
    const before = JSON.stringify([f.body, f.msgs, f.state, view]);
    assert.equal(f.plan(false), undefined);
    assert.equal(f.plan(true, "paired"), undefined);
    assert.throws(() => prepareGoogleCountTokens(f.body, core, config, () => {}, f.session, model), GoogleSignedBatchError);
    const plan = f.plan();
    assert.equal(plan?.expectedPairs, 1);
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
    const restored = replay.apply(view, f.state);
    assert.deepEqual(restored.filter(m => m.toolCallId), [a, b, c, ra, rb, rc]);
    assert.deepEqual(restored.filter(m => m !== a && m !== ra), view);
    assert.ok(view.every(m => restored.includes(m)));
    assert.ok(!restored.some(m => m.id === space.id));
    assert.equal(replay.apply(restored, f.state), restored);
    assert.equal(JSON.stringify([f.body, f.msgs, f.state, view]), before);
});

test("space replay requires the exact wire, neighboring roles, pure parts and unique transport IDs", () => {
    for (const reason of ["tab", "double", "NBSP", "text", "thought", "extra", "signed space", "another space",
        "separate space", "split calls", "split results", "model before", "tool after", "implicit after", "implicit call", "user result",
        "implicit result", "extra call", "extra result", "mixed call", "mixed result", "nested", "unsigned", "sentinel",
        "signed tail", "missing", "duplicate", "reused", "name"]) {
        const f = fixture(false, true);
        const [before, calls, answers, after] = f.body.contents;
        const [space, a, , c] = calls.parts;
        const [ra, rb] = answers.parts;
        if (reason === "tab") space.text = "\t";
        if (reason === "double") space.text = "  ";
        if (reason === "NBSP") space.text = "\u00a0";
        if (reason === "text") space.text = "x";
        if (reason === "thought") space.thought = true;
        if (reason === "extra") space.thought = false;
        if (reason === "signed space") space.thoughtSignature = "other";
        if (reason === "another space") calls.parts.unshift({ text: " " });
        if (reason === "separate space") f.body.contents.splice(1, 0, { role: "model", parts: calls.parts.splice(0, 1) });
        if (reason === "split calls") f.body.contents.splice(2, 0, { role: "model", parts: calls.parts.splice(2) });
        if (reason === "split results") f.body.contents.splice(3, 0, { role: "model", parts: answers.parts.splice(1) });
        if (reason === "model before") before.role = "model";
        if (reason === "tool after") after.parts = [exchange("other").result];
        if (reason === "implicit after") delete after.role;
        if (reason === "implicit call") delete calls.role;
        if (reason === "user result") answers.role = "user";
        if (reason === "implicit result") delete answers.role;
        if (reason === "extra call") c.extra = true;
        if (reason === "extra result") rb.extra = true;
        if (reason === "mixed call") calls.parts.push({ text: "other" });
        if (reason === "mixed result") answers.parts.push({ text: "other" });
        if (reason === "nested") Object.assign(ra.functionResponse!, { extra: true });
        if (reason === "unsigned") delete a.thoughtSignature;
        if (reason === "sentinel") a.thoughtSignature = "skip_thought_signature_validator";
        if (reason === "signed tail") c.thoughtSignature = "other";
        if (reason === "missing") delete ra.functionResponse!.id;
        if (reason === "duplicate") rb.functionResponse!.id = ra.functionResponse!.id;
        if (reason === "reused") f.body.contents.push({ role: "model", parts: [a] });
        if (reason === "name") rb.functionResponse!.name = "other";
        const { msgs } = googleToCore(f.body);
        f.blocks[0].effectiveMessageIds = [msgs[1].id];
        assert.equal(planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.state, f.session.id,
            undefined, "native", true), undefined, reason);
    }
});

test("space proof rejects core mismatches, stale owners and residual projections before every encode", () => {
    const f = fixture(false, true);
    const [, space, a, b, , ra] = f.msgs;
    const view = f.fold();
    const plan = f.plan()!;
    const checked = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
    for (const change of [{ rawGoogleParts: structuredClone(space.rawGoogleParts) }, { text: "" }, { wireIndex: 0 },
        { role: "user" }, { contentType: "reasoning" }, { googleThoughtSignature: "other" }, { toolName: "other" },
        { rawGoogleParts: [space.rawGoogleParts![0], { text: " " }] }]) {
        f.msgs[1] = { ...space, ...change } as BiliMessage;
        assert.equal(f.plan(), undefined);
    }
    f.msgs[1] = space;
    const at = view.indexOf(b);
    assert.ok(at >= 0);
    for (const bad of [
        view.filter(m => m.id !== summaryMessageId(f.blocks[0].blockId)),
        view.filter(m => m.id !== summaryMessageId(f.blocks[4].blockId)),
        [...view, { ...space, id: space.id + "#0", wireIndex: 99 }],
        [...view, { ...space, id: "other" }], [...view, ra],
        [...view.slice(0, at), space, ...view.slice(at)],
        [...view.slice(0, at), { ...space, id: "other", wireIndex: 99 }, ...view.slice(at)],
        [...view.slice(0, at + 4), { ...ra, id: "other", toolCallId: "other", wireIndex: 99 }, ...view.slice(at + 4)],
    ]) {
        assert.equal(plan.apply(bad, f.state), bad);
        assert.throws(() => checked.apply(bad, f.state), GoogleSignedBatchError);
    }
    for (const reason of ["inactive", "retired", "expanded", "conflict", "same block", "absorbed", "result", "sibling"]) {
        const g = fixture(false, true);
        if (reason === "inactive") g.blocks[0].active = false;
        if (reason === "retired") g.blocks[0].retired = true;
        if (reason === "expanded") g.blocks[0].expanded = true;
        if (reason === "conflict") g.blocks[1].effectiveMessageIds.push(space.id + "#1");
        if (reason === "same block") {
            g.blocks[0].effectiveMessageIds = [];
            g.blocks[4].effectiveMessageIds.push(space.id);
        }
        if (reason === "absorbed") g.state.absorbed = [{ toolCallId: a.toolCallId!, callMessageId: space.id,
            resultMessageId: "other", summary: "", tokensReclaimed: 0, createdAt: 1 }];
        if (reason === "result") g.blocks[4].effectiveMessageIds.push(ra.id);
        if (reason === "sibling") g.blocks[4].effectiveMessageIds.push(b.id);
        assert.equal(g.plan(), undefined, reason);
        assert.throws(() => checked.apply(view, g.state), GoogleSignedBatchError, reason);
    }
});

test("only native unwrapped CloudCode can repair a call-only hit, even with an ordinary response role", () => {
    const f = fixture();
    f.body.contents[2].role = "user";
    f.blocks[2].effectiveMessageIds = [];
    const count = (cloud: boolean) => prepareGoogleCountTokens(f.body, core, config, () => {}, f.session, model, cloud);
    assert.ok(!f.plan(true, "paired"));
    assert.ok(!f.plan(false));
    assert.throws(() => count(false), GoogleSignedBatchError);
    assert.equal(f.plan()?.expectedPairs, 1);
    assert.deepEqual(toolGroups(JSON.parse(String(count(true).body))).map(g => g.length), [3, 3]);
    for (const metadata of [{ pluginAgent: "synthetic" }, { egressAuthority: true }]) {
        f.session.metadata = metadata;
        assert.deepEqual(toolGroups(JSON.parse(String(count(true).body))).map(g => g.length), [2, 2]);
    }
});

test("mixed collisions preserve response order when the lead loses its result and a sibling loses its call", () => {
    const f = fixture();
    f.blocks[4].effectiveMessageIds = [f.msgs[3].id];
    f.blocks[2].effectiveMessageIds = [f.msgs[4].id];
    f.body.contents[2].parts.reverse();
    const counted = prepareGoogleCountTokens(f.body, core, config, () => {}, f.session, model, true);
    assert.ok(JSON.stringify(toolGroups(JSON.parse(String(counted.body)))) === JSON.stringify(toolGroups(f.body)));
});

test("no replay with ambiguous transport, invalid signatures or incomplete coverage evidence", () => {
    for (const reason of ["no call id", "no response id", "no name", "wrong name", "duplicate", "reused",
        "no signature", "sentinel", "signed survivor", "image", "budget", "retired", "expanded", "absorbed",
        "overlap", "different owners", "folded sibling", "intact lead", "all covered"]) {
        const f = fixture();
        const [, calls, results] = f.body.contents;
        const [, a, b, c, ra] = f.msgs;
        if (reason === "no call id") delete calls.parts[0].functionCall!.id;
        if (reason === "no response id") delete results.parts[0].functionResponse!.id;
        if (reason === "no name") calls.parts[0].functionCall!.name = "";
        if (reason === "wrong name") results.parts[2].functionResponse!.name = "other";
        if (reason === "duplicate") results.parts[2].functionResponse!.id = b.toolCallId;
        if (reason === "reused") f.body.contents.push(calls, results);
        if (reason === "no signature") delete calls.parts[0].thoughtSignature;
        if (reason === "sentinel") calls.parts[0].thoughtSignature = "skip_thought_signature_validator";
        if (reason === "signed survivor") calls.parts[1].thoughtSignature = "separate";
        if (reason === "image") results.parts[0].functionResponse!.parts = [{ inlineData: { mimeType: "image/png", data: "QQ==" } }];
        if (reason === "budget") calls.parts[0].thoughtSignature = "x".repeat(300_000);
        if (reason === "retired") f.blocks[4].retired = true;
        if (reason === "expanded") f.blocks[2].expanded = true;
        if (reason === "absorbed") f.state.absorbed = [{ toolCallId: a.toolCallId!, callMessageId: a.id,
            resultMessageId: ra.id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
        if (reason === "overlap") f.blocks[2].effectiveMessageIds.push(a.id);
        if (reason === "different owners") f.blocks[2].effectiveMessageIds = [ra.id];
        if (reason === "folded sibling") f.blocks[2].effectiveMessageIds.push(c.id);
        if (reason === "intact lead") f.blocks[4].effectiveMessageIds = [];
        if (reason === "all covered") f.blocks[4].effectiveMessageIds.push(b.id);
        const { msgs } = googleToCore(f.body);
        assert.ok(!planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.state, f.session.id, undefined, "native", true), reason);
        if (reason === "all covered" || reason === "intact lead") {
            const counted = prepareGoogleCountTokens(f.body, core, config, () => {}, f.session, model, true);
            assert.deepEqual(toolGroups(JSON.parse(String(counted.body))).map(g => g.length), reason === "all covered" ? [] : [2, 2]);
        }
    }
});

test("a half-pair, a damaged survivor or a missing owner summary vetoes the entire reconstruction", () => {
    const f = fixture();
    const view = f.fold();
    const plan = f.plan()!;
    const checked = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
    const [, a, b, c, ra, rb, rc] = f.msgs;
    for (const partial of [a, c, ra, rc]) {
        const altered = view.slice();
        const at = altered.findIndex(m => m.id === b.id);
        altered.splice(at + (partial === a ? 0 : partial === rc ? 2 : 1), 0, partial);
        assert.ok(plan.apply(altered, f.state) === altered);
        if (partial !== a) assert.throws(() => checked.apply(altered, f.state), GoogleSignedBatchError);
    }
    for (const id of [rb.id, summaryMessageId(f.blocks[2].blockId), summaryMessageId(f.blocks[4].blockId)]) {
        const altered = view.filter(m => m.id !== id);
        assert.throws(() => checked.apply(altered, f.state), GoogleSignedBatchError);
    }
    const stale = view.map(m => m.id === rb.id ? { ...m, rawGoogleParts: [] } : m);
    assert.throws(() => checked.apply(stale, f.state), GoogleSignedBatchError);
    f.blocks[4].retired = true;
    assert.throws(() => checked.apply(view, f.state), GoogleSignedBatchError);
});

for (const space of [false, true]) test(`snapshot replay requires each original including covered rows (space=${space})`, () => {
    const f = fixture(false, space);
    const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
    const rendered = f.msgs.map((m, seq) => ({ ...m, ledgerSeq: seq + 1 }));
    const plan = () => planGoogleSignedReplay(model, f.body.contents, f.msgs, rendered, f.state, f.session.id, {
        unifiedTailSeqs: () => rows.map(r => r.seq),
        unifiedMessageIdRows: () => rows,
        unifiedMessageContentByIds: (_, ids) => rows.filter(r => ids.includes(r.msgId)),
    }, "native", true);
    const replay = plan();
    assert.ok(replay);
    for (const index of space ? [1, 2, 5] : [1, 4]) {
        rows[index].content = JSON.stringify({ ...f.msgs[index], toolCallId: "obsolete" });
        assert.ok(!plan());
        rows[index].content = JSON.stringify(f.msgs[index]);
    }
    if (!space) return;
    const view = f.fold().map(m => m.role === "system" ? m : rendered.find(r => r.id === m.id)!);
    const restored = replay.apply(view, f.state);
    assert.deepEqual(restored.filter(m => m.toolCallId), rendered.slice(2, 8));
    assert.ok(!restored.some(m => m.id === f.msgs[1].id));
    const [prefix] = rows.splice(1, 1);
    assert.equal(plan(), undefined);
    rows.splice(2, 0, prefix);
    assert.equal(plan(), undefined);
    rows.splice(2, 1);
    rows.splice(1, 0, prefix);
    rendered[1].ledgerSeq++;
    assert.equal(plan(), undefined);
    rendered[1].ledgerSeq--;
    f.blocks[3].startSeq = f.blocks[3].endSeq = 2;
    assert.equal(plan(), undefined);
    assert.equal(replay.apply(view, f.state), view);
});

test("an unprovable space batch cannot cancel the ordinary repairs or bypass the final refusal", () => {
    for (const reason of ["budget", "projection", "snapshot", "read error", "view error"]) {
        const f = fixture(true, true);
        const space = f.msgs.find(m => m.text === " ")!;
        const lead = f.msgs[f.msgs.indexOf(space) + 1];
        if (reason === "budget") {
            const part = lead.rawGoogleParts![0] as GooglePart;
            part.thoughtSignature = lead.googleThoughtSignature = "x".repeat(256 * 1024);
        }
        if (reason === "projection") f.msgs.push({ ...space, wireIndex: 999, id: space.id + "#0" });
        const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const snapshot = reason === "snapshot" || reason === "read error";
        const plan = !snapshot ? f.plan() : planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.state, f.session.id, {
            unifiedTailSeqs: () => rows.map(r => r.seq),
            unifiedMessageIdRows: () => rows,
            unifiedMessageContentByIds: (_, ids) => {
                if (reason === "read error" && ids.includes(space.id)) throw new Error("unreadable");
                return rows.filter(r => ids.includes(r.msgId) && r.msgId !== space.id);
            },
        }, "native", true);
        assert.equal(plan?.planned, reason === "view error" ? 3 : 2, reason);
        assert.equal(plan?.expectedPairs, reason === "view error" ? 4 : 3, reason);
        const view = f.fold().map(m => !snapshot || m.role === "system" ? m
            : { ...m, ledgerSeq: rows.find(r => r.msgId === m.id)!.seq + 1 });
        if (reason === "view error") {
            const i = view.findIndex(m => m.toolCallId === "new-29-1");
            const part = view[i].rawGoogleParts![0] as GooglePart;
            view[i] = { ...view[i], rawGoogleParts: [{ ...part, toJSON() { throw new Error("broken projection"); } }] };
        }
        assert.equal(plan.apply(view, f.state).length, view.length + 6, reason);
        const checked = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
        assert.throws(() => checked.apply(view, f.state), GoogleSignedBatchError, reason);
    }
});
