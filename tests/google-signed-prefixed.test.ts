import assert from "node:assert/strict";
import type { IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, summaryMessageId, type CompressionBlock } from "acp-kernel";
import { coreToGoogle, googleToCore, type BiliMessage, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { checkedGoogleReplay, GoogleSignedBatchError, planGoogleSignedReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createSession } from "../src/session.ts";
import { buildProxyFailureResponse } from "../src/upstream-fail.ts";

process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";
process.env.BILI_SNAPSHOT_SHADOW = "0";
_setStoreForTest(new SessionStore({ enabled: false }));
setRegistryForTest({});

const model = "gemini-test";
const config = defaultConfig(1_048_576);
const core = createCore();

function pairs(size: number, tag: string, padding = 0) {
    const calls: GooglePart[] = [], results: GooglePart[] = [];
    for (let i = 0; i < size; i++) {
        const name = "synthetic-" + i % 3, id = tag + i;
        calls.push({ functionCall: { name, id, args: { id } } });
        results.push({ functionResponse: { name, id, response: { output: id + "t".repeat(padding) } } });
    }
    calls[0].thoughtSignature = "fixture-" + tag;
    return [{ role: "model", parts: calls }, { role: "model", parts: results }];
}

function fixture(active = false, width = 5, padding = 0) {
    const group = pairs(width, "parallel", padding);
    group[0].parts.unshift({ text: "Synthetic preamble" });
    const user = { role: "user", parts: [{ text: "fixture input" + (padding ? "例".repeat(8000) : "") }] };
    const body: GoogleRequestBody = { contents: [user, ...group] };
    const { msgs } = googleToCore(body);
    const session = createSession("fixture-prefixed");
    session.inFlight = 1;
    const state = core.processTurn({ messages: active ? msgs : msgs.slice(0, 1), state: createInitialState(), config, tokenCount: 0 }).state;
    session.state = state;
    const block = (id: number, direct: string[], child?: CompressionBlock): CompressionBlock => ({
        blockId: "b" + id, runId: "r1", compressCallId: "old", tier: 1, generation: "young", active: !!child && active,
        createdAt: id, summary: "fixture summary " + id, topic: "phase " + id, compressedTokens: 32, survivedCount: 0,
        directMessageIds: direct, effectiveMessageIds: [...direct, ...(child?.effectiveMessageIds ?? [])],
        directBlockIds: child ? [child.blockId] : [],
    });
    const child = block(1, [msgs[width + 2].id, "historical-1"]);
    const hit = 2 + Math.floor(width * 0.6);
    const parent = block(2, ["historical-2", msgs[hit].id, msgs[hit + width + 1].id], child);
    state.blocks.push(child, parent);
    state.nextBlockId = 3;
    state.nextRunId = 2;
    const lines: string[] = [];
    const log = (_: string, line: string) => { if (line.startsWith("[google-signed-replay]")) lines.push(line); };
    const count = () => prepareGoogleCountTokens(body, core, config, log, session, model, true);
    const generate = (stream = false) => prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, log, session,
        false, 1_048_576, model, stream, false, "http://127.0.0.1", { headers: {} } as IncomingMessage, undefined, true);
    const plan = (rows = msgs) => planGoogleSignedReplay(model, body.contents, rows, rows, state, session.id, undefined, "native", true);
    const fold = () => core.processTurn({ messages: msgs, state, config, tokenCount: 0, renderTags: "text-only" });
    return { body, msgs, session, state, parent, child, lines, count, generate, plan, fold };
}

function intact(f: ReturnType<typeof fixture>, output: GoogleRequestBody) {
    const tools = (b: GoogleRequestBody) => b.contents.map(c => c.parts.filter(p => p.functionCall || p.functionResponse)).filter(p => p.length);
    assert.ok(JSON.stringify(tools(output)) === JSON.stringify(tools(f.body)));
    const texts = output.contents.flatMap(c => c.parts.map(p => p.text ?? ""));
    for (const c of f.body.contents.slice(0, 2)) assert.equal(texts.filter(t => t.endsWith(c.parts[0].text!)).length, 1);
    assert.equal(texts.filter(t => t.includes(f.parent.summary)).length, 1);
    assert.ok(!texts.some(t => t.includes(f.child.summary)));
    assert.ok(output.contents.find(c => c.role === "model")?.parts[0].text?.endsWith(f.msgs[1].text!));
}

test("a nested fold wakes on a rewritten history and only the three lost pairs are inserted", () => {
    const f = fixture(false, 12, 17_000);
    const plan = f.plan()!;
    assert.equal(plan?.expectedPairs, 3);
    const turn = f.fold();
    assert.equal(f.msgs.length, 26);
    assert.equal(turn.messages.length, 21);
    assert.deepEqual(turn.state.blocks.map(b => b.active), [false, true]);
    assert.equal(turn.messages[1].id, summaryMessageId(f.parent.blockId));
    const repaired = plan.apply(turn.messages, turn.state);
    assert.equal(repaired.length, f.msgs.length + 1);
    assert.deepEqual(repaired.filter(m => !turn.messages.includes(m)).map(m => f.msgs.indexOf(m)), [2, 9, 10, 14, 21, 22]);
    const kept = repaired.filter(row => turn.messages.includes(row));
    assert.ok(turn.messages.every((m, i) => kept[i] === m));
    intact(f, { contents: coreToGoogle(repaired) });
    assert.equal(plan.apply(repaired, turn.state), repaired);
    intact(f, JSON.parse(String(f.count().body)));
});

for (const active of [false, true]) test(`count, generate, stream, resend and append (active=${active})`, async () => {
    const f = fixture(active);
    for (const pass of [0, 1, 2]) {
        if (pass === 2) f.body.contents.push(...pairs(2, "future"), { role: "user", parts: [{ text: "continue" }] });
        const before = JSON.stringify([f.body, f.session.state, f.session.metadata]);
        intact(f, JSON.parse(String(f.count().body)));
        assert.ok(JSON.stringify([f.body, f.session.state, f.session.metadata]) === before);
        const prepared = await f.generate(pass === 1);
        intact(f, JSON.parse(String(prepared.body)));
        const replay = (prepared.google as { signedReplay: GoogleSignedReplay }).signedReplay;
        const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        intact(f, { contents: coreToGoogle(replay.apply(turn.messages, turn.state)) });
        assert.ok(f.lines.splice(0).every(line => line.includes("restoredPairs=3 unsignedFirst=0 unsignedGroups=0")));
    }
});

function localRefusal(error: unknown) {
    assert.ok(error instanceof GoogleSignedBatchError);
    const failure = buildProxyFailureResponse(String(error), error);
    assert.equal(failure.status, 400);
    assert.equal(failure.headers["x-bili-retryable"], "false");
    return true;
}

test("the exception requires a pure, explicit, uniquely paired native CloudCode group", () => {
    const f = fixture(true);
    for (const [mode, cloud] of [["paired", true], ["native", false]] as const) {
        assert.equal(planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.state, f.session.id, undefined, mode, cloud), undefined);
    }
    assert.throws(() => prepareGoogleCountTokens(f.body, core, config, () => {}, f.session, model, false), localRefusal);
    for (const reason of ["thought", "signed text", "space", "extra", "multiple", "split", "user", "implicit call", "implicit result",
        "role", "order", "id", "name", "duplicate", "reused", "mixed", "unknown", "sentinel", "second signature", "unsigned"]) {
        const g = fixture();
        const [user, calls, results] = g.body.contents;
        const [prefix, first, second] = calls.parts;
        if (reason === "thought") prefix.thought = true;
        if (reason === "signed text") prefix.thoughtSignature = "fixture";
        if (reason === "space") prefix.text = " ";
        if (reason === "extra") prefix.extra = false;
        if (reason === "multiple") calls.parts.unshift({ text: "more" });
        if (reason === "split") g.body.contents.splice(1, 0, { role: "model", parts: calls.parts.splice(0, 1) });
        if (reason === "user") user.parts[0].extra = false;
        if (reason === "implicit call") delete calls.role;
        if (reason === "implicit result") delete results.role;
        if (reason === "role") results.role = "user";
        if (reason === "order") results.parts.splice(1, 2, ...results.parts.slice(1, 3).reverse());
        if (reason === "id") delete results.parts[1].functionResponse!.id;
        if (reason === "name") first.functionCall!.name = "changed";
        if (reason === "duplicate") second.functionCall!.id = first.functionCall!.id;
        if (reason === "reused") g.body.contents.push({ role: "model", parts: [first] });
        if (reason === "mixed") results.parts.push({ text: "more" });
        if (reason === "unknown") Object.assign(second.functionCall!, { extra: true });
        if (reason === "sentinel") first.thoughtSignature = "skip_thought_signature_validator";
        if (reason === "second signature") second.thoughtSignature = "extra";
        if (reason === "unsigned") delete first.thoughtSignature;
        assert.equal(g.plan(googleToCore(g.body).msgs), undefined, reason);
    }
});

test("only the pre-turn nested union can authorize replay, including the first encode", async () => {
    for (const reason of ["leaf", "active leaf", "run", "carrier", "ancestor", "retired", "expanded", "inline", "tier", "interval",
        "alias", "omitted", "duplicate", "overlap", "shadow", "both sides", "prefix", "absorbed", "other group"]) {
        const f = fixture();
        const { state, child, parent, msgs } = f;
        if (reason === "leaf") parent.directBlockIds = [];
        if (reason === "active leaf") child.active = true;
        if (reason === "run") child.runId = "different";
        if (reason === "carrier") child.compressCallId = "different";
        if (reason === "ancestor") state.blocks.push({ ...parent, blockId: "b3", directBlockIds: [parent.blockId] });
        if (reason === "retired") parent.retired = true;
        if (reason === "expanded") child.expanded = true;
        if (reason === "inline") parent.restoredInline = true;
        if (reason === "tier") child.tier = 2;
        if (reason === "interval") parent.startSeq = parent.endSeq = 1;
        if (reason === "alias") parent.effectiveMessageIds[1] += "#0";
        if (reason === "omitted") parent.effectiveMessageIds.pop();
        if (reason === "duplicate") child.effectiveMessageIds.push(child.directMessageIds[0]);
        if (reason === "overlap") parent.directMessageIds.push(child.directMessageIds[0]);
        if (reason === "shadow") state.blocks.push({ ...child, blockId: "b3", effectiveMessageIds: [msgs[2].id + "#0"] });
        if (reason === "absorbed") state.absorbed = [{ callMessageId: msgs[2].id, toolCallId: msgs[2].toolCallId!,
            resultMessageId: msgs[7].id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
        if (reason === "other group") f.body.contents.push(...pairs(2, "another"));
        const rows = googleToCore(f.body).msgs;
        if (["both sides", "prefix", "other group"].includes(reason)) {
            const extra = rows[reason === "both sides" ? 2 : reason === "prefix" ? 1 : msgs.length].id;
            parent.directMessageIds.push(extra);
            parent.effectiveMessageIds.push(extra);
        }
        assert.equal(f.plan(rows), undefined, reason);
    }
    const f = fixture();
    const turn = f.fold();
    const late = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, f.plan());
    assert.equal(late.apply(f.msgs, f.state), f.msgs);
    assert.throws(() => late.apply(turn.messages, turn.state), localRefusal);
    f.parent.directBlockIds = [];
    assert.throws(f.count, localRefusal);
    await assert.rejects(f.generate, localRefusal);
});

test("every encode checks the summary, surrounding texts, survivors, ownership and raw evidence", () => {
    const f = fixture();
    const { messages, state } = f.fold();
    const [user, summary, prefix, survivor] = messages;
    const plan = f.plan()!;
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
    assert.equal(replay.apply(messages, state).length, messages.length + 6);
    const changed = (m: BiliMessage, patch: Partial<BiliMessage>) => messages.map(row => row === m ? { ...row, ...patch } : row);
    for (const bad of [
        messages.filter(m => m !== summary), [user, prefix, summary, ...messages.slice(3)], [...messages, summary],
        changed(summary, { text: "replacement" }), changed(summary, { rawGoogleParts: [{ text: "changed" }] }),
        [...messages, { ...summary, id: summaryMessageId(f.child.blockId) }],
        [...messages, { ...summary, id: summary.id + "#0" }], changed(user, { text: "extra" + user.text }),
        changed(prefix, { text: "extra" + prefix.text }), changed(prefix, { ledgerSeq: 3 }), changed(prefix, { imagePart: true }),
        changed(prefix, { rawGoogleParts: [] }), messages.filter(m => m !== prefix),
        messages.filter(m => m !== survivor), [...messages, survivor],
        changed(survivor, { wireIndex: 100 }), changed(survivor, { rawGoogleParts: [] }),
        changed(messages.at(-1)!, { text: "truncated" }), [...messages, f.msgs[7]],
        [...messages, { ...survivor, wireIndex: 50, id: "outside", toolCallId: "another" }],
        [...messages.slice(0, 4), { ...survivor, wireIndex: 50, id: "outside", toolCallId: "another" }, ...messages.slice(4)],
    ]) {
        assert.equal(plan.apply(bad, state), bad);
        assert.throws(() => replay.apply(bad, state), localRefusal);
    }
    for (const reason of ["inactive", "new run", "summary", "replacement", "coverage", "child", "interval"]) {
        const current = structuredClone(state);
        const [child, parent] = current.blocks;
        if (reason === "inactive") parent.active = false;
        if (reason === "new run") child.runId = parent.runId = "new";
        if (reason === "summary") parent.summary = "new";
        if (reason === "replacement") child.createdAt++;
        if (reason === "coverage") parent.effectiveMessageIds.push(survivor.id);
        if (reason === "child") child.active = true;
        if (reason === "interval") child.startSeq = child.endSeq = 1;
        assert.throws(() => replay.apply(messages, current), localRefusal, reason);
    }
    f.body.contents[2].parts[0].functionResponse!.response = { output: "mutated" };
    assert.throws(() => replay.apply(messages, state), localRefusal);
});

test("a snapshot must prove both texts and every stamped pair before the first encode", async t => {
    process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "1";
    t.after(() => {
        process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
        _setStoreForTest(new SessionStore({ enabled: false }));
    });
    for (const mode of ["valid", "gap", "missing", "stale", "duplicate", "error", "degraded", "dormant"]) {
        const f = fixture(mode !== "dormant");
        const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const store = new SessionStore({ enabled: false });
        let reads = 0, late = 0;
        Object.assign(store, {
            unifiedTailSeqs: () => rows.filter(r => mode !== "gap" || r.seq !== 2).map(r => r.seq),
            unifiedMessageIdRows: () => mode === "duplicate" ? [...rows, { ...rows[1], seq: 99 }] : rows,
            unifiedUncoveredRows: (_: string, intervals: [number, number][]) =>
                mode === "degraded" ? [] : rows.filter(r => !intervals.some(([lo, hi]) => r.seq >= lo && r.seq <= hi)),
            unifiedMessageContentByIds(_: string, ids: string[]) {
                if (f.session.state !== f.state) late++;
                if (ids.length === rows.length) reads++;
                if (mode === "error") throw new Error("unavailable");
                return rows.filter(r => ids.includes(r.msgId) && (mode !== "missing" || r.seq !== 7))
                    .map(r => mode === "stale" && r.seq === 1 ? { ...r, content: rows[0].content } : r);
            },
        });
        _setStoreForTest(store);
        if (mode === "valid") {
            intact(f, JSON.parse(String(f.count().body)));
            const prepared = await f.generate();
            intact(f, JSON.parse(String(prepared.body)));
            const replay = (prepared.google as { signedReplay: GoogleSignedReplay }).signedReplay;
            const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
            const out = replay.apply(turn.messages, turn.state);
            assert.equal(out.at(-1)?.id, summaryMessageId(f.parent.blockId));
            assert.ok(f.msgs.every((m, i) => out[i].id === m.id && out[i].ledgerSeq === i + 1));
            out[2].ledgerSeq = 200;
            assert.throws(() => replay.apply(turn.messages, turn.state), localRefusal);
            assert.equal(reads, 2);
        } else {
            assert.throws(f.count, localRefusal, mode);
            await assert.rejects(f.generate, localRefusal, mode);
        }
        assert.equal(late, 0);
    }
});

test("a dormant prefixed group cannot enable a separate one-sided repair", () => {
    for (const prefix of [false, true]) {
        const f = fixture();
        const extras = pairs(2, "separate");
        const lead = googleToCore({ contents: extras }).msgs[0];
        if (!prefix) f.body.contents.splice(1);
        f.body.contents.push({ role: "user", parts: [{ text: "another" }] }, ...extras);
        f.state.blocks.push({ ...f.child, blockId: "b3", directMessageIds: [lead.id], effectiveMessageIds: [lead.id] });
        assert.throws(f.count, localRefusal);
        assert.ok(f.lines[0].includes(`"insertedPairs":${prefix ? 3 : 0}`));
        assert.ok(f.lines[0].includes(`"planSkipped":${prefix ? 0 : 1}`));
    }
});

test("untagged text survives replay and a remint on first encode cannot authorize a later repair", () => {
    const f = fixture();
    const turn = core.processTurn({ messages: f.msgs, state: f.state, config, tokenCount: 0, renderTags: "none" });
    const restored = f.plan()!.apply(turn.messages, turn.state);
    assert.ok(f.msgs.every(m => restored.includes(m)));
    const g = fixture(true);
    g.state.lastPassIds = [g.msgs[0].id];
    const plan = g.plan()!;
    const untouched = g.fold();
    assert.equal(plan.apply(untouched.messages, untouched.state), untouched.messages);
    const retry = core.processTurn({ messages: g.msgs, state: untouched.state, config, tokenCount: 0, renderTags: "text-only" });
    assert.equal(retry.messages.length, g.msgs.length - 5);
    assert.equal(plan.apply(retry.messages, retry.state), retry.messages);
});

test("include both texts in the byte budget and preserve older plans on exhaustion", () => {
    for (const extra of [0, 1]) {
        const f = fixture();
        const used = f.msgs.reduce((n, m) => n + Buffer.byteLength(JSON.stringify(m.rawGoogleParts)), 0);
        f.body.contents[0].parts[0].text += "z".repeat(256 * 1024 - used + extra);
        const { msgs } = googleToCore(f.body);
        assert.equal(f.plan(msgs)?.expectedPairs, extra ? undefined : 3);
        if (extra) assert.throws(f.count, localRefusal);
    }
    assert.equal(fixture(false, 16).plan()?.expectedPairs, 3);
    assert.equal(fixture(false, 17).plan(), undefined);
    for (const reason of ["attempts", "bytes", "coverage"]) {
        const f = fixture(true);
        const count = reason === "attempts" ? 8 : 1;
        const ids: string[] = [];
        for (let i = 0; i < count; i++) {
            const contents = pairs(2, "ordinary-" + i, reason === "bytes" ? 130_600 : 0);
            f.body.contents.push(...contents);
            ids.push(googleToCore({ contents }).msgs[0].id);
        }
        f.state.blocks.push({ ...f.parent, blockId: "b3", directBlockIds: [], directMessageIds: [...ids], effectiveMessageIds: ids });
        if (reason === "coverage") f.child.directMessageIds = Array(65_537).fill("stale");
        const { msgs } = googleToCore(f.body);
        f.state.lastPassIds = msgs.map(m => m.id);
        const plan = f.plan(msgs)!;
        assert.equal(plan?.planned, count, reason);
        const turn = core.processTurn({ messages: msgs, state: f.state, config, tokenCount: 0, renderTags: "text-only" });
        assert.equal(plan.apply(turn.messages, turn.state).length, turn.messages.length + 2 * count, reason);
        assert.throws(f.count, localRefusal, reason);
        assert.ok(f.lines[0].includes(`"insertedPairs":${count}`), reason);
    }
});
