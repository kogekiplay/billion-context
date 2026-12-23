import assert from "node:assert/strict";
import type { IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, summaryMessageId, type CompressionBlock } from "acp-kernel";
import { googleToCore, type BiliMessage, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { checkedGoogleReplay, GoogleSignedBatchError, planGoogleSignedReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { buildProxyFailureResponse } from "../src/upstream-fail.ts";
import { createSession } from "../src/session.ts";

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

function group(...pairs: ReturnType<typeof exchange>[]) {
    const calls: GooglePart[] = pairs.map(p => p.call);
    calls[0].thoughtSignature = "fixture-" + pairs[0].call.functionCall.id;
    return [{ role: "model", parts: calls }, { role: "model", parts: pairs.map(p => p.result) }];
}

function history() {
    const user = (text: string) => ({ role: "user", parts: [{ text }] });
    const body: GoogleRequestBody = { contents: Array.from({ length: 9 }, (_, i) => user(`intro-${i}`)) };
    const covered: string[] = [];
    for (let i = 0; i < 19; i++) {
        const values = Array.from({ length: 5 }, (_, j) => `prefix-${i}-${j}`);
        body.contents.push(user(`step-${i}`), ...group(...values.map(v => exchange(v))));
        if (i <= 6) covered.push(...values.slice(0, i < 3 ? 2 : i < 6 ? 1 : 5));
    }
    body.contents.push(user("first"));
    const prefix = googleToCore(body).msgs;
    const session = createSession("fixture-one-sided");
    session.inFlight = 1;
    session.state = core.processTurn({ messages: prefix, state: createInitialState(), config, tokenCount: 0 }).state;
    // Each dormant collision has a previous live occurrence of its root.
    // Derive the old suffixes with the codec, using distinct transport IDs.
    const old = [
        covered.slice(0, 6).map((v, i) => exchange(`a-${i}`, v)),
        covered.slice(6).map((v, i) => exchange(`b-${i}`, undefined, v)),
        [exchange("c-lead", undefined, "prefix-7-1"), exchange("c-single", undefined, "prefix-7-2")],
        [exchange("d-lead", "prefix-7-0")],
    ];
    session.state.blocks = old.map((pairs, i): CompressionBlock => {
        const ids = googleToCore({ contents: [...body.contents, ...group(...pairs)] }).msgs.slice(prefix.length)
            .map(m => m.id);
        const folded = i < 2 ? googleToCore({ contents: group(...pairs) }).msgs.map(m => m.id) : ids;
        return { blockId: `b${i + 1}`, runId: `r${i + 1}`, tier: 1, generation: "young", active: i < 2,
            createdAt: i + 1, directMessageIds: [...folded], effectiveMessageIds: folded, directBlockIds: [],
            compressedTokens: 300, survivedCount: 1, summary: `prior summary ${i + 1}` };
    });
    session.state.nextBlockId = session.state.nextRunId = 5;
    const steps = [
        group(exchange("d", "prefix-7-0"), exchange("d-peer")),
        group(exchange("single-d")),
        [user("second")],
        group(exchange("c", undefined, "prefix-7-1"), exchange("c-peer")),
        group(exchange("single-c", undefined, "prefix-7-2")),
    ];
    const lines: string[] = [];
    const log = (_: string, line: string) => { if (line.startsWith("[google-signed-replay]")) lines.push(line); };
    const count = () => prepareGoogleCountTokens(body, core, config, log, session, model, true);
    const generate = () => prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, log, session,
        false, 150_000, model, true, false, "http://127.0.0.1", { headers: {} } as IncomingMessage, undefined, true);
    return { body, session, steps, lines, log, count, generate };
}

function tools(body: GoogleRequestBody) {
    return body.contents.map(c => c.parts.filter(p => p.functionCall || p.functionResponse)).filter(parts => parts.length);
}

function intact(f: ReturnType<typeof history>, body: GoogleRequestBody, active: boolean[], single = true) {
    const expected = tools(f.body);
    expected.splice(12, 2); // fully covered parallel group
    if (!single) expected.splice(-2);
    assert.ok(JSON.stringify(tools(body)) === JSON.stringify(expected));
    for (const [i, b] of f.session.state.blocks.entries()) {
        assert.equal(JSON.stringify(body.contents).includes(b.summary), active[i]);
    }
}

test("count previews, generation persists and a retry leaves the separately covered single folded", async () => {
    const f = history();
    for (const [i, n] of [219, 223, 225, 226, 230, 232, 232].entries()) {
        if (i && i <= f.steps.length) f.body.contents.push(...f.steps[i - 1]);
        const { msgs } = googleToCore(f.body);
        assert.equal(msgs.length, n);
        const hits = f.session.state.blocks.slice(2).map(b => msgs.flatMap((m, j) => b.effectiveMessageIds.includes(m.id) ? [j] : []));
        assert.deepEqual(hits, [[228, 231].filter(j => j < n), [219].filter(j => j < n)]);
        const before = JSON.stringify([f.body, f.session.state, f.session.metadata]);
        const active = [true, true, i >= 5, i >= 2];
        if (i === 2 || i === 5) {
            // Without the dormant owner's pre-turn record, the same split
            // must still fail exactly as it did before one-sided replay.
            const state = f.session.state;
            const prior = { ...state, blocks: state.blocks.filter(b => b.active) };
            const plan = planGoogleSignedReplay(model, f.body.contents, msgs, msgs, prior, f.session.id, undefined, "native", true);
            const turn = core.processTurn({ messages: msgs, state, config, tokenCount: 0, renderTags: "text-only" });
            const guarded = checkedGoogleReplay(f.body.contents, msgs, msgs, plan, f.log);
            assert.throws(() => guarded.apply(turn.messages, turn.state), GoogleSignedBatchError);
            const [line] = f.lines.splice(0);
            assert.ok(line.includes(i === 2 ? "candidates=20 restoredPairs=9 unsignedFirst=1" : "candidates=21 restoredPairs=10 unsignedFirst=1"));
            assert.ok(line.includes('"leadUncovered":13') && line.includes('"fullyCovered":1'));
            assert.equal(plan?.planned, i === 2 ? 6 : 7);
        }
        intact(f, JSON.parse(String(f.count().body)), active, i < 6);
        assert.ok(JSON.stringify([f.body, f.session.state, f.session.metadata]) === before);
        const generated = await f.generate();
        intact(f, JSON.parse(String(generated.body)), active, i < 6);
        assert.deepEqual(f.session.state.blocks.map(b => b.active), active);
        assert.ok(JSON.stringify(f.session.state.lastPassIds) === JSON.stringify(msgs.map(m => m.id)));
        assert.equal(f.lines.length, 2);
        const candidates = i >= 4 ? 21 : i >= 1 ? 20 : 19;
        const restored = i >= 5 ? 11 : i >= 2 ? 10 : 9;
        for (const line of f.lines.splice(0)) {
            assert.ok(line.includes(`candidates=${candidates} restoredPairs=${restored} unsignedFirst=0 unsignedGroups=0`));
        }
        if (i === 2 || i === 5) {
            const replay = (generated.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
            assert.ok(replay);
            const round = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
            const out = replay.apply(round.messages, round.state);
            assert.equal(out.length, round.messages.length + 2 * restored);
            assert.ok(round.messages.every(m => out.includes(m)));
            assert.equal(replay.apply(out, round.state), out);
            assert.equal(f.lines.splice(0).length, 2);
            if (i === 5) assert.ok(!out.some(m => m.toolCallId === msgs[231].toolCallId));
        }
    }
});

function collision(result: boolean, extra = result, peers = 2) {
    const f = history();
    const user = (text: string) => ({ role: "user", parts: [{ text }] });
    const other = Array.from({ length: peers }, (_, i) => exchange(`peer-${i}`));
    const pairs = [exchange("current"), ...other];
    f.body.contents = [user("start"), user("anchor"), user("query"), ...group(...pairs), ...group(exchange("next"))];
    const { msgs } = googleToCore(f.body);
    const state = createInitialState(); // older sessions have no lastPassIds
    const [anchor, block] = f.session.state.blocks;
    anchor.directMessageIds = [...(anchor.effectiveMessageIds = [msgs[1].id])];
    const old = [result ? exchange("earlier", undefined, "current") : exchange("earlier", "current")];
    if (extra) old.push(exchange("another", undefined, "next"));
    block.active = false;
    block.effectiveMessageIds = googleToCore({ contents: group(...old) }).msgs.map(m => m.id);
    block.directMessageIds = [...block.effectiveMessageIds];
    state.blocks = [anchor, block];
    state.nextBlockId = state.nextRunId = 3;
    f.session.state = state;
    const lead = result ? 3 + pairs.length : 3;
    const plan = (rows = msgs, cloud = true, mode: "native" | "paired" = "native") =>
        planGoogleSignedReplay(model, f.body.contents, rows, rows, state, f.session.id, undefined, mode, cloud);
    const fold = () => core.processTurn({ messages: msgs, state, config, tokenCount: 0, renderTags: "text-only" });
    return { ...f, anchor, block, msgs, state, lead, plan, fold };
}

for (const result of [false, true]) test(`old state admits only the original signed lead pair (result=${result})`, () => {
    for (const marker of [undefined, 0, -1]) {
        const f = collision(result, result && marker !== 0);
        assert.equal(f.state.lastPassIds, undefined);
        if (marker !== undefined) f.block.startSeq = f.block.endSeq = marker;
        assert.equal(f.plan(f.msgs, false), undefined);
        assert.equal(f.plan(f.msgs, true, "paired"), undefined);
        const before = JSON.stringify([f.body, f.state, f.msgs]);
        const plan = f.plan()!;
        const turn = f.fold();
        assert.equal(plan.planned, 1);
        assert.equal(plan.expectedPairs, 1);
        const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, plan);
        const out = replay.apply(turn.messages, turn.state);
        const added = out.filter(m => !turn.messages.includes(m));
        assert.ok(added.length === 2 && added[0] === f.msgs[3] && added[1] === f.msgs[6]);
        assert.ok(out.filter(m => turn.messages.includes(m)).every((m, i) => m === turn.messages[i]));
        assert.ok(out.some(m => m.id === summaryMessageId(f.block.blockId)));
        assert.equal(out.some(m => m.toolCallId === f.msgs.at(-1)!.toolCallId), !result || marker === 0);
        assert.ok(JSON.stringify([f.body, f.state, f.msgs]) === before);
    }
});

test("only an exact dormant owner may authorize the first encode and later resends", () => {
    for (const result of [false, true]) {
        for (const reason of ["retired", "expanded", "restored", "consumed", "merged", "interval", "direct", "duplicate",
            "shadow", "sibling", "absorbed", "both", "extra", "alias", "new"]) {
            const f = collision(result);
            const { anchor, block, state, msgs, lead } = f;
            const turn = f.fold();
            if (reason === "retired") block.retired = true;
            if (reason === "expanded") block.expanded = true;
            if (reason === "restored") block.restoredInline = true;
            if (reason === "consumed") anchor.directBlockIds.push(block.blockId);
            if (reason === "merged") block.directBlockIds.push(anchor.blockId);
            if (reason === "interval") [block.startSeq, block.endSeq] = [1, 10];
            if (reason === "direct") block.directMessageIds = block.directMessageIds.filter(id => id !== msgs[lead].id);
            if (reason === "duplicate") anchor.blockId = block.blockId;
            if (reason === "shadow") state.blocks.push({ ...block, blockId: "shadow", effectiveMessageIds: [msgs[lead].id + "#1"] });
            if (reason === "sibling" || reason === "extra" || reason === "both") {
                const id = msgs[reason === "sibling" ? 4 : reason === "extra" ? 0 : result ? 3 : 6].id;
                block.directMessageIds.push(id);
                block.effectiveMessageIds.push(id);
            }
            if (reason === "absorbed") state.absorbed = [{ toolCallId: msgs[3].toolCallId!,
                callMessageId: msgs[3].id, resultMessageId: msgs[6].id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
            if (reason === "alias") block.effectiveMessageIds = block.effectiveMessageIds.map(id => id === msgs[lead].id ? id + "#1" : id);
            if (reason === "new") state.blocks.pop();
            const plan = f.plan();
            assert.equal(plan, undefined, reason);
            assert.throws(() => checkedGoogleReplay(f.body.contents, msgs, msgs, plan).apply(turn.messages, turn.state),
                (e: unknown) => e instanceof GoogleSignedBatchError && buildProxyFailureResponse("", e).status === 400, reason);
        }
        const f = collision(result);
        const turn = f.fold();
        const late = f.plan()!;
        assert.equal(late.apply(f.msgs, f.state), f.msgs);
        assert.equal(late.apply(turn.messages, turn.state), turn.messages);
        const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, f.plan());
        assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 2);
        for (const reason of ["inactive", "retired", "expanded", "merged", "replacement", "run", "rekey", "anchor",
            "interposed", "reordered", "residue", "bytes", "stamp", "absorbed"]) {
            const state = structuredClone(turn.state);
            const [a, b] = state.blocks;
            const view: BiliMessage[] = turn.messages.slice();
            const anchor = view.findIndex(m => m.id === summaryMessageId(b.blockId));
            const at = view.findIndex(m => m.id === f.msgs[4].id);
            if (reason === "inactive") b.active = false;
            if (reason === "retired") b.retired = true;
            if (reason === "expanded") b.expanded = true;
            if (reason === "merged") b.directBlockIds.push(a.blockId);
            if (reason === "replacement") b.createdAt++;
            if (reason === "run") b.runId = "replacement";
            if (reason === "rekey") b.effectiveMessageIds.push("new");
            if (reason === "anchor") view.splice(anchor, 1);
            if (reason === "interposed") view.splice(at + 1, 0, ...view.splice(anchor, 1));
            if (reason === "reordered") [view[at], view[at + 1]] = [view[at + 1], view[at]];
            if (reason === "residue") view.push(f.msgs[6]);
            if (reason === "bytes") view[at] = { ...view[at], rawGoogleParts: [] };
            if (reason === "stamp") view[at] = { ...view[at], ledgerSeq: 2 };
            if (reason === "absorbed") state.absorbed = [{ toolCallId: f.msgs[3].toolCallId!,
                callMessageId: f.msgs[3].id, resultMessageId: f.msgs[6].id, summary: "", tokensReclaimed: 0, createdAt: 1 }];
            assert.throws(() => replay.apply(view, state), GoogleSignedBatchError, reason);
        }
        delete f.body.contents[3].parts[0].thoughtSignature;
        assert.throws(() => replay.apply(turn.messages, turn.state), GoogleSignedBatchError);
    }
});

test("reject malformed groups, cross-pairing and any unproven additional hit", () => {
    for (const reason of ["implicit", "user result", "previous", "order", "signature", "sentinel", "second signature", "missing id",
        "single name", "single id", "single reused", "single role", "single split", "other group", "single owner", "text", "unpaired"]) {
        const f = collision(true);
        const [, , before, calls, results, single, answer] = f.body.contents;
        if (reason === "implicit") delete calls.role;
        if (reason === "user result") results.role = "user";
        if (reason === "previous") before.role = "model";
        if (reason === "order") results.parts.reverse();
        if (reason === "signature") delete calls.parts[0].thoughtSignature;
        if (reason === "sentinel") calls.parts[0].thoughtSignature = "skip_thought_signature_validator";
        if (reason === "second signature") calls.parts[1].thoughtSignature = "synthetic";
        if (reason === "missing id") delete calls.parts[1].functionCall!.id;
        if (reason === "single name") single.parts[0].functionCall!.name = "other";
        if (reason === "single id") delete single.parts[0].functionCall!.id;
        if (reason === "single reused") single.parts[0].functionCall!.id = answer.parts[0].functionResponse!.id = "current";
        if (reason === "single role") answer.role = "user";
        if (reason === "single split") single.parts.push(exchange("additional").call);
        if (reason === "other group") f.body.contents.splice(-2, 0, ...group(exchange("additional")));
        if (reason === "single owner") f.state.blocks.push({ ...f.anchor, blockId: "other", effectiveMessageIds: [f.msgs.at(-1)!.id] });
        if (reason === "text") single.parts.unshift({ text: " " });
        if (reason === "unpaired") answer.parts[0].functionResponse!.id = "other";
        assert.equal(f.plan(googleToCore(f.body).msgs), undefined, reason);
    }
    assert.equal(collision(false, true).plan(), undefined);
    const f = collision(true);
    const turn = f.fold();
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, f.plan());
    f.body.contents.at(-1)!.parts[0].functionResponse!.id = "other";
    assert.throws(() => replay.apply(turn.messages, turn.state), GoogleSignedBatchError);
});

test("an optional group and its independent evidence share the existing limits after ordinary batches", () => {
    assert.equal(collision(false, false, 16).plan(), undefined);
    for (const reason of ["groups", "bytes", "history"]) {
        const f = collision(true);
        const count = reason === "groups" ? 8 : 1;
        for (let i = 0; i < count; i++) {
            const pairs = group(exchange(`ordinary-${i}`), exchange(`peer-extra-${i}`));
            f.body.contents.push(...pairs);
            const id = googleToCore({ contents: pairs }).msgs[0].id;
            f.anchor.directMessageIds.push(id);
            f.anchor.effectiveMessageIds.push(id);
        }
        if (reason === "bytes") f.body.contents[5].parts[0].functionCall!.args = { input: "x".repeat(262_144) };
        if (reason === "history") f.block.effectiveMessageIds = Array(65_537).fill(f.msgs[f.lead].id);
        const { msgs } = googleToCore(f.body);
        const plan = f.plan(msgs)!;
        assert.equal(plan.planned, count, reason);
        if (reason !== "history") {
            const turn = core.processTurn({ messages: msgs, state: f.state, config, tokenCount: 0, renderTags: "text-only" });
            assert.equal(plan.apply(turn.messages, turn.state).length, turn.messages.length + 2 * count, reason);
            assert.throws(f.count, GoogleSignedBatchError, reason);
            assert.ok(f.lines[0].includes(`"insertedPairs":${count}`), reason);
        }
    }
});

test("snapshot verification includes every original before count, generation and same-request re-encode", async t => {
    process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "1";
    t.after(() => {
        process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
        _setStoreForTest(new SessionStore({ enabled: false }));
    });
    for (const result of [false, true]) for (const mode of ["valid", "missing", "duplicate", "stale", "gap", "interval", "error", "degraded"]) {
        const f = collision(result);
        const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const required = result ? rows.length - 1 : f.lead;
        if (mode === "interval") f.anchor.startSeq = f.anchor.endSeq = required + 1;
        const store = new SessionStore({ enabled: false });
        let reads = 0, late = 0;
        Object.assign(store, {
            unifiedTailSeqs: () => rows.map(r => r.seq).filter(seq => mode !== "gap" || seq !== required),
            unifiedMessageIdRows: () => mode === "duplicate" ? [...rows, { msgId: rows[required].msgId, seq: 100 }] : rows,
            unifiedUncoveredRows: (_: string, intervals: [number, number][]) =>
                mode === "degraded" ? [] : rows.filter(r => !intervals.some(([lo, hi]) => r.seq >= lo && r.seq <= hi)),
            unifiedMessageContentByIds(_: string, ids: string[]) {
                if (f.session.state !== f.state) late++;
                if (ids.includes(rows[required].msgId)) reads++;
                if (mode === "error") throw new Error("offline");
                return rows.filter(r => ids.includes(r.msgId) && (mode !== "missing" || r.seq !== required))
                    .map(r => mode === "stale" && r.seq === required ? { ...r, content: rows[4].content } : r);
            },
        });
        _setStoreForTest(store);
        if (mode === "valid") {
            const expected = tools(f.body).slice(0, result ? 2 : 4);
            const preview = f.count();
            assert.equal(f.state.blocks[1].active, false);
            const generated = await f.generate();
            for (const prepared of [preview, generated]) {
                assert.ok(JSON.stringify(tools(JSON.parse(String(prepared.body)))) === JSON.stringify(expected));
            }
            const replay = (generated.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
            assert.ok(replay);
            const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
            assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 2);
            assert.equal(reads, 2);
        } else {
            assert.throws(f.count, GoogleSignedBatchError, mode);
            await assert.rejects(f.generate, GoogleSignedBatchError, mode);
            if (mode === "degraded") assert.equal(reads, 0);
        }
        assert.equal(late, 0);
    }
});
