import assert from "node:assert/strict";
import type { IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, summaryMessageId, type CompressionBlock } from "acp-kernel";
import { googleToCore, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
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
const config = defaultConfig(150_000);
const core = createCore();

function fixture(widths: number[], options: {
    prior?: number; hits?: number[]; padding?: (group: number, pair: number) => string; paired?: boolean;
} = {}) {
    const body: GoogleRequestBody = { contents: Array.from({ length: 11 }, (_, i) => ({ role: "user", parts: [{ text: `step-${i}` }] })) };
    const first = body.contents.length;
    for (const [i, width] of widths.entries()) {
        const calls: GooglePart[] = [], results: GooglePart[] = [];
        for (let j = 0; j < width; j++) {
            const id = `item-${i}-${j}`;
            calls.push({ functionCall: { id, name: "read", args: { input: id } } });
            results.push({ functionResponse: { id, name: "read", response: { output: id + (options.padding?.(i, j) ?? "") } } });
        }
        calls[0].thoughtSignature = `generated-${i}`;
        body.contents.push({ role: "model", parts: calls }, { role: options.paired ? "user" : "model", parts: results });
    }
    const { msgs } = googleToCore(body);
    const session = createSession("test-budget");
    session.inFlight = 1;
    const prior = options.prior ?? msgs.length;
    const state = prior ? core.processTurn({ messages: msgs.slice(0, prior), state: createInitialState(), config, tokenCount: 0 }).state
        : createInitialState();
    session.state = state;
    const owners: string[][] = [[], [], [], []];
    let start = first;
    for (const [i, width] of widths.entries()) {
        const owner = owners[(i + 1) % owners.length];
        for (let j = 0; j < (options.hits?.[i] ?? 1); j++) {
            if (options.paired || i % 2 === 0) owner.push(msgs[start + j].id);
            if (options.paired || i % 2 === 1) owner.push(msgs[start + width + j].id);
        }
        start += 2 * width;
    }
    state.blocks = owners.filter(ids => ids.length).map((ids, i): CompressionBlock => ({
        blockId: `b${i + 1}`, runId: `r${i + 1}`, tier: 1, generation: "young", active: true, createdAt: i + 1,
        directMessageIds: [...ids], effectiveMessageIds: ids, directBlockIds: [], compressedTokens: 300,
        survivedCount: 1, summary: `folded step ${i + 1}`,
    }));
    state.nextBlockId = state.nextRunId = state.blocks.length + 1;
    const lines: string[] = [];
    const log = (_: string, line: string) => { if (line.startsWith("[google-signed-replay]")) lines.push(line); };
    const plan = () => planGoogleSignedReplay(model, body.contents, msgs, msgs, state, session.id, undefined, "native", true);
    const fold = () => core.processTurn({ messages: msgs, state: session.state, config, tokenCount: 0, renderTags: "text-only" });
    const count = () => prepareGoogleCountTokens(body, core, config, log, session, model, true);
    const generate = () => prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, log, session,
        false, 150_000, model, true, false, "http://127.0.0.1", { headers: {} } as IncomingMessage, undefined, true);
    return { body, msgs, state, session, lines, log, plan, fold, count, generate };
}

function groups(body: GoogleRequestBody) {
    return body.contents.map(c => c.parts.filter(p => p.functionCall || p.functionResponse)).filter(parts => parts.length);
}

function localRefusal(error: unknown) {
    assert.ok(error instanceof GoogleSignedBatchError);
    const failure = buildProxyFailureResponse(String(error), error);
    assert.equal(failure.status, 400);
    assert.equal(failure.headers["x-bili-retryable"], "false");
    return true;
}

test("a ninth collision remains intact on remint and is repaired on subsequent encodes and requests", async () => {
    const widths = [4, 4, 4, 3, 3, 3, 3, 3, 2, ...Array(12).fill(7), 2];
    const hits = [2, 2, 2, 1, 1, 1, 1, 1, 2, ...Array(12).fill(0), 1];
    const f = fixture(widths, { prior: 237, hits, padding: i => i < 8 || i === 21 ? "x".repeat(5000) : "" });
    assert.equal(f.msgs.length, 241);
    assert.equal(f.state.lastPassIds?.length, 237);
    assert.ok(f.state.blocks[2].effectiveMessageIds.includes(f.msgs[239].id));
    const first = f.fold();
    assert.ok(first.state.blocks.every(b => b.active));
    assert.ok(first.messages.some(m => m.toolCallId === f.msgs[239].toolCallId && m.role === "tool" && m.id !== f.msgs[239].id));
    const expected = groups(f.body);
    expected.splice(16, 2); // fully folded group
    for (const [i, restored] of [11, 12, 12].entries()) {
        if (i === 2) f.body.contents.push({ role: "user", parts: [{ text: "continue" }] });
        const before = JSON.stringify([f.body, f.session.state, f.session.metadata]);
        const preview = f.count();
        assert.ok(JSON.stringify([f.body, f.session.state, f.session.metadata]) === before);
        const generated = await f.generate();
        for (const prepared of [preview, generated]) {
            const outbound = JSON.parse(String(prepared.body));
            assert.ok(JSON.stringify(groups(outbound)) === JSON.stringify(expected));
            for (const b of f.state.blocks) assert.ok(JSON.stringify(outbound.contents).includes(b.summary));
        }
        assert.equal(f.session.state.lastPassIds?.length, i === 2 ? 242 : 241);
        assert.equal(f.lines.length, 2);
        for (const line of f.lines.splice(0)) {
            assert.ok(line.includes(`candidates=22 restoredPairs=${restored} unsignedFirst=0 unsignedGroups=0`));
        }
        const replay = (generated.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
        assert.ok(replay);
        const turn = core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        const repaired = replay.apply(turn.messages, turn.state);
        assert.equal(repaired.length, turn.messages.length + 24);
        assert.ok(turn.messages.every(m => repaired.includes(m)));
        assert.ok(f.state.blocks.every(b => repaired.some(m => m.id === summaryMessageId(b.blockId))));
        assert.equal(replay.apply(repaired, turn.state), repaired);
        assert.ok(f.lines[0].includes("restoredPairs=12 unsignedFirst=0 unsignedGroups=0"));
        assert.ok(f.lines[1].includes("restoredPairs=0 unsignedFirst=0 unsignedGroups=0"));
        f.lines.length = 0;
    }
});

test("cold and warm CloudCode plans admit small groups up to both work limits", () => {
    for (const [count, width] of [[8, 16], [9, 3], [17, 5], [32, 4]]) {
        for (const prior of [0, undefined]) {
            const f = fixture(Array(count).fill(width), { prior });
            assert.equal(f.plan()?.planned, count);
            const preview = f.count();
            assert.ok(JSON.stringify(groups(JSON.parse(String(preview.body)))) === JSON.stringify(groups(f.body)));
            assert.ok(f.lines[0].includes(`candidates=${count} restoredPairs=${count} unsignedFirst=0 unsignedGroups=0`));
        }
    }
});

function bytesOf(f: ReturnType<typeof fixture>) {
    return f.msgs.reduce((n, m) => n + (m.toolCallId ? Buffer.byteLength(JSON.stringify(m.rawGoogleParts)) : 0), 0);
}

function byteLimit(extra: number, prior?: number) {
    const widths = Array(9).fill(2);
    const remaining = 256 * 1024 - bytesOf(fixture(widths)) + extra;
    const padding = "é".repeat(Math.floor(remaining / 2)) + "x".repeat(remaining % 2);
    const f = fixture(widths, { prior, padding: (i, j) => i === 8 && j === 0 ? padding : "" });
    assert.equal(bytesOf(f), 256 * 1024 + extra);
    return f;
}

test("the raw budget admits exactly 256 KiB across nine groups, measured in UTF-8", () => {
    const f = byteLimit(0);
    assert.equal(f.plan()?.expectedPairs, 9);
    assert.ok(JSON.stringify(groups(JSON.parse(String(f.count().body)))) === JSON.stringify(groups(f.body)));
});

for (const reason of ["batchBudget", "callBudget", "byteBudget"]) {
    test(`${reason} preserves the prefix only when the extra group survives intact`, async () => {
        const count = reason === "batchBudget" ? 32 : 8;
        const width = reason === "callBudget" ? 16 : 2;
        const prior = 11 + 2 * count * width;
        const f = reason === "byteBudget" ? byteLimit(1, prior) : fixture([...Array(count).fill(width), 2], { prior });
        assert.equal(f.plan()?.planned, count);
        const preview = f.count();
        const generated = await f.generate();
        for (const prepared of [preview, generated]) {
            assert.ok(JSON.stringify(groups(JSON.parse(String(prepared.body)))) === JSON.stringify(groups(f.body)));
        }
        for (const line of f.lines.splice(0)) {
            assert.ok(line.includes(`restoredPairs=${count} unsignedFirst=0 unsignedGroups=0`));
        }
        // The same group is now pruned. Neither a retry of this plan nor
        // a fresh count or generation may emit the partially repaired view.
        const replay = (generated.google as { signedReplay: GoogleSignedReplay }).signedReplay;
        const turn = f.fold();
        assert.throws(() => replay.apply(turn.messages, turn.state), localRefusal);
        assert.throws(f.count, localRefusal);
        await assert.rejects(f.generate, localRefusal);
        assert.equal(f.lines.length, 3);
        for (const line of f.lines) {
            assert.ok(line.includes(`restoredPairs=${count} unsignedFirst=1 unsignedGroups=1`));
            assert.ok(line.includes(`"planned":${count}`) && line.includes(`"${reason}":1`));
            assert.doesNotMatch(line, /generated-|item-|folded step/);
        }
    });
}

test("other lanes retain the original batch limit and all lanes reject oversized individual groups", () => {
    for (const [mode, cloud] of [["native", false], ["paired", false], ["paired", true]] as const) {
        for (const count of [8, 9]) {
            const f = fixture(Array(count).fill(2), { paired: true });
            const plan = planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.state, f.session.id, undefined, mode, cloud);
            assert.equal(plan?.planned, count === 8 ? count : undefined);
        }
    }
    const tooWide = fixture([...Array(8).fill(2), 17]);
    assert.equal(tooWide.plan()?.planned, 8);
    assert.throws(tooWide.count, localRefusal);
    assert.ok(tooWide.lines[0].includes('"callBudget":1'));
});

test("the message limit still applies independently to the source and each view", () => {
    const f = fixture(Array(9).fill(2));
    const turn = f.fold();
    const source = f.msgs.concat(Array(65_536 - f.msgs.length).fill(f.msgs[0]));
    const plan = () => planGoogleSignedReplay(model, f.body.contents, source, source, f.state, f.session.id, undefined, "native", true);
    const admitted = plan();
    assert.equal(admitted?.planned, 9);
    const view = turn.messages.concat(Array(65_537 - turn.messages.length).fill(f.msgs[0]));
    const attempt = {};
    assert.equal(admitted!.apply(view, turn.state, attempt), view);
    assert.deepEqual(attempt, { viewBudget: 1 });
    source.push(f.msgs[0]);
    const rejected = plan();
    assert.equal(rejected, undefined);
    const replay = checkedGoogleReplay(f.body.contents, source, source, rejected, f.log);
    assert.throws(() => replay.apply(turn.messages, turn.state), localRefusal);
    assert.ok(f.lines[0].includes('"messageBudget":1'));
});

test("the ninth batch needs an original signature and every surviving claim needs its summary", () => {
    const f = fixture(Array(9).fill(2));
    const turn = f.fold();
    const replay = checkedGoogleReplay(f.body.contents, f.msgs, f.msgs, f.plan(), f.log);
    const withoutSummary = turn.messages.filter(m => m.id !== summaryMessageId(f.state.blocks[1].blockId));
    assert.throws(() => replay.apply(withoutSummary, turn.state), localRefusal);
    assert.ok(f.lines[0].includes('"viewSummary":3'));

    delete f.body.contents.at(-2)!.parts[0].thoughtSignature;
    const { msgs } = googleToCore(f.body);
    const plan = planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.state, f.session.id, undefined, "native", true);
    assert.equal(plan?.planned, 8);
    const unsigned = checkedGoogleReplay(f.body.contents, msgs, msgs, plan, f.log);
    const folded = core.processTurn({ messages: msgs, state: f.state, config, tokenCount: 0, renderTags: "text-only" });
    const out = unsigned.apply(folded.messages, folded.state);
    assert.ok(!out.some(m => m.toolCallId === msgs.at(-4)!.toolCallId));
    assert.ok(f.lines[1].includes("restoredPairs=8 unsignedFirst=0 unsignedGroups=1"));
});

test("snapshot proof covers all nine groups once, before any repair", () => {
    for (const mode of ["valid", "missing", "stale", "interval", "error"]) {
        const f = fixture(Array(9).fill(2));
        const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const last = rows.at(-4)!;
        if (mode === "interval") f.state.blocks[0].startSeq = f.state.blocks[0].endSeq = last.seq + 1;
        const base = f.msgs.map((m, i) => ({ ...m, ledgerSeq: i + 1 }));
        const reads: number[] = [];
        const plan = planGoogleSignedReplay(model, f.body.contents, f.msgs, base, f.state, f.session.id, {
            unifiedTailSeqs: () => rows.map(r => r.seq),
            unifiedMessageIdRows: () => rows,
            unifiedMessageContentByIds(_, ids) {
                reads.push(ids.length);
                if (mode === "error") throw new Error("offline");
                return rows.filter(r => ids.includes(r.msgId) && (mode !== "missing" || r !== last))
                    .map(r => mode === "stale" && r === last ? { ...r, content: rows[11].content } : r);
            },
        }, "native", true);
        const replay = checkedGoogleReplay(f.body.contents, f.msgs, base, plan, f.log);
        const turn = core.processTurn({ messages: base, state: f.state, config, tokenCount: 0, renderTags: "text-only" });
        if (mode === "valid") {
            assert.equal(plan?.planned, 9);
            assert.equal(replay.apply(turn.messages, turn.state).length, turn.messages.length + 18);
        } else {
            assert.equal(plan, undefined);
            assert.throws(() => replay.apply(turn.messages, turn.state), localRefusal);
            const reason = mode === "interval" ? "snapshotCoverage" : mode === "error" ? "snapshotError" : "snapshotRejected";
            assert.ok(f.lines[0].includes(`"${reason}":1`));
        }
        assert.deepEqual(reads, [36]);
    }
});
