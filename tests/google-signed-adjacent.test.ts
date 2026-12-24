import assert from "node:assert/strict";
import type { IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, summaryMessageId, type CompressionBlock, type CompressionState } from "acp-kernel";
import { googleToCore, type BiliMessage, type GoogleContent, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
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
const config = defaultConfig(200_000);
const core = createCore();
const user = (text: string): GoogleContent => ({ role: "user", parts: [{ text }] });
const rows = (contents: GoogleContent[]) => googleToCore({ contents }).msgs;
const turn = (messages: BiliMessage[], state: CompressionState) =>
    core.processTurn({ messages, state, config, tokenCount: 107_646, renderTags: "text-only" });

function group(...pairs: [id: string, input?: string, output?: string][]): GoogleContent[] {
    const name = "lookup";
    const calls: GooglePart[] = pairs.map(([id, input = id]) => ({ functionCall: { name, id, args: { input } } }));
    calls[0].thoughtSignature = "fixture-" + pairs[0][0];
    const results = pairs.map(([id, , output = id]) => ({ functionResponse: { name, id, response: { output } } }));
    return [{ role: "model", parts: calls }, { role: "model", parts: results }];
}

function block(n: number, messages: BiliMessage[], active = true): CompressionBlock {
    const ids = messages.map(m => m.id);
    return { blockId: "b" + n, runId: "r" + n, tier: 1, generation: "young", active, createdAt: n,
        directMessageIds: [...ids], effectiveMessageIds: ids, directBlockIds: [], compressedTokens: 300,
        survivedCount: 1, summary: "summary-" + n };
}

function history(prefix = [user("start")], earlier: CompressionBlock[] = []) {
    const contents = [...prefix, ...group(["a"], ["b"], ["old", "repeat"])];
    const state = turn(rows(contents), createInitialState()).state;
    // Two older folds owned different occurrences of the same input. Neither
    // stored result matches the new wire, and transport ids are independent.
    const past = rows([...group(["past", "repeat"]), ...group(["past-again", "repeat"])]);
    state.blocks = [...earlier, block(2, past.slice(0, 2)), block(3, past.slice(2), false)];
    state.nextBlockId = state.nextRunId = 4;
    contents.push(...group(["new", "repeat"], ["peer"]));
    const first = turn(rows(contents), state);
    return { contents, state, first };
}

function fixture() {
    const { contents, first } = history();
    contents.push(...group(["single"]));
    const source = rows(contents);
    const state = first.state;
    const folded = turn(source, state);
    const plan = (msgs = source, cloud = true, mode: "native" | "paired" = "native") =>
        planGoogleSignedReplay(model, contents, msgs, msgs, state, "fixture", undefined, mode, cloud);
    return { contents, source, state, folded, plan };
}

for (const terminal of [false, true]) test(`reminted call returns on preview, send, retry and append (terminal=${terminal})`, async () => {
    const prefix = Array.from({ length: 8 }, (_, i) => user("intro-" + i));
    prefix.push(...group(["lead"], ["second"]));
    for (let i = 0; i < 3; i++) prefix.push(user("u" + i), ...group(["p" + i], ["q" + i]), user("v" + i), user("w" + i));
    const earlier = block(1, rows(group(["past-lead", "lead", "lead"])));
    const { contents, state, first } = history(prefix, [earlier]);
    const body: GoogleRequestBody = { contents };
    const session = createSession("fixture-adjacent");
    session.inFlight = 1;
    session.state = state;
    const initial = rows(contents);
    assert.equal(initial.length, 43);
    assert.ok(initial[39].id === initial[35].id + "_1" && initial[39].toolCallId !== initial[35].toolCallId);
    assert.ok(first.messages.some(m => m.toolCallId === initial[39].toolCallId && m.role === "assistant" && m.id !== initial[39].id));
    assert.equal(first.state.blocks[2].active, false);
    const logs: string[] = [];
    const log = (_: string, line: string) => { if (line.startsWith("[google-signed-replay]")) logs.push(line); };
    const sizes = terminal ? [43, 43, 43, 45] : [43, 45, 45, 47];
    for (const [i, n] of sizes.entries()) {
        if (i === 1 && !terminal) contents.push(...group(["single"]));
        if (i === 3) contents.push(...group(["later"]));
        const msgs = rows(contents);
        assert.equal(msgs.length, n);
        const hits = session.state.blocks.map(b => msgs.flatMap((m, j) => b.effectiveMessageIds.includes(m.id) ? [j] : []));
        assert.deepEqual(hits, [[8, 10], [35], [39]]);
        const before = JSON.stringify([body, session.state, session.metadata]);
        const preview = prepareGoogleCountTokens(body, core, config, log, session, model, true);
        assert.ok(JSON.stringify([body, session.state, session.metadata]) === before);
        const generated = await prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, log, session,
            false, 200_000, model, true, false, "http://127.0.0.1", { headers: {} } as IncomingMessage, undefined, true);
        const active = [true, true, i > 0];
        assert.deepEqual(session.state.blocks.map(b => b.active), active);
        assert.ok(JSON.stringify(session.state.lastPassIds) === JSON.stringify(msgs.map(m => m.id)));
        assert.equal(logs.length, 2);
        assert.ok(logs.splice(0).every(line => line.includes(`candidates=6 restoredPairs=${i ? 2 : 1} unsignedFirst=0 unsignedGroups=0`)));
        const expected = msgs.filter((m, j) => m.toolCallId && j !== 35 && j !== 38).flatMap(m => m.rawGoogleParts);
        for (const prepared of [preview, generated]) {
            const output: GoogleRequestBody = JSON.parse(String(prepared.body));
            const tools = output.contents.flatMap(c => c.parts.filter(p => p.functionCall || p.functionResponse));
            assert.ok(JSON.stringify(tools) === JSON.stringify(expected));
            for (const [j, b] of session.state.blocks.entries()) assert.equal(JSON.stringify(output.contents).includes(b.summary), active[j]);
        }
        if (i === 1) {
            const replay = (generated.google as { signedReplay?: GoogleSignedReplay }).signedReplay!;
            const loop = turn(replay.base, session.state);
            const repaired = replay.apply(loop.messages, loop.state);
            assert.equal(repaired.length, loop.messages.length + 4);
            assert.equal(replay.apply(repaired, loop.state), repaired);
            logs.length = 0;
        }
    }
});

test("only ordered, independent signed neighbors and exact separate owners authorize this CloudCode split", () => {
    for (const reason of ["protocol", "paired", "previous role", "previous signature", "previous order", "previous owner",
        "collision", "text", "raw args", "target role", "single partial", "single role", "single signature", "single reused",
        "single covered", "ambiguous", "inactive", "oversize", "calls"]) {
        const { contents, state, folded, plan } = fixture();
        const [prior, target] = state.blocks;
        const [, calls, results, lead, response, single] = contents;
        if (reason === "previous role") results.role = "user";
        if (reason === "previous signature") delete calls.parts[0].thoughtSignature;
        if (reason === "previous order") results.parts.reverse();
        if (reason === "previous owner") prior.restoredInline = true;
        if (reason === "target role") response.role = "user";
        if (reason === "single partial") contents.pop();
        if (reason === "single role") single.role = "user";
        if (reason === "single signature") delete single.parts[0].thoughtSignature;
        if (reason === "single reused") {
            single.parts[0].functionCall!.id = calls.parts[0].functionCall!.id;
            contents[6].parts[0].functionResponse!.id = calls.parts[0].functionCall!.id;
        }
        if (reason === "single covered") state.blocks.push(block(4, rows([single])));
        if (reason === "ambiguous") state.blocks.push({ ...target, blockId: "extra" });
        if (reason === "inactive") prior.active = false;
        if (reason === "oversize") results.parts[0].functionResponse!.response = { output: "x".repeat(262_144) };
        if (reason === "calls") {
            const extras = group(...Array.from({ length: 11 }, (_, i): [string] => ["extra-" + i]));
            delete extras[0].parts[0].thoughtSignature;
            calls.parts.splice(1, 0, ...extras[0].parts);
            results.parts.splice(1, 0, ...extras[1].parts);
        }
        if (reason === "collision") {
            lead.parts[0].functionCall!.args = { input: "different" };
            const id = rows(contents)[7].id;
            target.directMessageIds = [id];
            target.effectiveMessageIds = [id];
        }
        const source = rows(contents);
        if (reason === "text") source[7].text = "different";
        if (reason === "raw args") lead.parts[0].functionCall!.args = { input: "different" };
        const candidate = plan(source, reason !== "protocol", reason === "paired" ? "paired" : "native");
        assert.equal(candidate, undefined, reason);
        const checked = checkedGoogleReplay(contents, source, source, candidate);
        assert.throws(() => checked.apply(folded.messages, folded.state),
            (e: unknown) => e instanceof GoogleSignedBatchError && buildProxyFailureResponse("", e).status === 400, reason);
    }
});

test("a terminal batch must end the wire, source and output at the same ordered result", () => {
    const { contents, first } = history();
    const source = rows(contents);
    const { state, messages } = turn(source, first.state);
    const extra = group(["unrelated"]);
    const withTail = rows(contents.concat(extra));
    const plan = (wire = contents, input = source) =>
        planGoogleSignedReplay(model, wire, input, input, first.state, "fixture", undefined, "native", true);
    const checked = checkedGoogleReplay(contents, source, source, plan());
    assert.equal(checked.apply(messages, state).length, messages.length + 2);
    assert.throws(() => checked.apply([...messages, ...withTail.slice(-2)], state), GoogleSignedBatchError);
    assert.throws(() => checked.apply(messages.slice(0, -1), state), GoogleSignedBatchError);
    assert.equal(plan(contents, withTail), undefined);
    assert.equal(plan(contents.concat(extra)), undefined);
    const withUser = contents.concat(user("unproven"));
    assert.equal(plan(withUser, rows(withUser)), undefined);
    contents[4].role = "user";
    assert.equal(plan(), undefined);
});

test("first encode must confirm the same owners, both summaries and every survivor on every resend", () => {
    const { contents, source, state, folded, plan } = fixture();
    const late = plan()!;
    assert.equal(late.apply(source, state), source);
    assert.equal(late.apply(folded.messages, folded.state), folded.messages);
    const proof = plan()!;
    assert.equal(proof.expectedPairs, 1);
    const replay = checkedGoogleReplay(contents, source, source, proof);
    const out = replay.apply(folded.messages, folded.state);
    const added = out.filter(m => !folded.messages.includes(m));
    assert.ok(added.length === 2 && added[0] === source[7] && added[1] === source[9]);
    assert.ok(out.filter(m => folded.messages.includes(m)).every((m, i) => m === folded.messages[i]));
    for (const reason of ["run", "owner", "previous summary", "separator", "residue", "previous bytes", "single stamp", "single missing"]) {
        const current = structuredClone(folded.state);
        const view: BiliMessage[] = folded.messages.slice();
        const [prior, target] = current.blocks;
        const index = (id: string) => view.findIndex(m => m.id === id);
        if (reason === "run") prior.runId = "other";
        if (reason === "owner") target.expanded = true;
        if (reason === "previous summary") view.splice(index(summaryMessageId(prior.blockId)), 1);
        if (reason === "separator") view.unshift(...view.splice(index(summaryMessageId(target.blockId)), 1));
        if (reason === "residue") view.push(source[6]);
        if (reason === "previous bytes") view[index(source[1].id)] = { ...source[1], rawGoogleParts: [] };
        if (reason === "single stamp") view[index(source[11].id)] = { ...source[11], ledgerSeq: 1 };
        if (reason === "single missing") view.splice(index(source[11].id), 2);
        assert.throws(() => replay.apply(view, current), GoogleSignedBatchError, reason);
    }
});

test("snapshot evidence must include both neighbors and the original signed pair in one stamped projection", () => {
    for (const missing of [-1, 3, 7, 9, 12]) {
        const { contents, source, state } = fixture();
        const records = source.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
        const store = new SessionStore({ enabled: false });
        Object.assign(store, {
            unifiedTailSeqs: () => records.map(r => r.seq),
            unifiedMessageIdRows: () => records,
            unifiedMessageContentByIds: (_: string, ids: string[]) => records.filter(r => ids.includes(r.msgId) && r.seq !== missing),
        });
        const rendered = source.map((m, i) => ({ ...m, ledgerSeq: i + 1 }));
        const folded = turn(rendered, state);
        const plan = planGoogleSignedReplay(model, contents, source, rendered, state, "fixture", store, "native", true);
        const checked = checkedGoogleReplay(contents, source, rendered, plan);
        if (missing >= 0) {
            assert.equal(plan, undefined);
            assert.throws(() => checked.apply(folded.messages, folded.state), GoogleSignedBatchError);
        } else {
            const out = checked.apply(folded.messages, folded.state);
            const added = out.filter(m => !folded.messages.includes(m));
            assert.deepEqual(added.map(m => m.ledgerSeq), [8, 10]);
            assert.ok(added[0].rawGoogleParts === source[7].rawGoogleParts && added[1].rawGoogleParts === source[9].rawGoogleParts);
        }
    }
});
