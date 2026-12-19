import assert from "node:assert/strict";
import type { IncomingMessage } from "node:http";
import { test } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, type CompressionBlock } from "acp-kernel";
import { googleToCore, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { createGoogleAdapter } from "../src/loop/adapter-google.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { GoogleSignedBatchError, planGoogleSignedReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createSession } from "../src/session.ts";

process.env.BILI_ROLLOUT_SNAPSHOT_RENDER = "0";
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";
process.env.BILI_SNAPSHOT_SHADOW = "0";
_setStoreForTest(new SessionStore({ enabled: false }));

const model = "antigravity/gemini-4-neon-xhigh";
const config = defaultConfig(150_000);
const quiet = () => {};

function pair(id: string, output = "", padding = "") {
    const name = "update_steps";
    return {
        call: { functionCall: { name, id, args: { step: id, padding } } },
        result: { functionResponse: { name, id, response: { output } } },
    };
}

function fixture(n: number, padding = "", survivorOutput = "") {
    // Each old block owns an entire, different exchange. Only the first n-1
    // outputs repeat in the shortened history, where occurrence numbers restart.
    const prior: GoogleRequestBody = { contents: [] };
    for (let i = 0; i < 8; i++) {
        const { call, result } = pair(`old-${i}`, i < n - 1 ? "" : `other-${i}`);
        prior.contents.push({ role: "model", parts: [call] }, { role: "user", parts: [result] });
    }
    const old = googleToCore(prior).msgs;
    const pairs = Array.from({ length: n }, (_, i) => pair(`current-${i}`, i === n - 1 ? survivorOutput : "", i ? "" : padding));
    const calls: GooglePart[] = pairs.map(p => p.call);
    calls[0].thoughtSignature = "synthetic+/=";
    const results = pairs.map(p => p.result);
    const body: GoogleRequestBody = { contents: [
        { role: "user", parts: [{ text: "begin" }] },
        { role: "model", parts: calls },
        { role: "user", parts: results },
        { role: "user", parts: [{ text: "continue" }] },
    ] };
    const { msgs } = googleToCore(body);
    const core = createCore();
    const session = createSession("synthetic-collision");
    session.inFlight = 1;
    session.state = core.processTurn({ messages: msgs, state: createInitialState(), config, tokenCount: 0 }).state;
    const blocks = Array.from({ length: 8 }, (_, i): CompressionBlock => {
        const ids = old.slice(i * 2, i * 2 + 2).map(m => m.id);
        return { blockId: `b${i + 1}`, runId: `r${i + 1}`, tier: 1, generation: "young", active: true,
            createdAt: i + 1, directMessageIds: ids, effectiveMessageIds: ids, directBlockIds: [],
            compressedTokens: 300, survivedCount: 1, summary: `old summary ${i + 1}` };
    });
    session.state.blocks.push(...blocks);
    const answers = msgs.filter(m => m.contentType === "tool-result");
    assert.deepEqual(msgs.filter(m => blocks.some(b => b.effectiveMessageIds.includes(m.id))), answers.slice(0, n - 1));
    for (let i = 0; i < n - 1; i++) {
        assert.equal(old[i * 2 + 1].id, answers[i].id);
        assert.notEqual(old[i * 2 + 1].toolCallId, answers[i].toolCallId);
    }
    const count = () => prepareGoogleCountTokens(body, core, config, quiet, session, model);
    const generate = () => prepareGoogle(body, loadOptions(), core, config, defaultPrompts, {}, quiet, session,
        false, 150_000, model, true, false, "https://example.invalid", { headers: {} } as IncomingMessage);
    return { core, session, blocks, msgs, body, count, generate };
}

function tools(body: GoogleRequestBody) {
    return body.contents.map(c => ({ role: c.role, parts: c.parts.filter(p => p.functionCall || p.functionResponse) }))
        .filter(c => c.parts.length);
}

for (const n of [2, 3]) {
    for (const path of ["count", "generate", "post-fold"]) {
        test(`${path}: preserve signed batch when only the first ${n - 1} of ${n} results collide`, async () => {
            const f = fixture(n);
            const expected = structuredClone(tools(f.body));
            let out: GoogleRequestBody;
            if (path === "post-fold") {
                const prepared = await f.generate();
                const replay = (prepared.google as { signedReplay?: GoogleSignedReplay }).signedReplay;
                assert.ok(replay);
                const turn = f.core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
                const adapter = createGoogleAdapter({}, undefined, undefined, model);
                out = adapter.buildRequest(replay.apply(turn.messages, turn.state), "", {}) as GoogleRequestBody;
            } else {
                const prepared = path === "count" ? f.count() : await f.generate();
                out = JSON.parse(String(prepared.body));
            }
            assert.match(JSON.stringify(out.contents), /old summary 1/);
            assert.deepEqual(tools(out), expected);
        });
    }
}

for (const role of [undefined, "function", "tool"]) {
    test(`native response role ${role ?? "omitted"}: restore the exact same signed batch as user`, async () => {
        const f = fixture(3);
        const expected = structuredClone(tools(f.body));
        if (role === undefined) delete f.body.contents[2].role;
        else f.body.contents[2].role = role;
        const input = structuredClone(f.body);
        assert.deepEqual(googleToCore(f.body).msgs, f.msgs);
        const count = f.count();
        const prepared = await f.generate();
        for (const p of [count, prepared]) assert.deepEqual(tools(JSON.parse(String(p.body))), expected);
        const replay = (prepared.google as { signedReplay: GoogleSignedReplay }).signedReplay;
        const turn = f.core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        const adapter = createGoogleAdapter({}, undefined, undefined, model);
        assert.deepEqual(tools(adapter.buildRequest(replay.apply(turn.messages, turn.state), "", {}) as GoogleRequestBody), expected);
        assert.deepEqual(f.body, input);
    });
}

test("contradictory roles and mixed response groups cannot authorize replay", () => {
    for (const role of ["model", "system", "assistant", "unknown", "function"]) {
        const f = fixture(2);
        f.body.contents[2].role = role;
        if (role === "function") f.body.contents[2].parts.push({ text: "extra" });
        const { msgs } = googleToCore(f.body);
        assert.equal(planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.session.state, f.session.id, undefined, "native"), undefined);
        if (role === "function") assert.throws(f.count, GoogleSignedBatchError);
    }
});

test("response role normalization does not bypass transport proof or retired coverage", async () => {
    const unpaired = fixture(2);
    delete unpaired.body.contents[2].role;
    delete unpaired.body.contents[2].parts[0].functionResponse!.id;
    for (const p of [unpaired.count(), await unpaired.generate()]) {
        assert.equal(tools(JSON.parse(String(p.body)))[0].parts.length, 1);
    }
    const retired = fixture(2);
    retired.body.contents[2].role = "function";
    retired.blocks[0].retired = true;
    assert.throws(retired.count, GoogleSignedBatchError);
    await assert.rejects(retired.generate(), GoogleSignedBatchError);
});

test("latched result clipping preserves the survivor and its full raw response across all outbound paths", async () => {
    const f = fixture(3, "", "output ".repeat(1200));
    const expected = structuredClone(tools(f.body));
    const result = f.msgs.filter(m => m.contentType === "tool-result").at(-1)!;
    const ref = f.session.state.messageRefs.byRaw[result.id];
    const text = "output ...[truncated for context space]... output";
    f.session.state.emergencyTruncateLatch = [{ ref, text }];
    const counted = f.count();
    const prepared = await f.generate();
    for (const p of [counted, prepared]) assert.deepEqual(tools(JSON.parse(String(p.body))), expected);
    const replay = (prepared.google as { signedReplay: GoogleSignedReplay }).signedReplay;
    const turn = f.core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
    const survivor = turn.messages.find(m => m.id === result.id)!;
    assert.equal(survivor.text, text);
    const restored = replay.apply(turn.messages, turn.state);
    assert.equal(restored.find(m => m.id === result.id), survivor);
    assert.equal(survivor.text, text);
    const adapter = createGoogleAdapter({}, undefined, undefined, model);
    assert.deepEqual(tools(adapter.buildRequest(restored, "", {}) as GoogleRequestBody), expected);
    assert.deepEqual(tools(f.body), expected);
    const altered = turn.messages.map(m => m === survivor ? { ...m, rawGoogleParts: [pair(m.toolCallId!, "changed").result] } : m);
    assert.throws(() => replay.apply(altered, turn.state), GoogleSignedBatchError);
    assert.throws(() => replay.apply(turn.messages, { ...turn.state, emergencyTruncateLatch: [] }), GoogleSignedBatchError);
});

test("a clipped snapshot original is rejected even with an exact raw response and a matching latch", () => {
    const f = fixture(2, "", "output ".repeat(1200));
    const result = f.msgs.filter(m => m.contentType === "tool-result").at(-1)!;
    const text = "clipped";
    f.session.state.emergencyTruncateLatch = [{ ref: f.session.state.messageRefs.byRaw[result.id], text }];
    const rows = f.msgs.map((m, seq) => ({ seq, msgId: m.id, role: m.role, kind: m.contentType, content: JSON.stringify(m) }));
    const plan = () => planGoogleSignedReplay(model, f.body.contents, f.msgs, f.msgs, f.session.state, f.session.id, {
        unifiedTailSeqs: () => rows.map(r => r.seq),
        unifiedMessageIdRows: () => rows,
        unifiedMessageContentByIds: (_, ids) => rows.filter(r => ids.includes(r.msgId)),
    }, "native");
    assert.ok(plan());
    rows.find(r => r.msgId === result.id)!.content = JSON.stringify({ ...result, text });
    assert.equal(plan(), undefined);
});

test("fully compressed signed batch stays compressed", async () => {
    const f = fixture(3);
    const ids = f.msgs.filter(m => m.contentType.startsWith("tool-")).map(m => m.id);
    f.session.state.blocks = [{ ...f.blocks[0], directMessageIds: ids, effectiveMessageIds: ids }];
    for (const prepared of [f.count(), await f.generate()]) {
        assert.deepEqual(tools(JSON.parse(String(prepared.body))), []);
    }
});

for (const reason of ["duplicate coverage", "retired owner", "byte budget"]) {
    for (const path of ["count", "generate"]) {
        test(`${path}: confirmed result-only split stops on ${reason}`, async () => {
            const f = fixture(2, reason === "byte budget" ? "x".repeat(300_000) : "");
            if (reason === "duplicate coverage") f.session.state.blocks.push({ ...f.blocks[0], blockId: "b9" });
            if (reason === "retired owner") f.blocks[0].retired = true;
            if (path === "count") assert.throws(f.count, GoogleSignedBatchError);
            else await assert.rejects(f.generate(), GoogleSignedBatchError);
        });
    }
}
