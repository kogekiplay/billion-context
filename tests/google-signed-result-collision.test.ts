import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer, type IncomingMessage, type RequestListener } from "node:http";
import { test, type TestContext } from "node:test";
import { createCore, createInitialState, defaultConfig, defaultPrompts, type CompressionBlock } from "acp-kernel";
import { googleToCore, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import { loadOptions } from "../src/config.ts";
import { createGoogleAdapter } from "../src/loop/adapter-google.ts";
import { _setStoreForTest, SessionStore } from "../src/persist.ts";
import { checkedGoogleReplay, GoogleSignedBatchError, planGoogleSignedReplay, type CheckedGoogleReplay, type GoogleSignedReplay } from "../src/server/google-signed-replay.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { startServer } from "../src/server.ts";
import { createSession, getSession } from "../src/session.ts";
import { buildProxyFailureResponse } from "../src/upstream-fail.ts";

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

function regroup(f: ReturnType<typeof fixture>) {
    const [, { parts: calls }, { parts: results }] = f.body.contents;
    results.reverse();
    f.body.contents.splice(1, 2, { role: "", parts: calls.slice(0, 1) }, { parts: calls.slice(1) },
        { role: "tool", parts: results.slice(0, 1) }, { role: "", parts: results.slice(1, 2) },
        { role: "function", parts: results.slice(2) });
}

for (const mode of ["empty", "omitted", "split calls", "split results", "reversed", "both", "paired"]) {
    test(`native ${mode}: explicit IDs preserve wire order through count, generate and re-encode`, async () => {
        const f = fixture(3, "", "visible");
        const [, calls, results] = f.body.contents;
        if (mode === "empty") calls.role = results.role = "";
        if (mode === "omitted") { delete calls.role; delete results.role; }
        if (mode === "split calls") f.body.contents.splice(2, 0, { role: "model", parts: calls.parts.splice(1) });
        if (mode === "split results") f.body.contents.splice(3, 0, { parts: results.parts.splice(1) });
        if (mode === "reversed") results.parts.reverse();
        if (mode === "both" || mode === "paired") regroup(f);
        if (mode === "paired") {
            calls.parts[0].thoughtSignature = "kept+/=";
            f.body.contents[2].parts[1].thoughtSignature = "independent";
            const rows = googleToCore(f.body).msgs;
            const ids = rows.filter(m => m.toolCallId === "current-0").map(m => m.id);
            f.session.state.blocks = [{ ...f.blocks[0], directMessageIds: ids, effectiveMessageIds: ids }];
        }
        const input = structuredClone(f.body);
        const expected = JSON.stringify(tools(input).flatMap(c => c.parts));
        const counted = f.count();
        const prepared = await f.generate();
        const replay = (prepared.google as { signedReplay: CheckedGoogleReplay }).signedReplay;
        const turn = f.core.processTurn({ messages: replay.base, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        const adapter = createGoogleAdapter({}, undefined, undefined, model);
        let builds = 0;
        const retry = replay.encode(turn.messages, turn.state, rows => {
            builds++;
            return adapter.buildRequest(rows, "", {}) as GoogleRequestBody;
        });
        assert.equal(builds, 1);
        for (const body of [JSON.parse(String(counted.body)), JSON.parse(String(prepared.body)), retry.body]) {
            const groups = tools(body);
            assert.deepEqual(groups.map(c => c.role), ["model", "user"]);
            assert.equal(JSON.stringify(groups.flatMap(c => c.parts)), expected);
        }
        assert.deepEqual(f.body, input);
    });
}

test("native grouping rejects role conflicts, mixed parts, ambiguous matches and forbidden coverage", async () => {
    for (const mode of ["user call", "model result", "space", "mixed call", "mixed result", "image", "sentinel", "retired", "duplicate", "name", "reused", "missing"]) {
        const f = fixture(3, "", "visible");
        regroup(f);
        const [, head, tail, first, second, last] = f.body.contents;
        if (mode === "user call") tail.role = "user";
        if (mode === "model result") last.role = "model";
        if (mode === "space") head.role = " ";
        if (mode === "mixed call") head.parts.unshift({ thought: true, text: "thought", thoughtSignature: "other" });
        if (mode === "mixed result") second.parts.push({ text: "text" });
        if (mode === "sentinel") tail.parts[0].thoughtSignature = "skip_thought_signature_validator";
        if (mode === "image") first.parts[0].functionResponse!.parts = [{ inlineData: { mimeType: "image/png", data: "QQ==" } }];
        if (mode === "retired") f.blocks[0].retired = true;
        if (mode === "duplicate") last.parts[0].functionResponse!.id = second.parts[0].functionResponse!.id;
        if (mode === "name") first.parts[0].functionResponse!.name = "other";
        if (mode === "reused") f.body.contents.push(head, last);
        if (mode === "missing") delete tail.parts[0].functionCall!.id;
        const { msgs } = googleToCore(f.body);
        assert.equal(planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.session.state, f.session.id, undefined, "native"), undefined, mode);
        if (["duplicate", "reused", "missing"].includes(mode)) continue;
        assert.throws(f.count, GoogleSignedBatchError, mode);
        await assert.rejects(f.generate(), GoogleSignedBatchError, mode);
    }
});

test("the wire check sees only the first call of a real model content, independently of planning or wire indices", async () => {
    const f = fixture(3, "", "visible");
    regroup(f);
    f.session.state.blocks = [];
    const prepared = await f.generate();
    const replay = (prepared.google as { signedReplay: CheckedGoogleReplay }).signedReplay;
    const shifted = replay.base.filter(m => m.toolCallId !== "current-0").map(m => ({ ...m, wireIndex: 90 }));
    const adapter = createGoogleAdapter({}, undefined, undefined, model);
    const build = () => adapter.buildRequest(shifted, "", {}) as GoogleRequestBody;
    assert.throws(() => replay.encode(replay.base, f.session.state, build), GoogleSignedBatchError);
    assert.throws(() => replay.apply(shifted, f.session.state), GoogleSignedBatchError);
    const preceding = pair("other").call;
    const body = build();
    body.contents.find(c => c.role === "model")!.parts.unshift({ ...preceding, thoughtSignature: "separate" });
    assert.equal(replay.encode(shifted, f.session.state, () => body).body, body);
});

test("debug counts distinguish unproven unsigned groups, proven splits and skipped lanes without payload fields", async () => {
    for (const mode of ["ok", "missing", "retired", "no-signed-group", "plugin", "msgids", "model", "authority", "title"]) {
        const f = fixture(2, "", "visible");
        const debug: string[] = [];
        const log = (level: string, message: string) => {
            if (!message.startsWith("[google-signed-replay]")) return;
            assert.equal(level, "debug");
            debug.push(message);
        };
        f.body.contents[1].role = "";
        delete f.body.contents[2].role;
        if (mode === "missing") delete f.body.contents[2].parts[0].functionResponse!.id;
        if (mode === "retired") f.blocks[0].retired = true;
        if (mode === "no-signed-group") delete f.body.contents[1].parts[0].thoughtSignature;
        if (mode === "plugin") f.session.metadata.pluginAgent = "synthetic";
        if (mode === "msgids") f.body.biliMsgIds = null;
        if (mode === "authority") f.session.metadata.egressAuthority = true;
        if (mode === "title") f.body.generationConfig = { maxOutputTokens: 100 };
        const target = mode === "model" ? "unknown" : "gemini-4-neon-xhigh";
        const count = () => prepareGoogleCountTokens(f.body, f.core, config, log, f.session, target);
        const generate = () => prepareGoogle(f.body, loadOptions(), f.core, config, defaultPrompts, {}, log, f.session,
            mode === "plugin", 150_000, target, true, false, "https://example.invalid", { headers: {} } as IncomingMessage);
        if (mode === "retired") {
            assert.throws(count, GoogleSignedBatchError);
            await assert.rejects(generate(), GoogleSignedBatchError);
        } else {
            if (mode !== "title") count();
            await generate();
        }
        assert.equal(debug.length, mode === "title" ? 1 : 2);
        for (const line of debug) {
            assert.doesNotMatch(line, /synthetic|current|visible|update_steps|unknown|padding|old summary/);
            assert.match(line, /implicitRoles=2/);
            assert.match(line, mode === "missing" ? /missingResponseIds=1/ : /missingResponseIds=0/);
            if (["ok", "missing", "retired"].includes(mode)) {
                const restored = mode === "ok" ? 1 : 0;
                const blocked = mode === "retired" ? 1 : 0;
                assert.ok(line.includes(`candidates=1 restoredPairs=${restored} unsignedFirst=${blocked} unsignedGroups=${1 - restored}`), line);
            } else {
                assert.ok(line.includes("skip=" + mode), line);
                assert.match(line, /unsignedGroups=1/);
            }
        }
    }
});

test("only a real Google signed batch refusal disables HTTP retry", () => {
    const error = new GoogleSignedBatchError();
    const fake = Object.assign(new Error(error.message), { name: error.name });
    assert.equal(buildProxyFailureResponse(String(error), fake).status, 502);
    const failure = buildProxyFailureResponse("unrelated text", error);
    assert.equal(failure.status, 400);
    assert.equal(failure.headers["x-bili-retryable"], "false");
    assert.equal(failure.headers["retry-after"], undefined);
    assert.equal(JSON.parse(failure.body).retryable, false);
    assert.doesNotMatch(failure.body, /unrelated text|blocked=/);
});

async function googleProxy(t: TestContext, handler: RequestListener) {
    setRegistryForTest({});
    const upstream = createServer(handler);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    t.after(() => upstream.close());
    const origin = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;
    const proxy = await startServer({
        ...loadOptions(), host: "127.0.0.1", port: 0, sessionHeader: "x-acp-session", upstream: origin,
        routes: { [origin]: { models: { "gemini-test": { context: 150_000 } } } },
        kernelConfig: config, modelContextLimit: 150_000, autoUpdate: false, autoRestartOnUpdate: false,
        advisoryCheck: false, releaseNotesCheck: false, log: false, mitm: { enabled: false, domains: [] },
    });
    if (!proxy.listening) await once(proxy, "listening");
    t.after(() => proxy.close());
    const port = (proxy.address() as { port: number }).port;
    return { origin, url: `http://127.0.0.1:${port}/bili/${origin}` };
}

test("Google proxy returns a deterministic 400 before any request reaches the upstream", async t => {
    let attempts = 0;
    const { origin, url } = await googleProxy(t, (_req, res) => {
        attempts++;
        res.writeHead(200, { "content-type": "application/json" }).end("{}");
    });
    const f = fixture(2);
    f.blocks[0].retired = true;
    const session = getSession("google-nonretry", { protocol: "google", upstreamOrigin: origin });
    session.state = f.session.state;
    const res = await fetch(`${url}/v1beta/models/gemini-test:generateContent`, {
        method: "POST", headers: { "content-type": "application/json", "x-acp-session": session.id },
        body: JSON.stringify(f.body),
    });
    const body = await res.text();
    assert.equal(res.status, 400, body);
    assert.equal(res.headers.get("x-bili-retryable"), "false");
    assert.match(JSON.parse(body).detail, /GOOGLE_SIGNED_BATCH_SPLIT/);
    assert.doesNotMatch(body, /synthetic|nonretry|current-|update_steps|old summary|blocked=/);
    assert.equal(attempts, 0);
});

test("blocked diagnostics count only fixed role buckets, never wire strings or successful turns", () => {
    for (const [role, bucket] of [
        ["assistant", "assistant"], ["MODEL", "upper"], ["private-role".repeat(5000), "other"], [null, "null"],
        ["model", "model"], ["", "empty"], [undefined, "empty"],
    ] as const) {
        const f = fixture(2);
        Object.assign(f.body.contents[1], { role });
        f.body.contents[2].role = "function";
        f.blocks[0].retired = true;
        const lines: string[] = [];
        const log = (level: string, line: string) => { if (level === "debug" && line.includes(" blocked=")) lines.push(line); };
        const count = () => prepareGoogleCountTokens(f.body, f.core, config, log, f.session, model);
        assert.throws(count, GoogleSignedBatchError);
        assert.equal(lines.length, 1);
        assert.ok(lines[0].length < 2048);
        assert.doesNotMatch(lines[0], /private-role|current-|synthetic|update_steps|old summary|padding|MODEL/);
        const diag = JSON.parse(lines[0].split(" blocked=")[1]);
        assert.deepEqual(diag.fc, { [bucket]: 2 });
        assert.deepEqual(diag.fr, { function: 2 });
        assert.equal(diag.planned, 0);
        assert.equal(diag.insertedPairs, 0);
        assert.deepEqual(diag.rejected, ["model", "empty"].includes(bucket) ? { coverageVeto: 1 } : { sourceRole: 1 });
        f.body.contents[1].role = "model";
        f.blocks[0].retired = false;
        assert.deepEqual(tools(JSON.parse(String(count().body))).map(c => c.parts.length), [2, 2]);
        assert.equal(lines.length, 1);
    }
});

test("blocked diagnostics separate planning from per-encode rejections, including retries", () => {
    for (const reason of ["sourceShape", "sourceIdentity", "sourceReference", "byteBudget", "snapshotRejected",
        "viewSummary", "viewCoverage", "viewAdjacent", "viewOrder", "viewIdentity", "viewReference", "viewLatch"]) {
        const f = fixture(3, reason === "byteBudget" ? "x".repeat(300_000) : "", "private-result");
        const { msgs } = googleToCore(f.body);
        if (reason === "sourceShape") f.body.contents[1].parts[0].extra = "private-shape";
        if (reason === "sourceIdentity") f.body.contents[2].parts[1].functionResponse!.name = "private-name";
        if (reason === "sourceReference") f.body.contents[1].parts[0] = structuredClone(f.body.contents[1].parts[0]);
        const snapshot = reason === "snapshotRejected" ? {
            unifiedTailSeqs: () => null, unifiedMessageIdRows: () => null, unifiedMessageContentByIds: () => null,
        } : undefined;
        const plan = planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.session.state, f.session.id, snapshot, "native");
        const lines: string[] = [];
        const replay = checkedGoogleReplay(f.body.contents, msgs, msgs, plan, (_, line) => lines.push(line));
        const turn = f.core.processTurn({ messages: msgs, state: f.session.state, config, tokenCount: 0, renderTags: "text-only" });
        const view = turn.messages.filter(m => reason !== "viewSummary" || m.role !== "system");
        const call = view.findIndex(m => m.contentType === "tool-call");
        if (reason === "viewCoverage") turn.state.blocks[0].retired = true;
        if (reason === "viewAdjacent") view.splice(call, 0, { id: "extra", role: "assistant", contentType: "text", text: "extra" });
        if (reason === "viewOrder") view.splice(call + 1, 0, { id: "extra", role: "user", contentType: "text", text: "gap" });
        if (reason === "viewIdentity") view.splice(call, 0, view[call]);
        if (reason === "viewReference" || reason === "viewLatch") {
            const result = view.findIndex(m => m.contentType === "tool-result");
            view[result] = { ...view[result], text: "private-clip" };
            if (reason === "viewReference") delete turn.state.messageRefs.byRaw[view[result].id];
        }
        for (let i = 0; i < 2; i++) assert.throws(() => replay.apply(view, turn.state), GoogleSignedBatchError, reason);
        assert.equal(lines.length, 2);
        assert.equal(lines[0], lines[1]);
        assert.doesNotMatch(lines[0], /private|current-|synthetic|update_steps|old summary/);
        const diag = JSON.parse(lines[0].split(" blocked=")[1]);
        assert.deepEqual(diag.rejected, { [reason]: 1 }, reason);
        assert.equal(diag.planned, reason.startsWith("view") ? 1 : 0);
        assert.equal(diag.expectedPairs, reason.startsWith("view") ? 2 : 0);
        assert.equal(diag.insertedPairs, 0);
    }
});

test("a failing diagnostic sink cannot turn a confirmed split into passthrough", () => {
    const f = fixture(2);
    f.blocks[0].retired = true;
    const log = (_level: string, line: string) => { if (line.includes(" blocked=")) throw new Error("sink failure"); };
    assert.throws(() => prepareGoogleCountTokens(f.body, f.core, config, log, f.session, model), GoogleSignedBatchError);
});

test("only unwrapped v1internal accepts model responses through count, generation and the live second round", async t => {
    const sent: { model: string; request: GoogleRequestBody }[] = [];
    let round = 0;
    const { origin, url } = await googleProxy(t, (req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (chunk: Buffer) => chunks.push(chunk));
        req.on("end", () => {
            sent.push(JSON.parse(Buffer.concat(chunks).toString()));
            if (req.url?.includes(":countTokens")) {
                res.writeHead(200, { "content-type": "application/json" }).end('{"totalTokens":123}');
                return;
            }
            const part = ++round === 1 ? { functionCall: { name: "acp_status", args: {} } } : { text: "finished" };
            const response = { candidates: [{ index: 0, content: { role: "model", parts: [part] }, finishReason: "STOP" }] };
            res.writeHead(200, { "content-type": "text/event-stream" }).end(`data: ${JSON.stringify({ response })}\n\n`);
        });
    });
    const f = fixture(3, "", "private-result");
    const expected = structuredClone(tools(f.body));
    f.body.contents[2].role = "model";
    const post = (path: string, body: unknown, id: string) => {
        const session = getSession(id, { protocol: "google", upstreamOrigin: origin });
        session.state = structuredClone(f.session.state);
        return fetch(url + path, {
            method: "POST", headers: { "content-type": "application/json", "x-acp-session": id, "x-cloud-code": "true" },
            body: JSON.stringify(body),
        });
    };
    const envelope = { model: "gemini-test", requestType: "agent", request: f.body };
    for (const method of ["countTokens", "generateContent"]) {
        const spoof = { ...f.body, ...envelope, cloudCode: true, v1Meta: {}, userAgent: "antigravity" };
        const denied = await post("/v1beta/models/gemini-test:" + method, spoof, "ordinary-" + method);
        assert.equal(denied.status, 400);
        assert.equal(denied.headers.get("x-bili-retryable"), "false");
        assert.doesNotMatch(await denied.text(), /current-|synthetic|private-result|update_steps|blocked=/);
    }
    assert.equal(sent.length, 0);
    const count = await post("/v1internal:countTokens", envelope, "cloud-count");
    assert.equal(count.status, 200);
    await count.text();
    assert.equal(sent.length, 1);
    const generation = await post("/v1internal:streamGenerateContent?alt=sse", envelope, "cloud-generate");
    assert.equal(generation.status, 200);
    assert.match(await generation.text(), /finished/);
    assert.equal(round, 2);
    assert.equal(sent.length, 3);
    for (const { model: target, request } of sent) {
        assert.equal(target, envelope.model);
        assert.equal(JSON.stringify(tools(request).slice(0, 2)), JSON.stringify(expected));
        assert.doesNotMatch(JSON.stringify(request), /cloudCode|v1Meta|google-signed-replay/);
    }
});

test("CloudCode model responses still require explicit model calls, pure parts and authorized coverage", async () => {
    for (const mode of ["valid", "implicit", "split", "empty", "mixed", "mismatch", "duplicate", "missing", "retired", "budget"]) {
        const f = fixture(2, mode === "budget" ? "x".repeat(300_000) : "");
        const [, calls, answers] = f.body.contents;
        answers.role = "model";
        if (mode === "implicit") delete calls.role;
        if (mode === "split") f.body.contents.splice(2, 0, { parts: calls.parts.splice(1) });
        if (mode === "empty") calls.role = "";
        if (mode === "mixed") answers.parts.push({ text: "private-mixed" });
        if (mode === "mismatch") answers.parts[1].functionResponse!.name = "private-tool";
        if (mode === "duplicate") answers.parts[1].functionResponse!.id = answers.parts[0].functionResponse!.id;
        if (mode === "missing") delete answers.parts[0].functionResponse!.id;
        if (mode === "retired") f.blocks[0].retired = true;
        const input = structuredClone(f.body);
        const { msgs } = googleToCore(f.body);
        const plan = planGoogleSignedReplay(model, f.body.contents, msgs, msgs, f.session.state, f.session.id, undefined, "native", true);
        assert.equal(!!plan, mode === "valid", mode);
        if (mode === "duplicate") continue;
        const lines: string[] = [];
        const log = (_level: string, line: string) => { if (line.startsWith("[google-signed-replay]")) lines.push(line); };
        const count = () => prepareGoogleCountTokens(f.body, f.core, config, log, f.session, model, true);
        const generate = () => prepareGoogle(f.body, loadOptions(), f.core, config, defaultPrompts, {}, log, f.session, false,
            150_000, model, true, false, "https://example.invalid", { headers: {} } as IncomingMessage, undefined, true);
        if (mode === "valid" || mode === "missing") {
            for (const p of [count(), await generate()]) {
                const groups = tools(JSON.parse(String(p.body)));
                assert.deepEqual(groups.map(c => c.role), ["model", "user"]);
                if (mode === "valid") assert.equal(JSON.stringify(groups.map(c => c.parts)), JSON.stringify([calls.parts, answers.parts]));
                else assert.deepEqual(groups.map(c => c.parts), [[calls.parts[1]], [answers.parts[1]]]);
            }
        } else {
            assert.throws(count, GoogleSignedBatchError, mode);
            await assert.rejects(generate(), GoogleSignedBatchError, mode);
        }
        assert.equal(lines.length, 2);
        assert.doesNotMatch(lines.join(" "), /private-|current-|synthetic|update_steps|old summary|padding/);
        assert.deepEqual(f.body, input);
    }
});
