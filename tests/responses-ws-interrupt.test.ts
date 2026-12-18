import assert from "node:assert/strict";
import { on, once } from "node:events";
import http from "node:http";
import test, { type TestContext } from "node:test";
import WebSocket, { WebSocketServer } from "ws";
import { currentFetchTransport } from "../src/fetch-transport.ts";
import { fetchWithTimeout, _liveUpstreamTimersForTest } from "../src/fetch-util.ts";
import { codexResponsesCodec, responsesCodec, ResponsesWsHistory } from "../src/responses-ws.ts";
import { installWebSocketBridge, type WsBridgeContext } from "../src/ws-bridge.ts";

type Frame = Record<string, unknown>;
const created = (id: string) => ({ type: "response.created", response: { id, status: "in_progress", output: [] } });
const done = (id: string, output: Frame[] = []) => ({ type: "response.completed", response: { id, status: "completed", output } });
const interrupt = (response_id: string) => ({ type: "response.interrupt", response_id, mode: "discard_partial_items" });
const accepted = (response_id: string) => ({ type: "response.interrupt.accepted", response_id });
const incomplete = (id: string) => ({
    type: "response.incomplete",
    response: { id, object: "response", status: "incomplete", incomplete_details: { reason: "interrupted" }, output: [] },
});
const user = (content: string) => ({ role: "user", content });
const create = (input: Frame[], previous_response_id?: string) => ({
    type: "response.create", model: "test", stream: true, input, previous_response_id,
});
const itemDone = (item: Frame, output_index?: number) => ({ type: "response.output_item.done", item, output_index });
const sse = (event: Frame) => "data: " + JSON.stringify(event) + "\n\n";
const timeout = { timeout: 10000 };

async function listen(server: http.Server): Promise<number> {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const address = server.address();
    assert.ok(address && typeof address !== "string");
    return address.port;
}

type Dispatch = (req: http.IncomingMessage, res: http.ServerResponse, url: string) => Promise<void>;

async function fixture(t: TestContext, replies: Frame[][], httpOnly = false, dispatch?: Dispatch, codec = codexResponsesCodec) {
    const requests: Frame[] = [];
    const logs: string[] = [];
    const closed = Promise.withResolvers<void>();
    const upstream = http.createServer(async (req, res) => {
        let body = "";
        for await (const chunk of req) body += chunk;
        requests.push(JSON.parse(body));
        const events = replies.shift() ?? [];
        res.writeHead(200, { "content-type": "text/event-stream" });
        for (const frame of events) res.write(sse(frame));
        if (events.at(-1)?.type === "response.completed" && requests.at(-1)?.generate !== false) res.end();
        else res.once("close", () => closed.resolve());
    });
    const wss = new WebSocketServer({ noServer: true });
    upstream.on("upgrade", (req, socket, head) => {
        if (httpOnly) { socket.end("HTTP/1.1 426 Upgrade Required\r\nConnection: close\r\n\r\n"); return; }
        wss.handleUpgrade(req, socket, head, peer => {
            peer.once("close", () => closed.resolve());
            peer.on("message", data => {
                requests.push(JSON.parse(data.toString()));
                for (const frame of replies.shift() ?? []) peer.send(JSON.stringify(frame));
            });
        });
    });
    const url = "http://127.0.0.1:" + await listen(upstream) + "/v1/responses";
    const bridge = http.createServer();
    const relay: WsBridgeContext["dispatch"] = async (req, res) => {
        let body = "";
        for await (const chunk of req) body += chunk;
        const { response, clearTimer } = await fetchWithTimeout(url, { method: "POST", body });
        try {
            const reader = response.body!.getReader();
            for (;;) {
                const chunk = await reader.read();
                if (chunk.done) break;
                res.write(chunk.value);
            }
            res.end();
        } finally { clearTimer(); }
    };
    const run: WsBridgeContext["dispatch"] = dispatch ? (req, res) => dispatch(req, res, url) : relay;
    bridge.on("upgrade", installWebSocketBridge(bridge, run, (_, msg) => logs.push(msg), [codec]));
    const codex = codec === codexResponsesCodec;
    const path = codex ? "/bili/" : "/bili/responses/";
    const headers: Record<string, string> = codex ? { "session-id": "synthetic" }
        : { "x-bili-plugin": "opencode", "x-bili-plugin-conversation": "synthetic" };
    const peer = new WebSocket("ws://127.0.0.1:" + await listen(bridge) + path + url, { headers });
    t.after(async () => {
        peer.terminate();
        for (const socket of wss.clients) socket.terminate();
        wss.close();
        upstream.closeAllConnections();
        await Promise.all([bridge, upstream].map(server => new Promise<void>(resolve => server.close(() => resolve()))));
    });
    const events = on(peer, "message", { signal: t.signal });
    await once(peer, "open");
    const next = async (): Promise<Frame> => JSON.parse((await events.next()).value[0].toString());
    const send = (frame: Frame) => peer.send(JSON.stringify(frame));
    const expect = async (...frames: Frame[]) => {
        for (const frame of frames) assert.deepEqual(await next(), JSON.parse(JSON.stringify(frame)));
    };
    return { peer, requests, send, expect, next, logs, closed: closed.promise, wss };
}

for (const httpOnly of [false, true]) {
    test(`Codex interrupt closes the ${httpOnly ? "HTTP fallback" : "WS upstream"} and safely resumes on the same client socket`, timeout, async t => {
        const id = "private-interrupted-id";
        const reasoning = { type: "reasoning", encrypted_content: "private-reasoning" };
        const call = { type: "custom_tool_call", name: "apply_patch", call_id: "private-call", input: "original args" };
        const result = { type: "custom_tool_call_output", call_id: call.call_id, output: "aborted before dispatch" };
        const first = [created(id), itemDone(reasoning), itemDone(call),
            itemDone({ type: "message", role: "assistant", content: "discarded" }, 2),
            itemDone({ type: "reasoning", id: "trailing" }, 3),
            { type: "response.output_item.added", item: { type: "function_call", call_id: "unfinished" } },
            { type: "response.output_text.delta", delta: "unfinished" }];
        const f = await fixture(t, [first, [created("next"), done("next")]], httpOnly);
        f.send(create([user("first")]));
        await f.expect(...first);
        f.send(interrupt(id));
        f.send(interrupt(id));
        f.send(create([result, user("second")], id));
        await f.expect(accepted(id), incomplete(id), created("next"), done("next"));
        await f.closed;
        assert.equal(f.requests.length, 2);
        assert.deepEqual(f.requests[1].input, [user("first"), reasoning, call, result, user("second")]);
        assert.ok(f.requests.every(req => req.previous_response_id === undefined && req.type === (httpOnly ? undefined : "response.create")));
        assert.doesNotMatch(f.logs.join("\n"), /private-|original args|unfinished/);
        assert.equal(_liveUpstreamTimersForTest(), 0);
    });
}

test("a completed response gets at most one late acknowledgement and retains its real checkpoint", timeout, async t => {
    const first = [created("complete"), done("complete", [{ type: "message", role: "assistant", content: "kept" }])];
    const f = await fixture(t, [first, [created("second")], [created("third"), done("third")]]);
    f.send(create([user("one")]));
    await f.expect(...first);
    f.send(interrupt("complete"));
    f.send(interrupt("complete"));
    f.send(create([user("two")], "complete"));
    await f.expect(accepted("complete"), created("second"));
    assert.equal(f.requests[1].previous_response_id, "complete");
    f.send(interrupt("complete"));
    f.send(interrupt("second"));
    f.send(create([user("three")], "second"));
    await f.expect(accepted("second"), incomplete("second"), created("third"), done("third"));
    assert.deepEqual(f.requests[2].input, [user("one"), { type: "message", role: "assistant", content: "kept" }, user("two"), user("three")]);
});

test("unknown, stale, malformed and unsupported controls cannot stop another response or bypass create validation", timeout, async t => {
    const f = await fixture(t, [[created("prior"), done("prior")], [created("current")]]);
    f.send(create([user("one")]));
    await f.expect(created("prior"), done("prior"));
    f.send(create([user("two")]));
    await f.expect(created("current"));
    for (const frame of [
        interrupt("prior"), interrupt("private-unknown"), interrupt(""),
        { ...interrupt("current"), response_id: null },
        { ...interrupt("current"), mode: "other" }, { ...interrupt("current"), background: true },
    ]) {
        f.send(frame);
        assert.deepEqual(await f.next(), { type: "response.interrupt.failed", response_id: frame.response_id ?? "" });
    }
    f.send(create([user("overlap")]));
    assert.equal((await f.next()).status, 409);
    f.send(interrupt("current"));
    await f.expect(accepted("current"), incomplete("current"));
    f.send({ type: "session.update" });
    f.send({ ...create([]), stream: false });
    f.peer.send("{");
    for (let n = 0; n < 3; n++) assert.equal((await f.next()).status, 400);
    assert.equal(f.requests.length, 2);
    assert.doesNotMatch(f.logs.join("\n"), /private-unknown/);
});

test("a delayed old dispatch cannot emit, commit, or clear its successor's busy state", timeout, async t => {
    const delayed = Promise.withResolvers<void>();
    const finished = Promise.withResolvers<void>();
    const second = Promise.withResolvers<void>();
    let count = 0;
    const f = await fixture(t, [], false, async (_req, res) => {
        if (++count === 1) {
            res.write(sse(created("visible")));
            await delayed.promise;
            res.write(sse({ type: "response.output_text.delta", delta: "discard" }));
            res.end(sse(done("hidden-upstream-id")));
            finished.resolve();
            return;
        }
        res.write(sse(created("new")));
        await second.promise;
        res.end(sse(done("new")));
    });
    f.send(create([user("one")]));
    await f.expect(created("visible"));
    f.send(interrupt("hidden-upstream-id"));
    await f.expect({ type: "response.interrupt.failed", response_id: "hidden-upstream-id" });
    f.send(interrupt("visible"));
    f.send(create([user("two")], "visible"));
    await f.expect(accepted("visible"), incomplete("visible"), created("new"));
    delayed.resolve();
    await finished.promise;
    f.send(create([user("three")]));
    assert.equal((await f.next()).status, 409);
    second.resolve();
    await f.expect(done("new"));
    f.send(create([user("stale")], "hidden-upstream-id"));
    assert.equal(((await f.next()).error as Frame).code, "previous_response_not_found");
    assert.equal(count, 2);
});

test("a completion racing dispatch cleanup needs one ack for the created ID, no second terminal", timeout, async t => {
    const release = Promise.withResolvers<void>();
    let count = 0;
    const f = await fixture(t, [], false, async (_req, res) => {
        if (++count === 1) {
            res.end(sse(created("visible")) + sse(done("final-round")));
            await release.promise;
        } else {
            res.end(sse(created("next")) + sse(done("next")));
        }
    });
    f.send(create([user("one")]));
    await f.expect(created("visible"), done("final-round"));
    f.send(interrupt("visible"));
    f.send(create([user("two")], "final-round"));
    await f.expect(accepted("visible"), created("next"), done("next"));
    release.resolve();
});

test("unsafe output or missing tool results require explicit full replay before egress", timeout, async t => {
    const call = { type: "function_call", name: "tool", arguments: "{}", call_id: "call-1", status: "completed" };
    const first = [created("first"), itemDone(call, 0)];
    const second = [created("second"), { ...itemDone(call, 0), response_id: "another-response" }];
    const malformed = [created("bad"), itemDone({ ...call, arguments: undefined }, 0)];
    const f = await fixture(t, [first, second, malformed, [created("last"), done("last")]]);
    for (const [id, frames] of [["first", first], ["second", second], ["bad", malformed]] as const) {
        f.send(create([user("full")]));
        await f.expect(...frames);
        f.send(interrupt(id));
        await f.expect(accepted(id), incomplete(id));
        const result = { type: "function_call_output", call_id: "call-1", output: "text" };
        const attempts = id === "first" ? [
            [user("missing result")], [{ ...result, call_id: "not-delivered" }], [{ ...result, type: "custom_tool_call_output" }],
            [result, result], [call, result], [{ ...result, output: undefined }], [{ ...result, output: null }],
        ] : [[result]];
        for (const input of attempts) {
            f.send(create(input, id));
            const refusal = await f.next();
            assert.equal(refusal.status, 400);
            assert.equal((refusal.error as Frame).code, "previous_response_not_found");
        }
    }
    f.send(create([user("replayed")]));
    await f.expect(created("last"), done("last"));
    assert.equal(f.requests.length, 4);
});

test("interrupted anchored deltas restore the original prefix and delivered calls exactly once", () => {
    const history = new ResponsesWsHistory();
    const prior = { type: "message", role: "assistant", content: "answer" };
    const call = { type: "function_call", name: "tool", arguments: "{  }", call_id: "id" };
    const result = { type: "function_call_output", call_id: "id", output: "value" };
    history.commit({ input: [user("base")] }, done("first", [prior]).response, { tailSig: "sig" });
    const tail = [user("question")];
    history.commitInterrupted({ input: [prior, ...tail] }, "second", [call], { id: "first", tail });
    assert.equal(history.current()?.tailSig, undefined);
    assert.deepEqual(history.expand(create([result, user("next")], "second")).input,
        [user("base"), prior, ...tail, call, result, user("next")]);
});

test("interrupted tool results allow empty and multipart outputs but reject ambiguous call IDs", () => {
    const history = new ResponsesWsHistory();
    const call = { type: "function_call", name: "tool", arguments: "{}", call_id: "same" };
    const result = { type: "function_call_output", call_id: "same", output: "" };
    history.commitInterrupted({ input: [] }, "turn", [call, call]);
    assert.throws(() => history.expand(create([result], "turn")), /previous_response_not_found/);
    history.commitInterrupted({ input: [] }, "turn", [call]);
    for (const output of ["", [{ type: "input_text", text: "ok" }]]) {
        const item = { ...result, output };
        assert.deepEqual(history.expand(create([item], "turn")).input, [call, item]);
    }
});

test("prewarm can be interrupted and the same socket can immediately continue", timeout, async t => {
    const f = await fixture(t, [[created("warm")], [created("next"), done("next")]]);
    f.send({ ...create([]), generate: false });
    await f.expect(created("warm"));
    f.send(interrupt("warm"));
    f.send(create([user("first prompt")], "warm"));
    await f.expect(accepted("warm"), incomplete("warm"), created("next"), done("next"));
    assert.equal(f.requests[1].generate, undefined);
    await f.closed;
});

test("HTTP prewarm releases a held SSE body and commits exactly once at the first terminal", timeout, async t => {
    const commit = t.mock.method(ResponsesWsHistory.prototype, "commit");
    const warm = [created("warm"), done("warm")];
    const f = await fixture(t, [[...warm, done("stray")], [created("next"), done("next")]], true);
    f.send({ ...create([]), generate: false });
    await f.expect(...warm);
    assert.equal(_liveUpstreamTimersForTest(), 0);
    assert.equal(commit.mock.callCount(), 1);
    f.send(create([user("first")], "warm"));
    await f.expect(created("next"), done("next"));
    await f.closed;
    assert.equal(f.requests[1].generate, undefined);
    assert.deepEqual(f.requests[1].input, [user("first")]);
    assert.equal(commit.mock.callCount(), 2);
});

for (const lateInterrupt of [false, true]) {
    test(`completed frees the session before dispatch returns (late interrupt=${lateInterrupt})`, timeout, async t => {
        const release = Promise.withResolvers<void>();
        const retired = Promise.withResolvers<unknown[]>();
        const commit = t.mock.method(ResponsesWsHistory.prototype, "commit");
        let turn = 0;
        const f = await fixture(t, [[done("one")], [created("two")]], false, async (req, res, url) => {
            let body = "";
            for await (const chunk of req) body += chunk;
            const fetch = currentFetchTransport()!;
            const response = await fetch(url, { method: "POST", body });
            const reader = response.body!.getReader();
            if (++turn === 1) {
                // The upstream terminal is queued but unread when the relay emits its own terminal.
                const retry = fetch(url, { method: "POST", body }).catch(error => error);
                res.write(sse(created("one")) + sse(done("one")));
                await release.promise;
                await reader.cancel();
                res.end(sse(done("stray")));
                retired.resolve(Promise.all([retry, fetch(url, { method: "POST", body }).catch(error => error)]));
                return;
            }
            for (;;) {
                const chunk = await reader.read();
                if (chunk.done) break;
                res.write(chunk.value);
            }
            res.end();
        });
        f.send(create([user("first")]));
        await f.expect(created("one"), done("one"));
        if (lateInterrupt) {
            f.send(interrupt("one"));
            f.send(interrupt("one"));
            await f.expect(accepted("one"));
        }
        f.send(create([user("second")], "one"));
        await f.expect(created("two"));
        assert.equal(f.requests[1].previous_response_id, "one");
        release.resolve();
        for (const error of await retired.promise) assert.ok(error instanceof Error && error.name === "AbortError");
        f.send(create([user("busy")]));
        assert.equal((await f.next()).status, 409);
        assert.equal(f.requests.length, 2);
        assert.equal(f.wss.clients.size, 1);
        for (const socket of f.wss.clients) socket.send(JSON.stringify(done("two")));
        await f.expect(done("two"));
        assert.equal(commit.mock.calls.filter(c => c.arguments[0].stream === true).length, 2);
    });
}

test("an upstream that reuses the acknowledged response ID can still be interrupted", timeout, async t => {
    const f = await fixture(t, [[created("same")], [created("same")], [done("last")]]);
    for (const text of ["one", "two"]) {
        f.send(create([user(text)]));
        await f.expect(created("same"));
        f.send(interrupt("same"));
        f.send(interrupt("same"));
        await f.expect(accepted("same"), incomplete("same"));
    }
    f.send(create([user("three")], "same"));
    await f.expect(done("last"));
    assert.deepEqual(f.requests[2].input, [user("two"), user("three")]);
});

const flatError = { type: "error", code: "upstream_error", message: "synthetic failure" };
const wrappedError = { type: "error", status: 502, error: { code: flatError.code, message: flatError.message } };
const structured = { type: "error", status: 429, error: { code: "rate_limit", message: "later", type: "quota" }, headers: { retry: "5" } };

for (const warmup of [false, true]) {
    test(`Codex wraps flat SSE errors, preserves structured errors and rejects continuations (warmup=${warmup})`, timeout, async t => {
        const cases = [
            [flatError, wrappedError],
            [{ ...flatError, status: 503 }, { ...wrappedError, status: 503 }],
            [{ ...flatError, status: 200 }, wrappedError],
            [structured, structured],
        ];
        const f = await fixture(t, [...cases.map(([frame]) => [created("bad"), frame]), [done("ok")]], true);
        for (const [, expected] of cases) {
            f.send(warmup ? { ...create([]), generate: false } : create([user("test")]));
            await f.expect(created("bad"), expected);
            f.send(interrupt("bad"));
            f.send(create([user("delta")], "bad"));
            await f.expect({ type: "response.interrupt.failed", response_id: "bad" });
            assert.equal(((await f.next()).error as Frame).code, "previous_response_not_found");
        }
        f.send(create([user("retry")]));
        await f.expect(done("ok"));
        assert.equal(f.requests.length, cases.length + 1);
        assert.equal(_liveUpstreamTimersForTest(), 0);
    });
}

test("OpenCode keeps its original SSE error shape", timeout, async t => {
    const f = await fixture(t, [[created("test"), flatError], [structured]], false, undefined, responsesCodec);
    f.send({ type: "response.create", input: [user("test")] });
    await f.expect(created("test"), flatError);
    f.send({ type: "response.create", input: [], generate: false });
    await f.expect({ type: "error", status: 429, error: { type: "invalid_request_error", code: "probe_failed", message: "Warmup failed" } });
});

test("a flat error before any created event on a Codex WS probe defaults to 502", timeout, async t => {
    const f = await fixture(t, [[flatError], [created("next"), done("next")]]);
    f.send({ ...create([]), generate: false });
    await f.expect(wrappedError);
    f.send(create([user("retry")]));
    await f.expect(created("next"), done("next"));
});

test("res.end errors retire the turn even while dispatch waits", timeout, async t => {
    const release = Promise.withResolvers<void>();
    const interrupted = t.mock.method(ResponsesWsHistory.prototype, "commitInterrupted");
    const errors = [undefined, JSON.stringify({ error: "failed" }), JSON.stringify(structured)];
    let i = 0;
    const f = await fixture(t, [], false, async (_req, res) => {
        if (i === errors.length) { res.end(sse(done("ok"))); return; }
        res.write(sse(created("bad")));
        res.end(errors[i++]);
        await release.promise;
    });
    for (const code of ["incomplete_response", "proxy_failure", "rate_limit"]) {
        f.send(create([user("test")]));
        await f.expect(created("bad"));
        const error = await f.next();
        assert.equal(error.type, "error");
        assert.equal((error.error as Frame).code, code);
        assert.equal(error.status, code === "rate_limit" ? 429 : 502);
        f.send(interrupt("bad"));
        f.send(create([user("delta")], "bad"));
        await f.expect({ type: "response.interrupt.failed", response_id: "bad" });
        assert.equal(((await f.next()).error as Frame).code, "previous_response_not_found");
    }
    f.send(create([user("retry")]));
    await f.expect(done("ok"));
    assert.equal(interrupted.mock.callCount(), 0);
    release.resolve();
});

test("upstream interruption never resumes a stale checkpoint with a reused ID", timeout, async t => {
    const f = await fixture(t, [[created("id"), done("id")], [created("id"), incomplete("id")], [done("ok")]]);
    f.send(create([user("first")]));
    await f.expect(created("id"), done("id"));
    f.send(create([user("next")], "id"));
    await f.expect(created("id"), incomplete("id"));
    f.send(interrupt("id"));
    f.send(create([user("delta")], "id"));
    await f.expect({ type: "response.interrupt.failed", response_id: "id" });
    assert.equal(((await f.next()).error as Frame).code, "previous_response_not_found");
    f.send(create([user("retry")]));
    await f.expect(done("ok"));
    assert.deepEqual(f.requests[2].input, [user("retry")]);
    assert.equal(f.requests[2].previous_response_id, undefined);
});

test("a downstream disconnect still closes a held WS exchange", timeout, async t => {
    const f = await fixture(t, [[created("held")]]);
    f.send(create([user("disconnect")]));
    await f.expect(created("held"));
    f.peer.terminate();
    await f.closed;
    assert.equal(f.requests.length, 1);
    assert.equal(_liveUpstreamTimersForTest(), 0);
});
