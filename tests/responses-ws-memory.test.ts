import assert from "node:assert/strict";
import { once } from "node:events";
import http from "node:http";
import net from "node:net";
import test from "node:test";
import { WebSocketServer } from "ws";
import { BufferedWsInput, encodeWsBody, parseWsFrame, pushWsBody, takeWsBody } from "../src/responses-ws-body.ts";
import { codexResponsesCodec, ResponsesWsHistory, ResponsesWsSession, ResponsesWsUpstream } from "../src/responses-ws.ts";
import type { WsBridgeContext } from "../src/ws-bridge.ts";

const MiB = 1024 * 1024;
const synthetic = () => Array.from({ length: 160 }, (_, i) => ({
    role: "user", content: [{ type: "input_text", text: "界" + i + "x".repeat(8192) }],
}));
const completed = (id: string, output: unknown[] = []) => ({ id, status: "completed", output });

test("a large UTF-8 full replay and a small continuation avoid whole-body JSON strings and isolate history", async t => {
    const original = synthetic();
    const tools = [{ name: "f", parameters: { nested: ["initial"] } }];
    const seed = Buffer.from(JSON.stringify({ type: "response.create", input: original, tools }));
    const tail = { role: "user", content: "next" };
    const answer = { type: "message", role: "assistant", content: "reply" };
    const socket = new net.Socket();
    const sent: string[] = [];
    const dispatches: Array<{ raw: Buffer; view?: ReturnType<typeof takeWsBody> }> = [];
    const context: WsBridgeContext = {
        log: () => {}, source: new http.IncomingMessage(socket), codec: codexResponsesCodec,
        peer: { readyState: 1, bufferedAmount: 0, send: (s: string) => sent.push(s) } as unknown as WsBridgeContext["peer"],
        upstreamUrl: "http://127.0.0.1/responses",
        dispatch: async (req, res) => {
            const chunks: Buffer[] = [];
            for await (const chunk of req) chunks.push(chunk);
            const raw = Buffer.concat(chunks);
            const view = takeWsBody(req, raw);
            dispatches.push({ raw, view });
            if (view && dispatches.length === 1) {
                (view.body.input as typeof original)[0].content[0].text = "changed";
                (view.body.tools as typeof tools)[0].parameters.nested.push("changed");
            }
            res.end("data: " + JSON.stringify({ type: "response.completed", response: completed(String(dispatches.length), [answer]) }) + "\n\n");
        },
    };
    const session = new ResponsesWsSession(context);
    t.after(() => { session.shutdown("test"); socket.destroy(); });
    const { parse, stringify } = JSON;
    let maxParse = 0;
    let maxStringify = 0;
    // Count sizes, without retaining the payloads in a mock call log. Heap
    // thresholds would be nondeterministic across Node versions and GCs.
    try {
        JSON.parse = (s, reviver) => { maxParse = Math.max(maxParse, s.length); return parse(s, reviver); };
        JSON.stringify = ((...args: Parameters<typeof stringify>) => {
            const s = stringify(...args);
            maxStringify = Math.max(maxStringify, s?.length ?? 0);
            return s;
        }) as typeof stringify;
        session.onMessage(seed, false);
        await new Promise(resolve => setImmediate(resolve));
        session.onMessage(Buffer.from(stringify({ type: "response.create", previous_response_id: "1", input: [tail] })), false);
        await new Promise(resolve => setImmediate(resolve));
    } finally {
        JSON.parse = parse;
        JSON.stringify = stringify;
    }
    assert.equal(sent.length, 2);
    assert.equal(dispatches.length, 2);
    assert.ok(maxParse < MiB && maxStringify < MiB, `largest parse=${maxParse}, stringify=${maxStringify}`);
    assert.equal(dispatches[0].raw.toString(), stringify({ input: original, tools, stream: true }));
    const expanded = { input: [...original, answer, tail], tools, stream: true };
    assert.deepEqual(dispatches[1].view?.body, expanded);
    assert.equal(dispatches[1].raw.toString(), stringify(expanded));
    session.onClose(1000);
    assert.equal((session as unknown as { history: ResponsesWsHistory }).history.current(), undefined);
});

test("batched JSON matches native parsing, including escapes, property order and malformed frames", () => {
    const pad = " ".repeat(MiB);
    for (const raw of [
        '{"input":[null,1.2e3,{"nested":[true,false,{},[]]}],"after":42}',
        '{"input":1,"in\\u0070ut" : [ "界", "a,b]}", "\\\\", "\\\"", "\\ud800" ] , "k" : [1]}',
        '{"__proto__":{"x":1},"input":[],"input":[1],"2":null}',
        '{"input": "text", "0":0}', '{}', '[]', 'null',
    ]) {
        assert.deepEqual(parseWsFrame(Buffer.from(pad + raw)), JSON.parse(raw));
    }
    for (const raw of ['{"input":[0,]}', '{"input":[,0]}', '{"input":[1 2]}', '{"input":[[1]}', '{"input":[1],}', '{"input":[]}"x"', '{"input":["unterminated]}', '{"input":[0] "b":1}', '{"a":01}']) {
        assert.throws(() => parseWsFrame(Buffer.from(pad + raw)), SyntaxError, raw);
    }
});

test("handoff is single-use, checks actual bytes, preserves image detection and nested settings", t => {
    const socket = new net.Socket();
    t.after(() => { socket.destroy(); });
    const body = JSON.parse('{"input":[{"image_url":"DATA:image/png;base64,QQ=="}],"tools":[{"nested":[1e400,-0]}],"__proto__":{"x":1}}');
    const wire = encodeWsBody(body, MiB);
    const bytes = Buffer.concat(wire.chunks);
    assert.equal(bytes.toString(), JSON.stringify(body));
    assert.equal(wire.bytes, bytes.length);
    const req = new http.IncomingMessage(socket);
    pushWsBody(req, body, wire);
    const view = takeWsBody(req, bytes);
    assert.deepEqual(view?.body, JSON.parse(bytes.toString()));
    assert.equal(view?.images, true);
    assert.notEqual(view?.body.tools, body.tools);
    assert.equal(takeWsBody(req, bytes), undefined);
    const other = new http.IncomingMessage(socket);
    other.headers["x-bili-ws-lane"] = "codex-responses-ws";
    assert.equal(takeWsBody(other, bytes), undefined);
    pushWsBody(other, body, wire);
    bytes[0] ^= 1;
    assert.equal(takeWsBody(other, bytes), undefined);
});

test("packed replay plus interrupted and anchored deltas retain only the newest settings", () => {
    const history = new ResponsesWsHistory();
    const input = synthetic();
    const wire = encodeWsBody({ input }, 2 * MiB);
    assert.ok(wire.input instanceof BufferedWsInput);
    history.commit({ input: wire.input }, completed("0", ["out"]), { requestBytes: wire.bytes });
    const expected: unknown[] = [...input, "out"];
    for (let i = 1; i <= 50; i++) {
        const tail = [i];
        const delta = { id: String(i - 1), tail };
        const req = { input: ["out", i], tools: [{ schema: "x".repeat(32768) + i }] };
        if (i === 50) history.commitInterrupted(req, "50", [], delta);
        else history.commit(req, completed(String(i), ["out"]), { continuedId: delta.id, tail });
        expected.push(i);
        if (i < 50) expected.push("out");
    }
    for (let level = history.current()?.base; level; level = level.base) {
        assert.ok(!("request" in level), "old levels must not retain tool definitions or augmented requests");
    }
    const next = history.expand({ previous_response_id: "50", input: ["next"] });
    assert.deepEqual(next.input, [...expected, "next"]);
    assert.deepEqual(next.tools, [{ schema: "x".repeat(32768) + 50 }]);
});

test("an idle upstream close releases its checkpoint before another client turn", { timeout: 10000 }, async t => {
    const server = new WebSocketServer({ port: 0, host: "127.0.0.1" });
    await once(server, "listening");
    const address = server.address();
    assert.ok(address && typeof address !== "string");
    server.on("connection", peer => peer.on("message", () => {
        peer.send(JSON.stringify({ type: "response.completed", response: completed("one") }));
    }));
    const upstream = new ResponsesWsUpstream(undefined, undefined, undefined, true);
    t.after(async () => {
        upstream.close();
        for (const peer of server.clients) peer.terminate();
        await new Promise<void>(resolve => server.close(() => resolve()));
    });
    let measuredBytes: number | undefined;
    const commit = ResponsesWsHistory.prototype.commit;
    const capture = t.mock.method(ResponsesWsHistory.prototype, "commit", function (this: ResponsesWsHistory, ...args: Parameters<typeof commit>) {
        measuredBytes = args[2]?.requestBytes;
        return commit.apply(this, args);
    });
    const request = { model: "模型", input: synthetic() };
    const expectedBytes = Buffer.byteLength(JSON.stringify(request));
    const response = await upstream.fetch(`http://127.0.0.1:${address.port}/responses`, {
        method: "POST", body: JSON.stringify({ ...request, stream: true, stream_options: { hint: "多字节" } }),
    });
    await response.text();
    assert.equal(measuredBytes, expectedBytes, "the checkpoint budget excludes transport fields and counts UTF-8 bytes");
    capture.mock.resetCalls();
    capture.mock.restore();
    const state = upstream as unknown as { history: ResponsesWsHistory; socket?: EventTarget; key?: string };
    assert.equal(state.history.current()?.id, "one");
    assert.ok(state.socket);
    const closed = once(state.socket, "close");
    for (const peer of server.clients) peer.close();
    await closed;
    assert.equal(state.history.current(), undefined);
    assert.equal(state.key, undefined);
    assert.equal(state.socket, undefined);
});
