import assert from "node:assert/strict";
import type http from "node:http";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { createContentStore, createInitialState, defaultConfig, defaultCountTokens, type CompressionCore } from "acp-kernel";
import { decodeRequestBody, DecompressedTooLargeError } from "../src/content-encoding.ts";
import { bodyMightCarryImages } from "../src/image-restore.ts";
import { exceedsResponsesStringLimit, isResponsesStringLimitError, parseLargeResponsesBody, parseResponsesJson } from "../src/responses-ws-body.ts";
import { serializeSideBody } from "../src/server/handle.ts";
import { estimateResponsesForgeInput, prepareResponsesCompact } from "../src/server/prepare-responses.ts";
import type { Session } from "../src/session.ts";

const MiB = 1024 * 1024;
const padded = (json: string, bytes = MiB) => Buffer.from(" ".repeat(bytes - Buffer.byteLength(json)) + json);

test("native Responses selects batching at the decoded byte boundary and respects the decode budget", async () => {
    const json = '{"model":"synthetic","input":[{"role":"user","content":"界😀"}]}';
    assert.equal(parseLargeResponsesBody(padded(json, MiB - 1)), undefined);
    const plain = padded(json);
    const gzip = gzipSync(plain);
    assert.ok(gzip.length < MiB);
    await assert.rejects(decodeRequestBody("gzip", gzip, MiB - 1), DecompressedTooLargeError);
    const decoded = await decodeRequestBody("gzip", gzip, MiB);
    assert.equal(decoded.decoded, true);
    assert.deepEqual(parseLargeResponsesBody(decoded.body), { body: JSON.parse(json), images: false });
    assert.deepEqual(decoded.body, plain);
});

test("large history and compaction re-read decode only individual JSON values, preserving wire bytes and order", () => {
    const input = [
        ...Array.from({ length: 140 }, (_, i) => ({ role: "user", content: "界" + i + "x".repeat(8192) })),
        { type: "function_call", arguments: ' { "text": "a,]}", "n": 1.20e2 } ' },
        { type: "reasoning", encrypted_content: "opaque/+==" },
        { type: "compaction_trigger" },
    ];
    const body = { model: "synthetic", prompt_cache_key: "isolated", input, tools: [{ name: "test" }] };
    const json = JSON.stringify(body);
    const raw = Buffer.from(json);
    assert.ok(raw.length > MiB);
    const decode = raw.toString.bind(raw);
    raw.toString = (encoding, start = 0, end = raw.length) => {
        assert.ok(end - start < 16384, "must not decode the entire input or body");
        return decode(encoding, start, end);
    };
    const first = parseLargeResponsesBody(raw);
    assert.deepEqual(first, { body, images: false });
    (first.body as typeof body).input.pop();
    assert.deepEqual(parseResponsesJson(raw), body);
    assert.ok(raw.equals(Buffer.from(json)));
});

test("the raw image marker and JSON result match the original full-text checks", () => {
    for (const json of [
        String.raw`{"__proto__":{"ok":true},"input":1,"in\u0070ut":[{"text":"\\\"😀,]}"},true,null,1e400,-0],"0":"x"}`,
        String.raw`{"input":[{"image_url":"D\u0041TA:image/png\u003bBASE64\u002cAA=="}]}`,
        String.raw`{"input":["data:text/plain,abc"],"input":[]}`,
        String.raw`{"input":[], "nested":{"a":"\u0064ata\u003aimage/jpeg;base64,AA=="}}`,
        '{"data:image/png,abc":false,"input":"raw"}',
        '{"input":["look data:image/png;base64,AA==","data:,","data:text/plain;wrong,"]}',
        '{"input":[["\\\\","\\\""]],"tail":42}',
        '[true,{"a":1}]', '"plain"', 'null',
    ]) {
        assert.deepEqual(parseLargeResponsesBody(padded(json)), {
            body: JSON.parse(json), images: bodyMightCarryImages(json, "responses"),
        }, json);
    }
});

test("syntax errors never retry the full decode, and item decode failures remain distinct", () => {
    for (const json of ['{"input":[,1]}', '{"input":[0,]}', '{"input":[1 2]}', '{"input":[{}] "x":1}', '{"a":1,}', '{"input":["x]}', '{"input":[[]}', '{"input":[]}null', '[]{}']) {
        const data = padded(json);
        const decode = data.toString.bind(data);
        data.toString = (encoding, start = 0, end = data.length) => {
            assert.ok(end - start < MiB);
            return decode(encoding, start, end);
        };
        assert.throws(() => parseLargeResponsesBody(data), SyntaxError, json);
    }
    const data = padded('{"input":["one","two"]}');
    const failure = Object.assign(new Error("synthetic string overflow"), { code: "ERR_STRING_TOO_LONG" });
    const decode = data.toString.bind(data);
    data.toString = (encoding, start = 0, end = data.length) => {
        const text = decode(encoding, start, end);
        if (text === '"two"') throw failure;
        return text;
    };
    assert.throws(() => parseLargeResponsesBody(data), err => err === failure && isResponsesStringLimitError(err));
});

test("passthrough guard counts UTF-16 units across split UTF-8 and trailing invalid bytes", () => {
    const data = Buffer.concat([Buffer.from("a".repeat(MiB - 1) + "😀界"), Buffer.from([0xe2, 0x82])]);
    const chars = data.toString("utf8").length;
    assert.ok(chars < data.length);
    assert.equal(exceedsResponsesStringLimit(data, chars - 1), true);
    assert.equal(exceedsResponsesStringLimit(data, chars), false);
    assert.equal(exceedsResponsesStringLimit(data, data.length), false);
});

test("inter-item whitespace is outside the decoded JSON value", () => {
    const data = Buffer.from('{"input":[1' + " ".repeat(MiB) + ', 2]}');
    const decode = data.toString.bind(data);
    data.toString = (encoding, start = 0, end = data.length) => {
        assert.ok(end - start < 10);
        return decode(encoding, start, end);
    };
    assert.deepEqual(parseLargeResponsesBody(data), { body: { input: [1, 2] }, images: false });
});

test("forged usage matches the kernel estimator including array punctuation, CJK and rounding", () => {
    const items = [{ text: "漢字かなカナ한글😀" }, "x", -0, null, "\ud800", true, { nested: ["a", "b"] }];
    for (let i = 0; i <= items.length; i++) {
        const input = items.slice(0, i);
        assert.equal(estimateResponsesForgeInput(input), defaultCountTokens(JSON.stringify(input)));
    }
    assert.equal(estimateResponsesForgeInput("界"), defaultCountTokens("界"));
    const history = Array.from({ length: 130 }, () => ({ text: "界" + "x".repeat(8192) }));
    const expected = defaultCountTokens(JSON.stringify(history));
    Object.defineProperty(history, "toJSON", { value: () => assert.fail("whole history serialized") });
    assert.equal(estimateResponsesForgeInput(history), expected);
});

test("only native Responses string overflows return 413 with a non-retryable header and body", () => {
    let status = 0;
    let headers: Record<string, string> = {};
    let payload = "";
    const res = {
        writeHead(code: number, fields: Record<string, string>) { status = code; headers = fields; },
        end(text: string) { payload = text; },
    } as unknown as http.ServerResponse;
    const body = { input: [{ role: "user", content: "abc" }] };
    assert.deepEqual(serializeSideBody(body, true, res), Buffer.from(JSON.stringify(body)));
    const overflow = new RangeError("Invalid string length");
    const failing = (err: Error) => ({ toJSON() { throw err; } });
    assert.throws(() => serializeSideBody(failing(overflow), false, res), err => err === overflow);
    for (const err of [new Error("Invalid string length"), new RangeError("Maximum call stack size exceeded"), new SyntaxError("bad JSON")]) {
        assert.throws(() => serializeSideBody(failing(err), true, res), actual => actual === err);
    }
    assert.equal(status, 0);
    assert.equal(serializeSideBody(failing(overflow), true, res), undefined);
    assert.equal(status, 413);
    assert.equal(headers["x-bili-retryable"], "false");
    const { error } = JSON.parse(payload);
    assert.equal(error.type, "request_too_large");
    assert.equal(error.stage, "prepare");
    assert.equal(error.retryable, false);
    assert.match(error.message, /Node\.js string length limit/);
});

test("compact restores state and propagates string overflow instead of returning the passthrough body", () => {
    const state = { ...createInitialState(), blocks: [{ active: true }] };
    const contentStore = createContentStore();
    const session = {
        id: "synthetic", state, contentStore, metadata: {}, stats: { requests: 0, lastInputTokens: 1 },
    } as unknown as Session;
    const req = { headers: { "user-agent": "codex_cli_rs/0.1" } } as http.IncomingMessage;
    const parsed = { input: [{ type: "message", role: "user", content: "test" }] };
    const raw = Buffer.from(JSON.stringify(parsed));
    function attempt(err: Error) {
        const core = {
            processTurn() {
                session.state = createInitialState();
                session.contentStore = createContentStore();
                session.contentStoreDirty = true;
                throw err;
            },
        } as unknown as CompressionCore;
        return prepareResponsesCompact(raw, parsed, session, req, core, defaultConfig(10_000), () => {});
    }
    const overflow = new RangeError("Invalid string length");
    assert.throws(() => attempt(overflow), err => err === overflow);
    assert.equal(session.state, state);
    assert.equal(session.contentStore, contentStore);
    assert.equal(session.contentStoreDirty, false);
    assert.equal(attempt(new Error("synthetic transform failure")).body, raw);
});
