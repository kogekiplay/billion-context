import type http from "node:http";
import { bodyMightCarryImages } from "./image-restore.js";

type JsonObject = Record<string, unknown>;
const BATCH_CHARS = 64 * 1024;
const WS_BATCH_BYTES = 1024 * 1024;

// Large Responses frames are mostly input[]. Decoding the entire Buffer first
// makes one non-Latin-1 character widen the whole history to two-byte text.
// Locate separators in UTF-8 (ASCII structural bytes never occur inside a
// multi-byte sequence). JSON.parse still validates every key and value.
export function parseWsFrame(data: Buffer): unknown {
    if (data.length < WS_BATCH_BYTES) return JSON.parse(data.toString());
    let i = 0;
    function space(): void {
        while (data[i] === 32 || data[i] === 9 || data[i] === 10 || data[i] === 13) i++;
    }
    function invalid(): never { throw new SyntaxError("Invalid JSON"); }
    function value(key = false): unknown {
        const start = i;
        let depth = 0;
        for (; i < data.length; i++) {
            const c = data[i];
            if (c === 34) {
                for (;;) {
                    i = data.indexOf(34, i + 1);
                    if (i < 0) invalid();
                    let j = i;
                    while (data[j - 1] === 92) j--;
                    if ((i - j) % 2 === 0) break;
                }
            } else if (!depth && (c === 44 || c === 93 || c === 125 || (key && c === 58))) break;
            else if (c === 91 || c === 123) depth++;
            else if (c === 93 || c === 125) depth--;
        }
        return JSON.parse(data.toString("utf8", start, i));
    }
    function input(): unknown[] {
        const items: unknown[] = [];
        i++;
        space();
        if (data[i] !== 93) {
            for (;;) {
                items.push(value());
                if (data[i] !== 44) break;
                i++;
            }
        }
        if (data[i++] !== 93) invalid();
        return items;
    }
    space();
    if (data[i] !== 123) return JSON.parse(data.toString());
    i++;
    space();
    const result: JsonObject = {};
    if (data[i] !== 125) {
        for (;;) {
            const key = value(true);
            if (typeof key !== "string" || data[i++] !== 58) invalid();
            space();
            const field = key === "input" && data[i] === 91 ? input() : value();
            // Own data properties, including duplicate keys and "__proto__".
            Object.defineProperty(result, key, { value: field, writable: true, enumerable: true, configurable: true });
            space();
            if (data[i] !== 44) break;
            i++;
        }
    }
    if (data[i++] !== 125) invalid();
    space();
    if (i !== data.length) invalid();
    return result;
}

// Each batch holds whole items, without the outer brackets. The exact same
// bytes back the request stream and the immutable replay checkpoint. A new
// full turn replaces it without ever decoding the previous turn.
export class BufferedWsInput {
    constructor(private readonly batches: Buffer[]) {}

    appendTo(items: unknown[]): void {
        for (const batch of this.batches) {
            for (const item of JSON.parse("[" + batch.toString("utf8") + "]")) items.push(item);
        }
    }
}

interface WsEnvelope {
    chunks: Buffer[];
    bytes: number;
    images: boolean;
    input?: BufferedWsInput;
}

export function encodeWsBody(body: JsonObject, limit: number): WsEnvelope {
    const chunks: Buffer[] = [];
    const batches: Buffer[] = [];
    let bytes = 0;
    let images = false;
    function write(text: string): Buffer {
        const chunk = Buffer.from(text);
        bytes += chunk.length;
        chunks.push(chunk);
        images ||= bodyMightCarryImages(text, "responses");
        return chunk;
    }
    // Emit the same key order and JSON escaping as JSON.stringify(body).
    // All fields are from parsed JSON plus stream:true. No item is split.
    let prefix = "{";
    for (const key of Object.keys(body)) {
        prefix += JSON.stringify(key) + ":";
        if (key === "input" && Array.isArray(body.input)) {
            write(prefix + "[");
            let batch = "";
            for (const item of body.input) {
                if (batch) batch += ",";
                batch += JSON.stringify(item);
                if (batch.length >= BATCH_CHARS) {
                    if (batches.length) write(",");
                    batches.push(write(batch));
                    batch = "";
                    if (bytes > limit) return { chunks, bytes, images };
                }
            }
            if (batch) {
                if (batches.length) write(",");
                batches.push(write(batch));
            }
            prefix = "]";
        } else {
            prefix += JSON.stringify(body[key]);
        }
        prefix += ",";
    }
    write(prefix.slice(0, -1) + "}");
    return { chunks, bytes, images, input: bytes >= WS_BATCH_BYTES && batches.length ? new BufferedWsInput(batches) : undefined };
}

// The pipeline mutates JSON containers. Copy them, including nested tool
// arguments and settings inherited from a previous turn, but share immutable
// strings. Normalize numbers like a JSON.stringify → JSON.parse round trip.
function copyJson(value: unknown): unknown {
    if (typeof value === "number") return Number.isFinite(value) ? value || 0 : null;
    if (Array.isArray(value)) return value.map(copyJson);
    if (value !== null && typeof value === "object") {
        const copy = { ...value } as JsonObject;
        for (const key of Object.keys(copy)) copy[key] = copyJson(copy[key]);
        return copy;
    }
    return value;
}

// Only an in-process IncomingMessage created by the codec can claim this
// handoff. No HTTP header can opt into it. Consume once, after readBody and
// the ordinary destination, admission, decode and passthrough checks.
const pending = new WeakMap<http.IncomingMessage, { body: JsonObject; wire: WsEnvelope }>();

export function pushWsBody(req: http.IncomingMessage, body: JsonObject, wire: WsEnvelope): void {
    pending.set(req, { body, wire });
    for (const chunk of wire.chunks) req.push(chunk);
    req.push(null);
}

export function discardWsBody(req: http.IncomingMessage): void {
    pending.delete(req);
}

export function takeWsBody(req: http.IncomingMessage, raw: Buffer): { body: JsonObject; images: boolean } | undefined {
    const entry = pending.get(req);
    if (!entry) return undefined;
    pending.delete(req);
    if (entry.wire.bytes !== raw.length) return undefined;
    let offset = 0;
    for (const chunk of entry.wire.chunks) {
        if (!chunk.equals(raw.subarray(offset, offset + chunk.length))) return undefined;
        offset += chunk.length;
    }
    try {
        return { body: copyJson(entry.body) as JsonObject, images: entry.wire.images };
    } catch {
        // Extremely deep JSON may exceed JS recursion before native JSON.parse.
        return undefined;
    }
}
