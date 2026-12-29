import type { CoreMessage } from "acp-kernel";
import { coreToGoogle } from "acp-kernel/wire";
import type { BiliMessage, GooglePart } from "acp-kernel/wire";
import { buildVisibilityMarker } from "./core.js";
import { ACP_NAME_ALT, composeStreamFilters, createBiliArtifactFilter, createMarkerLineFilter, createTagEchoFilter } from "./tag-echo-filter.js";
import { degenerateTurnWarning } from "../degenerate-turn.js";
import { log as loggerLog } from "../logger.js";
import { createSseFramer, sseEventData } from "../sse-util.js";
import { googleResponseBody } from "../v1internal.js";

import type {
    CompressLoopAdapter,
    EmitCompletionOpts,
    ParsedStreamEvent,
    ToolCallEmit,
} from "./core.js";

const PROXY_TOOL_SET = new Set([
    "compress", "decompress", "search_context", "acp_status",
    // #5765: function-only tools added after the original four must be listed
    // here or their chunks raw-replay to the client as "real" calls. acp_cache
    // had the same gap before this change.
    "acp_retire", "acp_restore", "acp_rewrite", "acp_cache",
    "acp_retrieve", "acp_rule", "acp_read_original_image",
    "bili_compress", "bili_decompress", "bili_search_context", "bili_status",
]);

// Gemini's own finish vocabulary. The loop hands emitCompletion whatever the
// round's `done` event carried, which may be another wire's word ("length"
// from a proxy-side truncation, "tool_calls" from the openai adapter) — every
// value must land on a real Gemini reason because the client THROWS on a
// stream that ends without one.
const GOOGLE_FINISH_REASONS: Record<string, true> = {
    STOP: true,
    MAX_TOKENS: true,
    SAFETY: true,
    RECITATION: true,
    OTHER: true,
    BLOCKLIST: true,
    PROHIBITED_CONTENT: true,
    SPII: true,
    MALFORMED_FUNCTION_CALL: true,
    IMAGE_SAFETY: true,
    LANGUAGE: true,
    FINISH_REASON_UNSPECIFIED: true,
};

function googleFinishReason(reason: string | undefined): string {
    if (!reason) return "STOP";
    const upper = reason.toUpperCase();
    if (GOOGLE_FINISH_REASONS[upper] === true) return upper;
    if (upper === "LENGTH") return "MAX_TOKENS";
    if (upper === "END_TURN" || upper === "TOOL_CALLS" || upper === "TOOL_USE" || upper === "COMPLETED" || upper === "STOP_SEQUENCE") return "STOP";
    return "OTHER";
}

function readUsageMetadata(usage: Record<string, unknown>): {
    inputTokens?: number;
    outputTokens?: number;
    cachedTokens?: number;
} {
    const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
    const candidates = num(usage.candidatesTokenCount);
    const thoughts = num(usage.thoughtsTokenCount);
    return {
        inputTokens: num(usage.promptTokenCount),
        cachedTokens: num(usage.cachedContentTokenCount),
        // Thinking tokens are billed as output; the client's own accounting
        // reads a single output number, so they are folded in here.
        outputTokens: candidates === undefined && thoughts === undefined ? undefined : (candidates ?? 0) + (thoughts ?? 0),
    };
}

function sseFrame(parsed: Record<string, unknown>): Buffer {
    return Buffer.from(`data: ${JSON.stringify(parsed)}\n\n`, "utf8");
}

// One chunk is edited in place — its parts replaced, and/or an early
// finishReason dropped. A forwarded chunk must never carry a finishReason
// unless it IS the round's completion: the loop may run another upstream round
// after this one (core.ts reRequest), and a leaked early finish makes every
// later token "content after the finish reason" to the client.
function cloneChunk(
    parsed: Record<string, unknown>,
    edit: { parts?: GooglePart[]; dropFinishReason?: boolean },
): Record<string, unknown> {
    const candidates = parsed.candidates as Array<Record<string, unknown>> | undefined;
    if (!candidates || candidates.length === 0) return parsed;
    const candidate = { ...candidates[0] };
    if (edit.dropFinishReason) delete candidate.finishReason;
    if (edit.parts) {
        candidate.content = { role: "model", ...(candidate.content as Record<string, unknown> | undefined), parts: edit.parts };
    }
    return { ...parsed, candidates: [candidate, ...candidates.slice(1)] };
}

interface FunctionCallBuffer {
    index: number;
    id: string;
    name: string;
    args: string;
    signature: string;
}

// A decision per buffered chunk that carried functionCall parts: "keep" = every
// call in it is real and needs no signature promotion (replay verbatim,
// preserving signatures/ids/order), null = only proxy calls (drop — the proxy
// executes them server-side), or a rewritten copy keeping the chunk's other
// parts plus its real calls (promoting a stripped proxy call's thoughtSignature
// onto the first surviving real functionCall part when Gemini placed the turn
// signature on the leading proxy call).
function filterRealCallChunk(
    parsed: Record<string, unknown>,
    realIndexes: Set<number>,
    callIndexes: number[],
    promoteSig?: { callIndex: number; signature: string },
): "keep" | null | Record<string, unknown> {
    const candidates = parsed.candidates as Array<Record<string, unknown>> | undefined;
    const parts = (candidates?.[0]?.content as { parts?: GooglePart[] } | undefined)?.parts;
    if (!Array.isArray(parts)) return "keep";
    let anyReal = false;
    let anyProxy = false;
    let sigPromoted = false;
    const outParts: GooglePart[] = [];
    let call = 0;
    for (const part of parts) {
        if (part && typeof part === "object" && part.functionCall) {
            const callIdx = callIndexes[call] ?? -1;
            const real = realIndexes.has(callIdx);
            call += 1;
            if (real) {
                anyReal = true;
                if (
                    promoteSig &&
                    callIdx === promoteSig.callIndex &&
                    (typeof part.thoughtSignature !== "string" || part.thoughtSignature.length === 0)
                ) {
                    outParts.push({ ...part, thoughtSignature: promoteSig.signature });
                    sigPromoted = true;
                } else {
                    outParts.push(part);
                }
            } else {
                anyProxy = true;
            }
        } else {
            outParts.push(part);
        }
    }
    if (!anyProxy && !sigPromoted) return "keep";
    if (!anyReal) return null;
    return cloneChunk(parsed, { parts: outParts });
}

function dataLine(frame: string): string | null {
    return sseEventData(frame)?.trim() ?? null;
}

interface GoogleChunk {
    /** The chunk's own SSE text, or a synthesized one in JSON-array mode. */
    frame: string;
    json: string;
}

// Gemini streams either as SSE (`?alt=sse`, what the real client asks for) or,
// without that query parameter, as one JSON array whose elements are the same
// chunk objects. Both forms are read here: the first non-whitespace byte of the
// body decides which, and array elements are emitted as they complete so text
// still reaches the client incrementally.
async function* iterGoogleChunks(stream: ReadableStream<Uint8Array>): AsyncGenerator<GoogleChunk> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    const framer = createSseFramer();
    let buf = "";
    let mode: "unknown" | "sse" | "array" = "unknown";
    let cursor = 0;
    let started = false;
    let elementStart = -1;
    let depth = 0;
    let inString = false;
    let escaped = false;
    let arrayDone = false;
    try {
        while (true) {
            let done: boolean;
            let value: Uint8Array | undefined;
            try {
                ({ done, value } = await reader.read());
            } catch {
                break;
            }
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            if (mode === "unknown") {
                const lead = buf.replace(/^[\uFEFF\s]+/, "");
                if (lead.length === 0) continue;
                if (lead.startsWith("[")) {
                    mode = "array";
                    cursor = buf.indexOf("[") + 1;
                } else {
                    mode = "sse";
                }
            }
            if (mode === "sse") {
                for (const raw of framer.push(buf)) {
                    const json = dataLine(raw);
                    if (json !== null) yield { frame: raw, json };
                }
                buf = "";
                continue;
            }
            for (; cursor < buf.length && !arrayDone; cursor++) {
                const ch = buf[cursor];
                if (inString) {
                    if (escaped) escaped = false;
                    else if (ch === "\\") escaped = true;
                    else if (ch === '"') inString = false;
                    continue;
                }
                if (!started) {
                    if (ch === "," || /\s/.test(ch)) continue;
                    if (ch === "]") {
                        arrayDone = true;
                        break;
                    }
                    started = true;
                    elementStart = cursor;
                }
                if (ch === '"') inString = true;
                else if (ch === "{" || ch === "[") depth += 1;
                else if (ch === "}" || ch === "]") {
                    depth -= 1;
                    if (depth === 0) {
                        const json = buf.slice(elementStart, cursor + 1);
                        started = false;
                        elementStart = -1;
                        yield { frame: `data: ${json.replace(/\r\n|\r|\n/g, "\ndata: ")}`, json };
                    }
                }
            }
            // Keep only the unfinished element across reads. Retaining completed
            // prefixes can repeatedly copy the history during concatenation/indexing.
            if (arrayDone) {
                buf = "";
                cursor = 0;
            } else {
                const consumed = started ? elementStart : cursor;
                if (consumed > 0) {
                    buf = buf.slice(consumed);
                    cursor -= consumed;
                    if (started) elementStart = 0;
                }
            }
        }
        if (mode === "sse") {
            for (const raw of framer.finish()) {
                const json = dataLine(raw);
                if (json !== null) yield { frame: raw, json };
            }
        }
    } finally {
        reader.releaseLock();
    }
}

// #7416: a standalone role line needs a strict turn opener outside code fences.
const BLEED_ACP_FOLLOWER = new RegExp("^\\x3c" + ACP_NAME_ALT + "(?=[\\s/>=])");
const BLEED_ENVELOPE_FOLLOWER = new RegExp("^\\x3c(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)(?=[\\s>])", "i");
const BLEED_SENTENCE_FOLLOWER = new RegExp("^The following is a \\x3cSYSTEM_MESSAGE\\x3e", "i");
const BLEED_ENVELOPE_LITERALS = ["\x3cUSER_REQUEST", "\x3cADDITIONAL_METADATA", "\x3cSYSTEM_MESSAGE"];
const BLEED_SENTENCE_LITERAL = "The following is a \x3cSYSTEM_MESSAGE\x3e";

type BleedFollower = "match" | "ambiguous" | "no";

/** What the text after a "user" line (leading whitespace skipped) proves:
 *  a follower opener starts it ("match"), it is still a strict prefix of a
 *  follower opener so the next chunk must decide ("ambiguous"), or it rules
 *  every follower out ("no" — the "user" line was ordinary prose). */
function bleedFollowerStatus(rest: string): BleedFollower {
    if (rest.length === 0) return "ambiguous";
    if (BLEED_ACP_FOLLOWER.test(rest) || BLEED_ENVELOPE_FOLLOWER.test(rest) || BLEED_SENTENCE_FOLLOWER.test(rest)) return "match";
    const upper = rest.toUpperCase();
    for (const lit of BLEED_ENVELOPE_LITERALS) {
        if (lit.startsWith(upper)) return "ambiguous";
    }
    if (BLEED_SENTENCE_LITERAL.toUpperCase().startsWith(upper)) return "ambiguous";
    // "\x3c" plus a still-growing tag name: an acp-style name or an envelope
    // name may still complete in the next chunk.
    if (/^\x3c[A-Za-z]{0,7}$/.test(rest)) return "ambiguous";
    return "no";
}

interface TurnBleedFence {
    inFence: boolean;
    char: string;
    len: number;
}

/** CommonMark fenced-code delimiter on one complete line, or null. A closing
 *  fence needs the same char, at least the opening length, and nothing but
 *  whitespace after it; a backtick opening's info string must hold no
 *  backtick. */
function bleedFenceDelimiter(line: string, st: TurnBleedFence): TurnBleedFence | null {
    const m = /^ {0,3}(`{3,}|~{3,})/.exec(line);
    if (m === null) return null;
    const run = m[1];
    const ch = run[0];
    const rest = line.slice(m[0].length);
    if (st.inFence) {
        if (ch !== st.char || run.length < st.len) return null;
        if (rest.trim() !== "") return null;
        return { inFence: false, char: "", len: 0 };
    }
    if (ch === "`" && rest.includes("`")) return null;
    return { inFence: true, char: ch, len: run.length };
}

/** Whether an incomplete line could still grow into a fence delimiter:
 *  a fence run is already there (its verdict needs the completed line), or
 *  only spaces plus at most two fence chars have arrived so far. */
function bleedCouldBeFenceLine(s: string, inFence: boolean): boolean {
    const m = /^ {0,3}(`{3,}|~{3,})/.exec(s);
    if (m !== null) {
        const rest = s.slice(m[0].length);
        if (m[1][0] === "`" && rest.includes("`")) return false;
        if (inFence && rest.trim() !== "") return false;
        return true;
    }
    return /^ {0,3}[`~]{0,2}$/.test(s);
}

const BLEED_ROLES = ["user", "ユーザー", "用户", "用戶"];

function bleedRoleLine(line: string, partial: boolean): boolean {
    if (!/^[uUユ用]/.test(line)) return false;
    const name = line.toLowerCase();
    return BLEED_ROLES.some(role => (partial && role.startsWith(name))
        || (name.startsWith(role) && /^[ \t]*\r?$/.test(line.slice(role.length))));
}

interface GoogleTurnBoundary {
    part: GooglePart;
    offset: number;
    confirmed: boolean;
}

// Scan visible prose before tag stripping. Keep the ORIGINAL part on which a
// potential role starts, even when later parts supply the confirming opener.
// null means mid-line (a part boundary cannot create a new line).
export function createGoogleTurnScanner(): (parts: GooglePart[]) => GoogleTurnBoundary | undefined {
    let fence: TurnBleedFence = { inFence: false, char: "", len: 0 };
    let tail: string | null = "";
    let boundary: GoogleTurnBoundary | undefined;
    return (parts) => {
        for (const part of parts) {
            if (!part || part.thought === true || part.functionCall || typeof part.text !== "string" || !part.text) continue;
            const prior = tail ?? "";
            const buf = prior + part.text;
            let pos = 0;
            if (tail === null) {
                pos = buf.indexOf("\n") + 1;
                if (pos === 0) continue;
            }
            for (;;) {
                const nl = buf.indexOf("\n", pos);
                const line = nl < 0 ? buf.slice(pos) : buf.slice(pos, nl);
                if (!fence.inFence && bleedRoleLine(line, nl < 0)) {
                    const status = nl < 0 ? "ambiguous" : bleedFollowerStatus(buf.slice(nl + 1).replace(/^[ \t\r\n]*/, ""));
                    if (status !== "no") {
                        if (!boundary || pos >= prior.length) {
                            let offset = pos - prior.length;
                            if (nl >= 0 && offset > 0) {
                                offset -= part.text[offset - 2] === "\r" ? 2 : 1;
                            }
                            boundary = { part, offset, confirmed: false };
                        }
                        if (status === "match") return { ...boundary, confirmed: true };
                        tail = buf.slice(pos);
                        break;
                    }
                }
                boundary = undefined;
                if (nl < 0) {
                    tail = bleedCouldBeFenceLine(line, fence.inFence) ? line : null;
                    break;
                }
                fence = bleedFenceDelimiter(line, fence) ?? fence;
                pos = nl + 1;
            }
        }
        return boundary;
    };
}

// KDD #10: discard a contaminated signed part as a unit. Only an unsigned
// part may contribute a prefix from inside the part itself.
export function googleTurnPrefix(parts: GooglePart[], { part, offset }: GoogleTurnBoundary): GooglePart[] {
    const safe = parts.slice(0, parts.indexOf(part));
    if (offset > 0 && !part.thoughtSignature && typeof part.text === "string") {
        const text = part.text.slice(0, offset);
        if (text.trim()) safe.push({ ...part, text });
    }
    return safe;
}

// Only undo the exact render-refs.ts prefix, and only when the remainder
// agrees byte-for-byte with the raw parts of this very same visible row.
const GOOGLE_RENDER_PREFIX = /^\x3cacp tokens="(?:\d+|\d+(?:\.\d)?K)" type="text"(?: time="\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")?\x3em\d{5,}\x3c\/acp\x3e\n/;

function googleModelTurn(rows: BiliMessage[]): BiliMessage[] {
    const prose: GooglePart[] = [];
    let canClip = true;
    for (const [i, row] of rows.entries()) {
        if (row.contentType === "reasoning") continue;
        const raw = row.rawGoogleParts as GooglePart[] | undefined;
        if (row.contentType !== "text" || row.imagePart || !Array.isArray(raw) || !raw.length
            || raw.some(p => !p || typeof p !== "object")) {
            canClip = false;
            continue;
        }
        const textParts = raw.filter(p => typeof p.text === "string" && !p.thought);
        const original = textParts.map(p => p.text).join("\n");
        const text = row.text ?? "";
        if (text !== original) {
            const prefix = GOOGLE_RENDER_PREFIX.exec(text);
            if (!prefix || text.slice(prefix[0].length) !== original) {
                canClip = false;
                continue;
            }
            if (textParts.some(p => p.thoughtSignature)) rows[i] = { ...row, text: original };
        }
        // Do not sever a call/result pair, a standalone signature anchor or
        // an opaque sidecar. Still restore signed prose on mixed turns.
        if (raw.length !== textParts.length || raw.some(p => Object.keys(p).some(k =>
            k !== "text" && k !== "thought" && k !== "thoughtSignature"))) canClip = false;
        if (canClip) prose.push(...textParts);
    }
    if (!canClip || !prose.length) return rows;
    const boundary = createGoogleTurnScanner()(prose);
    if (!boundary?.confirmed) return rows;
    const kept: BiliMessage[] = [];
    let cut = false;
    for (const row of rows) {
        if (row.contentType === "reasoning") {
            kept.push(row);
            continue;
        }
        if (cut) continue;
        const raw = row.rawGoogleParts as GooglePart[];
        if (!raw.includes(boundary.part)) {
            kept.push(row);
            continue;
        }
        cut = true;
        const safe = googleTurnPrefix(raw, boundary);
        if (safe.length) kept.push({ ...row, text: safe.map(p => p.text).join("\n"), rawGoogleParts: safe });
    }
    return kept;
}

// Mirror the codec's model runs on a temporary view only. Never reach into
// session history: a folded row is absent from this array by construction.
export function encodeGoogleContents(messages: BiliMessage[], model?: string) {
    const outbound: BiliMessage[] = [];
    let i = 0;
    while (i < messages.length) {
        if (messages[i].role !== "assistant") {
            outbound.push(messages[i++]);
            continue;
        }
        const start = i;
        while (messages[i]?.role === "assistant") i++;
        outbound.push(...googleModelTurn(messages.slice(start, i)));
    }
    return coreToGoogle(outbound, { model });
}

export const GOOGLE_TURN_STOP_NOTICE = "Response stopped because an unexpected turn boundary was detected.";

export function hasGoogleOutput(part: GooglePart): boolean {
    return !!part && part.thought !== true && ((typeof part.text === "string" && !!part.text.trim()) || !!part.functionCall
        || !!part.inlineData || !!part.fileData || !!part.executableCode || !!part.codeExecutionResult);
}

interface GoogleCandidate {
    index?: number;
    content?: { parts?: GooglePart[] };
    finishReason?: string;
}

export interface GoogleTurnFrame {
    outer: Record<string, unknown>;
    parsed: Record<string, unknown>;
    raw: string;
    changed: boolean;
    clipped?: Set<number>;
}

interface CandidateTurn {
    scan: ReturnType<typeof createGoogleTurnScanner>;
    start?: GoogleTurnFrame;
    boundary?: GoogleTurnBoundary;
    hasOutput: boolean;
    stopped: boolean;
    finished: boolean;
}

export function googleCandidateCount(body: unknown): number {
    const count = (body as { generationConfig?: { candidateCount?: number } } | undefined)?.generationConfig?.candidateCount;
    return count && Number.isInteger(count) && count > 0 ? count : 1;
}

// A single decision point for SSE, native arrays and JSON. Keep the original
// frame until every candidate in it is decided. Once a role is confirmed,
// remove only that candidate's suffix, including intervening non-text parts.
export function createGoogleTurnGuard(candidateCount = 1) {
    const turns = new Map<number, CandidateTurn>();
    const held: GoogleTurnFrame[] = [];
    const clipped = new Set<number>();
    function drain(): GoogleTurnFrame[] {
        const ready: GoogleTurnFrame[] = [];
        let consumed = 0;
        for (const frame of held) {
            const candidates = frame.parsed?.candidates as GoogleCandidate[] | undefined;
            if (Array.isArray(candidates)) {
                const turnAt = (c: GoogleCandidate, i: number) => turns.get(c?.index ?? i)!;
                if (candidates.some((c, i) => {
                    const turn = turnAt(c, i);
                    return turn.start === frame && !turn.boundary?.confirmed;
                })) break;
                let keep: GoogleCandidate[] | undefined;
                for (const [i, candidate] of candidates.entries()) {
                    const turn = turnAt(candidate, i);
                    if (turn.stopped) {
                        keep ??= candidates.slice(0, i);
                        frame.changed = true;
                        continue;
                    }
                    const content = candidate?.content;
                    if (content && Array.isArray(content.parts)) {
                        if (turn.start === frame && turn.boundary?.confirmed) {
                            content.parts = googleTurnPrefix(content.parts, turn.boundary);
                            candidate.finishReason = "STOP";
                            frame.changed = true;
                            (frame.clipped ??= new Set()).add(candidate.index ?? i);
                            turn.stopped = true;
                            turn.start = turn.boundary = undefined;
                        }
                    }
                    // A candidate without an explicit index was identified
                    // by its position. Preserve that index after a removal.
                    if (keep) keep.push(candidate && candidate.index === undefined ? { ...candidate, index: i } : candidate);
                }
                if (keep) frame.parsed.candidates = keep;
                if (keep?.length === 0 && !frame.parsed.usageMetadata) {
                    consumed++;
                    continue;
                }
            }
            ready.push(frame);
            consumed++;
        }
        held.splice(0, consumed);
        return ready;
    }
    return {
        push(outer: Record<string, unknown>, raw = ""): GoogleTurnFrame[] {
            const parsed = googleResponseBody(outer);
            const frame = { outer, parsed, raw, changed: false };
            held.push(frame);
            const candidates = parsed?.candidates as GoogleCandidate[] | undefined;
            if (Array.isArray(candidates)) {
                for (const [i, candidate] of candidates.entries()) {
                    const index = candidate?.index ?? i;
                    let turn = turns.get(index);
                    if (!turn) {
                        turn = { scan: createGoogleTurnScanner(), hasOutput: false, stopped: false, finished: false };
                        turns.set(index, turn);
                    }
                    if (turn.stopped || turn.boundary?.confirmed) continue;
                    const parts = candidate?.content?.parts;
                    const boundary = turn.scan(Array.isArray(parts) ? parts : []);
                    turn.finished = !!candidate?.finishReason;
                    if (!boundary || (turn.finished && !boundary.confirmed)) {
                        turn.start = turn.boundary = undefined;
                        continue;
                    }
                    if (turn.boundary?.part !== boundary.part) turn.start = frame;
                    turn.boundary = boundary;
                    if (boundary.confirmed) {
                        clipped.add(index);
                        // The confirming frame might be discarded in full.
                        if (turns.size === 1 && candidates.length === 1 && turn.start && turn.start !== frame && parsed.usageMetadata) {
                            turn.start.parsed.usageMetadata = parsed.usageMetadata;
                            delete parsed.usageMetadata;
                        }
                    }
                }
            }
            return drain();
        },
        flush(): GoogleTurnFrame[] {
            for (const turn of turns.values()) {
                if (!turn.boundary?.confirmed) turn.start = undefined;
            }
            return drain();
        },
        // Count what survived tag filtering. A stripped echo preceding a
        // quarantined signed part still needs a visible stop notice.
        recordOutput(frame: GoogleTurnFrame, clean = frame.parsed): boolean {
            const candidates = clean?.candidates as GoogleCandidate[] | undefined;
            if (!Array.isArray(candidates)) return false;
            let primaryNotice = false;
            for (const [i, candidate] of candidates.entries()) {
                const parts = candidate?.content?.parts;
                if (!Array.isArray(parts)) continue;
                const index = candidate.index ?? i;
                const turn = turns.get(index)!;
                turn.hasOutput ||= parts.some(hasGoogleOutput);
                if (!turn.hasOutput && frame.clipped?.has(index)) {
                    parts.push({ text: GOOGLE_TURN_STOP_NOTICE });
                    if (index === 0) primaryNotice = true;
                }
            }
            return primaryNotice;
        },
        clipped,
        get complete() {
            return clipped.size > 0 && turns.size >= candidateCount && turns.has(0)
                && Array.from(turns.values()).every(turn => turn.stopped || turn.finished);
        },
    };
}

// JSON tools, witnesses and handoff all inspect this same parsed object.
export function guardGoogleJson(body: unknown, strip?: (frame: Record<string, unknown>) => void): ReadonlySet<number> {
    const guard = createGoogleTurnGuard();
    if (!body || typeof body !== "object") return guard.clipped;
    const frames = Array.isArray(body) ? body : [body];
    let write = 0;
    const emit = (frame: GoogleTurnFrame) => {
        strip?.(frame.parsed);
        guard.recordOutput(frame);
        frames[write++] = frame.outer;
    };
    for (const outer of frames) guard.push(outer).forEach(emit);
    guard.flush().forEach(emit);
    frames.length = write;
    return guard.clipped;
}

// Handoff stores one model reply. Native array elements are deltas, and
// candidate zero can be anywhere in each element's candidates array.
export function googleHandoffJson(frames: Record<string, unknown>[]): Record<string, unknown> {
    if (frames.some(frame => frame?.error)) return { error: true };
    const parts = frames.flatMap(frame => {
        const candidates = frame?.candidates as GoogleCandidate[] | undefined;
        if (!Array.isArray(candidates)) return [];
        return candidates.find((c, i) => (c?.index ?? i) === 0)?.content?.parts ?? [];
    });
    return { candidates: [{ content: { role: "model", parts } }] };
}

async function* guardedGoogleChunks(stream: ReadableStream<Uint8Array>, candidateCount?: number): AsyncGenerator<GoogleTurnFrame> {
    const guard = createGoogleTurnGuard(candidateCount);
    for await (const { frame, json } of iterGoogleChunks(stream)) {
        let outer: Record<string, unknown>;
        try {
            outer = JSON.parse(json) as Record<string, unknown>;
        } catch {
            continue;
        }
        if (!outer || typeof outer !== "object") continue;
        for (const ready of guard.push(outer, frame)) {
            guard.recordOutput(ready);
            yield ready;
        }
        if (guard.complete) break;
    }
    for (const ready of guard.flush()) {
        guard.recordOutput(ready);
        yield ready;
    }
    if (guard.complete) void stream.cancel().catch(() => {});
}

export function createGoogleAdapter(
    requestBody: Record<string, unknown>,
    clientSystem?: string,
    absorbName?: string,
    model?: string,
    notes?: string[],
): CompressLoopAdapter {
    // Gemini carries the model in the URL path, not the body, so the server
    // hands it in; the body lookup only covers hand-built requests.
    const modelVersion = model ?? (typeof requestBody.model === "string" ? requestBody.model : undefined);

    const buildChunk = (
        parts: GooglePart[],
        extra: { candidate?: Record<string, unknown>; top?: Record<string, unknown> } = {},
    ): Buffer =>
        sseFrame({
            ...(modelVersion ? { modelVersion } : {}),
            candidates: [{ content: { role: "model", parts }, index: 0, ...(extra.candidate ?? {}) }],
            ...(extra.top ?? {}),
        });

    const buildToolArgs = (args: string): unknown => {
        if (args.length === 0) return {};
        try {
            const parsed: unknown = JSON.parse(args);
            return parsed === null || typeof parsed !== "object" ? {} : parsed;
        } catch {
            loggerLog("warn", "[google-adapter] tool-call arguments were not valid JSON; emitting an empty args object");
            return {};
        }
    };

    return {
        buildRequest(coreMessages, systemPrompt, body) {
            const contents = encodeGoogleContents(coreMessages, modelVersion);
            if (notes && notes.length > 0) {
                for (const text of notes) contents.push({ role: "user", parts: [{ text }] });
            }
            const rebuilt: Record<string, unknown> = { ...body, contents };
            // The model lives in the URL path, `alt=sse` in the query, and the
            // output cap in generationConfig.maxOutputTokens — a body carrying
            // any of these keys is rejected upstream.
            delete rebuilt.model;
            delete rebuilt.stream;
            delete rebuilt.max_tokens;
            const parts = [clientSystem, systemPrompt]
                .filter((p): p is string => typeof p === "string" && p.length > 0)
                .map((text) => ({ text }));
            if (parts.length > 0) rebuilt.systemInstruction = { parts };
            return rebuilt;
        },

        async *parseStream(upstream, _round) {
            const pending = new Map<number, FunctionCallBuffer>();
            const pendingFrames: { raw: Buffer; parsed: Record<string, unknown>; callIndexes: number[] }[] = [];
            // #206/#717: strip model-imitated render tags and forged ACP
            // confirmation markers from prose parts; filters may hold back a
            // short tail, flushed on finish (and at stream end).
            // #1960: there is deliberately NO filter instance for thought parts —
            // thought text is signed (thoughtSignature is verified byte-for-byte
            // on replay, the same fatality class as Anthropic thinking), so any
            // filtering of the forwarded or accumulated bytes desynchronizes
            // text from signature and bricks the session. Thought echoes are
            // forwarded verbatim; cosmetic leaks inside a thought pane are
            // accepted (#1960 verdict).
            // m00885: whole-field absorb-emission drop is armed only when this
            // request instructed the model about absorb (server-side provenance
            // — the absorb section exists on this request's wire iff absorbName
            // was resolved for it).
            const absorbArmedLocal = absorbName !== undefined;
            // m00885: the shipped request text lets the filter keep an
            // emission-shaped span the user asked to be output verbatim.
            const requestText = JSON.stringify(requestBody);
            const makeFilter = () => composeStreamFilters(
                composeStreamFilters(
                    createTagEchoFilter((snippet, duringDrain) => {
                        const what = duringDrain === true ? "held head dropped during drain" : "stripped model-emitted render tag";
                        loggerLog("warn", `[tag-echo] ${what}: ${snippet.slice(0, 80).replace(/\n/g, " ")}`);
                    }, (snippet) => {
                        // #2190: residue audit — log-only, see plugin.ts twins.
                        loggerLog("warn", `[tag-echo] filter released echo-residue-shaped bytes (#2190): ${snippet.slice(0, 80).replace(/\n/g, " ")}`);
                    }, absorbArmedLocal, requestText),
                    createMarkerLineFilter((snippet) => {
                        loggerLog("warn", `[marker-echo] stripped model-emitted ACP confirmation marker: ${snippet.slice(0, 80).replace(/\n/g, " ")}`);
                    }),
                ),
                createBiliArtifactFilter((snippet) => {
                    loggerLog("warn", `[bili-artifact] stripped model-emitted internal artifact: ${snippet.slice(0, 80).replace(/\n/g, " ")}`);
                }),
            );
            const tagFilter = makeFilter();
            let sawOutput = false;
            const flushFilter = function* (): Generator<ParsedStreamEvent> {
                const tail = tagFilter.flush();
                if (tail.length > 0) {
                    sawOutput ||= tail.trim().length > 0;
                    yield { kind: "text", delta: tail, raw: buildChunk([{ text: tail }]) } as ParsedStreamEvent;
                }
            };
            let callIndex = 0;
            let sawReasoning = false;
            let toolCallsEmitted = 0;
            let degenerateWarned = false;
            let lastUsage: { inputTokens?: number; outputTokens?: number; cachedTokens?: number } | null = null;
            let usageEmitted = false;
            let sawDone = false;
            let sawRealToolCall = false;
            const maybeWarnDegenerate = (reason: string | undefined) => {
                if (degenerateWarned) return;
                // #1881: the gate reads the TEXT channel only — thought
                // presence reaches it via sawReasoning, and counting thought
                // chars as visible output would silence a tag-echo-only turn.
                const msg = degenerateTurnWarning({
                    reason,
                    terminalReason: "STOP",
                    toolCalls: toolCallsEmitted,
                    text: tagFilter.stats(),
                    sawThinking: sawReasoning,
                    wire: "google",
                });
                if (msg) {
                    degenerateWarned = true;
                    loggerLog("warn", msg);
                }
            };
            // #2405(c): per-response strip total — see plugin.ts twin. n==1 is
            // covered by its one-shot detail line, so stay silent there.
            let stripSummarized = false;
            const maybeSummarizeStrips = () => {
                if (stripSummarized) return;
                stripSummarized = true;
                const total = tagFilter.stats().dropCount;
                if (total > 1) loggerLog("warn", `[tag-echo] stripped ${total} occurrence(s) total in this response`);
            };
            const usageEvent = (): ParsedStreamEvent => ({ kind: "usage", ...(lastUsage ?? {}) }) as ParsedStreamEvent;
            const flushPendingAsStructured = function* (): Generator<ParsedStreamEvent> {
                for (const [, tc] of pending) {
                    if (tc.name.length > 0 || tc.id.length > 0) {
                        toolCallsEmitted++;
                        yield {
                            kind: "tool_call",
                            name: tc.name,
                            callId: tc.id,
                            arguments: tc.args,
                            ...(tc.signature ? { signature: tc.signature } : {}),
                        } as ParsedStreamEvent;
                    }
                }
                pending.clear();
            };
            // #1881: a call chunk's non-call parts. Such a chunk was withheld from
            // immediate forwarding on the assumption it would be replayed whole
            // at settle; when settle decides nothing replays, the prose still
            // has to reach the client (master lost even UNEDITED sibling text
            // in all-proxy chunks through this same path). #3158: standalone
            // thoughtSignature parts count too — a resynthesized chunk must not
            // strip them either. Opaque output (media/code/results) also belongs
            // to the complete frame and must survive proxy-call removal.
            const nonCallPartsOf = (obj: Record<string, unknown>): GooglePart[] => {
                const cands = obj.candidates as Array<Record<string, unknown>> | undefined;
                const ps = (cands?.[0]?.content as { parts?: GooglePart[] } | undefined)?.parts;
                if (!Array.isArray(ps)) return [];
                return ps.filter((p): p is GooglePart => !!p && typeof p === "object" && p.functionCall === undefined
                    && (typeof p.text !== "string" || p.text.length > 0 || p.thought === true
                        || (typeof p.thoughtSignature === "string" && p.thoughtSignature.length > 0)));
            };
            const replayPendingFrames = function* (
                realIndexes: Set<number>,
                promoteSig?: { callIndex: number; signature: string },
            ): Generator<ParsedStreamEvent> {
                for (const { raw, parsed, callIndexes } of pendingFrames) {
                    const filtered = filterRealCallChunk(parsed, realIndexes, callIndexes, promoteSig);
                    if (filtered === "keep") {
                        yield { kind: "meta", chunk: raw };
                    } else if (filtered !== null) {
                        yield { kind: "meta", chunk: sseFrame(filtered) };
                    } else {
                        // #1881: retain cleaned siblings of stripped calls.
                        const parts = nonCallPartsOf(parsed);
                        if (parts.length) yield { kind: "meta", chunk: sseFrame(cloneChunk(parsed, { parts, dropFinishReason: true })) };
                    }
                }
                pendingFrames.length = 0;
            };
            // Decide proxy-vs-real from the buffered calls and emit events: real
            // calls → raw part replay (verbatim parts, original signatures/ids)
            // + passthrough-flagged structured events so the loop counts them;
            // proxy calls → structured events (executed server-side).
            const settleToolCalls = function* (): Generator<ParsedStreamEvent> {
                const realIndexes = new Set<number>();
                for (const [idx, tc] of pending) {
                    // absorb joins PROXY_TOOL_SET dynamically: its name is
                    // configurable per session, and misclassifying it as real
                    // would raw-replay its part to the client.
                    if (tc.name.length > 0 && !PROXY_TOOL_SET.has(tc.name) && tc.name !== absorbName) realIndexes.add(idx);
                }
                sawRealToolCall = realIndexes.size > 0;
                if (!sawRealToolCall) {
                    yield* flushPendingAsStructured();
                    yield* replayPendingFrames(realIndexes);
                    return;
                }
                // Gemini attaches thoughtSignature only to the FIRST functionCall
                // part in a parallel-call turn. When a stripped proxy call (e.g.
                // compress) led the turn and carried that signature, the first
                // surviving real functionCall part becomes the turn's leading call
                // on client replay and must inherit the signature or Gemini 3/4
                // rejects the next turn with 400 INVALID_ARGUMENT (missing
                // thought_signature).
                let firstRealIdx: number | undefined;
                let firstProxySig = "";
                for (const [idx, tc] of pending) {
                    if (realIndexes.has(idx)) {
                        if (firstRealIdx === undefined && tc.name.length > 0) firstRealIdx = idx;
                    } else if (firstProxySig.length === 0 && tc.signature.length > 0) {
                        firstProxySig = tc.signature;
                    }
                }
                const firstRealTc = firstRealIdx !== undefined ? pending.get(firstRealIdx) : undefined;
                const promoteSig =
                    firstRealIdx !== undefined && firstRealTc && firstRealTc.signature.length === 0 && firstProxySig.length > 0
                        ? { callIndex: firstRealIdx, signature: firstProxySig }
                        : undefined;
                for (const [idx, tc] of pending) {
                    if (realIndexes.has(idx) && tc.name.length > 0) {
                        toolCallsEmitted++;
                        const sig = tc.signature || (promoteSig?.callIndex === idx ? promoteSig.signature : "");
                        yield {
                            kind: "tool_call",
                            name: tc.name,
                            callId: tc.id,
                            arguments: tc.args,
                            passthrough: true,
                            ...(sig ? { signature: sig } : {}),
                        } as ParsedStreamEvent;
                    }
                }
                yield* replayPendingFrames(realIndexes, promoteSig);
                for (const [idx, tc] of pending) {
                    if (!realIndexes.has(idx) && tc.name.length > 0) {
                        toolCallsEmitted++;
                        yield {
                            kind: "tool_call",
                            name: tc.name,
                            callId: tc.id,
                            arguments: tc.args,
                            ...(tc.signature ? { signature: tc.signature } : {}),
                        } as ParsedStreamEvent;
                    }
                }
                pending.clear();
            };

            interface CandidateFrame {
                parsed: Record<string, unknown>;
                rawBuf: Buffer;
                parts: GooglePart[];
                finishReason?: string;
            }
            const emitFrame = function* ({ parsed, rawBuf, parts, finishReason }: CandidateFrame, clipped = false): Generator<ParsedStreamEvent> {
                const callIndexes: number[] = [];
                // Whether THIS chunk carries a functionCall part anywhere, not
                // only before the part being forwarded: a chunk that will be
                // replayed whole at settle must not also hand the client its
                // text or reasoning now, and its sibling call parts must not
                // ride along in an edited copy (a proxy call would leak there
                // even when settle drops the chunk).
                const hasCallPart = parts.some((p) => p && typeof p === "object" && p.functionCall !== undefined);
                const partEvents: Array<Extract<ParsedStreamEvent, { kind: "text" | "reasoning" | "standalone_signature" }>> = [];
                // #1881: cleaned copies of the prose parts this chunk carried.
                // When a call chunk's sibling prose was filtered, the settle-time
                // replay must carry the CLEANED bytes (the stored entry is
                // rebuilt from this), and the filtered part is NOT forwarded
                // ahead of settle (no double-send, no original-bytes leak).
                let editedParts: GooglePart[] | null = clipped ? parts : null;
                for (let i = 0; i < parts.length; i++) {
                    const part = parts[i];
                    if (!part || typeof part !== "object") continue;
                    const fc = part.functionCall as { name?: unknown; args?: unknown; id?: unknown } | undefined;
                    if (fc) {
                        const idx = callIndex++;
                        callIndexes.push(idx);
                        pending.set(idx, {
                            index: idx,
                            id: typeof fc.id === "string" ? fc.id : "",
                            name: typeof fc.name === "string" ? fc.name : "",
                            args: typeof fc.args === "string" ? fc.args : JSON.stringify(fc.args ?? {}),
                            signature: typeof part.thoughtSignature === "string" ? part.thoughtSignature : "",
                        });
                        continue;
                    }
                    const signature = typeof part.thoughtSignature === "string" ? part.thoughtSignature : "";
                    if (typeof part.text !== "string" || part.text.length === 0) {
                        // #3158: keep the signature at its original position on
                        // re-request, even if its frame awaits call settlement.
                        if (signature) partEvents.push({ kind: "standalone_signature", signature });
                        continue;
                    }
                    if (part.thought === true) {
                        sawReasoning = true;
                        // #1960: thought parts replay VERBATIM — never filtered
                        // (thoughtSignature is verified byte-for-byte; see the
                        // makeFilter note above).
                        partEvents.push({
                            kind: "reasoning",
                            delta: part.text,
                            rawHandled: true,
                            ...(signature ? { signature, blockEnd: true } : {}),
                        });
                        continue;
                    }
                    // A signature may belong to ordinary text, without thought:true.
                    // Preserve its bytes and part boundary on both replay paths.
                    const clean = signature ? part.text : tagFilter.push(part.text);
                    if (clean !== part.text) {
                        editedParts ??= [...parts];
                        editedParts[i] = { ...part, text: clean };
                    }
                    if (clean.length === 0) continue;
                    partEvents.push({ kind: "text", delta: clean, rawHandled: true, ...(signature ? { rawGooglePart: part } : {}) });
                }
                // Decide wire output only after every prose sibling has been
                // cleaned. Each complete frame belongs to one event, regardless
                // of how many structured deltas it supplies to the loop.
                const storedParsed = editedParts || finishReason
                    ? cloneChunk(parsed, { ...(editedParts ? { parts: editedParts } : {}), dropFinishReason: true })
                    : parsed;
                if (clipped) delete storedParsed.usageMetadata;
                sawOutput ||= (editedParts ?? parts).some(hasGoogleOutput);
                const hasNonCallOutput = !hasCallPart && nonCallPartsOf(storedParsed).length > 0;
                if (callIndexes.length || (pending.size && hasNonCallOutput)) {
                    // Later output cannot overtake signed parts in an unsettled
                    // call frame. Replay its wire bytes in the same queue.
                    const raw = storedParsed === parsed ? rawBuf : sseFrame(storedParsed);
                    pendingFrames.push({ raw, parsed: storedParsed, callIndexes });
                } else if (hasNonCallOutput) {
                    const raw = storedParsed === parsed ? rawBuf : sseFrame(storedParsed);
                    // A frame carrying prose is visible for the loop's retry
                    // gate even when its first part is a signed thought.
                    const carrier = partEvents.find(event => event.kind === "text") ?? partEvents.find(event => event.kind === "reasoning");
                    if (carrier) carrier.raw = raw;
                    else {
                        if (partEvents.length > 0) yield* flushFilter();
                        yield { kind: "meta", chunk: raw };
                    }
                }
                yield* partEvents;
                if (!clipped && callIndexes.length === 0 && !finishReason && parts.length === 0) {
                    yield { kind: "meta", chunk: rawBuf, firstRoundOnly: true } as ParsedStreamEvent;
                }
            };

            const flushIncomplete = function* (): Generator<ParsedStreamEvent> {
                if (pendingFrames.length) yield* replayPendingFrames(new Set());
                yield* flushFilter();
            };
            let turnBled = false;
            for await (const frame of guardedGoogleChunks(upstream, googleCandidateCount(requestBody))) {
                let parsed = frame.parsed;
                const usageMetadata = parsed.usageMetadata as Record<string, unknown> | undefined;
                if (usageMetadata) lastUsage = readUsageMetadata(usageMetadata);
                const candidates = parsed.candidates as Array<Record<string, unknown>> | undefined;
                let candidate = candidates?.[0];
                // Only candidate zero drives execution and re-request. Other
                // indices have independent terminals and stay on the wire.
                if (Array.isArray(candidates) && (candidates.length > 1 || candidate?.index)) {
                    candidate = candidates.find((c, i) => (c?.index ?? i) === 0);
                    if (!candidate) {
                        const alternate = { ...parsed };
                        delete alternate.usageMetadata;
                        yield { kind: "meta", chunk: sseFrame(alternate) };
                        continue;
                    }
                    const others: Record<string, unknown> = {
                        ...parsed,
                        candidates: candidates.flatMap((c, i) => c === candidate ? [] : [c && c.index === undefined ? { ...c, index: i } : c]),
                    };
                    delete others.usageMetadata;
                    yield { kind: "meta", chunk: sseFrame(others) };
                    parsed = { ...parsed, candidates: [candidate] };
                }
                const rawBuf = frame.changed || parsed !== frame.outer ? sseFrame(parsed) : Buffer.from(`${frame.raw}\n\n`, "utf8");
                const content = candidate?.content as { parts?: GooglePart[] } | undefined;
                const parts = Array.isArray(content?.parts) ? content.parts : [];
                const finishReason = typeof candidate?.finishReason === "string" ? candidate.finishReason : undefined;
                const feedback = parsed.promptFeedback as { blockReason?: unknown } | undefined;
                const blockReason = typeof feedback?.blockReason === "string" ? feedback.blockReason : undefined;
                const streamError = parsed.error;
                if (streamError !== undefined && streamError !== null) {
                    yield* flushIncomplete();
                    if (lastUsage && !usageEmitted) {
                        usageEmitted = true;
                        yield usageEvent();
                    }
                    let message: string;
                    if (typeof streamError === "object") {
                        const error = streamError as Record<string, unknown>;
                        const detail = typeof error.message === "string" ? error.message : JSON.stringify(streamError);
                        const status = typeof error.status === "string" ? error.status : undefined;
                        const code = typeof error.code === "number" || typeof error.code === "string" ? String(error.code) : undefined;
                        const prefix = [status, code ? `(${code})` : undefined].filter(Boolean).join(" ");
                        message = prefix ? `${prefix}: ${detail}` : detail;
                    } else {
                        message = String(streamError);
                    }
                    yield { kind: "error", message } as ParsedStreamEvent;
                    return;
                }

                // A prompt the safety filter refused up front carries no
                // candidate at all; the client needs the reason as a terminal.
                if (blockReason && !candidate && !sawDone) {
                    yield* flushIncomplete();
                    sawDone = true;
                    yield { kind: "meta", chunk: rawBuf } as ParsedStreamEvent;
                    yield { kind: "done", finishReason: blockReason } as ParsedStreamEvent;
                    continue;
                }
                if (!candidate) {
                    if (usageMetadata && !usageEmitted) {
                        usageEmitted = true;
                        yield usageEvent();
                    } else if (!usageMetadata) {
                        yield { kind: "meta", chunk: rawBuf, firstRoundOnly: true } as ParsedStreamEvent;
                    }
                    continue;
                }

                const current = { parsed, rawBuf, parts, finishReason };
                if (frame.clipped?.has(0)) {
                    if (parts.length) yield* emitFrame(current, true);
                    turnBled = true;
                    continue;
                }
                yield* emitFrame(current);

                if (finishReason && !sawDone) {
                    yield* flushFilter();
                    yield* settleToolCalls();
                    if (lastUsage && !usageEmitted) {
                        usageEmitted = true;
                        yield usageEvent();
                    }
                    sawDone = true;
                    maybeWarnDegenerate(finishReason);
                    maybeSummarizeStrips();
                    const truncated = finishReason === "MAX_TOKENS";
                    if (sawRealToolCall) {
                        // A finish chunk that also carried the functionCall was
                        // already replayed by settleToolCalls; re-sending it
                        // verbatim would duplicate the call on the wire.
                        // #1881: settle already delivered this chunk's parts in
                        // every classification ("keep" replays the stored/cleaned
                        // json, a filtered rewrite keeps the non-call parts, and
                        // a dropped proxy-only chunk delivers its withheld prose),
                        // so the stub carries NO parts — resending them duplicates
                        // the prose on the wire.
                        const finishChunk = parts.length > 0 ? sseFrame(cloneChunk(parsed, { parts: [] })) : rawBuf;
                        yield { kind: "meta", chunk: finishChunk } as ParsedStreamEvent;
                        yield { kind: "done", finishReason, suppressCompletion: true, ...(truncated ? { truncated: true } : {}) } as ParsedStreamEvent;
                    } else {
                        yield { kind: "done", finishReason, ...(truncated ? { truncated: true } : {}) } as ParsedStreamEvent;
                    }
                }
            }

            if (turnBled && !sawDone) {
                yield* flushFilter();
                yield* settleToolCalls();
                if (!sawOutput) {
                    yield { kind: "text", delta: GOOGLE_TURN_STOP_NOTICE, raw: buildChunk([{ text: GOOGLE_TURN_STOP_NOTICE }]) };
                }
                if (lastUsage && !usageEmitted) {
                    usageEmitted = true;
                    yield usageEvent();
                }
                sawDone = true;
                maybeSummarizeStrips();
                loggerLog("warn", "[tag-echo] turn-bleed: truncated response at hallucinated user turn");
                yield { kind: "done", finishReason: "STOP" } as ParsedStreamEvent;
            }
            // A stream that died mid-flight still has to hand the client the
            // usage it reported, and a held-back filter tail must not be lost.
            yield* flushIncomplete();
            if (!sawDone && lastUsage && !usageEmitted) {
                usageEmitted = true;
                yield usageEvent();
            }
        },

        emitText(delta) {
            return buildChunk([{ text: delta }]);
        },

        emitReasoning(delta) {
            return buildChunk([{ text: delta, thought: true }]);
        },

        emitToolCall(call: ToolCallEmit) {
            return buildChunk([{
                functionCall: {
                    name: call.name,
                    args: buildToolArgs(call.arguments),
                    ...(call.callId ? { id: call.callId } : {}),
                },
                ...(call.signature ? { thoughtSignature: call.signature } : {}),
            }]);
        },

        emitMarker(toolName, result) {
            return buildChunk([{ text: buildVisibilityMarker(toolName, result) }]);
        },

        emitCompletion(opts?: EmitCompletionOpts) {
            const usage = opts?.usage
                ? {
                      usageMetadata: {
                          promptTokenCount: opts.usage.inputTokens ?? 0,
                          candidatesTokenCount: opts.usage.outputTokens ?? 0,
                          totalTokenCount: (opts.usage.inputTokens ?? 0) + (opts.usage.outputTokens ?? 0),
                          ...(typeof opts.usage.cachedTokens === "number"
                              ? { cachedContentTokenCount: opts.usage.cachedTokens }
                              : {}),
                      },
                  }
                : {};
            return buildChunk([], { candidate: { finishReason: googleFinishReason(opts?.finishReason) }, top: usage });
        },

        emitError(message) {
            return sseFrame({ error: { code: 500, message, status: "INTERNAL" } });
        },
    };
}
