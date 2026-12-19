import { baseIdOf, summaryMessageId, type CompressionBlock, type CompressionState } from "acp-kernel";
import type { BiliMessage, GoogleContent } from "acp-kernel/wire";
import type { SessionStore } from "../persist.js";

const MAX_MESSAGES = 65_536;
const MAX_BATCHES = 8;
const MAX_CALLS = 16;
const MAX_BYTES = 256 * 1024;

type Snapshot = Pick<SessionStore, "unifiedMessageIdRows" | "unifiedTailSeqs" | "unifiedMessageContentByIds">;
type Batch = { rows: BiliMessage[]; claims: ReturnType<Coverage>[] };

export interface GoogleSignedReplay {
    base: BiliMessage[];
    apply(view: BiliMessage[], state: CompressionState): BiliMessage[];
}

type Coverage = (row: BiliMessage) => string | null | undefined;

function coversStamp({ startSeq, endSeq }: CompressionBlock, seq: number): boolean {
    return Number.isInteger(seq) && typeof startSeq === "number" && typeof endSeq === "number"
        && startSeq >= 0 && startSeq <= seq && seq <= endSeq;
}

function coverage(state: CompressionState): Coverage | undefined {
    // Mirror prune's union of base ids and stamped intervals. null is a veto,
    // undefined is uncovered. Two projections of the same owner agree.
    const owners = new Map<string, string | null>();
    const intervals: { block: CompressionBlock; owner: string | null }[] = [];
    let remaining = MAX_MESSAGES - state.blocks.length - (state.absorbed?.length ?? 0);
    if (remaining < 0) return;
    for (const block of state.blocks) {
        if (!block.active) continue;
        remaining -= block.effectiveMessageIds.length;
        if (remaining < 0) return;
        const owner = block.retired || block.expanded ? null : block.blockId;
        for (const id of block.effectiveMessageIds) {
            const base = baseIdOf(id);
            owners.set(base, owners.has(base) && owners.get(base) !== owner ? null : owner);
        }
        if (block.startSeq !== undefined) intervals.push({ block, owner });
    }
    for (const record of state.absorbed ?? []) {
        if (record.callMessageId) owners.set(baseIdOf(record.callMessageId), null);
        if (record.resultMessageId) owners.set(baseIdOf(record.resultMessageId), null);
    }
    return ({ id, ledgerSeq }) => {
        let found = owners.get(baseIdOf(id));
        if (ledgerSeq === undefined) return found;
        for (const { block, owner } of intervals) {
            if (!coversStamp(block, ledgerSeq)) continue;
            if (found !== undefined && found !== owner) return null;
            found = owner;
        }
        return found;
    };
}

function splitMatches(owners: Coverage, { rows, claims }: Batch): boolean {
    return rows.every((m, i) => owners(m) === claims[i]);
}

function sameRow(a: BiliMessage, b: BiliMessage): boolean {
    return a.id === b.id && a.role === b.role && a.contentType === b.contentType && a.wireIndex === b.wireIndex
        && a.toolName === b.toolName && a.toolCallId === b.toolCallId && a.googleThoughtSignature === b.googleThoughtSignature
        && a.text === b.text && (a.rawGoogleParts === b.rawGoogleParts || JSON.stringify(a.rawGoogleParts) === JSON.stringify(b.rawGoogleParts));
}

// Match the entire ordered projection, including negative evidence: neither
// missing calls nor their results may occur elsewhere under the same ids.
function locate(view: BiliMessage[], rows: BiliMessage[], expected = rows, current?: CompressionState): number {
    const n = rows.length / 2;
    const ids = new Set(rows.map(m => baseIdOf(m.id)));
    const calls = new Set(rows.map(m => m.toolCallId));
    if (ids.size !== rows.length || calls.size !== n) return -1;
    let start = -1;
    let seen = 0;
    for (let i = 0; i < view.length; i++) {
        const m = view[i];
        if (!ids.has(baseIdOf(m.id)) && !(m.toolCallId && calls.has(m.toolCallId))
            && m.wireIndex !== rows[0].wireIndex && m.wireIndex !== rows[n].wireIndex) continue;
        if (start === -1) start = i;
        const original = expected[seen];
        if (i !== start + seen || !original || m.ledgerSeq !== original.ledgerSeq) return -1;
        seen++;
        if (sameRow(m, original)) continue;
        // Emergency truncation clips the display text. Google still sends the
        // original raw functionResponse, which must match byte for byte.
        if (!current || m.contentType !== "tool-result" || m.text === original.text || m.rawGoogleParts?.length !== 1) return -1;
        const ref = current.messageRefs.byRaw[m.id];
        if (!ref || !current.emergencyTruncateLatch?.some(e => e.ref === ref && e.text === m.text)
            || !sameRow({ ...m, text: original.text }, original)) return -1;
    }
    if (seen !== expected.length || view[start - 1]?.role === "assistant" || view[start + seen]?.role === "tool") return -1;
    return start;
}

// A rendered snapshot omits covered rows. Require the same live, unique,
// contiguous rows in its transcript BEFORE this request can update the store.
function verifySnapshot(store: Snapshot, sessionId: string, batches: Batch[], rendered?: BiliMessage[]): boolean {
    const tail = store.unifiedTailSeqs(sessionId);
    if (!tail || tail.length > MAX_MESSAGES || new Set(tail).size !== tail.length) return false;
    const ids = batches.flatMap(b => b.rows.map(m => m.id));
    const wanted = new Set(ids);
    const seqs = new Map<string, number>();
    const live = store.unifiedMessageIdRows(sessionId);
    if (!live || live.length > MAX_MESSAGES) return false;
    for (const { seq, msgId } of live) {
        if (!wanted.has(msgId)) continue;
        if (!Number.isSafeInteger(seq) || seq < 0 || seqs.has(msgId)) return false;
        seqs.set(msgId, seq);
    }
    if (seqs.size !== ids.length) return false;
    // The render stamps seq + 1. Never bridge a server prefix to an unstamped client tail.
    if (rendered?.some(m => wanted.has(m.id) && m.ledgerSeq !== seqs.get(m.id)! + 1)) return false;
    for (const batch of batches) {
        const { rows } = batch;
        const start = tail.indexOf(seqs.get(rows[0].id)!);
        if (start < 0 || rows.some((m, i) => tail[start + i] !== seqs.get(m.id)
            || (m.ledgerSeq !== undefined && m.ledgerSeq !== seqs.get(m.id)! + 1))) return false;
        batch.rows = rows.map(m => ({ ...m, ledgerSeq: seqs.get(m.id)! + 1 }));
    }
    const stored = store.unifiedMessageContentByIds(sessionId, ids);
    if (stored?.length !== ids.length) return false;
    const byId = new Map(stored.map(r => [r.msgId, r]));
    let remaining = MAX_BYTES * 3; // stored cores carry both raw parts and their flattened text
    return batches.every(b => b.rows.every(m => {
        const row = byId.get(m.id);
        if (!row || row.role !== m.role || row.kind !== m.contentType) return false;
        remaining -= row.content.length;
        return remaining >= 0 && sameRow(m, JSON.parse(row.content));
    }));
}

function originalBatch(contents: GoogleContent[], source: BiliMessage[], start: number, proofOnly = false): BiliMessage[] | undefined {
    const wire = source[start].wireIndex;
    if (wire === undefined) return;
    const model = contents[wire];
    const user = contents[wire + 1];
    if (model?.role !== "model" || !Array.isArray(user?.parts)) return;
    // googleToCore derives the tool role from functionResponse. Replay still
    // requires every part below to be an explicitly paired response.
    if (user.role !== undefined && user.role !== "user" && user.role !== "function" && user.role !== "tool") return;
    const parts = proofOnly ? model.parts.filter(p => p.functionCall) : model.parts;
    const answers = proofOnly ? user.parts.filter(p => p.functionResponse) : user.parts;
    const n = parts.length;
    if (n < 2 || (!proofOnly && n > MAX_CALLS) || answers.length !== n || start + 2 * n > source.length
        || source[start].rawGoogleParts?.[0] !== parts[0]) return;
    const rows = source.slice(start, start + 2 * n);
    for (let i = 0; i < n; i++) {
        const call = rows[i], result = rows[n + i];
        const part = parts[i], answer = answers[i];
        const fc = part.functionCall, fr = answer.functionResponse;
        if (!fc || !fr || typeof fc.id !== "string" || !fc.id.trim() || fc.id !== fr.id || !fc.name || fc.name !== fr.name
            || call.toolCallId !== fc.id || result.toolCallId !== fc.id || call.toolName !== fc.name || result.toolName !== fc.name
            || call.wireIndex !== wire || result.wireIndex !== wire + 1 || call.role !== "assistant" || result.role !== "tool"
            || call.contentType !== "tool-call" || result.contentType !== "tool-result"
            || call.rawGoogleParts?.length !== 1 || call.rawGoogleParts[0] !== part || call.googleThoughtSignature !== part.thoughtSignature
            || result.rawGoogleParts?.length !== 1 || result.rawGoogleParts[0] !== answer || fr.response == null) return;
        if (!proofOnly && ((fr.parts !== undefined && fr.parts.length !== 0) || Object.keys(answer).length !== 1
            || Object.keys(part).some(k => k !== "functionCall" && k !== "thoughtSignature"))) return;
    }
    return rows;
}

function signedLead(row: BiliMessage): boolean {
    return row.contentType === "tool-call" && typeof row.googleThoughtSignature === "string" && !!row.googleThoughtSignature.trim()
        && row.googleThoughtSignature !== "skip_thought_signature_validator";
}

export function signedGemini(model: string | undefined, source: BiliMessage[]): boolean {
    return !!model && /^(?:(?:antigravity|google|models)\/)?gemini(?:-[\w.-]+)?$/i.test(model)
        && !/claude/i.test(model) && source.some((m, i) => signedLead(m)
            && source[i + 1]?.contentType === "tool-call" && source[i + 1].wireIndex === m.wireIndex);
}

export class GoogleSignedBatchError extends Error {
    constructor() {
        super("GOOGLE_SIGNED_BATCH_SPLIT: a fold removed the signed first call. Restore the folded batch and retry, or start a new conversation. History is preserved.");
        this.name = "GoogleSignedBatchError";
    }
}

// Proof of a broken batch is independent of the budget for restoring it.
// Require the actual outbound first call to be an unsigned, byte-identical
// sibling of a signed lead whose call OR result was folded.
export function checkedGoogleReplay(
    contents: GoogleContent[], source: BiliMessage[], base: BiliMessage[], plan: GoogleSignedReplay | undefined,
): GoogleSignedReplay {
    return {
        base,
        apply(view, state) {
            const out = plan?.apply(view, state) ?? view;
            const first = new Map<number, BiliMessage>();
            for (const m of out) {
                if (m.contentType === "tool-call" && m.wireIndex !== undefined && !first.has(m.wireIndex)) first.set(m.wireIndex, m);
            }
            for (let i = 0; i < source.length; i++) {
                const lead = source[i];
                if (!signedLead(lead) || lead.wireIndex === undefined) continue;
                const survivor = first.get(lead.wireIndex);
                if (!survivor || survivor.googleThoughtSignature || survivor.id === lead.id) continue;
                if (source[i - 1]?.wireIndex === lead.wireIndex && source[i - 1].contentType === "tool-call") continue;
                const rows = originalBatch(contents, source, i, true);
                if (!rows) continue;
                const calls = rows.slice(0, rows.length / 2);
                if (new Set(calls.map(m => m.toolCallId)).size !== calls.length || !calls.some(m => sameRow(m, survivor))) continue;
                if (out.some(m => m.id === lead.id)) continue;
                for (const row of [lead, rows[calls.length]]) {
                    const seq = base === source ? row.ledgerSeq : base.find(m => sameRow(m, row))?.ledgerSeq;
                    const id = baseIdOf(row.id);
                    if (state.blocks.some(b => b.active && ((seq !== undefined && coversStamp(b, seq))
                        || b.effectiveMessageIds.some(raw => baseIdOf(raw) === id)))
                        || state.absorbed?.some(r => r.callMessageId === row.id || r.resultMessageId === row.id)) throw new GoogleSignedBatchError();
                }
            }
            return out;
        },
    };
}

export function planGoogleSignedReplay(
    model: string | undefined, contents: GoogleContent[], source: BiliMessage[], base: BiliMessage[],
    state: CompressionState, sessionId: string, snapshot?: Snapshot, mode: "paired" | "native" = "paired",
): GoogleSignedReplay | undefined {
    if (source.length > MAX_MESSAGES || (base !== source && !snapshot) || !signedGemini(model, source)) return;
    try {
        const owners = coverage(state);
        if (!owners) return;
        const batches: Batch[] = [];
        let budget = MAX_BYTES;
        for (let i = 0; i < source.length; i++) {
            const first = source[i];
            if (!signedLead(first)) continue;
            const rows = originalBatch(contents, source, i);
            if (!rows) continue;
            const n = rows.length / 2;
            const claims = rows.map(owners);
            if (!claims[n] || claims.includes(null)) continue;
            if (claims[0]) {
                if (claims[0] !== claims[n] || claims.filter(Boolean).length !== 2
                    || !rows.slice(1, n).some(m => m.googleThoughtSignature === undefined)) continue;
            } else {
                // A result id can collide after history shrinks. Prune then
                // strips its uncovered call as an orphan, even across blocks.
                if (mode !== "native" || claims.slice(0, n).some(Boolean)) continue;
                const survivor = claims.slice(n).findIndex(owner => owner === undefined);
                if (survivor < 0 || rows[survivor].googleThoughtSignature !== undefined) continue;
            }
            if (batches.length >= MAX_BATCHES) return;
            for (const m of rows) {
                if ((m.text?.length ?? 0) + (m.googleThoughtSignature?.length ?? 0) > budget) return;
                budget -= Buffer.byteLength(JSON.stringify(m.rawGoogleParts));
                if (budget < 0) return;
            }
            if (locate(source, rows) !== i) return;
            batches.push({ rows, claims });
        }
        if (!batches.length || (snapshot && (!verifySnapshot(snapshot, sessionId, batches, base !== source ? base : undefined)
            || !batches.every(batch => splitMatches(owners, batch))))) return;
        return {
            base,
            apply(view, current) {
                try {
                    if (view.length > MAX_MESSAGES) return view;
                    const active = coverage(current);
                    if (!active) return view;
                    const summaries = new Set(view.filter(m => m.role === "system").map(m => m.id));
                    let out = view;
                    for (const batch of batches) {
                        if (!splitMatches(active, batch)) continue;
                        const { claims, rows } = batch;
                        const n = rows.length / 2;
                        if (claims.some(id => id && !summaries.has(summaryMessageId(id)))) continue;
                        const missing = (i: number) => claims[n + i % n] !== undefined;
                        const survivors = rows.filter((_, i) => !missing(i));
                        const start = locate(out, rows, survivors, current);
                        if (start < 0) continue;
                        if (out === view) out = view.slice();
                        for (let i = 0; i < rows.length; i++) {
                            if (missing(i)) out.splice(start + i, 0, rows[i]);
                        }
                    }
                    return out;
                } catch {
                    return view;
                }
            },
        };
    } catch {
        return;
    }
}
