import { baseIdOf, prune, renderVisibleRefs, summaryMessageId, type CompressionBlock, type CompressionState } from "acp-kernel";
import { coreToGoogle, googleToCore, type BiliMessage, type GoogleContent, type GooglePart, type GoogleRequestBody } from "acp-kernel/wire";
import type { SessionStore } from "../persist.js";
import { GoogleSignedBatchError } from "../upstream-fail.js";

export { GoogleSignedBatchError };

const MAX_MESSAGES = 65_536;
const MAX_BATCHES = 8;
const MAX_CALLS = 16;
// Ordinary native CloudCode batches may be small. Bound full projection
// scans separately while retaining the original aggregate call ceiling.
const MAX_CLOUD_BATCHES = 32;
const MAX_ORDINARY_CALLS = MAX_BATCHES * MAX_CALLS;
const MAX_BYTES = 256 * 1024;

type Snapshot = Pick<SessionStore, "unifiedMessageIdRows" | "unifiedTailSeqs" | "unifiedMessageContentByIds">;
type Projection = {
    rows: BiliMessage[];
    claims: ReturnType<Coverage>[];
    missing: Set<string>;
};
type Batch = Projection & {
    adjacent?: { proof: Projection; offset: number; collision: BiliMessage; owner: string; terminal: boolean };
    reactivated?: (state: CompressionState, owners: Coverage) => boolean;
    prefixed?: { expected: BiliMessage[]; toolOffset: number; child: string };
};

// Prefixes participate in the proof but are never reinserted.
function toolRows(rows: BiliMessage[]): BiliMessage[] {
    if (rows[0].role === "user") return rows.slice(2);
    return rows[0].contentType === "text" ? rows.slice(1) : rows;
}

// The planner returns undefined on rejection. Pass its fixed-size counters
// to checkedGoogleReplay even in that case. The key is the request-local
// googleToCore array. Never retain a request, ID or user string in the value.
type Rejection =
    | "sourceShape" | "sourceRole" | "sourceIdentity" | "sourceOrder" | "sourceReference" | "sourceSignature"
    | "sourceAdjacent" | "sourceProjection" | "sourceWire" | "sourceStamp"
    | "coverageBudget" | "coverageVeto" | "leadUncovered" | "ownerConflict" | "callCoverage"
    | "fullyCovered" | "signedSurvivor" | "messageBudget" | "batchBudget" | "callBudget" | "byteBudget"
    | "snapshotUnavailable" | "snapshotRejected" | "snapshotCoverage" | "snapshotError" | "planError"
    | "viewBudget" | "viewCoverage" | "viewSummary" | "viewOrder" | "viewAdjacent" | "viewStamp"
    | "viewIdentity" | "viewReference" | "viewLatch" | "viewError";
type Counts = Partial<Record<Rejection, number>>;
const planning = new WeakMap<BiliMessage[], Counts>();

function reject(counts: Counts, reason: Rejection): undefined {
    counts[reason] = (counts[reason] ?? 0) + 1;
}

export interface GoogleSignedReplay {
    base: BiliMessage[];
    readonly planned?: number;
    readonly expectedPairs?: number;
    apply(view: BiliMessage[], state: CompressionState, counts?: Counts): BiliMessage[];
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

function splitMatches(owners: Coverage, { rows, claims }: Projection): boolean {
    return rows.every((m, i) => owners(m) === claims[i]);
}

function sameRow(a: BiliMessage, b: BiliMessage): boolean {
    return a.id === b.id && a.role === b.role && a.contentType === b.contentType && a.wireIndex === b.wireIndex
        && a.toolName === b.toolName && a.toolCallId === b.toolCallId && a.googleThoughtSignature === b.googleThoughtSignature
        && a.text === b.text && (a.rawGoogleParts === b.rawGoogleParts || JSON.stringify(a.rawGoogleParts) === JSON.stringify(b.rawGoogleParts));
}

function sameText(m: BiliMessage, original: BiliMessage, state: CompressionState): boolean {
    if (m.imagePart || m.imageBase64 || m.summaryOfBlockId || !sameRow({ ...m, text: original.text }, original)) return false;
    if (original.text === m.text) return true;
    if (!original.text || !m.text?.endsWith(original.text)) return false;
    const ref = state.messageRefs.byRaw[original.id];
    if (!ref || state.messageRefs.byRef[ref] !== original.id || !Number.isFinite(state.tokenSnapshot[ref])) return false;
    const stamped = { ...original, ts: state.tsStamps?.[original.id] ?? original.ts };
    const [rendered] = renderVisibleRefs([stamped], state, () => state.tokenSnapshot[ref], "text-only", stamped.ts === m.ts);
    return rendered.text === m.text;
}

// Match the entire ordered projection, including negative evidence: neither
// missing calls nor their results may occur elsewhere under the same ids.
function locate(
    view: BiliMessage[], rows: BiliMessage[], counts: Counts, expected = rows, current?: CompressionState,
    separator?: { id: string; offset: number; terminal: boolean },
): number {
    const fail = (reason: Rejection) => {
        reject(counts, reason);
        return -1;
    };
    const tools = toolRows(rows);
    const ids = new Set(rows.map(m => baseIdOf(m.id)));
    const calls = new Set(tools.map(m => m.toolCallId));
    const wires = new Set(rows.map(m => m.wireIndex));
    if (ids.size !== rows.length || calls.size !== tools.length / 2) return fail(current ? "viewIdentity" : "sourceIdentity");
    for (const row of expected) if (row.role === "system") ids.add(row.id);
    let start = -1;
    let seen = 0;
    let gap = 0;
    let partsLeft = MAX_MESSAGES;
    for (let i = 0; i < view.length; i++) {
        const m = view[i];
        // Only the newly active summary may separate the preceding
        // survivors from the unsigned batch in this projection.
        if (separator && m.id === separator.id) {
            if (gap || m.role !== "system" || seen !== separator.offset || i !== start + seen) return fail("viewSummary");
            gap = 1;
            continue;
        }
        if (!ids.has(baseIdOf(m.id)) && !(m.toolCallId && calls.has(m.toolCallId)) && !wires.has(m.wireIndex)) {
            // The codec prefers the raw transport id even if a different
            // core id was assigned to that row outside the projection.
            if (rows[0].role === "user" && m.rawGoogleParts) {
                partsLeft -= m.rawGoogleParts.length;
                if (partsLeft < 0) return fail(current ? "viewBudget" : "messageBudget");
                for (const raw of m.rawGoogleParts) {
                    const part = raw as GooglePart | undefined;
                    if (calls.has(part?.functionCall?.id) || calls.has(part?.functionResponse?.id)) {
                        return fail(current ? "viewIdentity" : "sourceIdentity");
                    }
                }
            }
            continue;
        }
        if (start === -1) start = i;
        const original = expected[seen];
        if (i !== start + seen + gap || !original) return fail(current ? "viewOrder" : "sourceOrder");
        if (m.ledgerSeq !== original.ledgerSeq) return fail(current ? "viewStamp" : "sourceStamp");
        seen++;
        if (current && original.contentType === "text" && rows[0].role === "user") {
            if (!sameText(m, original, current)) return fail(original.role === "system" ? "viewSummary" : "viewIdentity");
            continue;
        }
        if (sameRow(m, original)) continue;
        // Emergency truncation clips the display text. Google still sends the
        // original raw functionResponse, which must match byte for byte.
        if (!current) return fail("sourceProjection");
        if (m.contentType !== "tool-result" || m.text === original.text || m.rawGoogleParts?.length !== 1) return fail("viewIdentity");
        const ref = current.messageRefs.byRaw[m.id];
        if (!ref) return fail("viewReference");
        if (!current.emergencyTruncateLatch?.some(e => e.ref === ref && e.text === m.text)) return fail("viewLatch");
        if (!sameRow({ ...m, text: original.text }, original)) return fail("viewIdentity");
    }
    if (seen !== expected.length) return fail(current ? "viewOrder" : "sourceOrder");
    if (separator && !gap) return fail("viewSummary");
    if (separator?.terminal && start + seen + gap !== view.length) return fail("viewAdjacent");
    if (view[start - 1]?.role === "assistant" || view[start + seen + gap]?.role === "tool") return fail(current ? "viewAdjacent" : "sourceAdjacent");
    return separator ? start + separator.offset + gap : start;
}

// A rendered snapshot omits covered rows. Require the same live, unique,
// contiguous rows in its transcript BEFORE this request can update the store.
function verifySnapshot(store: Snapshot, sessionId: string, batches: Projection[], budget: { stored: number }, rendered?: BiliMessage[]): boolean {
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
    return batches.every(b => b.rows.every(m => {
        const row = byId.get(m.id);
        if (!row || row.role !== m.role || row.kind !== m.contentType) return false;
        budget.stored -= row.content.length;
        return budget.stored >= 0 && sameRow(m, JSON.parse(row.content));
    }));
}

// The native codec joins adjacent model contents and adjacent user contents.
// Check every physical part against its core before pairing. Keep the row order
// intact: a response can answer an earlier call at any index on the user side.
function originalBatch(
    contents: GoogleContent[], source: BiliMessage[], start: number, native: boolean, cloudCode: boolean, counts: Counts,
    shape: "ordinary" | "reactivation" | "single" = "ordinary",
): BiliMessage[] | undefined {
    const wire = source[start].wireIndex;
    if (wire === undefined) return reject(counts, "sourceWire");
    if (source[start - 1]?.role === "assistant") return reject(counts, "sourceAdjacent");
    const calls = new Map<string, string>();
    const results = new Set<string>();
    // Unwrapped CloudCode can label both sides "model". Only an explicit
    // model call run qualifies. The same physical part and pairing checks
    // still apply, and no role is rewritten on the input.
    let allowModelResults = native && cloudCode;
    const prefixed = native && cloudCode && source[start].contentType === "text";
    const reactivation = shape !== "ordinary";
    const strict = prefixed || reactivation;
    const firstCall = prefixed ? start + 1 : start;
    let pos = firstCall;
    for (let i = wire; i < contents.length; i++) {
        const { role, parts } = contents[i];
        const offset = prefixed && i === wire ? 1 : 0;
        if (!Array.isArray(parts) || parts.length <= offset) return reject(counts, "sourceShape");
        const calling = !!parts[offset].functionCall;
        if (strict && (i > wire + 1 || calling !== (i === wire) || role !== "model"
            || Object.keys(contents[i]).length !== 2)) return reject(counts, "sourceShape");
        const implicit = role === undefined || role === "";
        if (calling) {
            if (results.size || (!native && i !== wire)) return reject(counts, "sourceOrder");
            if (role !== "model" && !(native && implicit)) return reject(counts, "sourceRole");
            if (role !== "model") allowModelResults = false;
        } else {
            if (!calls.size || (!native && i !== wire + 1)) return reject(counts, "sourceOrder");
            if (!(role === "user" || role === "function" || role === "tool" || role === undefined
                || (native && role === "") || (allowModelResults && role === "model"))) return reject(counts, "sourceRole");
        }
        for (let j = offset; j < parts.length; j++) {
            const part = parts[j];
            const row = source[pos++];
            const fn = calling ? part.functionCall : part.functionResponse;
            if (!fn) return reject(counts, "sourceShape");
            if (strict && Object.keys(fn).some(k => k !== "id" && k !== "name" && k !== (calling ? "args" : "response"))) {
                return reject(counts, "sourceShape");
            }
            if (typeof fn.id !== "string" || !fn.id.trim() || typeof fn.name !== "string" || !fn.name.trim()) return reject(counts, "sourceIdentity");
            if (row?.wireIndex !== i) return reject(counts, "sourceWire");
            if (row.toolCallId !== fn.id || row.toolName !== fn.name) return reject(counts, "sourceIdentity");
            if (row.rawGoogleParts?.length !== 1 || row.rawGoogleParts[0] !== part) return reject(counts, "sourceReference");
            if (calling) {
                if (calls.size >= MAX_CALLS) return reject(counts, "callBudget");
                if (calls.has(fn.id) || row.role !== "assistant" || row.contentType !== "tool-call") return reject(counts, "sourceIdentity");
                if (row.googleThoughtSignature !== part.thoughtSignature
                    || (strict && calls.size > 0 && "thoughtSignature" in part)
                    || (part.thoughtSignature !== undefined && !genuineSignature(part.thoughtSignature))) return reject(counts, "sourceSignature");
                if (Object.keys(part).some(k => k !== "functionCall" && k !== "thoughtSignature")) return reject(counts, "sourceShape");
                calls.set(fn.id, fn.name);
            } else {
                const fr = part.functionResponse!;
                if (calls.get(fn.id) !== fn.name || results.has(fn.id) || row.role !== "tool" || row.contentType !== "tool-result") return reject(counts, "sourceIdentity");
                if ((!native || reactivation) && source[firstCall + results.size].toolCallId !== fn.id) return reject(counts, "sourceOrder");
                if (fr.response == null || (fr.parts !== undefined && (!Array.isArray(fr.parts) || fr.parts.length))
                    || Object.keys(part).length !== 1) return reject(counts, "sourceShape");
                results.add(fn.id);
            }
        }
        if ((shape === "single" ? calls.size === 1 : calls.size >= 2) && results.size === calls.size) return source.slice(start, pos);
    }
    return reject(counts, "sourceOrder");
}

// A repeated call may be reminted on arrival, then reclaim its original
// id on the next pass and wake a dormant fold. Prove both boundaries of
// that batch without replaying the earlier, separately folded exchange.
function adjacentProof(
    contents: GoogleContent[], source: BiliMessage[], start: number, batch: Batch, owners: Coverage, counts: Counts,
): Batch["adjacent"] {
    const wire = source[start].wireIndex!;
    const width = contents[wire - 1].parts.length;
    const offset = 2 * width;
    const next = start + batch.rows.length;
    const terminal = next === source.length && wire + 2 === contents.length;
    if (width < 2 || start < offset || (!terminal && !source[next])) return reject(counts, "sourceAdjacent");
    if (width + batch.rows.length / 2 + (terminal ? 0 : 1) > MAX_CALLS) return reject(counts, "callBudget");
    const previous = originalBatch(contents, source, start - offset, true, true, counts, "reactivation");
    if (!previous) return;
    const single = terminal ? [] : originalBatch(contents, source, next, true, true, counts, "single");
    if (!single) return;
    if (previous[0].wireIndex !== wire - 2 || previous.length !== offset || !signedLead(previous[0])
        || (!terminal && !signedLead(single[0]))) {
        return reject(counts, "sourceAdjacent");
    }
    const collision = previous[width - 1], lead = batch.rows[0];
    const cluster = /^(h_[0-9a-f]{16})(?:_(\d+))?$/.exec(collision.id);
    if (!cluster || lead.id !== `${cluster[1]}_${Number(cluster[2] ?? 0) + 1}` || collision.toolCallId === lead.toolCallId
        || collision.toolName !== lead.toolName || collision.text !== lead.text) {
        return reject(counts, "sourceIdentity");
    }
    const rows = previous.concat(batch.rows, single);
    const claims = rows.map(owners);
    const owner = claims[width - 1];
    if (!owner || claims.some((id, i) => i !== width - 1 && id !== undefined)) return reject(counts, "coverageVeto");
    const missing = new Set([collision.toolCallId!, lead.toolCallId!]);
    return { proof: { rows, claims, missing }, offset, collision, owner, terminal };
}

function cloudOptionalBatch(
    contents: GoogleContent[], source: BiliMessage[], start: number, owners: Coverage, counts: Counts, oneSided?: OneSided,
): Batch | undefined {
    const wire = source[start].wireIndex;
    const before = source[start - 1], first = source[start];
    const adjacent = oneSided?.lead === 0 && before?.role === "tool";
    if (wire === undefined || !Number.isSafeInteger(wire) || wire < 1 || (!adjacent && before?.role !== "user") || before.wireIndex !== wire - 1
        || contents[wire - 1]?.role !== (adjacent ? "model" : "user") || !contents[wire - 1].parts.length
        || before.rawGoogleParts?.at(-1) !== contents[wire - 1].parts.at(-1)) {
        return reject(counts, "sourceAdjacent");
    }
    const space = first.contentType === "text";
    if (space) {
        const part = contents[wire]?.parts[0];
        if (part?.text !== " " || Object.keys(part).length !== 1 || first.role !== "assistant"
            || first.text !== " " || source[start + 1].wireIndex !== wire
            || first.rawGoogleParts?.length !== 1 || first.rawGoogleParts[0] !== part
            || first.toolCallId !== undefined || first.toolName !== undefined || first.googleThoughtSignature !== undefined) {
            return reject(counts, "sourceReference");
        }
    }
    const rows = originalBatch(contents, source, start, true, true, counts, space ? "ordinary" : "reactivation");
    if (!rows) return;
    const next = contents[wire + 2], after = source[start + rows.length];
    if (next || after) {
        if (!next?.parts.length || !after || after.wireIndex !== wire + 2 || after.rawGoogleParts?.[0] !== next.parts[0]
            || !(next.role === "user" && after.role === "user"
                || next.role === "model" && after.role === "assistant" && after.contentType === "tool-call")) {
            return reject(counts, "sourceAdjacent");
        }
    }
    const claims = rows.map(owners);
    if (space) {
        if (!claims[0] || !claims[1] || claims[0] === claims[1] || claims.slice(2).some(id => id !== undefined)) {
            return reject(counts, "coverageVeto");
        }
        return { rows, claims, missing: new Set([rows[1].toolCallId!]) };
    }
    if (oneSided) {
        if (claims.some(id => id !== undefined)) return reject(counts, "coverageVeto");
        const batch: Batch = { rows, claims, missing: new Set([first.toolCallId!]) };
        if (adjacent) {
            batch.adjacent = adjacentProof(contents, source, start, batch, owners, counts);
            if (!batch.adjacent) return;
        }
        return batch;
    }
    const n = rows.length / 2;
    const calls = claims.find(Boolean);
    if (!calls || claims[0] !== undefined || claims.slice(n).some(id => id !== undefined)
        || claims.some(id => id !== undefined && id !== calls)) return reject(counts, "coverageVeto");
    const missing = new Set(rows.filter((_, i) => i === 0 || claims[i]).map(m => m.toolCallId!));
    if (missing.size >= n) return reject(counts, "fullyCovered");
    return { rows, claims, missing };
}

// Candidate filter only. Don't spend a batch attempt on each untouched
// parallel group, or rescan the historical blocks once per group.
function dormantIds(state: CompressionState, counts: Counts) {
    const ids = new Set<string>();
    let remaining = MAX_MESSAGES - state.blocks.length;
    try {
        for (const b of state.blocks) {
            if (b.active) continue;
            remaining -= b.effectiveMessageIds.length;
            if (remaining < 0) return reject(counts, "coverageBudget");
            for (const id of b.effectiveMessageIds) ids.add(id);
        }
        return ids;
    } catch {
        return reject(counts, "coverageVeto");
    }
}

type OneSided = { lead: number; next: number };

// syncBlocks can reactivate an old block during processTurn. Either an
// active call owner is joined by a dormant lead response owner, or the
// entire group starts uncovered and only one side of the lead is claimed.
function reactivationOwners(
    state: CompressionState, source: BiliMessage[], { rows, claims, adjacent }: Batch, active: boolean, oneSided?: OneSided,
) {
    if (source.length > MAX_MESSAGES) return;
    const lead = rows[oneSided?.lead ?? rows.length / 2].id;
    const calls = oneSided ? adjacent?.owner : claims.find(Boolean);
    const ids = new Set((adjacent?.proof.rows ?? rows).map(m => baseIdOf(m.id)));
    let callBlock: CompressionBlock | undefined, owner: CompressionBlock | undefined;
    let remaining = MAX_MESSAGES - state.blocks.length;
    const consumed = new Set<string>();
    const seen = new Set<string>();
    for (const b of state.blocks) {
        remaining -= b.effectiveMessageIds.length + b.directMessageIds.length + b.directBlockIds.length;
        if (remaining < 0 || seen.has(b.blockId)) return;
        seen.add(b.blockId);
        for (const id of b.directBlockIds) consumed.add(id);
        if (calls && b.blockId === calls) {
            if (!b.active) return;
            callBlock = b;
        } else if (b.effectiveMessageIds.includes(lead)) {
            if (owner || b.active !== active || !b.directMessageIds.includes(lead)) return;
            owner = b;
        } else if (b.effectiveMessageIds.some(id => ids.has(baseIdOf(id)))
            || oneSided && b.directMessageIds.some(id => ids.has(baseIdOf(id)))) return;
    }
    if (!owner || ((!oneSided || adjacent) && !callBlock)) return;
    const blocks = callBlock ? [callBlock, owner] : [owner];
    for (const b of blocks) {
        if (!b.blockId || !b.runId || b.retired || b.expanded || consumed.has(b.blockId) || b.directBlockIds.length
            || !(b.startSeq === undefined && b.endSeq === undefined
                || b.startSeq === b.endSeq && (b.startSeq === 0 || b.startSeq === -1))) return;
        const direct = new Set(b.directMessageIds);
        if (b.effectiveMessageIds.some(id => ids.has(baseIdOf(id)) && (baseIdOf(id) !== id || !direct.has(id)))) return;
        if (adjacent) {
            const hit = b === owner ? lead : adjacent.collision.id;
            if (!direct.has(hit) || new Set(b.effectiveMessageIds.map(baseIdOf)).size !== direct.size
                || b.effectiveMessageIds.some(id => ids.has(baseIdOf(id)) && id !== hit)) return;
        }
        if (oneSided && (b.restoredInline || direct.size !== b.directMessageIds.length
            || direct.size !== b.effectiveMessageIds.length || b.effectiveMessageIds.some(id => !direct.has(id)))) return;
    }
    const covered = new Set(owner.effectiveMessageIds.map(baseIdOf));
    if (oneSided && covered.size !== owner.effectiveMessageIds.length) return;
    // A repeated result can also occur in the immediately following single
    // exchange. Require separate proof of that exchange below. It never
    // joins the target rows, even when prune removes it entirely.
    let single = false;
    for (const [i, m] of source.entries()) {
        if (m.id === lead || !covered.has(baseIdOf(m.id))) continue;
        if (!oneSided || oneSided.lead === 0 || i !== oneSided.next + 1
            || !owner.effectiveMessageIds.includes(m.id)) return;
        single = true;
    }
    if (single && oneSided) {
        const adjacent = new Set(source.slice(oneSided.next, oneSided.next + 2).map(m => baseIdOf(m.id)));
        if (state.blocks.some(b => b !== owner && (b.effectiveMessageIds.some(id => adjacent.has(baseIdOf(id)))
            || b.directMessageIds.some(id => adjacent.has(baseIdOf(id)))))) return;
    }
    return { owner: owner.blockId, single, key: JSON.stringify(blocks.map(b =>
        [b.blockId, b.runId, b.createdAt, b.tier, b.compressCallId, b.startSeq, b.endSeq, b.directMessageIds, b.effectiveMessageIds])) };
}

function prefixedRows(contents: GoogleContent[], source: BiliMessage[], start: number, counts: Counts) {
    const user = source[start], prefix = source[start + 1];
    const wire = user?.wireIndex;
    if (wire === undefined || !Number.isSafeInteger(wire) || wire < 0 || user.role !== "user" || contents[wire]?.role !== "user"
        || contents[wire].parts.length !== 1 || Object.keys(contents[wire]).length !== 2
        || prefix.role !== "assistant" || prefix.wireIndex !== wire + 1) return reject(counts, "sourceAdjacent");
    for (const row of [user, prefix]) {
        const part = contents[row.wireIndex!]?.parts[0];
        if (row.contentType !== "text" || !row.text?.trim() || row.text !== part?.text || Object.keys(part).length !== 1
            || row.rawGoogleParts?.length !== 1 || row.rawGoogleParts[0] !== part || row.imagePart || row.imageBase64) {
            return reject(counts, "sourceReference");
        }
    }
    const batch = originalBatch(contents, source, start + 1, true, true, counts, "reactivation");
    if (!batch) return;
    const next = contents[wire + 3], after = source[start + 1 + batch.length];
    if ((next || after) && (!after || !next?.parts.length || after.wireIndex !== wire + 3
        || after.rawGoogleParts?.[0] !== next.parts[0]
        || !(next.role === "user" && after.role === "user" || next.role === "model" && after.role === "assistant"))) {
        return reject(counts, "sourceAdjacent");
    }
    return [user, ...batch];
}

// A dormant leaf owns only the lead result. Its sole consumer owns the
// other collisions directly. Prove the union, including absent history,
// before treating either an activation or an already active retry alike.
function nestedOwner(state: CompressionState, source: BiliMessage[], rows: BiliMessage[]) {
    const tools = toolRows(rows);
    const n = tools.length / 2;
    const lead = tools[n].id;
    const ids = new Set(rows.map(m => m.id));
    const seen = new Set<string>(), consumed = new Set<string>();
    let parent: CompressionBlock | undefined, child: CompressionBlock | undefined;
    let remaining = MAX_MESSAGES - state.blocks.length;
    for (const b of state.blocks) {
        remaining -= b.effectiveMessageIds.length + b.directMessageIds.length + b.directBlockIds.length;
        if (remaining < 0 || seen.has(b.blockId)) return;
        seen.add(b.blockId);
        for (const id of b.directBlockIds) {
            if (consumed.has(id)) return;
            consumed.add(id);
        }
        if (!b.effectiveMessageIds.includes(lead)) {
            if (b.effectiveMessageIds.some(id => ids.has(baseIdOf(id))) || b.directMessageIds.some(id => ids.has(baseIdOf(id)))) return;
            continue;
        }
        if (!b.blockId || !b.runId || typeof b.active !== "boolean" || b.tier !== 1 || b.expanded || b.retired || b.restoredInline
            || b.startSeq !== undefined || b.endSeq !== undefined) return;
        if (!b.directBlockIds.length && !child && !b.active) child = b;
        else if (b.directBlockIds.length === 1 && !parent) parent = b;
        else return;
    }
    if (!parent || !child || consumed.has(parent.blockId) || parent.directBlockIds[0] !== child.blockId
        || parent.runId !== child.runId || parent.compressCallId !== child.compressCallId) return;
    const inherited = new Set(child.directMessageIds);
    const union = new Set([...child.directMessageIds, ...parent.directMessageIds]);
    for (const [block, expected, size] of [[child, inherited, child.directMessageIds.length],
        [parent, union, child.directMessageIds.length + parent.directMessageIds.length]] as const) {
        if (expected.size !== size || new Set(block.effectiveMessageIds).size !== size || block.effectiveMessageIds.length !== size
            || block.effectiveMessageIds.some(id => baseIdOf(id) !== id || !expected.has(id))) return;
    }
    if (source.length > MAX_MESSAGES || !inherited.has(lead) || source.some(m => union.has(baseIdOf(m.id))
        && (!ids.has(m.id) || inherited.has(m.id) && m.id !== lead))) return;
    const owner = parent.blockId;
    const claims = rows.map(m => union.has(m.id) ? owner : undefined);
    const hits = tools.filter(m => union.has(m.id));
    const missing = new Set(hits.map(m => m.toolCallId!));
    if (claims[0] || claims[1] || missing.size !== hits.length || missing.size >= n
        || !hits.some(m => m.role === "assistant") || !hits.some(m => m.role === "tool" && m.id !== lead)) return;
    if (state.absorbed?.some(a => tools.some(m => m.toolCallId === a.toolCallId))) return;
    const key = JSON.stringify([parent, child].map(b => [b.blockId, b.runId, b.createdAt, b.compressCallId, b.directBlockIds,
        b.directMessageIds, b.effectiveMessageIds, b.summary, b.topic, b.startRef, b.endRef]));
    return { parent, child, claims, missing, key };
}

// A live snapshot replaces the covered rows with one empty anchor. Re-run
// prune on just this proven window to get the exact summary and its safe
// position, which can differ from the non-snapshot input.
function prefixedProjection(
    batch: Batch, parent: CompressionBlock, child: CompressionBlock, state: CompressionState,
    rendered: BiliMessage[] | undefined, counts: Counts,
): Batch["prefixed"] {
    const { rows, claims, missing } = batch;
    const summary = summaryMessageId(parent.blockId);
    const input = rows.filter((_, j) => !rendered || !claims[j]);
    if (rendered && parent.active) {
        const last = claims.lastIndexOf(parent.blockId);
        input.splice(last + 1 - missing.size, 0, { id: summary, role: "system", contentType: "text", text: "" });
    }
    if (rendered && (rendered.length > MAX_MESSAGES || locate(rendered, rows, counts, input) < 0)) return;
    const expected = prune(input, { ...state, blocks: [{ ...parent, active: true }] });
    const survivors = rows.filter(m => !m.toolCallId || !missing.has(m.toolCallId));
    const at = expected.findIndex(m => m.id === summary);
    if ((at !== 1 && at !== survivors.length) || expected.length !== survivors.length + 1
        || survivors.some((m, j) => m !== expected[j < at ? j : j + 1])) return reject(counts, "viewSummary");
    return { expected, toolOffset: expected.findIndex(m => m.contentType === "tool-call"), child: summaryMessageId(child.blockId) };
}

function genuineSignature(value: unknown): boolean {
    const signature = typeof value === "string" ? value.trim() : "";
    return signature !== "" && signature !== "skip_thought_signature_validator";
}

function signedLead(row: BiliMessage): boolean {
    return row.contentType === "tool-call" && genuineSignature(row.googleThoughtSignature);
}

// Match coreToGoogle's model runs, including mixed contents: a model run
// can be unsafe to replay but still prove the loss of a signed first call.
function* signedGroups(source: BiliMessage[]): Generator<BiliMessage[]> {
    let calls: BiliMessage[] = [];
    for (const row of source) {
        if (row.role === "assistant") {
            if (row.contentType === "tool-call") calls.push(row);
        } else if (calls.length) {
            if (calls.length > 1 && signedLead(calls[0])) yield calls;
            calls = [];
        }
    }
    if (calls.length > 1 && signedLead(calls[0])) yield calls;
}

export function isGeminiModel(model: string | undefined): boolean {
    return !!model && /^(?:(?:antigravity|google|models)\/)?gemini(?:-[\w.-]+)?$/i.test(model)
        && !/claude/i.test(model);
}

export function signedGemini(model: string | undefined, source: BiliMessage[]): boolean {
    return isGeminiModel(model) && !signedGroups(source).next().done;
}

export interface CheckedGoogleReplay extends GoogleSignedReplay {
    encode(view: BiliMessage[], state: CompressionState, build: (rows: BiliMessage[]) => GoogleRequestBody):
        { messages: BiliMessage[]; body: GoogleRequestBody };
}

export type ReplaySkip = "plugin" | "msgids" | "authority" | "envelope" | "title" | "zed" | "egress" | "model" | "no-signed-group";
type Sibling = { lead: string; name: string };

function inputStats(contents: GoogleContent[]): string {
    let implicitRoles = 0, missingResponseIds = 0;
    for (const content of Array.isArray(contents) ? contents : []) {
        if (content.role === undefined || content.role === "") implicitRoles++;
        if (!Array.isArray(content.parts)) continue;
        for (const { functionResponse: fr } of content.parts) {
            if (fr && (typeof fr.id !== "string" || !fr.id.trim())) missingResponseIds++;
        }
    }
    return `implicitRoles=${implicitRoles} missingResponseIds=${missingResponseIds}`;
}

function inspectWire(contents: GoogleContent[], siblings?: Map<string, Sibling>) {
    const present = new Set<string>();
    const promoted: string[] = [];
    let unsignedGroups = 0;
    for (const content of contents) {
        if (content.role !== "model") continue;
        let first = true;
        for (const part of content.parts) {
            const fc = part.functionCall;
            if (!fc) continue;
            if (siblings && fc.id) present.add(fc.id);
            if (first && !genuineSignature(part.thoughtSignature)) {
                unsignedGroups++;
                const sibling = fc.id && siblings?.get(fc.id);
                if (sibling && sibling.name === fc.name) promoted.push(sibling.lead);
            }
            first = false;
        }
    }
    return { unsignedGroups, blocked: promoted.filter(lead => !present.has(lead)) };
}

function roleBucket(role: unknown) {
    switch (role) {
        case "user": case "model": case "function": case "tool": case "assistant": return role;
        case undefined: case "": return "empty";
        case null: return "null";
        case "USER": case "MODEL": case "FUNCTION": case "TOOL": case "ASSISTANT": return "upper";
        default: return "other";
    }
}

// Count raw parts only for the blocked parallel groups. Never interpolate a
// wire value, even for an unrecognized role. The output has fixed cardinality.
function blockedRoles(contents: GoogleContent[], blocked: string[], siblings: Map<string, Sibling>) {
    const leads = new Set(blocked);
    type Roles = Partial<Record<ReturnType<typeof roleBucket>, number>>;
    const fc: Roles = {}, fr: Roles = {};
    const affected = (id?: string) => id && (leads.has(id) || leads.has(siblings.get(id)?.lead ?? ""));
    for (const { role, parts } of contents) {
        if (!Array.isArray(parts)) continue;
        const bucket = roleBucket(role);
        for (const part of parts) {
            if (affected(part.functionCall?.id)) fc[bucket] = (fc[bucket] ?? 0) + 1;
            if (affected(part.functionResponse?.id)) fr[bucket] = (fr[bucket] ?? 0) + 1;
        }
    }
    return { fc, fr };
}

export function logSkippedGoogleReplay(
    skip: ReplaySkip, input: GoogleContent[], output: GoogleContent[], log: (level: string, msg: string) => void,
): void {
    log("debug", `[google-signed-replay] skip=${skip} ${inputStats(input)} unsignedGroups=${inspectWire(output).unsignedGroups}`);
}

// This proof never consults originalBatch, snapshot positions or replay
// budgets. Index explicit calls in the original model runs, then inspect the
// actual encoded first call of each outgoing model content. A result whose
// ID the codec inferred cannot prove the removal of its matching call.
export function checkedGoogleReplay(
    contents: GoogleContent[], source: BiliMessage[], base: BiliMessage[], plan: GoogleSignedReplay | undefined,
    log?: (level: string, msg: string) => void,
): CheckedGoogleReplay {
    const calls = new Set<string>();
    const duplicate = new Set<string>();
    const answered = new Set<string>();
    for (const row of source) {
        if (!row.toolCallId) continue;
        if (row.contentType === "tool-call") {
            if (calls.has(row.toolCallId)) duplicate.add(row.toolCallId);
            calls.add(row.toolCallId);
        } else if (row.contentType === "tool-result") {
            const fr = (row.rawGoogleParts?.[0] as GooglePart | undefined)?.functionResponse;
            if (fr?.id === row.toolCallId) answered.add(fr.id);
        }
    }
    const siblings = new Map<string, Sibling>();
    let candidates = 0;
    for (const group of signedGroups(source)) {
        candidates++;
        const first = group[0].rawGoogleParts?.[0] as GooglePart | undefined;
        const lead = first?.functionCall?.id;
        if (typeof lead !== "string" || !lead.trim() || duplicate.has(lead) || !answered.has(lead)
            || !genuineSignature(first?.thoughtSignature)) continue;
        for (let i = 1; i < group.length; i++) {
            const fc = (group[i].rawGoogleParts?.[0] as GooglePart | undefined)?.functionCall;
            if (typeof fc?.id === "string" && fc.id.trim() && !duplicate.has(fc.id) && answered.has(fc.id)) {
                siblings.set(fc.id, { lead, name: fc.name });
            }
        }
    }
    const stats = inputStats(contents);
    const reasons = planning.get(source);
    planning.delete(source);
    const encode: CheckedGoogleReplay["encode"] = (view, state, build) => {
        const counts: Counts = { ...reasons };
        const messages = plan?.apply(view, state, counts) ?? view;
        const body = build(messages);
        const { unsignedGroups, blocked } = inspectWire(body.contents, siblings);
        const restoredPairs = (messages.length - view.length) / 2;
        const summary = `[google-signed-replay] candidates=${candidates} restoredPairs=${restoredPairs} unsignedFirst=${blocked.length} unsignedGroups=${unsignedGroups} ${stats}`;
        if (blocked.length) {
            // A logging failure must never reach prepare's passthrough catch.
            try {
                log?.("debug", `${summary} blocked=${JSON.stringify({
                    ...blockedRoles(contents, blocked, siblings),
                    planSkipped: reasons === undefined ? 1 : 0, planned: plan?.planned ?? 0,
                    expectedPairs: plan?.expectedPairs ?? 0, insertedPairs: restoredPairs, rejected: counts,
                })}`);
            } catch { /* The typed refusal takes precedence. */ }
            throw new GoogleSignedBatchError();
        }
        log?.("debug", summary);
        return { messages, body };
    };
    return {
        base, encode,
        apply(view, state) {
            return encode(view, state, rows => ({ contents: coreToGoogle(rows) })).messages;
        },
    };
}

export function planGoogleSignedReplay(
    model: string | undefined, contents: GoogleContent[], source: BiliMessage[], base: BiliMessage[],
    state: CompressionState, sessionId: string, snapshot?: Snapshot, mode: "paired" | "native" = "paired", cloudCode = false,
    dormantPrefixOnly = false,
): GoogleSignedReplay | undefined {
    const counts: Counts = {};
    planning.set(source, counts);
    if (source.length > MAX_MESSAGES) return reject(counts, "messageBudget");
    if (base !== source && !snapshot) return reject(counts, "snapshotUnavailable");
    if (!signedGemini(model, source)) return;
    let readingSnapshot = false;
    try {
        const owners = coverage(state);
        if (!owners) return reject(counts, "coverageBudget");
        const batches: Batch[] = [];
        const spaces: number[] = [];
        const reactivations: number[] = [];
        const prefixes: number[] = [];
        const oneSidedHits = new Map<number, OneSided>();
        const nativeCloudCode = mode === "native" && cloudCode;
        const dormant = nativeCloudCode ? dormantIds(state, counts) : undefined;
        const batchLimit = nativeCloudCode ? MAX_CLOUD_BATCHES : MAX_BATCHES;
        let callsLeft = MAX_ORDINARY_CALLS;
        let exhausted: Rejection | undefined;
        const budget = { raw: MAX_BYTES, stored: MAX_BYTES * 3 }; // stored cores also carry flattened text
        const fits = (rows: BiliMessage[]) => rows.every(m => {
            if ((m.text?.length ?? 0) + (m.googleThoughtSignature?.length ?? 0) > budget.raw) return false;
            budget.raw -= Buffer.byteLength(JSON.stringify(m.rawGoogleParts));
            return budget.raw >= 0;
        });
        for (let i = 0; i < source.length; i++) {
            const first = source[i];
            if (!signedLead(first)) continue;
            const before = source[i - 1];
            if (dormant && source[i - 2]?.role === "user" && before.role === "assistant" && before.contentType === "text"
                && before.wireIndex === first.wireIndex && before.text?.trim() && first.wireIndex !== undefined) {
                const width = contents[first.wireIndex]?.parts?.length - 1;
                if (width >= 2 && source[i + width] && dormant.has(source[i + width].id)) prefixes.push(i - 2);
                continue;
            }
            if (dormantPrefixOnly) continue;
            if (nativeCloudCode && source[i - 1]?.role === "assistant" && source[i - 1].text === " ") {
                spaces.push(i - 1);
                continue;
            }
            // Exclude ordinary single-call turns from parallel-group rejection counts.
            const rows = originalBatch(contents, source, i, mode === "native", cloudCode,
                source[i + 1]?.contentType === "tool-call" ? counts : {});
            if (!rows) continue;
            const n = rows.length / 2;
            const claims = rows.map(owners);
            // A collision can orphan the opposite side. Only unwrapped native
            // CloudCode admits a call-side hit without a covered response.
            const missing = new Set(rows.filter((_, j) => claims[j] && (j >= n || nativeCloudCode)).map(m => m.toolCallId!));
            if (!missing.has(first.toolCallId!) || claims.includes(null)) {
                if (nativeCloudCode && missing.size && !claims.includes(null) && claims.slice(n).every(id => id === undefined)) {
                    reactivations.push(i);
                    continue;
                }
                if (dormant && claims.every(id => id === undefined)) {
                    const call = dormant.has(first.id);
                    if (call !== dormant.has(rows[n].id)) {
                        oneSidedHits.set(i, { lead: call ? 0 : n, next: i + rows.length });
                        continue;
                    }
                }
                reject(counts, claims.includes(null) ? "coverageVeto" : "leadUncovered");
                continue;
            }
            const survivor = rows.slice(0, n).find(m => !missing.has(m.toolCallId!));
            if (!survivor || survivor.googleThoughtSignature !== undefined) {
                reject(counts, survivor ? "signedSurvivor" : "fullyCovered");
                continue;
            }
            const leadResult = rows.findIndex((m, j) => j >= n && m.toolCallId === first.toolCallId);
            const hits = claims.filter(Boolean).length;
            if (claims[0] && claims[leadResult]) {
                if (claims[0] !== claims[leadResult] || hits !== 2) {
                    reject(counts, "ownerConflict");
                    continue;
                }
            } else if (mode !== "native" || hits !== missing.size) {
                // Every collision must explain exactly one covered row per pair.
                reject(counts, "callCoverage");
                continue;
            }
            if (batches.length >= batchLimit) exhausted = "batchBudget";
            else if (n > callsLeft) exhausted = "callBudget";
            else if (!fits(rows)) exhausted = "byteBudget";
            if (exhausted) {
                reject(counts, exhausted);
                if (!nativeCloudCode) return;
                // A new collision may survive remint intact. Keep the prefix
                // and let the final wire check refuse any outstanding split.
                break;
            }
            if (locate(source, rows, counts) !== i) return;
            callsLeft -= n;
            batches.push({ rows, claims, missing });
        }
        const rendered = base !== source ? base : undefined;
        if (snapshot && batches.length) {
            readingSnapshot = true;
            if (!verifySnapshot(snapshot, sessionId, batches, budget, rendered)) return reject(counts, "snapshotRejected");
            if (!batches.every(batch => splitMatches(owners, batch))) return reject(counts, "snapshotCoverage");
            readingSnapshot = false;
        }
        // Optional repairs still share the original eight attempts with
        // ordinary batches. Never retry an exhausted budget.
        let attempts = batches.length;
        for (const i of exhausted ? [] : [...spaces, ...reactivations, ...oneSidedHits.keys(), ...prefixes]) {
            try {
                if (source[i].role === "user") {
                    const rows = prefixedRows(contents, source, i, counts);
                    if (!rows) continue;
                    if (++attempts > MAX_BATCHES) { reject(counts, "batchBudget"); break; }
                    if (!fits(rows)) { reject(counts, "byteBudget"); break; }
                    if (locate(source, rows, counts) !== i) continue;
                    const wire = rows[0].wireIndex!;
                    const decoded = googleToCore({ contents: contents.slice(wire, wire + 3) }).msgs;
                    if (decoded.length !== rows.length || decoded.some((m, j) => !sameRow({ ...m, wireIndex: m.wireIndex! + wire }, rows[j]))) {
                        reject(counts, "sourceIdentity");
                        continue;
                    }
                    const prior = nestedOwner(state, source, rows);
                    if (!prior) { reject(counts, "coverageVeto"); continue; }
                    const { parent, child, claims, missing } = prior;
                    const batch: Batch = { rows, claims: parent.active ? claims : rows.map(() => undefined), missing };
                    if (snapshot ? !verifySnapshot(snapshot, sessionId, [batch], budget, rendered) : rows.some(m => m.ledgerSeq !== undefined)) {
                        reject(counts, "snapshotRejected");
                        continue;
                    }
                    if (!splitMatches(owners, batch)) { reject(counts, "snapshotCoverage"); continue; }
                    batch.prefixed = prefixedProjection(batch, parent, child, state, rendered, counts);
                    if (!batch.prefixed) continue;
                    batch.claims = claims;
                    const bytes = JSON.stringify(rows);
                    const stamped = snapshot && JSON.stringify(batch.rows);
                    batch.reactivated = current => {
                        if (source.length > MAX_MESSAGES || (stamped && JSON.stringify(batch.rows) !== stamped)
                            || JSON.stringify(prefixedRows(contents, source, i, {})) !== bytes || locate(source, rows, {}) !== i) return false;
                        const now = nestedOwner(current, source, rows);
                        return now?.parent.active === true && now.key === prior.key;
                    };
                    batches.push(batch);
                    continue;
                }
                const pending = source[i].contentType === "tool-call";
                const oneSided = oneSidedHits.get(i);
                const batch = cloudOptionalBatch(contents, source, i, owners, counts, oneSided);
                if (!batch) continue;
                if (++attempts > MAX_BATCHES) { reject(counts, "batchBudget"); break; }
                let proof = batch.adjacent?.proof ?? batch;
                const offset = batch.adjacent?.offset ?? 0;
                if (!fits(proof.rows)) { reject(counts, "byteBudget"); break; }
                if (batch.adjacent && [batch.adjacent.collision, batch.rows[0]].some(row =>
                    JSON.stringify((row.rawGoogleParts![0] as GooglePart).functionCall!.args) !== row.text)) {
                    reject(counts, "sourceIdentity");
                    continue;
                }
                const prior = pending ? reactivationOwners(state, source, batch, false, oneSided) : undefined;
                if (pending && !prior) { reject(counts, "coverageVeto"); continue; }
                if (oneSided && prior?.single) {
                    const pair = originalBatch(contents, source, oneSided.next, true, true, counts, "single");
                    if (!pair) continue;
                    if (!fits(pair)) { reject(counts, "byteBudget"); break; }
                    proof = { ...batch, rows: batch.rows.concat(pair), claims: [...batch.claims, undefined, undefined] };
                }
                if (locate(source, proof.rows, counts) !== i - offset) continue;
                if (snapshot && !verifySnapshot(snapshot, sessionId, [proof], budget, rendered)) {
                    reject(counts, "snapshotRejected");
                    continue;
                }
                if (!splitMatches(owners, proof)) { reject(counts, "snapshotCoverage"); continue; }
                // Only after checking pre-turn coverage, including snapshot
                // stamps, require the additional exact owner on every encode.
                if (prior) {
                    const hit = oneSided?.lead ?? batch.rows.length / 2;
                    batch.claims[hit] = prior.owner;
                    if (proof !== batch) {
                        batch.rows = proof.rows.slice(offset, offset + batch.rows.length);
                        proof.claims[offset + hit] = prior.owner;
                        if (prior.single) proof.claims[proof.rows.length - 1] = prior.owner;
                    }
                    const bytes = JSON.stringify(proof.rows);
                    batch.reactivated = (current, active) => {
                        if (JSON.stringify(proof.rows) !== bytes || proof !== batch && !splitMatches(active, proof)) return false;
                        const now = reactivationOwners(current, source, batch, true, oneSided);
                        return now?.key === prior.key && now.single === prior.single;
                    };
                }
                batches.push(batch);
            } catch {
                reject(counts, snapshot ? "snapshotError" : "planError");
            }
        }
        if (!batches.length) return;
        // A later loop fold cannot authorize a repair absent on the first encode.
        const confirmed = new Set<Batch>();
        let firstEncode = true;
        return {
            base, planned: batches.length,
            expectedPairs: batches.reduce((sum, b) => sum + b.missing.size, 0),
            apply(view, current, attempt = {}) {
                const initial = firstEncode;
                firstEncode = false;
                try {
                    if (view.length > MAX_MESSAGES) {
                        reject(attempt, "viewBudget");
                        return view;
                    }
                    const active = coverage(current);
                    if (!active) {
                        reject(attempt, "coverageBudget");
                        return view;
                    }
                    const summaries = new Set(view.filter(m => m.role === "system").map(m => m.id));
                    let out = view;
                    for (const batch of batches) {
                        if (!splitMatches(active, batch)) {
                            reject(attempt, "viewCoverage");
                            continue;
                        }
                        const { claims, rows, missing, adjacent, prefixed } = batch;
                        const projection = adjacent?.proof ?? batch;
                        if (projection.claims.some(id => id && !summaries.has(summaryMessageId(id)))) {
                            reject(attempt, "viewSummary");
                            continue;
                        }
                        const tools = toolRows(rows);
                        const survivors = prefixed?.expected ?? toolRows(projection.rows).filter(m => !projection.missing.has(m.toolCallId!));
                        let start: number;
                        try {
                            if (batch.reactivated && ((!initial && !confirmed.has(batch)) || !batch.reactivated(current, active))) {
                                reject(attempt, "viewCoverage");
                                continue;
                            }
                            if (prefixed && out.some(m => baseIdOf(m.id) === prefixed.child)) {
                                reject(attempt, "viewSummary");
                                continue;
                            }
                            const separator = adjacent ? {
                                id: summaryMessageId(claims[0]!), offset: adjacent.offset - 2, terminal: adjacent.terminal,
                            } : undefined;
                            start = locate(out, projection.rows, attempt, survivors, current, separator);
                        } catch (error) {
                            // An unreadable optional projection must not undo earlier repairs.
                            if (rows[0].contentType !== "text" && !batch.reactivated) throw error;
                            reject(attempt, "viewError");
                            continue;
                        }
                        if (start < 0) continue;
                        if (prefixed) start += prefixed.toolOffset;
                        if (batch.reactivated) confirmed.add(batch);
                        if (out === view) out = view.slice();
                        for (let i = 0; i < tools.length; i++) {
                            if (missing.has(tools[i].toolCallId!)) out.splice(start + i, 0, tools[i]);
                        }
                    }
                    return out;
                } catch {
                    reject(attempt, "viewError");
                    return view;
                }
            },
        };
    } catch {
        return reject(counts, readingSnapshot ? "snapshotError" : "planError");
    }
}
