import { limitsOutboundBytes, limitsReceiveBytes } from "./knobs.js";

export const MAX_REQUEST_BYTES = 100 * 1024 * 1024;
export const MAX_DECODED_REQUEST_BYTES = 2 * MAX_REQUEST_BYTES;
const MAX_LARGE_DECODED_REQUESTS = 2;
const MAX_WAITING_REQUESTS = 8;
const MAX_WAITING_RAW_BYTES = 256 * 1024 * 1024;
const MAX_WAIT_MS = 90_000;
type WaitResult = "admitted" | "full" | "timeout" | "cancelled";
const waiting = new Set<() => void>();
let waitingRawBytes = 0;
let largeDecodedRequests = 0;

// #5794: the slot budget above was keyed on limitsReceiveBytes() — whose #3128
// default is 5 GiB — so it could only count a body OVER 5 GiB and the 2-slot
// cap was effectively dead: #5794's 51.2 MiB / 6s-ingest request (29,619
// messages, 54.6% of all local CPU, 747 s event-loop FATAL → #4762 self-restart)
// never consumed a slot. Key the budget on a cost-meaningful threshold
// instead: a decoded body this size costs seconds of single-threaded
// ingest+parse per request, so at most TWO such bodies may be admitted at once
// and later requests wait in FIFO order. The Math.min with limitsReceiveBytes()
// keeps any operator-set SMALLER receive cap binding (strictly stricter, never
// looser than before).

export const LARGE_DECODED_ADMISSION_BYTES = 32 * 1024 * 1024;

export class DecodedRequestBusyError extends Error {
    constructor(readonly reason?: Exclude<WaitResult, "admitted">) {
        super("large decoded request budget is busy; retry after an active request finishes");
        this.name = "DecodedRequestBusyError";
    }
}

/** #5794：超过 min(limitsReceiveBytes(), 32MiB) 的解码请求占用超大正文名额；
 *  普通请求不占。阈值取 min 保持单调：运维把接收预算调小时仍按更小者生效，
 *  同时补上 32MiB 成本带（51.2MiB 的请求体一次摄入口约 6s）——旧阈值默认 5GiB，名额实际从未生效。 */
export class DecodedRequestAdmission {
    private admitted = false;
    private cancelWait?: () => void;

    observe(bytes: number): void {
        if (this.admitted || bytes <= Math.min(limitsReceiveBytes(), LARGE_DECODED_ADMISSION_BYTES)) return;
        if (largeDecodedRequests >= MAX_LARGE_DECODED_REQUESTS || waiting.size > 0) throw new DecodedRequestBusyError();
        largeDecodedRequests++;
        this.admitted = true;
    }

    async decode<T extends { body: Buffer }>(
        rawBytes: number,
        signal: AbortSignal,
        log: (level: string, message: string) => void,
        decodeBody: (onBytes: (bytes: number) => void) => Promise<T>,
    ): Promise<T> {
        let queued: Promise<WaitResult> | undefined;
        const observe = (bytes: number) => {
            try {
                this.observe(bytes);
            } catch (err) {
                // Reserve FIFO position at the threshold, before asynchronous codec teardown.
                if (err instanceof DecodedRequestBusyError) queued ??= this.enqueue(rawBytes, signal, log);
                throw err;
            }
        };
        const attempt = async () => {
            signal.throwIfAborted();
            const decoded = await decodeBody(observe);
            signal.throwIfAborted();
            observe(decoded.body.byteLength); // Identity bodies never fire the decoder's onBytes hook.
            return decoded;
        };
        try {
            return await attempt();
        } catch (err) {
            if (!(err instanceof DecodedRequestBusyError) || !queued) throw err;
        }
        const result = await queued;
        signal.throwIfAborted();
        if (result !== "admitted") throw new DecodedRequestBusyError(result);
        return attempt();
    }

    private async enqueue(rawBytes: number, signal: AbortSignal, log: (level: string, message: string) => void): Promise<WaitResult> {
        if (signal.aborted) return "cancelled";
        if (waiting.size >= MAX_WAITING_REQUESTS || waitingRawBytes + rawBytes > MAX_WAITING_RAW_BYTES) {
            return "full";
        }
        const started = performance.now();
        const result = await new Promise<WaitResult>((resolve) => {
            const finish = (result: WaitResult) => {
                if (!waiting.delete(grant)) return;
                waitingRawBytes -= rawBytes;
                clearTimeout(timer);
                signal.removeEventListener("abort", cancel);
                this.cancelWait = undefined;
                if (result === "admitted") {
                    this.admitted = true;
                    largeDecodedRequests++;
                }
                resolve(result);
            };
            const cancel = () => finish("cancelled");
            const grant = () => {
                if (signal.aborted) return cancel();
                finish(performance.now() - started >= MAX_WAIT_MS ? "timeout" : "admitted");
            };
            const timer = setTimeout(() => finish("timeout"), MAX_WAIT_MS);
            timer.unref?.();
            signal.addEventListener("abort", cancel, { once: true });
            this.cancelWait = cancel;
            waiting.add(grant);
            waitingRawBytes += rawBytes;
            log("info", `[request-body] queued depth=${waiting.size}`);
        });
        if (result === "admitted" && !signal.aborted) {
            log("info", `[request-body] admitted depth=${waiting.size} waitMs=${Math.round(performance.now() - started)}`);
        }
        return result;
    }

    release(): void {
        this.cancelWait?.();
        if (!this.admitted) return;
        this.admitted = false;
        largeDecodedRequests--;
        for (const grant of waiting) {
            if (largeDecodedRequests >= MAX_LARGE_DECODED_REQUESTS) break;
            grant();
        }
    }
}

export class OutboundBodyTooLargeError extends Error {
    constructor(public readonly bytes: number) {
        super(`rebuilt request exceeds ${limitsOutboundBytes()} bytes (${bytes} bytes); reduce historical images or content before retrying`);
        this.name = "OutboundBodyTooLargeError";
    }
}

export function checkOutboundBody(body: unknown): void {
    const bytes = typeof body === "string" ? Buffer.byteLength(body) : Buffer.isBuffer(body) ? body.byteLength : 0;
    if (bytes > limitsOutboundBytes()) throw new OutboundBodyTooLargeError(bytes);
}
