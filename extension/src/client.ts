/** ~/Library/Logs/LM_Pipe/sidecar-stderr.log, created on first use with private permissions. */
const MAX_STDERR_LOG_BYTES = 10 * 1024 * 1024;
function stderrLogPath(): string {
  const dir = join(homedir(), "Library", "Logs", "LM_Pipe");
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  try {
    chmodSync(dir, 0o700);
  } catch {
    /* best effort */
  }
  return join(dir, "sidecar-stderr.log");
}

function appendStderrLog(chunk: Buffer): void {
  const logPath = stderrLogPath();
  try {
    const st = lstatSync(logPath);
    if (st.isSymbolicLink()) return;
    if (st.size > MAX_STDERR_LOG_BYTES) {
      try {
        renameSync(logPath, `${logPath}.prev`);
      } catch {
        /* best effort rotate */
      }
    }
  } catch {
    /* file may not exist yet */
  }
  const fd = openSync(
    logPath,
    fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_APPEND | (fsConstants.O_NOFOLLOW ?? 0),
    0o600
  );
  try {
    try {
      fchmodSync(fd, 0o600);
    } catch {
      /* best effort tighten pre-existing log mode */
    }
    writeSync(fd, chunk);
  } finally {
    closeSync(fd);
  }
}

function killProcessGroup(proc: ChildProcess | undefined, sig: NodeJS.Signals): void {
  if (!proc) return;
  if (typeof proc.pid === "number" && proc.pid > 0 && process.platform !== "win32") {
    try {
      process.kill(-proc.pid, sig);
      return;
    } catch {
      /* fall through to direct child kill */
    }
  }
  try {
    proc.kill(sig);
  } catch {
    /* ignore already-exited */
  }
}

// Protocol client: spawns the sidecar and speaks lmp/* over stdio (spec S4, S12.3).
//
// Framing is symmetric with the C++ side (src/surface/transport.cpp): newline-delimited
// JSON, and the READER assembles whole messages before anything inspects them. A read
// boundary is never semantically visible on either end.

import { spawn, ChildProcess } from "child_process";
import { EventEmitter } from "events";
import {
  chmodSync,
  closeSync,
  constants as fsConstants,
  fchmodSync,
  lstatSync,
  mkdirSync,
  openSync,
  renameSync,
  writeSync,
} from "fs";
import { homedir } from "os";
import { join } from "path";
import { StringDecoder } from "string_decoder";
import {
  PROTOCOL_VERSION,
  RunSettings,
  SessionSummary,
  ResumeResult,
  StartParams,
  MessageResult,
  LoadModelResult,
  RunEndNotification,
  TurnNotification,
  TokenNotification,
  ChecklistNotification,
  ApprovalRequestNotification,
  EditNotification,
  CodeIntelNotification,
  VerificationNotification,
  PerfNotification,
  ModelStatusNotification,
  NoticeNotification,
} from "./protocol.generated";

export interface SidecarEvents {
  token: TokenNotification;
  turn: TurnNotification;
  checklist: ChecklistNotification;
  verification: VerificationNotification;
  approval_request: ApprovalRequestNotification;
  edit: EditNotification;
  code_intel: CodeIntelNotification;
  perf: PerfNotification;
  model_status: ModelStatusNotification;
  notice: NoticeNotification;
  run_end: RunEndNotification;
  exit: { code: number | null; stderr: string };
}

/** What a request settles to: the result, or a STATED failure. Never a rejection.
 *
 *  It used to be a rejection, and every call site in sidebar.ts discarded it with `void`.
 *  So "the sidecar is not running" -- which is the state the extension is in until
 *  something starts one -- became an unhandled promise nobody saw, while the view had
 *  already switched itself to "Thinking". Typing into the sidebar of a freshly opened
 *  window did exactly nothing, visibly and indefinitely, and that is the bug that made
 *  the whole extension look broken.
 *
 *  A failure the caller can ignore by accident is a failure the user finds instead. */
export type Reply<T> = Partial<T> & { error?: string };

export class SidecarClient extends EventEmitter {
  private proc: ChildProcess | undefined;
  private accumulator = "";
  private stdoutDecoder = new StringDecoder("utf8");
  private stderrDecoder = new StringDecoder("utf8");
  private nextId = 1;
  private pending = new Map<string, (result: unknown) => void>();
  // Last stderr lines, kept so a crash can be SURFACED rather than guessed at (S12.3).
  private stderrTail: string[] = [];
  private stopTimer?: NodeJS.Timeout;

  get running(): boolean {
    return this.proc !== undefined && this.proc.exitCode === null;
  }

  private settlePending(why: string): void {
    for (const [, resolve] of this.pending) resolve({ error: why });
    this.pending.clear();
  }

  start(binaryPath: string): void {
    if (this.running) {
      // Single instance (S12.3). Two sidecars means two models in unified memory,
      // which takes the machine down rather than degrading.
      throw new Error("sidecar already running");
    }
    this.accumulator = "";
    this.stdoutDecoder = new StringDecoder("utf8");
    this.stderrDecoder = new StringDecoder("utf8");
    this.stderrTail = [];
    const proc = spawn(binaryPath, [], {
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
    });
    this.proc = proc;

    proc.on("error", (err: Error) => {
      if (this.stopTimer) {
        clearTimeout(this.stopTimer);
        this.stopTimer = undefined;
      }
      if (this.proc === proc) this.proc = undefined;
      this.settlePending(`sidecar process error: ${err.message}`);
      this.emit("exit", { code: null, stderr: err.message });
    });
    proc.stdin?.on("error", (err: Error) => {
      this.settlePending(`sidecar stdin error: ${err.message}`);
    });
    proc.stdout?.on("error", (err: Error) => {
      this.settlePending(`sidecar stdout error: ${err.message}`);
    });
    proc.stderr?.on("error", () => {
      /* stderr pipe error is non-fatal */
    });
    proc.stdout?.on("data", (chunk: Buffer) => this.onStdout(chunk));
    proc.stderr?.on("data", (chunk: Buffer) => {
      // PERSISTED, not just tailed. The 40-line buffer below is what a notification can
      // show; it lives in this process and dies with the window. When the sidecar is
      // KILLED there is no crash report and nothing in the unified log, so MLX's own
      // last words on stderr -- an allocation failure, a Metal error -- are the only
      // account of the end, and they have to outlive the reader.
      //
      // Appended synchronously and best-effort: a stderr sink that can itself throw
      // during a crash is worse than none.
      try {
        appendStderrLog(chunk);
      } catch {
        /* the tail below still works */
      }
      const str = this.stderrDecoder.write(chunk);
      let start = 0;
      while (start <= str.length) {
        let nl = str.indexOf("\n", start);
        if (nl === -1) nl = str.length;
        if (nl > start) {
          this.stderrTail.push(str.slice(start, nl));
          if (this.stderrTail.length > 40) this.stderrTail.shift();
        }
        start = nl + 1;
      }
    });
    proc.on("exit", (code) => {
      if (this.stopTimer) {
        clearTimeout(this.stopTimer);
        this.stopTimer = undefined;
      }
      if (this.proc === proc) this.proc = undefined;
      // Settle everything still outstanding BEFORE announcing the exit. A pending
      // request whose sidecar has died can never be answered, and an `await` on one
      // would hang the caller for the lifetime of the window -- including sidebar's
      // applyEdit, whose whole contract is that every path replies.
      const why = `sidecar exited (code ${code ?? "signal"})`;
      this.settlePending(why);
      this.emit("exit", { code, stderr: this.stderrTail.join("\n") });
    });
  }

  /** Closes stdin and arms a forced-kill deadline so an unresponsive child cannot orphan weights. */
  stop(): void {
    const proc = this.proc;
    if (!proc) return;
    try {
      proc.stdin?.end();
    } catch {
      /* ignore write-after-end */
    }
    if (!this.stopTimer) {
      this.stopTimer = setTimeout(() => {
        this.stopTimer = undefined;
        if (this.proc === proc && proc.exitCode === null) {
          killProcessGroup(proc, "SIGKILL");
        }
      }, 3000);
    }
  }

  kill(): void {
    if (this.stopTimer) {
      clearTimeout(this.stopTimer);
      this.stopTimer = undefined;
    }
    killProcessGroup(this.proc, "SIGKILL");
  }

  private onStdout(chunk: Buffer): void {
    this.accumulator += this.stdoutDecoder.write(chunk);
    const lastNl = this.accumulator.lastIndexOf("\n");
    if (lastNl === -1) return;

    // Single-pass extraction: slice complete messages up to the last newline in one go,
    // avoiding quadratic string re-allocations (accumulator.slice(nl + 1)) on multi-line chunks.
    const complete = this.accumulator.slice(0, lastNl);
    this.accumulator = this.accumulator.slice(lastNl + 1);

    let start = 0;
    while (start <= complete.length) {
      let nl = complete.indexOf("\n", start);
      if (nl === -1) nl = complete.length;
      if (nl > start) {
        this.dispatch(complete.slice(start, nl));
      }
      start = nl + 1;
    }
  }

  private dispatch(raw: string): void {
    let msg: { id?: string; method?: string; params?: unknown; result?: unknown;
               error?: { message: string } };
    try {
      msg = JSON.parse(raw);
    } catch {
      this.settlePending("unparseable sidecar output");
      const proc = this.proc;
      this.kill();
      if (!proc) {
        this.emit("exit", { code: null, stderr: `unparseable sidecar output: ${raw}` });
      }
      return;
    }
    if (msg.id !== undefined && (msg.result !== undefined || msg.error !== undefined)) {
      const resolve = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      resolve?.(msg.error ? { error: msg.error.message } : msg.result);
      return;
    }
    if (msg.method === undefined) return;
    const event = msg.method.startsWith("lmp/") ? msg.method.slice(4) : msg.method;
    this.emit(event, msg.params);
  }

  private request<T extends object>(method: string, params: unknown): Promise<Reply<T>> {
    if (!this.proc?.stdin || this.proc.stdin.destroyed) {
      return Promise.resolve({
        error: `cannot send ${method}: the sidecar is not running`,
      } as Reply<T>);
    }
    const id = String(this.nextId++);
    const line = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";
    return new Promise((resolve) => {
      this.pending.set(id, resolve as (result: unknown) => void);
      try {
        this.proc?.stdin?.write(line);
      } catch (err) {
        this.pending.delete(id);
        resolve({
          error: `failed to send ${method}: ${err instanceof Error ? err.message : String(err)}`,
        } as Reply<T>);
      }
    });
  }

  start_run(mission: string, settings: RunSettings, imagePaths: string[] = []): Promise<Reply<{ run_id: string }>> {
    const params: StartParams = { mission, settings, image_paths: imagePaths };
    return this.request("lmp/start", params);
  }

  /** Loads the weights, as its own act.
   *
   *  Separate from start_run because it is the expensive, visible thing: ~19 GB and tens
   *  of seconds on a 48 GB machine. It used to be a side effect of the first mission, so
   *  the operator had no way to say WHEN it happened and no way to see that it was --
   *  the sidebar just read "Thinking" for a minute. Progress arrives as model_status
   *  notifications; this promise settles only once the load is over. */
  loadModel(modelDir: string, draftModelDir = ""): Promise<Reply<LoadModelResult>> {
    // The draft head travels WITH the load. The session compares both directories when
    // deciding whether a load is a no-op, so omitting it here would load without a
    // drafter and then make the first mission reload all 15 GB to attach one.
    return this.request("lmp/load_model", {
      model_dir: modelDir,
      draft_model_dir: draftModelDir,
    });
  }

  /** The runs this workspace can return to, newest first.
   *
   *  Answered from the sidecar's event log, not from extension state. The panel used to
   *  read a Memento the extension wrote itself, which meant history knew what you had
   *  ASKED for and nothing about what happened -- and could not be resumed, because the
   *  thing you would resume from lives on the sidecar's side. */
  sessions(workspaceRoot: string, limit = 50): Promise<Reply<{ sessions: SessionSummary[] }>> {
    return this.request("lmp/sessions", { workspace_root: workspaceRoot, limit });
  }

  /** Reloads a previous run's conversation into the sidecar's session.
   *
   *  Does NOT restart the run: the context comes back and the sidecar stops there, so the
   *  operator reads the history and then continues it by sending a message. `settings`
   *  travels for the same reason start_run carries it -- the model may not be loaded, and
   *  the sidecar reads model_dir and workspace_root out of it. */
  resume(runId: string, settings: RunSettings): Promise<Reply<ResumeResult>> {
    return this.request("lmp/resume", { run_id: runId, settings });
  }

  /** Gives the memory back without killing the process. The conversation goes with it. */
  unloadModel(): Promise<Reply<{ unloaded: boolean }>> {
    return this.request("lmp/unload_model", {});
  }

  /** Deliverable while the model is generating: the sidecar's reader thread sets the
   *  cancel token as soon as the message is framed (S4.3). */
  cancel(runId: string): Promise<Reply<{ accepted: boolean }>> {
    return this.request("lmp/cancel", { run_id: runId });
  }

  /** `allowWritesForRun` carries the operator's consent to the rest of THIS run's
   *  whole-file writes. Run-scoped and never persisted, unlike the command allowlist,
   *  which the extension stores in settings -- see protocol/schema.json for why the two
   *  gates need different shapes. */
  /** `allowCommandForRun` is the other half of "Always allow". The persistent rule goes
   *  to settings, which is where it belongs -- but settings reach the sidecar only at the
   *  next lmp/start, so the run that raised the card would keep asking. Both halves are
   *  sent because each covers what the other cannot. */
  approve(
    requestId: string,
    approved: boolean,
    allowWritesForRun = false,
    allowCommandForRun = false
  ): Promise<Reply<{ accepted: boolean }>> {
    return this.request("lmp/approve", {
      request_id: requestId,
      approved,
      allow_writes_for_run: allowWritesForRun,
      allow_command_for_run: allowCommandForRun,
    });
  }

  /** The answer to an lmp/edit. The sidecar BLOCKS on this: `applied:false` carries the
   *  reason and becomes a tool error the model can act on, rather than a silent no-op. */
  editApplied(
    requestId: string,
    applied: boolean,
    error: string
  ): Promise<Reply<{ accepted: boolean }>> {
    return this.request("lmp/edit_applied", { request_id: requestId, applied, error });
  }

  /** The answer to lmp/code_intel. The sidecar BLOCKS on this the same way as edit. */
  codeIntelResult(
    requestId: string,
    ok: boolean,
    error: string,
    resultText: string
  ): Promise<Reply<{ accepted: boolean }>> {
    return this.request("lmp/code_intel_result", {
      request_id: requestId,
      ok,
      error,
      result_text: resultText,
    });
  }

  /** Say something to the agent.
   *
   *  One method, two outcomes, and the caller does not choose between them: with a run
   *  in flight the text is steering and lands at the next turn boundary; with nothing
   *  running it is a follow-up and starts a run over the same conversation. `started_run`
   *  in the reply says which happened. */
  message(
    runId: string,
    text: string,
    imagePaths: string[] = [],
    settings?: RunSettings
  ): Promise<Reply<MessageResult>> {
    return this.request("lmp/message", {
      run_id: runId,
      text,
      image_paths: imagePaths,
      ...(settings ? { settings } : {}),
    });
  }

  shutdown(): Promise<Reply<{ ok: boolean }>> {
    return this.request("lmp/shutdown", {});
  }

  get protocolVersion(): string {
    return PROTOCOL_VERSION;
  }
}
