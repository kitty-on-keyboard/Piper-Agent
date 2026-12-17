// The sidebar's protocol wiring (spec S12.2).
//
// Notifications in, view messages out. What the view LOOKS like -- markup, styles, the
// typewriter, the thinking indicator -- lives in webview.ts.
//
// The transcript is one ordered feed: user turns, the answer, reasoning behind a
// disclosure (peeled off the answer body upstream by TOKEN ID, never inlined), tool rows
// where refused/denied is visually distinct from failed, verification rows carrying
// falsifiability state, and HITL cards with capability chips. The checklist and the perf
// HUD are pinned outside the feed because they are live state rather than history.

import * as crypto from "crypto";
import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import { rememberableCommand } from "./allowlist";
import { SidecarClient } from "./client";
import { webviewHtml } from "./webview";
import {
  RunSettings,
  TokenNotification,
  TurnNotification,
  ChecklistNotification,
  VerificationNotification,
  ApprovalRequestNotification,
  EditNotification,
  CodeIntelNotification,
  PerfNotification,
  ModelStatusNotification,
  NoticeNotification,
  PlanReadyNotification,
  RunEndNotification,
  SessionSummary,
} from "./protocol.generated";
import { editPreconditionError } from "./edit_version";
import { handleCodeIntel, isPathWithinWorkspace } from "./code_intel";
import {
  classifyCheckpoint,
  effectiveDraftDir,
  findSiblingMtp,
  isUsableMtp,
  pushRecent,
} from "./checkpoint";

/** One finished run, as the history panel shows it.
 *
 *  Deliberately NOT the transcript. Keeping every turn of every run in workspace state
 *  would be a slow leak that nobody reads; what a human wants weeks later is what they
 *  asked for, whether it worked, and roughly when.
 */
interface RunRecord {
  runId?: string;
  mission: string;
  reason: string;
  iterations: number;
  completed: boolean;
  at: number;
}

/** What the view needs from the extension host.
 *
 *  The sidebar can now start things -- which is the whole point of it, and was the whole
 *  bug: the composer's only path was `lmp/message` to a sidecar nobody had spawned, so
 *  typing into a fresh window posted into a void while the view said "Thinking". Starting
 *  needs the binary path, the configuration and the modal confirmations, all of which are
 *  the host's business and none of which belong in a view.
 *
 *  Four methods rather than a reference to the extension: what the view may ask the host
 *  to do should be readable in one place, and this is that place. */
/** The one message that has to name its own fix. Everything else the sidebar reports is
 *  something that went wrong; this is a thing the operator has simply not done yet, and
 *  it is the state a fresh install is in. */
const NO_MODEL =
  "No model is configured. Use the model button at the top of this panel to choose a " +
  "Qwen3 MLX checkpoint directory, or set lmPipe.modelDir in settings.";

export interface ExtensionHost {
  /** Spawns the sidecar if it is not already up -- the PROCESS, not the model. Cheap,
   *  idempotent, and holds no weights, so doing it on demand costs nothing. Returns the
   *  empty string on success, or the reason it could not. */
  ensureSidecar(): string;
  /** The current configuration, in the shape the sidecar wants. */
  settings(): RunSettings;
  /** Settings that are unusable, one message each. Empty means the run may proceed. */
  problems(settings: RunSettings): string[];
  /** The once-per-window unsandboxed confirmation (tier 3). May edit `settings` down to
   *  the sandbox; returns false if the operator backed out entirely. */
  confirmContainment(settings: RunSettings): Promise<boolean>;
  /** The once-per-window trusted-MCP confirmation. May clear `trusted` on every server;
   *  returns false if the operator backed out entirely. */
  confirmTrustedMcp(settings: RunSettings): Promise<boolean>;
  /** The once-per-window workspace `.mcp.json` spawn confirmation. Sets
   *  `allow_workspace_mcp`; returns false if the operator backed out entirely. */
  confirmWorkspaceMcp(settings: RunSettings): Promise<boolean>;
}


/**
 * A safe file extension for a dropped image, chosen from an ALLOWLIST rather than taken
 * from the drop event. The name on a DataTransfer item is attacker-influenced content: a
 * "../../.ssh/authorized_keys" would otherwise walk out of the attachments directory, and
 * a ".sh" would leave an executable in the workspace. Unknown types become .png, which is
 * what the sidecar's decoder will sniff anyway -- it reads the bytes, not the name.
 */
function extensionOf(name: string): string {
  const m = /\.([A-Za-z0-9]{1,5})$/.exec(name);
  const ext = (m ? m[1] : "").toLowerCase();
  const allowed = ["png", "jpg", "jpeg", "heic", "heif", "gif", "bmp", "tif", "tiff", "webp"];
  return allowed.includes(ext) ? `.${ext}` : ".png";
}

/** Prose for a notice code. The CODE is the contract and the wording is this side's
 *  business, so a surface can improve the sentence without the sidecar shipping a new
 *  string -- and an unrecognised code still says something true rather than nothing. */
function describeNotice(n: NoticeNotification): string {
  switch (n.code) {
    case "context_journal_unavailable":
      return "durable context is unavailable for this run, so compacted turns cannot be recovered later";
    case "mcp_server_unavailable":
      return "an MCP server did not connect, so its tools are not available";
    default:
      return n.detail || n.code;
  }
}

export class SidebarProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "lmPipe.sidebar";
  public currentRunId: string | undefined;
  /** True between the first notification of a run and its run_end. Decides whether typing
   *  into the box steers the live run or starts a follow-up -- the sidecar makes the same
   *  decision independently, so this only chooses the wording shown to the user. */
  private runInFlight = false;
  private view: vscode.WebviewView | undefined;
  private watcher: vscode.Disposable | undefined;
  /** The last model_status seen, replayed to a view that attaches later.
   *
   *  A webview is destroyed and rebuilt whenever the panel is hidden, so a state that
   *  lived only in the view would come back blank -- and blank has to mean something.
   *  Here it means "no model", which is also the sidecar's starting truth. */
  private model: ModelStatusNotification = {
    state: "unloaded",
    model_dir: "",
    detail: "",
    elapsed_ms: 0,
    // No checkpoint, so nothing supports anything. The drawer reads this as "not
    // supported here" until a real model_status says otherwise, which is the correct
    // reading of "no model" and not a placeholder.
    supports_reasoning_effort: false,
  };

  /** The mission of the run currently in flight, so run_end can file it under something
   *  a human recognises. run_end carries the outcome and not the ask. */
  private missionInFlight = "";

  /** The plan a conversational run handed over, waiting on the operator's decision.
   *
   *  Cleared when a new run starts, so an approval can never start the run that a
   *  previous, unrelated plan asked for. */
  private planReady: string | undefined;

  /** Outstanding approval cards issued by the sidecar, keyed by request_id.
   *  Webview `approve` messages must reference a live request_id and may only
   *  persist `remember` for the exact command on that card when `can_remember` is true. */
  private pendingApprovals = new Map<string, ApprovalRequestNotification>();

  constructor(
    private readonly extensionUri: vscode.Uri,
    private readonly client: SidecarClient,
    private readonly host: ExtensionHost,
    /** Where run history lives. Workspace-scoped on purpose: "what did I ask this repo to
     *  do" is a property of the repo, and a global list would mix every project together.
     *  It survives a window reload, which is the whole point -- the transcript does not. */
    private readonly memento: vscode.Memento
  ) {
    this.client.on("token", (n: TokenNotification) => this.observe(n.run_id, "token", n));
    this.client.on("turn", (n: TurnNotification) => this.observe(n.run_id, "turn", n));
    this.client.on("checklist", (n: ChecklistNotification) =>
      this.observe(n.run_id, "checklist", n)
    );
    this.client.on("verification", (n: VerificationNotification) =>
      this.observe(n.run_id, "verification", n)
    );
    this.client.on("perf", (n: PerfNotification) => this.observe(n.run_id, "perf", n));
    this.client.on("plan_ready", (n: PlanReadyNotification) => {
      // Held here as well as posted. The card's button comes back as a webview message
      // carrying nothing but "yes", because the plan is several kilobytes of markdown and
      // round-tripping it through an untrusted sender to use as a MISSION is not a thing
      // to do -- what starts the run has to be the text the sidecar sent us.
      this.planReady = n.plan;
      this.observe(n.run_id, "plan_ready", n);
    });
    this.client.on("approval_request", (n: ApprovalRequestNotification) => {
      if (n.request_id) {
        this.pendingApprovals.set(n.request_id, n);
      }
      this.observe(n.run_id, "approval", n);
    });
    this.client.on("edit", (n: EditNotification) => void this.applyEdit(n));
    this.client.on("code_intel", (n: CodeIntelNotification) =>
      void handleCodeIntel(this.client, n)
    );
    // Not run-scoped: the model outlives every run, and its state is the one thing that
    // decides whether a prompt can be answered at all.
    this.client.on("model_status", (n: ModelStatusNotification) => {
      this.model = n;
      // Unloading destroys the ContextStore in the sidecar, so the conversation this
      // side is holding a run id for no longer exists. Forgetting it here is what makes
      // the next prompt start a new run rather than a follow-up to a dead session.
      if (n.state !== "ready") {
        this.currentRunId = undefined;
        this.runInFlight = false;
        this.pendingApprovals.clear();
      }
      this.post("model", n);
    });
    // A degradation the run survived. These used to reach the event log and nowhere
    // else, which meant a run could lose its durable context store on turn one and
    // behave subtly worse for the rest of its life without anyone being told. Shown
    // once, non-modally, and never as an error: the run is still going, and interrupting
    // it with a dialog would be a worse trade than the thing being reported.
    this.client.on("notice", (n: NoticeNotification) => {
      const where = n.subject ? ` (${n.subject})` : "";
      const text = `LM_Pipe: ${describeNotice(n)}${where}`;
      if (n.severity === "error") {
        void vscode.window.showErrorMessage(text, { detail: n.detail, modal: false });
      } else {
        void vscode.window.showWarningMessage(text, { detail: n.detail, modal: false });
      }
    });
    // The sidecar died. The view is mid-"Thinking" whenever this happens during a run,
    // and nothing else will ever arrive to move it off that.
    this.client.on("exit", ({ code }: { code: number | null }) => {
      this.model = {
        state: "unloaded", model_dir: "", detail: "", elapsed_ms: 0,
        supports_reasoning_effort: false,
      };
      this.currentRunId = undefined;
      this.runInFlight = false;
      this.pendingApprovals.clear();
      this.post("model", this.model);
      this.fail(`The sidecar exited (code ${code ?? "signal"}). Nothing is loaded.`);
    });
    this.client.on("run_end", (n: RunEndNotification) => {
      // termination_reason is the one unambiguous signal for WHICH ENDING a run took
      // (S14). It is shown, not summarized away.
      this.observe(n.run_id, "run_end", n);
      this.runInFlight = false;
      this.pendingApprovals.clear();
      this.record(n);
      this.post("idle", {});
    });
  }

  /** One line of history per finished run.
   *
   *  `completed` means the model answered and, when an operator check is configured,
   *  that check's last reading passed -- the same claim the dot makes everywhere else
   *  in this UI.
   */
  private record(n: RunEndNotification): void {
    const runs = this.history();
    runs.unshift({
      runId: n.run_id,
      mission: this.missionInFlight || "(untitled run)",
      reason: n.termination_reason,
      iterations: n.iterations,
      completed: n.completed,
      at: Date.now(),
    });
    // Bounded. This is a Memento, not a database, and an unbounded list in workspace
    // state is a slow leak nobody ever looks at.
    void this.memento.update("runHistory", runs.slice(0, 50));
    this.missionInFlight = "";
  }

  private history(): RunRecord[] {
    return this.memento.get<RunRecord[]>("runHistory", []);
  }

  /** Sessions from the SIDECAR, with the local Memento as the fallback.
   *
   *  The sidecar's list is authoritative -- it is derived from the event log, which is the
   *  same stream a resume replays, so every row it returns can actually be opened. The
   *  Memento is kept for the case where there is no sidecar yet (a cold window that has
   *  never loaded a model): it still answers "what did I ask this repo to do", which is
   *  what the panel was before, and its rows are simply not resumable. */
  private async sendHistory(): Promise<void> {
    const root = this.host.settings().workspace_root;
    // No ready() here on purpose: opening the history panel must not start a sidecar or
    // load 19 GB of weights. If one is already up its list is used, and if not the panel
    // falls back to what this window remembers.
    let source = "memento";
    let runs: Array<{
      runId: string;
      mission: string;
      reason: string;
      iterations: number;
      completed: boolean;
      finished?: boolean;
      observations?: number;
      at: number;
      resumable: boolean;
    }> = [];
    if (root && this.client.running) {
      const reply = await this.client.sessions(root);
      if (!reply.error && reply.sessions && reply.sessions.length > 0) {
        source = "sidecar";
        runs = reply.sessions.map((s: SessionSummary) => ({
          runId: s.run_id,
          mission: s.mission,
          reason: s.termination_reason || (s.finished ? "" : "died mid-run"),
          iterations: s.iterations,
          completed: s.completed,
          finished: s.finished,
          observations: s.observations,
          at: Math.round(s.started_wall_ns / 1e6),
          // A minted run_id is enough. Requiring observations > 0 hid plan-heavy
          // conversations and made the row look clickable-or-not at random.
          resumable: Boolean(s.run_id),
        }));
      }
    }
    if (runs.length === 0) {
      runs = this.history().map((r) => ({
        ...r,
        runId: r.runId || "",
        resumable: Boolean(r.runId),
      }));
    }
    this.post("history", { runs, source });
  }

  /** Reopens a previous run's conversation. Restores context; does not restart the run. */
  private async resume(runId: string): Promise<void> {
    // ready() is the same gate a first prompt passes: it is what starts the sidecar and
    // loads the weights if the operator has not yet. Resuming is exactly as much of a
    // reason to do that as sending a message is.
    if (!(await this.ready())) return;
    const settings = this.host.settings();
    if (!(await this.host.confirmContainment(settings))) {
      this.fail("Cancelled: the run needs a containment choice.");
      return;
    }
    if (!(await this.host.confirmTrustedMcp(settings))) {
      this.fail("Cancelled: the run needs a trusted-MCP choice.");
      return;
    }
    if (!(await this.host.confirmWorkspaceMcp(settings))) {
      this.fail("Cancelled: the run needs a workspace-MCP choice.");
      return;
    }
    this.post("status", { text: "Resuming…" });
    const reply = await this.client.resume(runId, settings);
    // Two different failures, and both land here: `error` is the transport's (no sidecar,
    // malformed reply) and `ok === false` is the resume gate's considered refusal, which
    // carries the reason the operator needs -- which workspace, model or tool schema
    // stopped matching.
    if (reply.error || !reply.ok) {
      const why = reply.why || reply.error || "that run could not be resumed";
      this.post("status", { text: "" });
      void vscode.window.showWarningMessage("LM_Pipe: " + why);
      return;
    }
    // The pane is showing a DIFFERENT conversation from the one it has painted, so it is
    // cleared and repainted from the transcript the sidecar returned. That transcript is
    // BOUNDED (see src/surface/transcript.hpp) and `omitted` says how many leading turns
    // it left out, which the view prints rather than implying the run began where the
    // paint begins.
    this.post("resumed", {
      runId,
      mission: reply.mission ?? "",
      turns: reply.turns_restored ?? 0,
      transcript: reply.transcript ?? [],
      omitted: reply.omitted_leading ?? 0,
    });
    this.currentRunId = runId;
    this.missionInFlight = reply.mission ?? "";
  }

  /** Applies a workspace edit through VS Code, then answers the sidecar.
   *
   *  Through WorkspaceEdit rather than fs.writeFile so undo, dirty buffers and the diff
   *  UI all work -- that is the whole point of routing writes back here (S12.4).
   *
   *  EVERY path replies, including the failures. The sidecar blocks the run thread on
   *  this answer, so a throw that skipped the reply would wedge the run until its wall
   *  clock -- holding 19 GB of weights -- and the user would see a hang with no cause.
   */
  private static isProtectedControlPath(targetPath: string): boolean {
    const folders = vscode.workspace.workspaceFolders;
    if (!folders || folders.length === 0) return true;
    const abs = path.resolve(targetPath);
    for (const folder of folders) {
      const root = path.resolve(folder.uri.fsPath);
      const rel = path.relative(root, abs);
      if (rel === "" || rel === ".." || rel.startsWith(".." + path.sep) || path.isAbsolute(rel)) {
        continue;
      }
      const parts = rel.split(path.sep).filter(Boolean).map((p) => p.toLowerCase());
      if (parts.length === 0) return true;
      const top = parts[0];
      if (
        top === ".git" ||
        top === ".piper" ||
        top === ".mcp.json" ||
        top === ".agents" ||
        top === ".cursor" ||
        top === ".claude"
      ) {
        return true;
      }
      if (parts.some((p) => p === ".git")) {
        return true;
      }
      return false;
    }
    return true;
  }

  private async applyEdit(n: EditNotification): Promise<void> {
    try {
      if (!isPathWithinWorkspace(n.path)) {
        await this.client.editApplied(
          n.request_id,
          false,
          `refused edit outside workspace: ${n.path}`
        );
        return;
      }
      if (SidebarProvider.isProtectedControlPath(n.path)) {
        await this.client.editApplied(
          n.request_id,
          false,
          `refused edit to protected workspace control path: ${n.path}`
        );
        return;
      }
      const uri = vscode.Uri.file(n.path);
      const edit = new vscode.WorkspaceEdit();
      let existing: vscode.TextDocument | undefined;
      try {
        existing = await vscode.workspace.openTextDocument(uri);
      } catch {
        existing = undefined; // a new file; createFile below
      }
      // Compare against the in-memory buffer, not disk alone: a dirty human edit that
      // diverged from the sidecar's preimage must refuse rather than overwrite.
      const currentText = existing === undefined ? undefined : existing.getText();
      const precondition = editPreconditionError(
        currentText,
        n.expected_version,
        n.expected_absent
      );
      if (precondition !== undefined) {
        await this.client.editApplied(n.request_id, false, precondition);
        return;
      }
      if (existing === undefined) {
        edit.createFile(uri, { overwrite: false, ignoreIfExists: false });
        edit.insert(uri, new vscode.Position(0, 0), n.new_content);
      } else {
        const whole = new vscode.Range(
          existing.positionAt(0),
          existing.positionAt(existing.getText().length)
        );
        edit.replace(uri, whole, n.new_content);
      }
      const ok = await vscode.workspace.applyEdit(edit);
      // Saved explicitly: an applied-but-unsaved buffer means the next `shell` call --
      // a test run, a build -- reads the OLD bytes off disk, and the model would be told
      // its edit did not take. A declined save is a failed edit, never a silent success.
      if (ok) {
        const doc = await vscode.workspace.openTextDocument(uri);
        const saved = await doc.save();
        if (!saved) {
          await this.client.editApplied(
            n.request_id,
            false,
            "VS Code applied the edit but refused to save the buffer"
          );
          return;
        }
      }
      await this.client.editApplied(
        n.request_id,
        ok,
        ok ? "" : "VS Code declined to apply the edit"
      );
    } catch (err) {
      await this.client.editApplied(n.request_id, false, String(err));
    }
  }

  /** Every notification carries the run it belongs to, so the run id is READ off the
   *  stream rather than remembered from the start reply.
   *
   *  It was remembered from nowhere at all before this: `currentRunId` was declared,
   *  never assigned, and `lmPipe.cancel` read it -- so the Cancel command sent nothing
   *  and silently did nothing, for every run. Reading it here also keeps it correct
   *  across a follow-up, which mints a new run id without a start reply to carry it. */
  private observe(runId: string, kind: string, payload: unknown): void {
    if (runId) {
      this.currentRunId = runId;
      this.runInFlight = true;
    }
    this.post(kind, payload);
  }

  /** `reset` wipes the transcript, and only a DELIBERATE start over does.
   *
   *  The command-palette path is one: a new mission, a clean feed. The composer path is
   *  not -- the user's message is already on screen by the time the run begins, and
   *  clearing the feed there would delete the thing they just typed. */
  beginRun(mission: string, reset = true): void {
    this.runInFlight = true;
    this.missionInFlight = mission;
    // A new run retires any plan still waiting on a decision. Left set, the Start button
    // on a card scrolled off the top of a long transcript would begin implementing a plan
    // from a conversation two missions ago.
    this.planReady = undefined;
    this.post("run_start", {
      mission,
      reset,
      // What this run is ALLOWED to do, as opposed to what the segmented control says the
      // NEXT one will be. Those are different facts, and they diverge exactly when it
      // matters -- the control is set before a run and read at lmp/start, so a mode
      // changed mid-run shows the new word over the old behaviour.
      mode: vscode.workspace.getConfiguration("lmPipe").get<string>("mode", "agent"),
    });
  }

  /** The plan handoff: approve, and the plan becomes the mission of a fresh agent run.
   *
   *  `lmp/start` rebuilds the context store by design, and that is right here -- the plan
   *  IS the handoff artifact, and the exploratory reading behind it should not be
   *  inherited. What must not be inherited is plan mode itself, so the mode is written
   *  before the settings are read rather than overridden after. */
  private async startImplementing(): Promise<void> {
    const plan = this.planReady;
    if (plan === undefined) return;
    this.planReady = undefined;

    await this.updateSetting("mode", "agent");
    if (!(await this.ready())) return;
    const settings = this.host.settings();
    const problems = this.host.problems(settings);
    if (problems.length > 0) return this.fail(problems.join("\n"));
    if (!(await this.host.confirmContainment(settings))) {
      this.fail("Cancelled: the run needs a containment choice.");
      return;
    }
    if (!(await this.host.confirmTrustedMcp(settings))) {
      this.fail("Cancelled: the run needs a trusted-MCP choice.");
      return;
    }
    if (!(await this.host.confirmWorkspaceMcp(settings))) {
      this.fail("Cancelled: the run needs a workspace-MCP choice.");
      return;
    }
    // A fresh run, not a follow-up. Clearing the id is what makes the composer's next
    // message continue the IMPLEMENTATION rather than the planning conversation whose
    // session this would otherwise still be pointing at.
    this.currentRunId = undefined;
    this.beginRun(plan, false);
    const reply = await this.client.start_run(plan, settings);
    if (reply.error) this.fail(reply.error);
    else if (reply.run_id) this.currentRunId = reply.run_id;
  }

  /** An explicit start: the mission comes from the palette, not the composer. */
  async startRun(mission: string): Promise<void> {
    if (!(await this.ready())) return;
    const settings = this.host.settings();
    const problems = this.host.problems(settings);
    if (problems.length > 0) return this.fail(problems.join("\n"));
    if (!(await this.host.confirmContainment(settings))) return;
    if (!(await this.host.confirmTrustedMcp(settings))) return;
    if (!(await this.host.confirmWorkspaceMcp(settings))) return;
    this.beginRun(mission);
    const reply = await this.client.start_run(mission, settings);
    if (reply.error) this.fail(reply.error);
    else if (reply.run_id) this.currentRunId = reply.run_id;
  }

  /** Loads the weights on purpose, from the model chip.
   *
   *  Deliberately NOT called on activation. 19 GB of unified memory on a 48 GB machine
   *  is not something an editor should take because a panel became visible; the operator
   *  says when. Sending a prompt counts as saying when -- see ready(). */
  async loadModel(modelDir?: string): Promise<boolean> {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const dir = modelDir ?? cfg.get<string>("modelDir", "");
    if (!dir) {
      this.fail(NO_MODEL);
      return false;
    }
    const err = this.host.ensureSidecar();
    if (err) {
      this.fail(err);
      return false;
    }
    const storedDraft = cfg.get<string>("draftModelDir", "");
    const draft = effectiveDraftDir(dir, {
      speculative: cfg.get<boolean>("speculativeDecoding", true),
      draftModelDir: storedDraft,
    });
    // Persist a sibling we discovered so switching back to dense does not have to
    // find it again, and so the drawer can say whether a head is actually configured.
    if (draft && draft !== storedDraft) {
      await this.updateSetting("draftModelDir", draft);
    }
    // No await on the view: model_status carries `loading` before this settles, which is
    // the only progress there is to show for a load that owns the sidecar for a minute.
    const reply = await this.client.loadModel(dir, draft);
    if (reply.loaded !== true) {
      this.fail(reply.error || `could not load ${dir}`);
      return false;
    }
    await this.rememberRecent(dir);
    return true;
  }

  async unloadModel(): Promise<void> {
    if (!this.client.running) return;
    const reply = await this.client.unloadModel();
    if (reply.error) this.fail(reply.error);
  }

  /** Folder picker result: classify, remember, pair an MTP head on dense, then load. */
  async selectModelDir(dir: string): Promise<void> {
    const kind = classifyCheckpoint(dir);
    if (kind === "mtp") {
      await this.updateSetting("draftModelDir", dir);
      void vscode.window.showInformationMessage(
        "That folder is an MTP draft head, not a chat model. It will be used for " +
          "speculative decoding when the dense checkpoint is loaded."
      );
      return;
    }
    await this.updateSetting("modelDir", dir);
    if (kind === "dense") {
      await this.updateSetting("speculativeDecoding", true);
      await this.ensureDraftForDense(dir);
    }
    await this.loadModel(dir);
  }

  /** One-click swap to a remembered checkpoint. Does not force spec on — that is the
   *  checkbox — but never sends an MTP head at A3B. */
  async switchModelDir(dir: string): Promise<void> {
    await this.updateSetting("modelDir", dir);
    await this.loadModel(dir);
  }

  /** Everything that has to be true before a prompt can be answered: a sidecar process,
   *  and weights inside it.
   *
   *  Loading here is the one place it happens implicitly, and it is not the thing the
   *  operator asked to avoid: this fires because they sent a prompt, not because the
   *  window opened. The alternative is refusing their first message to tell them to press
   *  a button that does exactly what they already asked for. */
  private async ready(): Promise<boolean> {
    const err = this.host.ensureSidecar();
    if (err) {
      this.fail(err);
      return false;
    }
    if (this.model.state === "ready") return true;
    return this.loadModel();
  }

  private async rememberRecent(dir: string): Promise<void> {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const prev = cfg.get<string[]>("recentModelDirs", []);
    await this.updateSetting("recentModelDirs", pushRecent(prev, dir));
  }

  private async ensureDraftForDense(dir: string): Promise<void> {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const stored = cfg.get<string>("draftModelDir", "");
    if (isUsableMtp(stored)) return;
    const sibling = findSiblingMtp(dir);
    if (sibling) {
      await this.updateSetting("draftModelDir", sibling);
      return;
    }
    const picked = await vscode.window.showOpenDialog({
      canSelectFiles: false,
      canSelectFolders: true,
      canSelectMany: false,
      openLabel: "Use this MTP head",
      title: "MTP draft head for speculative decoding (model_type qwen3_5_mtp)",
    });
    const draft = picked?.[0]?.fsPath;
    if (!draft) return;
    if (!isUsableMtp(draft)) {
      void vscode.window.showWarningMessage(
        "That folder is not a usable MTP draft head (needs config.json with " +
          "model_type qwen3_5_mtp and block_size >= 2). Loading without speculation."
      );
      return;
    }
    await this.updateSetting("draftModelDir", draft);
  }

  private async reloadSpecIfNeeded(): Promise<void> {
    if (this.model.state !== "ready" && this.model.state !== "failed") return;
    const dir = vscode.workspace.getConfiguration("lmPipe").get<string>("modelDir", "");
    if (classifyCheckpoint(dir) !== "dense") return;
    await this.loadModel(dir);
  }

  /** Says what went wrong, in the feed, and puts the view back to rest.
   *
   *  Both halves matter. Every one of these used to be a discarded promise, so the view
   *  kept whatever state it had optimistically switched to -- and "Thinking" forever is
   *  the single worst thing a surface can show, because it is indistinguishable from
   *  working. */
  private fail(text: string): void {
    this.post("error", { text });
    this.runInFlight = false;
    this.post("idle", {});
  }

  private post(kind: string, payload: unknown): void {
    void this.view?.webview.postMessage({ kind, payload });
  }

  /** Writes a setting to the scope it is ALREADY defined in, falling back to global.
   *
   *  This used to write Global unconditionally, while settingsFromConfig() reads with
   *  normal resolution -- workspace before global. So a repo carrying `lmPipe.mode` in its
   *  .vscode/settings.json silently won every time: the segmented control moved, the write
   *  landed in a scope nothing read, and the run used the workspace's mode. The control
   *  was decoration, and the failure is invisible from the UI -- you set Plan, the header
   *  says Plan, and the run writes files.
   *
   *  Whether that is what happened to any particular run cannot be established after the
   *  fact, which is the other half of the problem: nothing anywhere recorded which scope
   *  the effective value came from. */
  private async updateSetting(key: string, value: unknown): Promise<void> {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const scope = cfg.inspect(key);
    const target =
      scope?.workspaceFolderValue !== undefined
        ? vscode.ConfigurationTarget.WorkspaceFolder
        : scope?.workspaceValue !== undefined
          ? vscode.ConfigurationTarget.Workspace
          : vscode.ConfigurationTarget.Global;
    await cfg.update(key, value, target);
  }

  /** Keys the drawer can read and write. Everything else stays in the Settings UI --
   *  this is the set worth changing between one run and the next. */
  private static readonly LIVE_KEYS = [
    "mode",
    // Not a run setting -- it never reaches the sidecar. It rides this path because the
    // drawer's settings channel is what already survives a webview rebuild, and a view
    // preference that forgets itself every time the panel is hidden is the bug, not the
    // feature.
    "showThinking",
    "sandboxTier",
    "autoApproveExec",
    "autoApproveWrites",
    // The operator's check. On the drawer because it is per-project and per-run -- the
    // command that proves THIS workspace builds is not the one that proved the last.
    "verifyContract",
    // Whether the checkpoint honours it is NOT on this channel -- it is not a setting,
    // it is a property of the loaded model, and it arrives with model_status so the
    // control can settle before the weights are up.
    "reasoningEffort",
    "sampling.temperature",
    "sampling.topP",
    "sampling.topK",
    "sampling.minP",
    "sampling.repetitionPenalty",
    // All three budgets, together. The turn limit is the one that keeps ending real
    // missions mid-work, and it is worthless on the drawer on its own: raised without the
    // clock it just moves the cutoff to `wall_clock` at the same wall. The stall dial is
    // here for the opposite reason -- it is what lets the clock be raised safely, since
    // it, not the clock, is what now catches a hung run.
    "maxIterations",
    "wallClockSeconds",
    "stallSeconds",
    "prompts.agent",
    "prompts.plan",
    "prompts.debug",
    "speculativeDecoding",
    "commitThink",
    "shadowCompact",
  ];

  /** Pushes current configuration into the drawer. The drawer holds no state of its
   *  own: it renders this and writes back, so it and the Settings UI cannot drift. */
  private pushSettings(): void {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const out: Record<string, unknown> = {};
    for (const key of SidebarProvider.LIVE_KEYS) out[key] = cfg.get(key);
    const modelDir = cfg.get<string>("modelDir", "");
    const draftModelDir = cfg.get<string>("draftModelDir", "");
    out.modelDir = modelDir;
    out.draftModelDir = draftModelDir;
    out.recentModelDirs = cfg.get<string[]>("recentModelDirs", []);
    out.checkpointKind = classifyCheckpoint(modelDir);
    out.hasUsableDraft = isUsableMtp(draftModelDir);
    this.post("settings", out);
  }

  resolveWebviewView(view: vscode.WebviewView): void {
    this.view = view;
    view.webview.options = { enableScripts: true, localResourceRoots: [this.extensionUri] };
    view.webview.html = this.html();
    view.webview.onDidReceiveMessage(
      (msg: {
        kind: string; id?: string; approved?: boolean; text?: string;
        key?: string; value?: unknown; remember?: string; dir?: string;
        allowWrites?: boolean;
        allowForRun?: boolean;
        // Attachments. `images` are workspace paths already written by attachImage;
        // `data` is one image's bytes, base64, on its way to becoming one of them.
        images?: string[];
        data?: string;
        name?: string;
        // The session a history row asks to reopen.
        runId?: string;
      }) => {
        if (msg.kind === "approve" && typeof msg.id === "string") {
          const pending = this.pendingApprovals.get(msg.id);
          if (!pending) return;
          this.pendingApprovals.delete(msg.id);
          const approved = msg.approved === true;
          const isCommand = typeof pending.command === "string" && pending.command.length > 0;
          const isIrreversible = pending.irreversible === true;
          const canRemember =
            approved &&
            !isIrreversible &&
            pending.can_remember === true &&
            typeof msg.remember === "string" &&
            msg.remember.length > 0 &&
            msg.remember === pending.command;
          if (canRemember) this.remember(msg.remember);
          void this.client.approve(
            msg.id,
            approved,
            approved && !isCommand && msg.allowWrites === true,
            canRemember || (approved && isCommand && !isIrreversible && msg.allowForRun === true)
          );
        }
        if (msg.kind === "cancel") {
          void vscode.commands.executeCommand("lmPipe.cancel");
        }
        if (msg.kind === "history") {
          void this.sendHistory();
        }
        if (msg.kind === "resume" && typeof msg.runId === "string") {
          void this.resume(msg.runId);
        }
        if (msg.kind === "message" && typeof msg.text === "string" && msg.text) {
          const images = Array.isArray(msg.images)
            ? msg.images.filter((img): img is string => typeof img === "string")
            : [];
          void this.send(msg.text, images);
        }
        // Bytes dropped or pasted into the pane. Written to a file here, in the HOST --
        // the webview has no filesystem, and shipping the bytes on to the sidecar would
        // put megabytes of base64 into the wire format and then into every replayed
        // transcript. The reply carries the path back so the composer can show a chip.
        if (msg.kind === "attach" && typeof msg.data === "string") {
          void this.attachImage(msg.id, msg.name, msg.data);
        }
        if (msg.kind === "load_model") void this.loadModel();
        if (msg.kind === "unload_model") void this.unloadModel();
        if (msg.kind === "pick_model") void vscode.commands.executeCommand("lmPipe.selectModel");
        if (msg.kind === "switch_model" && typeof msg.dir === "string") {
          const cfg = vscode.workspace.getConfiguration("lmPipe");
          const allowed = new Set<string>(
            [cfg.get<string>("modelDir", ""), ...cfg.get<string[]>("recentModelDirs", [])].filter(
              (d): d is string => typeof d === "string" && d.length > 0
            )
          );
          if (allowed.has(msg.dir)) {
            void this.switchModelDir(msg.dir);
          }
        }
        if (msg.kind === "ready") {
          // The view's script is up and listening -- NOW replay works. Anything posted
          // before this arrived while the webview was still parsing HTML and was
          // silently dropped, which is why the replay lives here and not below the
          // resolve: the old unconditional post raced the script load and lost often
          // enough that a loaded model showed "unloaded" after every rebuild.
          this.pushSettings();
          this.post("model", this.model);
        }
        if (msg.kind === "setting" && typeof msg.key === "string") {
          // Only the keys the drawer owns. A webview message is untrusted input, and
          // "write whatever key it names into the user's settings" is not a thing to
          // offer on trust.
          if (!SidebarProvider.LIVE_KEYS.includes(msg.key)) return;
          void this.handleWebviewSetting(msg.key, msg.value);
        }
        // The plan handoff. Carries no payload on purpose -- see `planReady`.
        if (msg.kind === "start_implementing") void this.startImplementing();
        if (msg.kind === "keep_planning") this.planReady = undefined;
      }
    );
    // No replay here: it waits for the view's "ready" message. Posting now races the
    // script load -- the webview drops messages until its listener exists -- and losing
    // that race is how a loaded model showed "unloaded" after every rebuild.
    // Settings changed elsewhere -- the Settings UI, another window, a sync -- must
    // reach the drawer too, or it would show a stale copy of state it does not own.
    this.watcher?.dispose();
    this.watcher = vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("lmPipe")) this.pushSettings();
    });
  }

  /** Adds a command to the allowlist, deduplicated.
   *
   *  Refuses a rule the matcher could never hit, as a backstop behind the card: the button
   *  is only offered when the gate says `can_remember`, but this is the function that grows
   *  a settings file the user then has to read, and a rule in there that cannot fire is a
   *  lie told in writing. Shell chaining is one condition that actually fired -- all 19
   *  dead rules in the run that prompted this carried `;` or `|`. Embedded newlines are
   *  another: they would become extra allowlist lines when settings are joined for the
   *  wire. Kept in sync with loop::is_allowlisted by matching its character set exactly;
   *  the authority is still the gate. */
  private async handleWebviewSetting(key: string, value: unknown): Promise<void> {
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const isFiniteIn = (v: unknown, lo: number, hi: number): boolean =>
      typeof v === "number" && Number.isFinite(v) && v >= lo && v <= hi;

    // Strict per-key schema validation for untrusted webview messages.
    switch (key) {
      case "mode":
        if (value !== "agent" && value !== "plan" && value !== "debug") return;
        break;
      case "reasoningEffort":
        if (value !== "" && value !== "low" && value !== "medium" && value !== "xhigh") return;
        break;
      case "sandboxTier":
        if (value !== 0 && value !== 1 && value !== 2 && value !== 3) return;
        if (value === 3 && cfg.get<number>("sandboxTier", 1) !== 3) {
          const choice = await vscode.window.showWarningMessage(
            "Switch LM_Pipe to UNSANDBOXED host execution (tier 3)? Shell commands will have your host permissions with no filesystem jail or egress denial.",
            { modal: true },
            "Enable tier 3",
            "Cancel"
          );
          if (choice !== "Enable tier 3") {
            this.pushSettings();
            return;
          }
        }
        break;
      case "autoApproveExec":
      case "autoApproveWrites":
        if (typeof value !== "boolean") return;
        if (value === true && cfg.get<boolean>(key, false) !== true) {
          const label =
            key === "autoApproveExec"
              ? "auto-approve reversible shell commands"
              : "auto-approve workspace file writes";
          const choice = await vscode.window.showWarningMessage(
            `Enable LM_Pipe ${label} without per-call approval cards?`,
            { modal: true },
            "Enable",
            "Cancel"
          );
          if (choice !== "Enable") {
            this.pushSettings();
            return;
          }
        }
        break;
      case "showThinking":
      case "speculativeDecoding":
      case "commitThink":
      case "shadowCompact":
        if (typeof value !== "boolean") return;
        break;
      case "sampling.temperature":
        if (!isFiniteIn(value, 0, 2)) return;
        break;
      case "sampling.topP":
        if (!isFiniteIn(value, 0.0001, 1)) return;
        break;
      case "sampling.topK":
        if (!isFiniteIn(value, 0, 100000)) return;
        break;
      case "sampling.minP":
        if (!isFiniteIn(value, 0, 1)) return;
        break;
      case "sampling.repetitionPenalty":
        if (!isFiniteIn(value, 0.5, 2.5)) return;
        break;
      case "maxIterations":
        if (!isFiniteIn(value, 1, 10000)) return;
        break;
      case "wallClockSeconds":
      case "stallSeconds":
        if (!isFiniteIn(value, 1, 86400)) return;
        break;
      case "prompts.agent":
      case "prompts.plan":
      case "prompts.debug":
        if (typeof value !== "string" || value.length > 65536) return;
        break;
      case "verifyContract": {
        if (typeof value !== "string" || value.length > 4096) return;
        const trimmed = value.trim();
        const prev = cfg.get<string>("verifyContract", "").trim();
        if (trimmed && trimmed !== prev) {
          const choice = await vscode.window.showWarningMessage(
            `Set LM_Pipe check command to:\n${trimmed}\n\nThis command runs automatically after edit turns.`,
            { modal: true },
            "Set check command",
            "Cancel"
          );
          if (choice !== "Set check command") {
            this.pushSettings();
            return;
          }
        }
        break;
      }
      default:
        return;
    }
    await this.updateSetting(key, value);
    if (key === "speculativeDecoding") await this.reloadSpecIfNeeded();
  }

  private remember(command: unknown): void {
    const trimmed = rememberableCommand(command);
    if (!trimmed) return;
    const cfg = vscode.workspace.getConfiguration("lmPipe");
    const current = cfg.get<string[]>("allowedCommands", []);
    if (current.includes(trimmed)) return;
    void cfg.update(
      "allowedCommands",
      [...current, trimmed],
      vscode.ConfigurationTarget.Global
    );
  }

  dispose(): void {
    this.watcher?.dispose();
  }

  /** Sends the user's text and echoes it into the transcript immediately.
   *
   *  The echo is local because the sidecar does not reflect user turns back -- it puts
   *  them in the model's context, which is a different thing from putting them on the
   *  user's screen. Without it, typing into a running agent looked like typing into a
   *  void for however long the current turn had left.
   *
   *  THREE things the text can be, and the user chooses none of them: steering for a run
   *  in flight, a follow-up over an existing conversation, or -- the case that did not
   *  exist and is why the extension appeared dead -- the mission of a brand new run. The
   *  composer is the only input this view has; it had better be able to start something.
   */
  /**
   * Writes a dropped or pasted image into the workspace and tells the view where it went.
   *
   * INSIDE THE WORKSPACE, not a system temp dir: the sidecar resolves every image path
   * through the same containment jail it uses for reads, so a path outside the root is
   * refused -- correctly, and the picture would simply never appear. `.lmp/attachments`
   * is the harness's own corner of the tree, and the agent can `view_image` anything left
   * there in a later turn.
   */
  private async attachImage(id: unknown, name: unknown, dataBase64: string): Promise<void> {
    const root = this.host.settings().workspace_root;
    if (!root) {
      this.post("attached", { id, error: "no workspace is open" });
      return;
    }
    const maxEncodedBytes = 28 * 1024 * 1024;
    const maxDecodedBytes = 20 * 1024 * 1024;
    if (dataBase64.length === 0 || dataBase64.length > maxEncodedBytes) {
      this.post("attached", { id, error: "image exceeds 20 MB limit" });
      return;
    }
    try {
      const lmpDir = path.join(root, ".lmp");
      const attDir = path.join(lmpDir, "attachments");
      for (const d of [lmpDir, attDir]) {
        try {
          if (fs.lstatSync(d).isSymbolicLink()) {
            this.post("attached", { id, error: "refused symlinked attachments directory" });
            return;
          }
        } catch {
          /* does not exist yet */
        }
      }
      const bytes = Buffer.from(dataBase64, "base64");
      if (bytes.length === 0 || bytes.length > maxDecodedBytes) {
        this.post("attached", { id, error: "invalid or oversized image payload" });
        return;
      }
      const dir = vscode.Uri.joinPath(vscode.Uri.file(root), ".lmp", "attachments");
      await vscode.workspace.fs.createDirectory(dir);
      // The extension is what names the file, never the page: a name off the drop event
      // is attacker-influenced content and `../` in it would escape the directory.
      const ext = extensionOf(typeof name === "string" ? name : "");
      const file = vscode.Uri.joinPath(dir, `${Date.now()}-${this.attachSeq++}${ext}`);
      await vscode.workspace.fs.writeFile(file, bytes);
      this.post("attached", { id, path: file.fsPath, name: typeof name === "string" ? name : "image" });
    } catch (e) {
      this.post("attached", { id, error: e instanceof Error ? e.message : String(e) });
    }
  }

  private attachSeq = 0;

  private async send(text: string, imagePaths: string[] = []): Promise<void> {
    this.post("said", { text, steering: this.runInFlight, images: imagePaths });
    if (!(await this.ready())) return;

    const settings = this.host.settings();
    if (!(await this.host.confirmContainment(settings))) {
      this.fail("Cancelled: the run needs a containment choice.");
      return;
    }
    if (!(await this.host.confirmTrustedMcp(settings))) {
      this.fail("Cancelled: the run needs a trusted-MCP choice.");
      return;
    }
    if (!(await this.host.confirmWorkspaceMcp(settings))) {
      this.fail("Cancelled: the run needs a workspace-MCP choice.");
      return;
    }

    // A run id survives its run: it is what makes the NEXT prompt a follow-up over the
    // same context rather than a fresh mission. It is cleared when the model unloads,
    // because that is when the context it names stops existing.
    if (this.currentRunId !== undefined) {
      this.runInFlight = true;
      const reply = await this.client.message(
        this.currentRunId,
        text,
        imagePaths,
        settings
      );
      if (reply.error) this.fail(reply.error);
      else if (reply.run_id) this.currentRunId = reply.run_id;
      return;
    }

    const problems = this.host.problems(settings);
    if (problems.length > 0) return this.fail(problems.join("\n"));
    this.beginRun(text, false);
    const reply = await this.client.start_run(text, settings, imagePaths);
    if (reply.error) this.fail(reply.error);
    else if (reply.run_id) this.currentRunId = reply.run_id;
  }

  private html(): string {
    // Markup, styles and the view script live in webview.ts. This class owns the
    // protocol wiring; mixing a stylesheet into it made both harder to read.
    return webviewHtml(crypto.randomBytes(16).toString("hex"));
  }
}
