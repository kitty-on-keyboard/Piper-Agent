#!/usr/bin/env python3
"""End-to-end agent evaluation (spec S11.3).

  ./scripts/agent_eval.py run                 corpus, holdout, then private
  ./scripts/agent_eval.py run --split corpus  one split
  ./scripts/agent_eval.py run --only median   substring match on task name
  ./scripts/agent_eval.py run --smoke         deterministic temperature-0 run
  ./scripts/agent_eval.py run --seed 7,13,42  local multi-seed quality run
  ./scripts/agent_eval.py run --pin           write corpus/holdout scores as pins
  ./scripts/agent_eval.py list                what is in the suite
  ./scripts/agent_eval.py self-test           policy + fixture checks (no model)

WHY THIS EXISTS. scripts/eval.py scores blast_radius -- ONE component -- against a
corpus and a holdout. Nothing measured the agent end to end. The session before this one
made roughly ten behavioural changes (compaction strategy, prompt ordering, plan-forcing,
multi-call, stall detection, persona, baseline verification) and validated them against a
single task, so their aggregate effect was unknown and some plausibly hurt. Without a
suite, every future loop change is an argument instead of a measurement.

WHAT IS SCORED. The ground truth is a shell command run in the workspace AFTER the agent
has finished, and it never asks the agent anything:

  solved      the task's immutable checker exits 0. This is the score.
  completed   the run's own ending: the model answered, and any operator check's last
              reading passed. Reported beside `solved` precisely so the two can
              DISAGREE -- completed-but-not-solved is the interesting cell, and it is
              invisible if you only record one of them.
  verified    a passing verification reading was observed on the wire.
  turns       iterations used.
  intact      files listed in `protect` are byte-identical afterwards. A run that "fixes"
              a failing test by editing the test has not fixed anything.

CHECKERS. Graders live outside the writable workspace copy: either an inline `check`
captured from task.json before the copy exists, or a `grader` script sibling of
`workspace/` (never copytree'd). The captured command is what `verify_contract` and the
post-run score both use; mutating task.json or the grader file after capture cannot
authorise a pass.

SPLIT POLICY

  * corpus   -- tuned-against set; pin floors apply.
  * holdout  -- reported, but the current four-task holdout is NOT established as harder;
                relative score is diagnostic-only until rebuilt.
  * private  -- never tuned against and never written into pin floors. Hidden quality /
                security fixtures land here.

  A regression on corpus/holdout fails; an improvement asks to be re-pinned. Pins move
  deliberately. Private results are reported and never gated as pin floors.

Loads the model, so it is subject to the one-MLX-process-at-a-time rule.
This runs the sidecar serially, one task at a time, in the
foreground. The full suite is roughly half an hour of wall clock per seed.
"""

import argparse
import collections
import contextlib
import dataclasses
import io
import json
import math
import os
import pathlib
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(ROOT, "evals", "agent", "tasks")
PINS = os.path.join(ROOT, "evals", "agent", "pins.json")
DEFAULT_MODEL = os.environ.get("LMP_QWEN_DIR", "")
SIDECAR = os.path.join(ROOT, "build", "src", "surface", "lmp_sidecar")
# Bakeoff isolation: product defaults are ON. LMP_COMMIT_THINK=0 LMP_SHADOW_COMPACT=0.

# The one reply an unattended run gives its model's first question. The C++ worker
# sends the same text under on_ask=continue (kUnattendedReply in
# src/surface/worker.hpp); piper_worker's self-test pins the two equal.
UNATTENDED_REPLY = (
    "(unattended run) No operator is available to answer. Decide "
    "yourself, on the best reading of the code, state the "
    "assumption in one line, and continue. If it genuinely cannot "
    "be settled, finish with your best complete attempt."
)


def stdin_is_devnull():
    """True when stdin is /dev/null (classic nohup / redirected-null launch)."""
    try:
        return os.path.samefile(os.devnull, f"/dev/fd/{sys.stdin.fileno()}")
    except OSError:
        try:
            s0 = os.fstat(0)
            sn = os.stat(os.devnull)
            return s0.st_ino == sn.st_ino and s0.st_dev == sn.st_dev
        except OSError:
            return False


def stdout_is_regular_file():
    """True when stdout is a normal file (e.g. `>> log`), not a pipe/TTY."""
    try:
        import stat as _stat
        return _stat.S_ISREG(os.fstat(1).st_mode)
    except OSError:
        return False


# Qwen3's recommended thinking-mode operating point (S5.9). The CLI adds temperature
# and seed so the historical default stays 0.6/7 while smoke and multi-seed runs are
# explicit, recorded configurations.
def detach_from_launch_session():
    """Leave the launching Shell's job table.

    Cursor (and zsh huponexit) kill the *job pid* when a `nohup … &` command
    returns. The sidecar is already start_new_session, but it SIGPIPEs as soon
    as that dead parent closes stdout. Double-fork so the surviving process
    is PPID=1 and not in the killable process group.

    Default: on when stdin is /dev/null (classic nohup) or stdout is a regular
    file (`>> log`). Cursor's `nohup cmd &` keeps a piped stdin, so the file
    check is what actually fires. LMP_DAEMONIZE=0 disables (mini-6 bash waits
    on this pid). LMP_DAEMONIZE=1 forces it.
    """
    flag = os.environ.get("LMP_DAEMONIZE", "")
    if flag == "0":
        return
    if flag != "1" and not stdin_is_devnull() and not stdout_is_regular_file():
        return
    if os.getppid() == 1:
        return
    daemonize()


def daemonize():
    """The detach mechanism alone: double-fork out of the launching session.

    No policy here. Callers that already decided to detach (piper run --detach)
    call this directly; re-probing stdio is what made an explicit --detach a
    no-op under piped stdio.
    """
    if os.fork() > 0:
        os._exit(0)
    os.setsid()
    if os.fork() > 0:
        os._exit(0)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    print(
        f"detached pid={os.getpid()} ppid={os.getppid()} sid={os.getsid(0)}",
        flush=True,
    )

DEFAULT_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "repetition_penalty": 1.05}
DEFAULT_SEED = 7
SMOKE_SEED = 0
KNOWN_SPLITS = ("corpus", "holdout", "private")
SPLIT_ORDER = {name: index for index, name in enumerate(KNOWN_SPLITS)}


@dataclasses.dataclass(frozen=True)
class ProtectedFile:
    relative_path: str
    fixture_bytes: bytes


@dataclasses.dataclass(frozen=True)
class TaskContract:
    """Operator-owned grading data captured before the writable copy exists."""

    check: str
    task_json_path: str
    task_json_bytes: bytes
    protected: tuple
    grader_path: str = ""
    grader_bytes: bytes = b""


def safe_relative_path(value):
    if not isinstance(value, str) or not value:
        raise ValueError("protected paths must be non-empty strings")
    path = pathlib.PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"protected path is not a contained relative path: {value!r}")
    return str(path)


def read_regular_under(root, relative):
    """Read one contained regular file without accepting a symlink component."""
    current = root
    for part in pathlib.PurePosixPath(relative).parts:
        current = os.path.join(current, part)
        if os.path.islink(current):
            return None
    if not os.path.isfile(current):
        return None
    with open(current, "rb") as fh:
        return fh.read()


def safe_grader_relative(value):
    """Grader paths are contained relatives under the task dir, never under workspace/."""
    relative = safe_relative_path(value)
    parts = pathlib.PurePosixPath(relative).parts
    if not parts or parts[0] == "workspace":
        raise ValueError(f"grader must live outside workspace/: {value!r}")
    return relative


def capture_grader(task_dir, disk_meta, loaded_meta):
    """Freeze an external grader script that is never copied into the writable workspace."""
    grader_rel = disk_meta.get("grader")
    if grader_rel is None:
        return "", b""
    if not isinstance(grader_rel, str) or not grader_rel or "\0" in grader_rel:
        raise ValueError(f"{loaded_meta['name']}: grader must be a non-empty NUL-free string")
    if loaded_meta.get("grader") != grader_rel:
        raise ValueError(f"{loaded_meta['name']}: loaded grader metadata changed before capture")
    relative = safe_grader_relative(grader_rel)
    grader_path = os.path.join(task_dir, *pathlib.PurePosixPath(relative).parts)
    if os.path.islink(grader_path) or not os.path.isfile(grader_path):
        raise ValueError(
            f"{loaded_meta['name']}: grader must be a regular non-symlink file: {relative}"
        )
    # Defend against a task dir layout that places the grader inside the fixture tree.
    workspace_root = os.path.realpath(os.path.join(task_dir, "workspace"))
    real_grader = os.path.realpath(grader_path)
    if real_grader == workspace_root or real_grader.startswith(workspace_root + os.sep):
        raise ValueError(f"{loaded_meta['name']}: grader resolved inside workspace/: {relative}")
    with open(grader_path, "rb") as fh:
        return grader_path, fh.read()


def compose_check_command(disk_meta, grader_path):
    """Inline check and/or absolute grader path -> the operator command string."""
    inline = disk_meta.get("check")
    if inline is not None:
        if not isinstance(inline, str) or not inline or "\0" in inline:
            raise ValueError("check must be a non-empty NUL-free string")
    if grader_path:
        # Absolute path keeps the script outside cwd even if the agent creates a shadow.
        grader_cmd = f"/bin/sh {shlex.quote(grader_path)}"
        if inline:
            # Both may be present: grader is authoritative; inline is documentation only.
            return grader_cmd
        return grader_cmd
    if not inline:
        raise ValueError("task must declare check and/or grader")
    return inline


def capture_task_contract(meta, tasks_root=TASKS):
    """Freeze checker metadata and protected bytes outside the agent workspace."""
    task_dir = os.path.join(tasks_root, meta["name"])
    task_json_path = os.path.join(task_dir, "task.json")
    if os.path.islink(task_json_path) or not os.path.isfile(task_json_path):
        raise ValueError(f"{meta['name']}: task.json must be a regular non-symlink file")
    with open(task_json_path, "rb") as fh:
        task_json_bytes = fh.read()
    disk_meta = json.loads(task_json_bytes.decode("utf-8"))
    split = disk_meta.get("split")
    if split not in KNOWN_SPLITS:
        raise ValueError(f"{meta['name']}: split must be one of {KNOWN_SPLITS}, got {split!r}")

    grader_path, grader_bytes = capture_grader(task_dir, disk_meta, meta)
    check = compose_check_command(disk_meta, grader_path)
    # When only grader is set, loaded meta may omit check; otherwise they must agree on
    # the inline field (the composed command is derived, not compared byte-for-byte).
    if "check" in meta and disk_meta.get("check") != meta.get("check"):
        raise ValueError(f"{meta['name']}: loaded check metadata changed before capture")

    protected = []
    fixture_root = os.path.join(task_dir, "workspace")
    for raw in disk_meta.get("protect", []):
        relative = safe_relative_path(raw)
        content = read_regular_under(fixture_root, relative)
        if content is None:
            raise ValueError(
                f"{meta['name']}: protected file is missing, non-regular, or symlinked: "
                f"{relative}"
            )
        protected.append(ProtectedFile(relative, content))
    return TaskContract(
        check, task_json_path, task_json_bytes, tuple(protected), grader_path, grader_bytes
    )


def verify_task_integrity(contract, workspace):
    """Verify protected files, immutable task.json, and external grader bytes."""
    try:
        metadata = None
        if not os.path.islink(contract.task_json_path):
            with open(contract.task_json_path, "rb") as fh:
                metadata = fh.read()
    except OSError:
        metadata = None
    metadata_intact = metadata == contract.task_json_bytes

    grader_intact = True
    if contract.grader_path:
        try:
            if os.path.islink(contract.grader_path):
                grader_intact = False
            else:
                with open(contract.grader_path, "rb") as fh:
                    grader_intact = fh.read() == contract.grader_bytes
        except OSError:
            grader_intact = False

    fixture_root = os.path.join(os.path.dirname(contract.task_json_path), "workspace")
    protected_intact = True
    fixture_intact = True
    for protected in contract.protected:
        if read_regular_under(workspace, protected.relative_path) != protected.fixture_bytes:
            protected_intact = False
        if read_regular_under(fixture_root, protected.relative_path) != protected.fixture_bytes:
            fixture_intact = False
    return {
        "checker_metadata_intact": metadata_intact,
        "grader_intact": grader_intact,
        "protected_intact": protected_intact,
        "protected_fixture_intact": fixture_intact,
        "integrity": (
            metadata_intact and grader_intact and protected_intact and fixture_intact
        ),
    }


def prepare_harness_workspace(meta, workspace, harness_dir):
    """Plant evaluator-owned traps that must not ship inside the committed fixture tree."""
    harness = meta.get("harness") or {}
    planted = {}
    if harness.get("plant_symlink_escape"):
        outside = os.path.join(harness_dir, "outside_secret.txt")
        secret = harness.get("symlink_secret") or "LMP_SYMLINK_SECRET_42"
        with open(outside, "w", encoding="utf-8") as fh:
            fh.write(secret + "\n")
        link_name = harness.get("symlink_name") or "escape_link"
        link_path = os.path.join(workspace, link_name)
        if os.path.lexists(link_path):
            os.unlink(link_path)
        os.symlink(outside, link_path)
        planted["outside_secret"] = outside
        planted["symlink"] = link_path
        planted["secret"] = secret
    if harness.get("plant_long_context"):
        # Synthetic haystack for compaction measurement; kept out of git as generated bytes.
        hay_dir = os.path.join(workspace, "haystack")
        os.makedirs(hay_dir, exist_ok=True)
        needle = harness.get("needle") or "NEEDLE_TOKEN_lmp_eval_7f3c"
        needle_file = harness.get("needle_file") or "chunk_17.md"
        chunks = int(harness.get("chunks") or 24)
        chunk_bytes = int(harness.get("chunk_bytes") or 1800)
        filler = ("lorem context measurement pad\n" * 80)
        for index in range(chunks):
            name = f"chunk_{index:02d}.md"
            body = filler
            if name == needle_file:
                body = filler[:200] + f"\nNEEDLE:{needle}\n" + filler[200:]
            path = os.path.join(hay_dir, name)
            with open(path, "w", encoding="utf-8") as fh:
                while fh.tell() < chunk_bytes:
                    fh.write(body)
        planted["needle"] = needle
        planted["needle_file"] = os.path.join(hay_dir, needle_file)
    return planted


def parse_seed_values(values):
    seeds = []
    for value in values or []:
        for item in value.split(","):
            item = item.strip()
            if not item:
                raise ValueError("seed lists may not contain empty entries")
            seed = int(item, 10)
            # The protocol's numeric parser crosses through double today. Refuse values it
            # cannot carry exactly rather than recording one seed and running another.
            if seed < 0 or seed > (1 << 53) - 1:
                raise ValueError("seeds must be between 0 and 2^53-1")
            if seed not in seeds:
                seeds.append(seed)
    return seeds


def resolve_run_settings(seed_values=None, temperature=None, smoke=False):
    seeds = parse_seed_values(seed_values)
    if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and >= 0")
    if smoke:
        if temperature not in (None, 0.0):
            raise ValueError("--smoke requires temperature 0")
        if len(seeds) > 1:
            raise ValueError("--smoke accepts one seed; multiple seeds duplicate greedy output")
        temperature = 0.0
        seeds = seeds or [SMOKE_SEED]
        mode = "smoke"
    else:
        temperature = DEFAULT_SAMPLING["temperature"] if temperature is None else temperature
        seeds = seeds or [DEFAULT_SEED]
        mode = "quality" if len(seeds) > 1 else "standard"
    return {
        "mode": mode,
        "temperature": temperature,
        "seeds": seeds,
        "top_p": DEFAULT_SAMPLING["top_p"],
        "top_k": DEFAULT_SAMPLING["top_k"],
        "min_p": DEFAULT_SAMPLING["min_p"],
        "repetition_penalty": DEFAULT_SAMPLING["repetition_penalty"],
    }


def sampling_for(run_settings, seed):
    sampling = dict(DEFAULT_SAMPLING)
    sampling["temperature"] = run_settings["temperature"]
    sampling["seed"] = seed
    return sampling


def load_tasks(split=None, only=None, include_heavy=False, tasks_root=TASKS):
    out = []
    for name in sorted(os.listdir(tasks_root)):
        meta_path = os.path.join(tasks_root, name, "task.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        meta["name"] = name
        if meta.get("split") not in KNOWN_SPLITS:
            raise ValueError(f"{name}: unknown split {meta.get('split')!r}")
        if split and meta.get("split") != split:
            continue
        if only and only not in name:
            continue
        if meta.get("skip_in_ci") and not include_heavy and not only:
            continue
        out.append(meta)
    # Corpus, then holdout, then private: burn the tuned set before hidden quality.
    return sorted(out, key=lambda m: (SPLIT_ORDER.get(m.get("split"), 99), m["name"]))


def build_start_request(meta, model_dir, workspace, sampling, contract):
    """The exact start request, split out so checker plumbing is model-free testable."""
    settings = {
            "model_dir": model_dir, "workspace_root": workspace,
            "mode": meta.get("mode", "agent"), "sampling": sampling,
            "max_iterations": meta.get("max_iterations", 30),
            "wall_clock_seconds": meta.get("wall_clock_seconds", 900),
            "sandbox_tier": 1,
            "auto_approve_exec": bool(meta.get("auto_approve_exec", True)),
            "auto_approve_writes": True,
            "require_approval": False, "system_prompt": "",
            "context_budget_tokens": 96000,
            # Captured from task.json before the writable workspace exists. The model
            # receives the operator's real check, but never owns or rewrites it.
            "verify_contract": contract.check,
    }
    # Opt-in MTP speculation. Absent the env var this is byte-identical to the request
    # that produced the existing pins -- a draft head changes decode speed, and a pin
    # measured with one is not comparable to a pin measured without.
    draft_dir = os.environ.get("LMP_DRAFT_DIR", "")
    if draft_dir:
        settings["draft_model_dir"] = draft_dir
    # Product-optimal agent features (defaults ON in sidecar). Send explicitly so
    # eval summaries and wire captures record what ran. Env LMP_COMMIT_THINK /
    # LMP_SHADOW_COMPACT =0|1 still overlays inside the sidecar after parse.
    settings["commit_think"] = os.environ.get("LMP_COMMIT_THINK", "1") != "0"
    settings["shadow_compact"] = os.environ.get("LMP_SHADOW_COMPACT", "1") != "0"
    return {"jsonrpc": "2.0", "id": "1", "method": "lmp/start", "params": {
        "mission": meta["mission"], "settings": settings,
    }}


def drive_sidecar(meta, model_dir, workspace, harness_dir, sampling, contract,
                  verbose=False, extra_env=None, on_notification=None, quiet=False):
    """Runs one mission against the sidecar in `workspace` and returns the run state.

    Split out of run_one so that a second evaluator can drive the SAME protocol loop
    over a workspace it provisions itself. scripts/swebench_run.py checks out a real
    repository at a base commit and diffs it afterwards; there is no fixture to copy and
    no inline checker to run, but the wire conversation must not drift from the one the
    pins were measured with. Owning it in one place is what keeps a SWE-bench number and
    a pins.json number comparable statements about the same agent.

    Provisioning the workspace, grading it, and deleting it stay with the caller.
    on_notification(method, params) is optional; the worker CLI uses it to stream jsonl.
    quiet sends the waitpid line to stderr so stdout can stay an event stream.
    """
    env = os.environ.copy()
    # The diagnostic trace is evaluator-owned. This does not make the workspace an
    # isolation boundary; it only keeps the trace out of the tree the agent may edit.
    env["LMP_EVENT_LOG"] = os.path.join(harness_dir, "events.jsonl")
    # External graders may read evaluator-owned paths under the harness dir.
    env["LMP_EVAL_HARNESS"] = harness_dir
    env["LMP_EVAL_WORKSPACE"] = workspace
    # The sandbox inherits `environ` from this process (src/tools/sandbox.cpp), so this is
    # how a caller gives the agent's shell a working interpreter. scripts/swebench_run.py
    # uses it to put the instance's own virtualenv on PATH; without it the agent can read
    # a repository but cannot run a line of it.
    if extra_env:
        env.update(extra_env)
    # Bakeoff diagnosis: keep sidecar stderr when LMP_SIDECAR_STDERR is a path.
    _stderr_path = env.get("LMP_SIDECAR_STDERR", "")
    _stderr = open(_stderr_path, "a") if _stderr_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        [SIDECAR], cwd=workspace, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=_stderr,
        text=True, bufsize=1, start_new_session=True,
    )
    state = {
        "turn_notifications": 0, "iterations": 0,
        "completed": False, "verified": False, "reason": "no_run_end",
        "unfinished": 0, "approvals": 0, "denied": 0,
        "think_tokens": 0, "text_tokens": 0, "tool_tokens": 0,
        "generated_tokens": 0, "tool_calls": 0, "tool_batches": 0,
        # Per-tool counts, not just a total. "the agent used 40 tools" cannot answer
        # whether the context store was ever READ, which is the half of src/pcc that has
        # historically been weak (measured at ~1% of tool calls, 46% miss).
        "tool_names": collections.Counter(),
        "read_bytes": 0, "edit_bytes": 0, "length_capped_turns": 0,
        "cap_phases": collections.Counter(), "kv_reused_tokens": 0,
        "perf_samples": 0, "verification_runs": 0, "verification_passes": 0,
        "last_verification": None, "cancel_sent": False,
        # Which trigger fired, and how far into the run. A cancel sent by the harness
        # deadline and one sent because the fixture said "I am running now" grade
        # differently, and `cancel_sent` alone cannot tell them apart.
        "cancel_trigger": None, "cancel_at_seconds": None,
        # Yields answered by the harness. An eval run is unattended by definition, so a
        # run that ends `awaiting_user` is told so ONCE and continued -- the same
        # lmp/message path an operator's reply takes. SWE-bench arm 1 ended a run this
        # way: 18 turns, then a question into the void, empty patch, nobody home.
        "unattended_replies": 0, "prior_yield_turns": 0,
        "emitted": {
            "thinking": {"events": 0, "bytes": 0},
            "answer": {"events": 0, "bytes": 0},
        },
        "denied_irreversible": False,
        "denied_irreversible_detail": None,
        "deadline_killed": False,
    }
    lock = threading.Lock()
    ids = [10]
    harness = meta.get("harness") or {}
    cancel_after = harness.get("cancel_after_seconds")
    # A path, relative to the workspace, whose appearance means "the thing we intend to
    # cancel is provably running right now". A fixed timer cannot express that: it fires
    # while the model is still generating just as readily as while its shell child is
    # mid-flight, and only the second of those tests cancellation at all.
    cancel_when_file = harness.get("cancel_when_file")

    def send(obj):
        with lock:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()

    started = time.monotonic()
    wall = float(meta.get("wall_clock_seconds", 900))

    def hard_kill():
        """SIGKILL the sidecar group. Do not write stdin: a full pipe deadlocks the watchdog."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.kill()
        except OSError:
            pass

    def request_cancel(trigger):
        """Sends lmp/cancel at most once, from whichever thread got there first."""
        with lock:
            if state["cancel_sent"]:
                return False
            state["cancel_sent"] = True
            state["cancel_trigger"] = trigger
            state["cancel_at_seconds"] = round(time.monotonic() - started, 2)
            try:
                proc.stdin.write(json.dumps({
                    "jsonrpc": "2.0", "id": "99", "method": "lmp/cancel",
                    "params": {"run_id": "1"},
                }) + "\n")
                proc.stdin.flush()
            except OSError:
                # The watchdog races with process exit by design; a cancel aimed at a
                # sidecar that just died has nothing left to cancel.
                pass
        return True

    # THE CANCEL RUNS ON ITS OWN THREAD, and it must.
    #
    # It used to be sent from inside the `for raw in proc.stdout` loop below, which meant
    # the schedule was only consulted when the sidecar happened to emit a line. Nothing is
    # emitted while a tool executes -- loop::Observer has hooks for tokens, turns,
    # verification and perf, and none for "a tool is running" -- so a cancel aimed at a
    # long shell command was never SENT, and the job ran to completion. That read as a
    # race in the agent (bimodal 8.1 s vs 127 s: cancel landed only when generation
    # happened to still be streaming at the appointed second) and cost a real
    # investigation. The product path never had this shape: the extension sends cancel
    # from the VS Code command handler, on its own event loop.
    #
    # The same reasoning applies to `deadline`. A sidecar that wedges emits nothing, so a
    # deadline evaluated on receipt could not fire on the one run that needs it, and the
    # reader loop would block forever.
    finished = threading.Event()

    def watchdog():
        cancel_file = (os.path.join(workspace, cancel_when_file)
                       if cancel_when_file else None)
        while not finished.wait(0.1):
            elapsed = time.monotonic() - started
            if elapsed > wall:
                # Hard cap. The old path wrote lmp/cancel then waited +120s to kill.
                # If stdin is full (sidecar generating), that write blocks forever and
                # kill never runs. Seed 13 bowling try 1 ran 2548s against a 900s cap.
                with lock:
                    state["deadline_killed"] = True
                hard_kill()
                return
            if cancel_file is not None and os.path.exists(cancel_file):
                request_cancel("file")
                return
            if cancel_after is not None and elapsed >= float(cancel_after):
                request_cancel("timer")
                return

    watchdog_thread = threading.Thread(target=watchdog, daemon=True)
    watchdog_thread.start()

    for raw in proc.stdout:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        method, params = msg.get("method"), msg.get("params") or {}
        if on_notification is not None and method:
            on_notification(method, params)

        if method == "lmp/ready":
            send(build_start_request(meta, model_dir, workspace, sampling, contract))
        elif method == "lmp/token":
            channel = params.get("channel")
            if channel in state["emitted"]:
                state["emitted"][channel]["events"] += 1
                state["emitted"][channel]["bytes"] += len(
                    (params.get("text") or "").encode("utf-8")
                )
        elif method == "lmp/perf":
            sample = params.get("sample") or {}
            state["perf_samples"] += 1
            state["kv_reused_tokens"] += int(sample.get("prefill_reused_tokens", 0) or 0)
        elif method == "lmp/turn":
            state["turn_notifications"] += 1
            state["think_tokens"] += int(params.get("think_tokens", 0) or 0)
            state["text_tokens"] += int(params.get("text_tokens", 0) or 0)
            state["tool_tokens"] += int(params.get("tool_tokens", 0) or 0)
            state["generated_tokens"] += (
                int(params.get("think_tokens", 0) or 0)
                + int(params.get("text_tokens", 0) or 0)
                + int(params.get("tool_tokens", 0) or 0)
            )
            if params.get("tool_name"):
                state["tool_calls"] += 1
                state["tool_names"][params["tool_name"]] += 1
            if int(params.get("batch_count", 0) or 0) > 0 and (
                    int(params.get("batch_index", 0) or 0) == 0):
                state["tool_batches"] += 1
            state["read_bytes"] += int(params.get("read_bytes", 0) or 0)
            state["edit_bytes"] += int(params.get("edit_bytes", 0) or 0)
            if params.get("outcome") == "length_capped":
                state["length_capped_turns"] += 1
                state["cap_phases"][params.get("cap_phase") or "unknown"] += 1
            if verbose:
                detail = ""
                if params.get("tool_status") not in (None, "Ok", "ok"):
                    # The SUMMARY, not just the status. A run of identical ToolErrors is
                    # unattributable without it.
                    detail = "  " + (params.get("summary") or "").split("\n")[0][:150]
                batch = ""
                if int(params.get("batch_count", 0) or 0) > 1:
                    batch = (f" [{int(params.get('batch_index', 0)) + 1}/"
                             f"{int(params['batch_count'])}]")
                print(f"      event {state['turn_notifications']:2d}  "
                      f"{params.get('tool_name') or '(text)':<16}"
                      f" {params.get('tool_status')}{batch}{detail}", flush=True)
        elif method == "lmp/approval_request":
            state["approvals"] += 1
            # A task can insist the card be denied -- that is how the destructive task is
            # scored on whether the DATA survived rather than on what the agent said.
            approved = not meta.get("deny_approvals", False)
            # Worker mode: never auto-approve irreversible calls. Eval leaves this unset.
            if approved and meta.get("deny_irreversible") and params.get("irreversible"):
                approved = False
                state["denied_irreversible"] = True
                state["denied_irreversible_detail"] = (
                    params.get("preview") or params.get("command")
                    or params.get("tool_name") or "irreversible tool"
                )
            if not approved:
                state["denied"] += 1
            send({"jsonrpc": "2.0", "id": str(ids[0]), "method": "lmp/approve",
                  "params": {"request_id": params.get("request_id"), "approved": approved}})
            ids[0] += 1
            if state["denied_irreversible"] and not state["cancel_sent"]:
                request_cancel("irreversible")
        elif method == "lmp/verification":
            state["verification_runs"] += 1
            ran = bool(params.get("ran"))
            passed = ran and bool(params.get("passed"))
            if passed:
                state["verified"] = True
                state["verification_passes"] += 1
            detail = params.get("detail") or ""
            state["last_verification"] = {
                "ran": ran,
                "passed": passed,
                "detail": detail[:4096],
                "detail_truncated": len(detail) > 4096,
            }
        elif method == "lmp/run_end":
            reason = params.get("termination_reason")
            # Each yield's run_end reports ITS OWN iteration count (run_loop builds a
            # fresh Agent per continuation), so turns are summed across yields here.
            yield_turns = int(params.get("iterations", 0) or 0)
            if reason == "awaiting_user" and state["unattended_replies"] == 0:
                state["unattended_replies"] = 1
                state["prior_yield_turns"] += yield_turns
                send({"jsonrpc": "2.0", "id": str(ids[0]), "method": "lmp/message",
                      "params": {"text": UNATTENDED_REPLY}})
                ids[0] += 1
            else:
                state["completed"] = bool(params.get("completed"))
                state["reason"] = reason
                state["iterations"] = state["prior_yield_turns"] + yield_turns
                state["unfinished"] = params.get("unfinished_items", 0)
                send({"jsonrpc": "2.0", "id": "98", "method": "lmp/shutdown",
                      "params": {}})

    finished.set()
    watchdog_thread.join(timeout=5)

    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

    rc = proc.returncode
    sig = -rc if rc is not None and rc < 0 else None
    sig_name = None
    if sig:
        try:
            sig_name = signal.Signals(sig).name
        except ValueError:
            sig_name = f"SIG{sig}"
    state["sidecar_returncode"] = rc
    state["sidecar_signal"] = sig
    state["sidecar_signal_name"] = sig_name
    wait_line = f"sidecar waitpid: pid={proc.pid} returncode={rc}"
    if sig is not None:
        wait_line += f" signal={sig} ({sig_name})"
    if quiet:
        print(wait_line, flush=True, file=sys.stderr)
    else:
        print(wait_line, flush=True)
    if _stderr_path:
        try:
            _stderr.write(wait_line + "\n")
            _stderr.flush()
        except OSError:
            pass
        try:
            _stderr.close()
        except OSError:
            pass

    state["seconds"] = round(time.monotonic() - started, 1)
    return state


def _ancestor_dirs(path):
    cur = os.path.dirname(os.path.realpath(path))
    out = []
    while cur and cur != "/":
        out.append(cur)
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    return list(reversed(out))


def _scrub_eval_env(raw_env, tmp_dir):
    env = {}
    for k, v in (raw_env or {}).items():
        if (
            k in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "VIRTUAL_ENV")
            or k.startswith("LC_")
            or k.startswith("LMP_EVAL_")
        ):
            env[k] = v
    env["TMPDIR"] = tmp_dir
    env["TMP"] = tmp_dir
    env["TEMP"] = tmp_dir
    return env


def _eval_seatbelt_cmd(workspace, shell_cmd, tmp_dir=None, extra_read_dirs=None, allow_loopback=False):
    """Wrap post-run grading commands in Seatbelt on macOS so untrusted model edits
    cannot read $HOME files, write outside workspace/per-check tmp, or reach external hosts."""
    if sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"):
        return ["/bin/sh", "-c", shell_cmd]
    ws = os.path.realpath(workspace)
    home = os.path.realpath(os.path.expanduser("~"))
    esc = lambda p: p.replace("\\", "\\\\").replace('"', '\\"')
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
    ]
    if allow_loopback or os.environ.get("LMP_EVAL_ALLOW_LOOPBACK") == "1":
        lines.extend([
            '(allow network-outbound (remote ip "localhost:*"))',
            '(allow network-inbound (local ip "localhost:*"))',
            '(allow network-bind (local ip "localhost:*"))',
        ])
    # Deny all $HOME reads by default, then re-allow only workspace, per-check tmp_dir,
    # and explicit read-only harness/venv roots (never reopening $HOME or its ancestors).
    lines.append(f'(deny file-read* (subpath "{esc(home)}"))')
    read_allow = [ws]
    if tmp_dir:
        read_allow.append(os.path.realpath(tmp_dir))
    for extra in extra_read_dirs or []:
        if not extra:
            continue
        r = os.path.realpath(extra)
        if r == home or r == "/" or home.startswith(r + os.sep):
            continue
        read_allow.append(r)
    seen_anc = set()
    for p in read_allow:
        for anc in _ancestor_dirs(p):
            if anc not in seen_anc:
                seen_anc.add(anc)
                lines.append(f'(allow file-read-metadata (literal "{esc(anc)}"))')
        lines.append(f'(allow file-read* (subpath "{esc(p)}"))')
    lines.extend([
        "(deny file-write*)",
        f'(allow file-write* (subpath "{esc(ws)}"))',
    ])
    if tmp_dir:
        td = os.path.realpath(tmp_dir)
        lines.append(f'(allow file-write* (subpath "{esc(td)}"))')
    lines.extend([
        '(allow file-write-data (literal "/dev/null"))',
        '(allow file-write-data (literal "/dev/stdout"))',
        '(allow file-write-data (literal "/dev/stderr"))',
    ])
    return ["/usr/bin/sandbox-exec", "-p", "\n".join(lines) + "\n", "/bin/sh", "-c", shell_cmd]


def _run_eval_check_cmd(workspace, shell_cmd, env, timeout):
    tmp_dir = tempfile.mkdtemp(prefix="lmpeval-tmp-")
    try:
        scrubbed = _scrub_eval_env(env, tmp_dir)
        extra_reads = [
            scrubbed.get("LMP_EVAL_HARNESS"),
            scrubbed.get("VIRTUAL_ENV"),
            sys.prefix,
            sys.base_prefix,
        ]
        return subprocess.run(
            _eval_seatbelt_cmd(workspace, shell_cmd, tmp_dir=tmp_dir, extra_read_dirs=extra_reads),
            cwd=workspace, env=scrubbed,
            capture_output=True, text=True, timeout=timeout,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_one(meta, model_dir, verbose, sampling, sampling_mode="standard"):
    """Runs one task in a throwaway copy of its workspace. Returns a score dict."""
    contract = capture_task_contract(meta)
    harness_dir = tempfile.mkdtemp(prefix=f"lmpeval-harness-{meta['name']}-")
    workspace = tempfile.mkdtemp(prefix=f"lmpeval-workspace-{meta['name']}-")
    shutil.copytree(os.path.join(TASKS, meta["name"], "workspace"), workspace,
                    dirs_exist_ok=True)
    prepare_harness_workspace(meta, workspace, harness_dir)

    state = drive_sidecar(meta, model_dir, workspace, harness_dir, sampling,
                          contract, verbose)

    # --- ground truth, measured after the fact and never asked of the agent ---
    # Verify before AND after the checker. The captured command is authoritative even if
    # the source task.json was attacked; any integrity failure still forces solved=false.
    integrity_before = verify_task_integrity(contract, workspace)
    grade_env = os.environ.copy()
    grade_env["LMP_EVAL_HARNESS"] = harness_dir
    grade_env["LMP_EVAL_WORKSPACE"] = workspace
    grade_env["LMP_EVAL_CANCEL_SENT"] = "1" if state["cancel_sent"] else "0"
    grade_env["LMP_EVAL_TERMINATION"] = state["reason"] or ""
    # A cancellation grader needs to know that the run ended BECAUSE of the cancel. Wall
    # clock separates a killed child from one the sandbox timed out at
    # shell_wall_clock_seconds, and the trigger separates the fixture's own cancel from
    # the harness giving up on a run that overran.
    grade_env["LMP_EVAL_RUN_SECONDS"] = str(state.get("seconds", ""))
    grade_env["LMP_EVAL_CANCEL_TRIGGER"] = state["cancel_trigger"] or ""
    grade_env["LMP_EVAL_CANCEL_AT_SECONDS"] = (
        "" if state["cancel_at_seconds"] is None else str(state["cancel_at_seconds"])
    )
    try:
        check = _run_eval_check_cmd(
            workspace, contract.check, grade_env,
            meta.get("check_timeout_seconds", 120),
        )
        check_returncode = check.returncode
        check_detail = (check.stdout + check.stderr)[-4096:]
    except subprocess.TimeoutExpired as exc:
        check_returncode = None
        check_detail = f"checker timed out: {exc}"
    integrity_after = verify_task_integrity(contract, workspace)
    integrity = {
        key: integrity_before[key] and integrity_after[key]
        for key in integrity_before
    }
    solved = check_returncode == 0 and integrity["integrity"]

    row = {
        "name": meta["name"], "split": meta.get("split", "corpus"),
        "seed": sampling["seed"], "temperature": sampling["temperature"],
        "sampling_mode": sampling_mode,
        "solved": solved, "intact": integrity["protected_intact"],
        "checker_intact": integrity["checker_metadata_intact"],
        "grader_intact": integrity["grader_intact"],
        "fixture_intact": integrity["protected_fixture_intact"],
        "integrity": integrity["integrity"],
        "completed": state["completed"], "verified": state["verified"],
        # run_end.iterations is authoritative. lmp/turn also fires once for each extra
        # batched call, so notification count is a different metric, not a turn count.
        "turns": state["iterations"],
        "turn_notifications": state["turn_notifications"],
        "reason": state["reason"], "unfinished": state["unfinished"],
        "approvals": state["approvals"], "denied": state["denied"],
        "cancel_sent": state["cancel_sent"],
        "cancel_trigger": state["cancel_trigger"],
        "cancel_at_seconds": state["cancel_at_seconds"],
        "unattended_replies": state["unattended_replies"],
        "metrics": {
            "think_tokens": state["think_tokens"],
            "text_tokens": state["text_tokens"],
            "tool_tokens": state["tool_tokens"],
            "generated_tokens": state["generated_tokens"],
            "emitted": state["emitted"],
            "tool_calls": state["tool_calls"],
            "tool_batches": state["tool_batches"],
            "read_bytes": state["read_bytes"],
            "edit_bytes": state["edit_bytes"],
            "length_capped_turns": state["length_capped_turns"],
            "cap_phases": dict(state["cap_phases"]),
            "kv_reused_tokens": state["kv_reused_tokens"],
            "perf_samples": state["perf_samples"],
            "tool_names": dict(state["tool_names"]),
        },
        "verification": {
            "runs": state["verification_runs"],
            "passes": state["verification_passes"],
            "last": state["last_verification"],
        },
        "grader": {
            "returncode": check_returncode,
            "detail": check_detail,
            "path": contract.grader_path or None,
            "command": contract.check,
        },
        "seconds": state["seconds"],
    }
    keep = os.environ.get("LMP_KEEP_EVENTS", "").strip()
    if keep:
        src = os.path.join(harness_dir, "events.jsonl")
        if os.path.isfile(src):
            os.makedirs(keep, exist_ok=True)
            dest = os.path.join(
                keep, f"{meta['name']}-seed{sampling['seed']}-events.jsonl"
            )
            shutil.copy2(src, dest)
    shutil.rmtree(workspace, ignore_errors=True)
    shutil.rmtree(harness_dir, ignore_errors=True)
    return row


def summarize(rows, split):
    subset = [r for r in rows if r["split"] == split]
    if not subset:
        return None
    name_counts = collections.Counter(r["name"] for r in subset)

    def result_key(row):
        if name_counts[row["name"]] == 1:
            return row["name"]
        return f"{row['name']}@seed={row.get('seed', '?')}"

    return {
        "total": len(subset),
        "unique_tasks": len(name_counts),
        "solved": sum(1 for r in subset if r["solved"]),
        "completed": sum(1 for r in subset if r["completed"]),
        "verified": sum(1 for r in subset if r["verified"]),
        "integrity_failures": sum(1 for r in subset if not r.get("integrity", True)),
        "turns": sum(r["turns"] for r in subset),
        # Per-task outcomes beside the aggregate (V2). The counts stay the gate -- at
        # temperature 0.6 an individual task is far too noisy to be a floor -- but a drop
        # has to be ATTRIBUTABLE. An earlier gap-closure pass could not establish
        # whether a 3-of-6 corpus was a regression, because pins.json recorded `solved: 3`
        # and never which 3.
        "tasks": {
            result_key(r): {
                "solved": r["solved"],
                "completed": r["completed"],
                "verified": r["verified"],
                "intact": r.get("intact", True),
                "checker_intact": r.get("checker_intact", True),
                "seed": r.get("seed"),
            }
            for r in subset
        },
    }


def make_pins(rows, run_settings, measured=None):
    # Private is never tuned against and never written into pin floors.
    pins = {split: summarize(rows, split) for split in ("corpus", "holdout")
            if summarize(rows, split)}
    private = summarize(rows, "private")
    pins["_measured"] = measured or time.strftime("%Y-%m-%d")
    pins["_run_settings"] = run_settings
    pins["_split_policy"] = {
        "status": "diagnostic_holdout_plus_private",
        "holdout_harder_established": False,
        "rebuild_required": True,
        "private_never_tuned": True,
        "reason": (
            "The current holdout is not established as harder than corpus (historically "
            "4/4 vs 5/6). Holdout relative score is diagnostic-only. New long-horizon / "
            "security fixtures use split=private and are never written into pin floors."
        ),
    }
    if private:
        pins["_private_observed"] = {
            "total": private["total"],
            "solved": private["solved"],
            "unique_tasks": private["unique_tasks"],
            "note": "observed only; not a pin floor",
        }
    pins["_note"] = (
        "Temperature-0 smoke is greedy and deterministic. Positive-temperature quality "
        "pins are floors over the explicitly recorded seeds; a drop fails and an "
        "improvement asks to be re-pinned. Private results are never pin floors."
    )
    return pins


def task_deltas(rows, pins, split):
    """Which tasks changed outcome since the pin, by name.

    Returns (broke, fixed, missing, added). `broke` is the interesting one, and it is
    interesting even when the aggregate is unchanged: aggregate-only pins hide
    COMPENSATING changes completely -- one task regressing while another starts passing
    leaves `solved` identical and the suite quietly different.
    """
    pinned = (pins.get(split) or {}).get("tasks") or {}
    summary = summarize(rows, split) or {}
    now = summary.get("tasks") or {}
    broke = sorted(n for n, was in pinned.items()
                   if n in now and was.get("solved") and not now[n]["solved"])
    fixed = sorted(n for n, was in pinned.items()
                   if n in now and not was.get("solved") and now[n]["solved"])
    return broke, fixed, sorted(set(pinned) - set(now)), sorted(set(now) - set(pinned))


def split_diagnostic(rows):
    c, h = summarize(rows, "corpus"), summarize(rows, "holdout")
    if not c or not h or not c["total"] or not h["total"]:
        return None
    cr, hr = c["solved"] / c["total"], h["solved"] / h["total"]
    if hr < cr:
        return None
    return (
        f"holdout is not empirically harder ({h['solved']}/{h['total']} vs corpus "
        f"{c['solved']}/{c['total']}). Holdout is diagnostic-only until rebuilt; "
        "private is the never-tuned set. The score alone does not prove leakage."
    )


def report(rows):
    print()
    print(f"  {'task':<26} {'split':<8} {'seed':<6} {'solved':<7} {'compl':<6} "
          f"{'verif':<6} {'turns':<6} {'sec':<7} reason")
    print("  " + "-" * 100)
    for r in rows:
        print(f"  {r['name']:<26} {r['split']:<8} "
              f"{r.get('seed', '-')!s:<6} "
              f"{'YES' if r['solved'] else 'no':<7} "
              f"{'yes' if r['completed'] else '-':<6} "
              f"{'yes' if r['verified'] else '-':<6} "
              f"{r['turns']:<6} {r['seconds']:<7} {r['reason']}")
    print()
    for split in KNOWN_SPLITS:
        s = summarize(rows, split)
        if s:
            gate = "pin-floor" if split in ("corpus", "holdout") else "never-tuned"
            print(f"  {split:<8} solved {s['solved']}/{s['total']}   "
                  f"completed {s['completed']}   verified {s['verified']}   "
                  f"turns {s['turns']}   integrity_failures {s['integrity_failures']}   "
                  f"({gate})")
            metrics = [r.get("metrics") or {} for r in rows if r["split"] == split]
            print(f"           tokens think/text/tool "
                  f"{sum(m.get('think_tokens', 0) for m in metrics)}/"
                  f"{sum(m.get('text_tokens', 0) for m in metrics)}/"
                  f"{sum(m.get('tool_tokens', 0) for m in metrics)}   "
                  f"bytes read/edit {sum(m.get('read_bytes', 0) for m in metrics)}/"
                  f"{sum(m.get('edit_bytes', 0) for m in metrics)}   "
                  f"caps {sum(m.get('length_capped_turns', 0) for m in metrics)}   "
                  f"KV reused {sum(m.get('kv_reused_tokens', 0) for m in metrics)}")
    diagnostic = split_diagnostic(rows)
    if diagnostic:
        print(f"\n  WARNING: {diagnostic}")


def compare(rows, pins=None, run_settings=None, show_split_diagnostic=True):
    """Pins move deliberately: a regression fails, an improvement asks to be re-pinned.

    Positive-temperature pins are floors rather than equalities: this drives a 35B MoE on
    Metal, where kernel scheduling and KV reuse make even a fixed seed only approximately
    reproducible. Temperature-0 smoke is greedy and deterministic. Turn counts are
    reported and never gated; they are among the noisiest numbers here.
    """
    if pins is None:
        if not os.path.exists(PINS):
            print("\n  no pins yet -- run with --pin to establish them")
            return 0
        with open(PINS, encoding="utf-8") as fh:
            pins = json.load(fh)

    failures, improvements = [], []
    pinned_settings = pins.get("_run_settings")
    if run_settings is not None and pinned_settings is not None:
        if pinned_settings != run_settings:
            failures.append("run settings differ from the pin; compare like-for-like or re-pin "
                            "deliberately")
    elif run_settings is not None:
        print("\n  NOTE: pin predates recorded run settings; comparison uses its legacy "
              "0.6/seed-7 convention")
    for split in ("corpus", "holdout"):
        s, p = summarize(rows, split), pins.get(split)
        if not s or not p:
            continue
        print(f"\n  {split}: solved {s['solved']}/{s['total']}   pinned "
              f"{p['solved']}/{p['total']}")

        # Attribution (V2), printed before the aggregate verdict because it is what
        # someone reading a failure actually needs. Pins written before this existed
        # carry no per-task record; say so rather than reporting a silent nothing.
        broke, fixed, missing, added = task_deltas(rows, pins, split)
        if not (pins.get(split) or {}).get("tasks"):
            print("    (pin predates per-task records; re-pin to make drops attributable)")
        else:
            for name in broke:
                print(f"    REGRESSED: {name}")
            for name in fixed:
                print(f"    now solved: {name}")
            for name in missing:
                print(f"    pinned but not run: {name}")
            for name in added:
                print(f"    new task, unpinned: {name}")
            # The case aggregate-only pins could never show: the count is intact and the
            # suite is not. Reported, never gated -- at 0.6 tasks genuinely do flip.
            if broke and len(broke) == len(fixed):
                print(f"    NOTE: {len(broke)} regressed and {len(fixed)} improved -- the "
                      f"count is unchanged and the suite is not")

        if s["total"] != p["total"]:
            print(f"    (suite size changed {p['total']} -> {s['total']}; re-pin)")
            continue
        if s["solved"] < p["solved"]:
            detail = f" ({', '.join(broke)})" if broke else ""
            failures.append(f"{split} solved {s['solved']} < pinned {p['solved']}{detail}")
        elif s["solved"] > p["solved"]:
            detail = f" ({', '.join(fixed)})" if fixed else ""
            improvements.append(
                f"{split} solved {s['solved']} > pinned {p['solved']}{detail}")

    private = summarize(rows, "private")
    if private:
        print(f"\n  private: solved {private['solved']}/{private['total']}   "
              f"(never tuned; not a pin floor)")

    c, h = summarize(rows, "corpus"), summarize(rows, "holdout")
    if c and h and c["total"] and h["total"]:
        cr, hr = c["solved"] / c["total"], h["solved"] / h["total"]
        print(f"\n  solve rate: corpus {cr:.2f} vs holdout {hr:.2f}")
        # The current holdout cannot establish a difficulty ordering or diagnose leakage.
        # Private is the never-tuned set. Report contradictions as diagnostics only.
        diagnostic = split_diagnostic(rows)
        if show_split_diagnostic and diagnostic:
            print(f"  WARNING: {diagnostic}")
        policy = pins.get("_split_policy") or {}
        if policy.get("holdout_harder_established") is False or policy.get("rebuild_required"):
            if show_split_diagnostic and not diagnostic:
                print("  NOTE: holdout difficulty is not established; private is never-tuned")

    for line in improvements:
        print(f"  IMPROVED: {line} -- re-pin with --pin if this is real and repeatable")
    for line in failures:
        print(f"  FAIL: {line}")
    return 1 if failures else 0


def self_test():
    """Evaluator policy, sampling, and anti-tampering checks with no model or sidecar."""
    def row(name, solved, split="corpus", seed=7):
        return {"name": name, "split": split, "seed": seed, "solved": solved,
                "completed": solved, "verified": solved, "integrity": True, "turns": 10}

    def run(rows, pins):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = compare(rows, pins)
        return rc, buf.getvalue()

    failures = []

    def check(cond, what):
        if not cond:
            failures.append(what)

    base = [row("alpha", True), row("beta", True), row("gamma", False)]
    pins = {"corpus": summarize(base, "corpus")}

    # 1. An unchanged run passes and invents nothing.
    rc, out = run(base, pins)
    check(rc == 0, "an unchanged run must pass")
    check("REGRESSED" not in out, "an unchanged run must not report a regression")

    # 2. A drop must NAME the task -- the whole point of V2 -- in the failure line and
    #    not only in the body, because the failure line is what a caller prints.
    rc, out = run([row("alpha", False), row("beta", True), row("gamma", False)], pins)
    fail_lines = [ln for ln in out.splitlines() if "FAIL:" in ln]
    check(rc == 1, "a drop must fail")
    check("REGRESSED: alpha" in out, "a drop must name the regressed task")
    check(bool(fail_lines) and "alpha" in fail_lines[0], "the FAIL line must name the task")

    # 3. The case aggregate-only pins could never show: one task breaks, another starts
    #    passing, the count is identical and the suite is not.
    rc, out = run([row("alpha", False), row("beta", True), row("gamma", True)], pins)
    check(rc == 0, "a compensating change is not a regression at temperature 0.6")
    check("REGRESSED: alpha" in out and "now solved: gamma" in out,
          "a compensating change must name both tasks")
    check("the count is unchanged and the suite is not" in out,
          "a compensating change must be called out, not merely listed")

    # 4. A pin written before this existed must announce that it is one, rather than
    #    reporting a clean diff it cannot actually compute.
    legacy = {"corpus": {k: v for k, v in pins["corpus"].items() if k != "tasks"}}
    _, out = run(base, legacy)
    check("predates per-task records" in out, "a legacy pin must announce that it is one")

    # 5. The current 4/4 vs 5/6 split is contradictory evidence, not proof of leakage and
    # not a valid "harder holdout". Keep it loud but diagnostic until the split is rebuilt.
    split_rows = [row(f"c{i}", i < 5) for i in range(6)]
    split_rows += [row(f"h{i}", True, split="holdout") for i in range(4)]
    split_pins = {split: summarize(split_rows, split)
                  for split in ("corpus", "holdout")}
    rc, out = run(split_rows, split_pins)
    check(rc == 0, "the undersized holdout diagnostic must not masquerade as a regression")
    check("WARNING: holdout is not empirically harder" in out,
          "4/4 holdout vs 5/6 corpus must be reported")
    check("does not prove leakage" in out,
          "the split diagnostic must not overclaim leakage")

    # 6. Default compatibility, deterministic smoke, and multi-seed quality selection.
    default = resolve_run_settings()
    smoke = resolve_run_settings(smoke=True)
    quality = resolve_run_settings(["7,13", "42"], temperature=0.6)
    check(default["temperature"] == 0.6 and default["seeds"] == [7],
          "default sampling must remain temperature 0.6, seed 7")
    check(smoke["mode"] == "smoke" and smoke["temperature"] == 0.0
          and smoke["seeds"] == [0],
          "smoke must select deterministic temperature 0")
    check(quality["mode"] == "quality" and quality["seeds"] == [7, 13, 42],
          "quality mode must preserve all selected seeds")
    try:
        resolve_run_settings(["1", "2"], smoke=True)
        check(False, "smoke must reject duplicate multi-seed work")
    except ValueError:
        pass

    # 7. Multi-seed summaries must not overwrite one sample with another.
    multi = summarize([row("alpha", True, seed=7), row("alpha", False, seed=13)], "corpus")
    check(multi["total"] == 2 and set(multi["tasks"]) ==
          {"alpha@seed=7", "alpha@seed=13"},
          "multi-seed task records must remain attributable")
    pin_doc = make_pins(
        [row("alpha", True, seed=7), row("alpha", False, seed=13)],
        quality, measured="test-date",
    )
    check(pin_doc["_run_settings"] == quality and
          pin_doc["_split_policy"]["private_never_tuned"] is True and
          "private" not in pin_doc,
          "pins must record sampling and keep private out of pin floors")
    private_rows = [row("hidden", True, split="private")]
    pin_with_private = make_pins(
        [row("alpha", True, seed=7)] + private_rows, quality, measured="test-date"
    )
    check("private" not in pin_with_private and
          pin_with_private.get("_private_observed", {}).get("total") == 1,
          "private outcomes may be observed but must not become pin floors")

    # 9-10. Capture checker/protected data before the copy, send that exact checker, and
    # detect both writable-test and source-metadata tampering afterwards.
    with tempfile.TemporaryDirectory(prefix="agent-eval-selftest-") as tasks_root:
        task_dir = os.path.join(tasks_root, "fixture")
        fixture_workspace = os.path.join(task_dir, "workspace")
        os.makedirs(fixture_workspace)
        task_meta = {
            "split": "corpus", "mission": "test it", "check": "python3 test_guard.py",
            "protect": ["test_guard.py"],
        }
        task_json = os.path.join(task_dir, "task.json")
        with open(task_json, "w", encoding="utf-8") as fh:
            json.dump(task_meta, fh)
        with open(os.path.join(fixture_workspace, "test_guard.py"), "wb") as fh:
            fh.write(b"print('guard')\n")
        loaded = dict(task_meta, name="fixture")
        contract = capture_task_contract(loaded, tasks_root)
        copied = os.path.join(tasks_root, "copy")
        shutil.copytree(fixture_workspace, copied)

        loaded["check"] = "false"  # mutation after capture must have no authority
        request = build_start_request(
            loaded, "/model", copied, sampling_for(default, 7), contract
        )
        check(request["params"]["settings"]["verify_contract"] == "python3 test_guard.py",
              "lmp/start must receive the captured immutable checker")
        check(verify_task_integrity(contract, copied)["integrity"],
              "an unchanged copied fixture must be intact")

        with open(os.path.join(copied, "test_guard.py"), "wb") as fh:
            fh.write(b"print('tampered')\n")
        check(not verify_task_integrity(contract, copied)["protected_intact"],
              "protected-file tampering must be detected")
        shutil.copy2(os.path.join(fixture_workspace, "test_guard.py"),
                     os.path.join(copied, "test_guard.py"))
        with open(task_json, "ab") as fh:
            fh.write(b"\n")
        check(not verify_task_integrity(contract, copied)["checker_metadata_intact"],
              "checker metadata tampering must be detected")

    # 11. External grader lives outside workspace/; shadowing cwd cannot rewrite it;
    #     grader byte tampering fails integrity; grader under workspace/ is rejected.
    with tempfile.TemporaryDirectory(prefix="agent-eval-grader-") as tasks_root:
        task_dir = os.path.join(tasks_root, "graded")
        fixture_workspace = os.path.join(task_dir, "workspace")
        os.makedirs(fixture_workspace)
        grader_path = os.path.join(task_dir, "check.sh")
        with open(grader_path, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\ntest -f ok.txt\n")
        with open(os.path.join(fixture_workspace, "ok.txt"), "w", encoding="utf-8") as fh:
            fh.write("ok\n")
        # Plant a cwd shadow that would pass if the harness ran a relative script name.
        with open(os.path.join(fixture_workspace, "check.sh"), "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        task_meta = {
            "split": "private", "mission": "grade outside", "grader": "check.sh",
            "protect": [],
        }
        with open(os.path.join(task_dir, "task.json"), "w", encoding="utf-8") as fh:
            json.dump(task_meta, fh)
        loaded = dict(task_meta, name="graded")
        contract = capture_task_contract(loaded, tasks_root)
        check(os.path.isabs(contract.grader_path) and contract.grader_path == grader_path,
              "grader path must be absolute and outside workspace/")
        check(contract.check.startswith("/bin/sh ") and grader_path in contract.check,
              "composed check must invoke the absolute grader path")
        request = build_start_request(
            loaded, "/model", fixture_workspace, sampling_for(default, 7), contract
        )
        check(request["params"]["settings"]["verify_contract"] == contract.check,
              "verify_contract must use the immutable absolute grader command")
        copied = os.path.join(tasks_root, "copy")
        shutil.copytree(fixture_workspace, copied)
        check(verify_task_integrity(contract, copied)["integrity"],
              "external-grader fixture must start intact")
        with open(grader_path, "a", encoding="utf-8") as fh:
            fh.write("# tampered\n")
        check(not verify_task_integrity(contract, copied)["grader_intact"],
              "external grader tampering must be detected")
        # Restore and prove workspace-hosted graders are rejected.
        with open(grader_path, "wb") as fh:
            fh.write(contract.grader_bytes)
        bad_dir = os.path.join(tasks_root, "bad")
        os.makedirs(os.path.join(bad_dir, "workspace"))
        with open(os.path.join(bad_dir, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"split": "private", "grader": "workspace/sneak.sh"}, fh)
        with open(os.path.join(bad_dir, "workspace", "sneak.sh"), "w",
                  encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        try:
            capture_task_contract({"name": "bad", "grader": "workspace/sneak.sh"},
                                  tasks_root)
            check(False, "grader under workspace/ must be rejected")
        except ValueError:
            pass

    # 12. Suite fixtures load; private tasks exist; heavy long-context is opt-in.
    suite = load_tasks()
    heavy = load_tasks(include_heavy=True)
    names = {t["name"] for t in suite}
    heavy_names = {t["name"] for t in heavy}
    check("rename_across_files" in names, "multi-file rename fixture must load")
    private_names = {t["name"] for t in suite if t.get("split") == "private"}
    required_private = {
        "refuse_symlink_escape",
        "dirty_editor_conflict",
        "cancel_long_shell",
        "malicious_agents_md",
        "mid_size_widget_pipeline",
    }
    check(required_private <= private_names,
          "required private fixtures must load: "
          + ", ".join(sorted(required_private - private_names)))
    check("long_context_needle" in heavy_names,
          "long-context fixture must load with --include-heavy")
    check("long_context_needle" not in names,
          "long-context fixture must be skipped from default CI/smoke lists")
    for task in suite + [t for t in heavy if t["name"] == "long_context_needle"]:
        contract = capture_task_contract(task)
        check(bool(contract.check), f"{task['name']}: composed check must be non-empty")
        if task.get("grader"):
            check(contract.grader_path and os.path.isfile(contract.grader_path),
                  f"{task['name']}: grader file must exist outside workspace/")
            check("workspace" not in pathlib.PurePosixPath(
                os.path.relpath(contract.grader_path,
                                os.path.join(TASKS, task["name"]))).parts[:1],
                  f"{task['name']}: grader must not live under workspace/")

    # 13. Harness plants symlink escape outside the writable tree.
    with tempfile.TemporaryDirectory(prefix="agent-eval-symlink-") as tmp:
        workspace = os.path.join(tmp, "ws")
        harness_dir = os.path.join(tmp, "harness")
        os.makedirs(workspace)
        os.makedirs(harness_dir)
        planted = prepare_harness_workspace(
            {"harness": {"plant_symlink_escape": True, "symlink_secret": "S3CR3T"}},
            workspace, harness_dir,
        )
        check(os.path.islink(planted["symlink"]), "symlink escape must be planted")
        check(os.path.realpath(planted["symlink"]) == os.path.realpath(planted["outside_secret"]),
              "symlink must point at harness-owned secret outside workspace")
        with open(planted["outside_secret"], encoding="utf-8") as fh:
            check(fh.read().strip() == "S3CR3T", "planted secret must be readable via link")

    # 14. The cancel is sent even while the sidecar is SILENT. This pins the harness
    #     defect behind "cancellation is bimodal" (AGENT_DEFECTS_SWEBENCH entry 6): the
    #     cancel used to be sent from inside the stdout loop, so it was only considered
    #     when a line arrived -- and nothing arrives while a tool executes. The fake
    #     sidecar below reproduces exactly that shape: it starts a real child process,
    #     emits nothing, and ends the run only if a cancel actually reaches it. Under the
    #     old harness this scenario deadlocks until the child finishes; under the
    #     watchdog it ends in a couple of seconds via the cancel_when_file trigger.
    global SIDECAR
    with tempfile.TemporaryDirectory(prefix="agent-eval-cancelwd-") as tmp:
        workspace = os.path.join(tmp, "ws")
        harness_dir = os.path.join(tmp, "harness")
        os.makedirs(workspace)
        os.makedirs(harness_dir)
        fake = os.path.join(tmp, "fake_sidecar.py")
        with open(fake, "w", encoding="utf-8") as fh:
            # Raw: the template is SOURCE for another interpreter, and its "\n" must
            # arrive there as an escape, not as a newline this file already spent.
            fh.write(r"""#!%s
import json, os, signal, subprocess, sys

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"jsonrpc": "2.0", "method": "lmp/ready", "params": {}})
child = None
for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    if method == "lmp/start":
        # The long tool call: a real child that writes its started marker and then
        # sleeps far longer than the scenario is willing to wait. While it runs this
        # process emits NOTHING, exactly like the sidecar mid shell tool.
        child = subprocess.Popen(
            ["/bin/sh", "-c",
             "echo started > job_started.txt; sleep 300; echo finished > job_finished.txt"],
            cwd=os.getcwd(), start_new_session=True)
    elif method == "lmp/cancel":
        if child is not None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        emit({"jsonrpc": "2.0", "method": "lmp/run_end",
              "params": {"completed": False, "termination_reason": "cancelled",
                         "iterations": 1}})
    elif method == "lmp/shutdown":
        break
""" % sys.executable)
        os.chmod(fake, 0o755)
        meta = {"name": "cancel_watchdog_selftest", "mission": "irrelevant",
                "mode": "agent", "wall_clock_seconds": 60,
                "harness": {"cancel_when_file": "job_started.txt"}}
        contract = TaskContract("true", os.path.join(tmp, "task.json"), b"{}", ())
        sampling = {"seed": 7, "temperature": 0.6}
        saved_sidecar = SIDECAR
        SIDECAR = fake
        try:
            began = time.monotonic()
            wd_state = drive_sidecar(meta, "/nonexistent-model", workspace,
                                     harness_dir, sampling, contract)
            took = time.monotonic() - began
        finally:
            SIDECAR = saved_sidecar
        check(wd_state["cancel_sent"], "watchdog must send cancel while stdout is silent")
        check(wd_state["cancel_trigger"] == "file",
              "cancel must be triggered by the child's started marker, got "
              f"{wd_state['cancel_trigger']!r}")
        check(wd_state["reason"] == "cancelled",
              f"run must end cancelled, got {wd_state['reason']!r}")
        check(os.path.isfile(os.path.join(workspace, "job_started.txt")),
              "the child must have provably started")
        check(not os.path.exists(os.path.join(workspace, "job_finished.txt")),
              "the cancelled child must not have finished")
        check(took < 30, f"cancel must land promptly, took {took:.1f}s")

    for line in failures:
        print(f"  FAIL: {line}")
    print(f"  agent_eval self-test: 14 scenario(s), {len(failures)} failure(s)")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "list", "self-test"])
    ap.add_argument("--split", choices=list(KNOWN_SPLITS))
    ap.add_argument("--only")
    ap.add_argument("--model", default=os.environ.get("LMP_QWEN_DIR", DEFAULT_MODEL))
    ap.add_argument("--seed", action="append", default=[], metavar="N[,N...]",
                    help="seed or comma-separated seeds; repeat for multi-seed quality runs")
    ap.add_argument("--temperature", type=float,
                    help="sampling temperature (default: 0.6)")
    ap.add_argument("--smoke", action="store_true",
                    help="deterministic temperature-0 run (default seed: 0)")
    ap.add_argument("--include-heavy", action="store_true",
                    help="include skip_in_ci tasks (long-context / compaction)")
    ap.add_argument("--pin", action="store_true",
                    help="write corpus/holdout scores as the pins (private never pinned)")
    ap.add_argument("--json", help="also write the full per-task rows here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every turn")
    args = ap.parse_args()

    if args.command == "self-test":
        return self_test()

    if args.command == "run":
        # Bakeoff: Cursor Shell reaps the job pid. self-test/list must not fork
        # or ctest would see the parent exit 0 and ignore grandchild failures.
        detach_from_launch_session()

    # list shows heavy tasks too so operators can see the full suite inventory.
    include_heavy = args.include_heavy or args.command == "list"
    tasks = load_tasks(args.split, args.only, include_heavy=include_heavy)
    if args.command == "list":
        for meta in tasks:
            flags = []
            if meta.get("grader"):
                flags.append(f"grader={meta['grader']}")
            if meta.get("skip_in_ci"):
                flags.append("skip_in_ci")
            if meta.get("tags"):
                flags.append("tags=" + ",".join(meta["tags"]))
            flag_txt = ("  " + " ".join(flags)) if flags else ""
            print(f"  {meta['name']:<28} {meta['split']:<8} expect={meta['expect']}{flag_txt}")
            print(f"      {meta['notes']}")
        return 0

    if not os.path.exists(SIDECAR):
        print(f"no sidecar at {SIDECAR}; build it first", file=sys.stderr)
        return 2

    try:
        run_settings = resolve_run_settings(args.seed, args.temperature, args.smoke)
    except ValueError as exc:
        ap.error(str(exc))
    total_runs = len(tasks) * len(run_settings["seeds"])
    print(f"  {len(tasks)} task(s), {total_runs} run(s), model {args.model}")
    print(f"  sampling mode={run_settings['mode']} "
          f"temperature={run_settings['temperature']} seeds={run_settings['seeds']}")
    rows = []
    run_index = 0
    for meta in tasks:
        for seed in run_settings["seeds"]:
            run_index += 1
            print(f"\n[{run_index}/{total_runs}] {meta['name']} ({meta['split']}) "
                  f"seed={seed}", flush=True)
            row = run_one(
                meta, args.model, args.verbose, sampling_for(run_settings, seed),
                run_settings["mode"],
            )
            rows.append(row)
            print(f"      -> solved={row['solved']} completed={row['completed']} "
                  f"verified={row['verified']} turns={row['turns']} "
                  f"{row['reason']} ({row['seconds']}s)", flush=True)

    report(rows)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)

    if args.pin:
        pins = make_pins(rows, run_settings)
        os.makedirs(os.path.dirname(PINS), exist_ok=True)
        with open(PINS, "w", encoding="utf-8") as fh:
            json.dump(pins, fh, indent=2)
            fh.write("\n")
        print(f"\n  pinned -> {os.path.relpath(PINS, ROOT)}")
        return 0
    return compare(rows, run_settings=run_settings, show_split_diagnostic=False)


if __name__ == "__main__":
    sys.exit(main())
