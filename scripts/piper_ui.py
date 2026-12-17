#!/usr/bin/env python3
"""Piper Orchestrator Visualizer Server

Zero-dependency local dashboard pairing Piper Local Worker and Cloud Orchestrator.
Streams task packets, thinking blocks, tool calls, and result diffs in real-time.

Usage:
    python3 scripts/piper_ui.py [workspace_dir] [--port 8765] [--no-open]
"""

import argparse
import http.server
import json
import mimetypes
import os
import queue
import re
import secrets
import stat
import sys
import threading
import time
import webbrowser
from urllib.parse import parse_qs, urlparse

# Ensure mime types are registered
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/html", ".html")


def is_within_dir(root, candidate):
    """True iff `candidate` resolves inside `root` (following symlinks cleanly)."""
    if not root or not candidate or "\0" in str(candidate):
        return False
    try:
        real_root = os.path.realpath(root)
        real_cand = os.path.realpath(candidate)
        return os.path.commonpath([real_root, real_cand]) == real_root
    except (OSError, ValueError):
        return False


def _has_symlink_component(root, candidate):
    """True if any path component from `root` down to `candidate` is a symlink."""
    try:
        abs_root = os.path.abspath(root)
        abs_cand = os.path.abspath(candidate)
        rel = os.path.relpath(abs_cand, abs_root)
    except (OSError, ValueError):
        return True
    if rel == ".." or rel.startswith(".." + os.sep):
        return True
    if rel == ".":
        return False
    cur = abs_root
    for part in rel.split(os.sep):
        if not part or part == ".":
            continue
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return True
    return False


def _open_no_symlink(path, mode="r", root=None, max_bytes=16 * 1024 * 1024):
    """Open a regular file refusing symlinks (all ancestors + leaf O_NOFOLLOW) and root escape."""
    if not path or "\0" in str(path):
        return None
    if root is not None:
        if not is_within_dir(root, path) or _has_symlink_component(root, path):
            return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None
        if max_bytes is not None and st.st_size > max_bytes:
            os.close(fd)
            return None
        if "b" in mode:
            return os.fdopen(fd, mode)
        return os.fdopen(fd, mode, encoding="utf-8", errors="replace")
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def read_appended(path, offset, root=None):
    """Return (parsed_objects, new_offset).

    Missing file -> ([], offset) and do not change offset.
    If the file shrinks below offset, start over at 0.
    Incomplete trailing JSON is left for the next read: only consume
    complete lines (split on \\n). A partial last line stays unparsed
    and the returned offset points at the start of that partial line.
    Malformed complete lines are skipped.
    """
    fh = _open_no_symlink(path, "rb", root=root, max_bytes=None)
    if fh is None:
        return [], offset

    with fh as f:
        size = os.fstat(f.fileno()).st_size
        if size < offset:
            offset = 0
        if size <= offset:
            return [], offset
        f.seek(offset)
        data = f.read(4 * 1024 * 1024)

    if not data:
        return [], offset

    lines = data.split(b"\n")

    if data.endswith(b"\n"):
        complete_lines = lines[:-1]
        has_partial = False
    else:
        complete_lines = lines[:-1]
        partial = lines[-1]
        has_partial = bool(partial)

    parsed = []
    for line in complete_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
            parsed.append(obj)
        except Exception:
            pass

    if has_partial:
        last_newline = data.rfind(b"\n")
        new_offset = offset if last_newline < 0 else (offset + last_newline + 1)
    else:
        new_offset = offset + len(data)

    return parsed, new_offset


def read_json(path, root=None):
    fh = _open_no_symlink(path, "r", root=root)
    if fh is None:
        return None
    try:
        with fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def read_jsonl(path, limit=None, root=None):
    rows = []
    fh = _open_no_symlink(path, "r", root=root)
    if fh is None:
        return rows
    try:
        with fh:
            lines = fh.readlines()
    except OSError:
        return rows
    if limit is not None and len(lines) > limit:
        lines = lines[-limit:]
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError:
            pass
    return rows


def list_slice_records(workspace_dir):
    """Slice dirs under .piper/slices/. A missing root task.json is normal."""
    root = os.path.join(workspace_dir, ".piper", "slices")
    records = []
    if (
        not is_within_dir(workspace_dir, root)
        or _has_symlink_component(workspace_dir, root)
        or not os.path.isdir(root)
    ):
        return records
    for name in sorted(os.listdir(root)):
        directory = os.path.join(root, name)
        if (
            os.path.islink(directory)
            or not is_within_dir(workspace_dir, directory)
            or not os.path.isdir(directory)
        ):
            continue
        task_path = os.path.join(directory, "task.json")
        if not os.path.isfile(task_path) or os.path.islink(task_path):
            continue
        task = read_json(task_path, root=workspace_dir) or {}
        result_path = task.get("result_path") or os.path.join(directory, "result.json")
        if not isinstance(result_path, str):
            result_path = os.path.join(directory, "result.json")
        if not os.path.isabs(result_path):
            result_path = os.path.abspath(os.path.join(directory, result_path))
        if not is_within_dir(workspace_dir, result_path) or _has_symlink_component(workspace_dir, result_path):
            result_path = os.path.join(directory, "result.json")
        result = read_json(result_path, root=workspace_dir)
        if isinstance(result, dict) and result.get("status"):
            status = str(result["status"])
        elif os.path.isfile(os.path.join(directory, "live.jsonl")):
            status = "running"
        else:
            status = "idle"
        records.append({
            "id": str(task.get("id") or name),
            "dir": os.path.abspath(directory),
            "task_path": os.path.abspath(task_path),
            "result_path": os.path.abspath(result_path),
            "status": status,
            "prompt": task.get("prompt") if isinstance(task.get("prompt"), str) else "",
        })
    return records


def read_progress(workspace_dir):
    path = os.path.join(workspace_dir, ".piper", "progress.log")
    fh = _open_no_symlink(path, "r", root=workspace_dir)
    if fh is None:
        return []
    try:
        with fh:
            return [line.rstrip("\n") for line in fh if line.strip()]
    except OSError:
        return []


def resolve_watch_dir(workspace_dir):
    """Active slice (the same resolver `piper status` uses), else the last slice dir."""
    import piper_worker as pw

    workspace_dir = os.path.abspath(workspace_dir)
    active = pw.find_active_slice(workspace_dir)
    if active is not None:
        raw_res = active.get("result_path") or ""
        raw_task = active.get("task_path") or ""
        if is_within_dir(workspace_dir, raw_res):
            safe_task = raw_task if is_within_dir(workspace_dir, raw_task) else None
            return os.path.dirname(os.path.realpath(raw_res)), {
                "id": str(active.get("id") or ""),
                "task_path": safe_task,
                "result_path": os.path.realpath(raw_res),
            }
    slices = list_slice_records(workspace_dir)
    if slices:
        last = slices[-1]
        return last["dir"], {
            "id": last["id"],
            "task_path": last["task_path"],
            "result_path": last["result_path"],
        }
    return os.path.abspath(workspace_dir), None


def collect_status(workspace_dir):
    """Snapshot the watch UI needs. Does not require a root task.json."""
    workspace_dir = os.path.abspath(workspace_dir)
    watch_dir, active = resolve_watch_dir(workspace_dir)
    task = None
    if active and os.path.isfile(active.get("task_path") or ""):
        task = read_json(active["task_path"], root=workspace_dir)
    if task is None:
        task = read_json(os.path.join(watch_dir, "task.json"), root=workspace_dir)
    result_path = (active or {}).get("result_path") or os.path.join(watch_dir, "result.json")
    result = read_json(result_path, root=workspace_dir) if os.path.isfile(result_path) else None
    return {
        "cwd": workspace_dir,
        "active": active,
        "watch_dir": watch_dir,
        "slices": list_slice_records(workspace_dir),
        "progress": read_progress(workspace_dir),
        "task": task,
        "result": result,
        "recent_live": read_jsonl(os.path.join(watch_dir, "live.jsonl"), root=workspace_dir),
        "recent_orch": read_jsonl(os.path.join(watch_dir, "orch.jsonl"), root=workspace_dir),
        "recent_events": read_jsonl(os.path.join(watch_dir, "events.jsonl"), limit=200, root=workspace_dir),
    }


class EventBroker:
    def __init__(self):
        # Per-client bounded queues so slow/stalled SSE tabs never block the watcher.
        self._clients = {}
        self._lock = threading.Lock()

    def register(self, client):
        q = queue.Queue(maxsize=256)
        with self._lock:
            self._clients[client] = q
        return q

    def unregister(self, client):
        with self._lock:
            self._clients.pop(client, None)

    def broadcast(self, event_type, data):
        payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        with self._lock:
            queues = list(self._clients.values())
        for q in queues:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass


class WorkspaceWatcher:
    """Tails the active slice. A missing workspace-root task.json is normal."""

    def __init__(self, workspace_dir, broker, log_path=None):
        self.workspace_dir = os.path.abspath(workspace_dir)
        self.broker = broker
        self.explicit_log = os.path.abspath(log_path) if log_path else None
        self.file_mtimes = {}
        self.offsets = {}
        self.watch_dir = None
        self.active_id = None
        self.running = True

    def _arm_offset(self, path):
        """Start at EOF so history comes from /api/status, not a replay."""
        if path not in self.offsets:
            try:
                self.offsets[path] = os.path.getsize(path) if os.path.isfile(path) else 0
            except OSError:
                self.offsets[path] = 0

    def start(self):
        thread = threading.Thread(target=self._watch_loop, daemon=True)
        thread.start()

    def _read_json_safe(self, path):
        return read_json(path, root=self.workspace_dir)

    def _watch_loop(self):
        while self.running:
            watch_dir, active = resolve_watch_dir(self.workspace_dir)
            active_id = (active or {}).get("id") or ""
            if watch_dir != self.watch_dir or active_id != self.active_id:
                self.watch_dir = watch_dir
                self.active_id = active_id
                self.file_mtimes = {}
                self.offsets = {}
                self.broker.broadcast("slice_changed", collect_status(self.workspace_dir))

            journal_names = ("live.jsonl", "orch.jsonl", "events.jsonl")
            journals = [os.path.join(watch_dir, name) for name in journal_names]
            if self.explicit_log:
                journals.append(self.explicit_log)
            event_name = {
                "live.jsonl": "live_event",
                "orch.jsonl": "orch_event",
                "events.jsonl": "log_event",
            }
            for path in journals:
                self._arm_offset(path)
                root_scope = None if path == self.explicit_log else self.workspace_dir
                try:
                    objs, new_offset = read_appended(path, self.offsets.get(path, 0), root=root_scope)
                except OSError:
                    continue
                self.offsets[path] = new_offset
                kind = event_name.get(os.path.basename(path), "log_event")
                for obj in objs:
                    self.broker.broadcast(kind, obj)

            contract = {}
            if active and active.get("task_path"):
                contract[active["task_path"]] = "task_updated"
            else:
                contract[os.path.join(watch_dir, "task.json")] = "task_updated"
            result_path = (active or {}).get("result_path") or os.path.join(watch_dir, "result.json")
            contract[result_path] = "result_updated"
            contract[os.path.join(watch_dir, "awaiting_user.json")] = "gate_requested"
            contract[os.path.join(watch_dir, "answer.json")] = "answer_updated"
            for filepath, event_name_s in contract.items():
                if not os.path.isfile(filepath):
                    self.file_mtimes.pop(filepath, None)
                    continue
                try:
                    mtime = os.path.getmtime(filepath)
                except OSError:
                    continue
                if self.file_mtimes.get(filepath) == mtime:
                    continue
                self.file_mtimes[filepath] = mtime
                data = self._read_json_safe(filepath)
                if data:
                    self.broker.broadcast(event_name_s, data)

            time.sleep(0.1)


def make_handler(static_dir, workspace_dir, broker, watcher, wake_token=None):
    real_static = os.path.realpath(static_dir)

    class VisualizerHTTPHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Suppress normal HTTP logging for clean CLI output
            pass

        _LOOPBACK_HOST_RE = re.compile(
            r"^(?:127\.0\.0\.1|localhost|\[::1\])(?::(\d{1,5}))?$",
            re.IGNORECASE,
        )

        def _is_loopback_host(self):
            host_hdr = (self.headers.get("Host") or "").strip()
            if not host_hdr:
                return getattr(self, "request_version", "HTTP/1.1") == "HTTP/1.0"
            m = self._LOOPBACK_HOST_RE.match(host_hdr)
            if not m:
                return False
            if m.group(1) is not None:
                port_num = int(m.group(1))
                if port_num < 1 or port_num > 65535:
                    return False
            return True

        def _is_loopback_origin(self):
            origin = self.headers.get("Origin")
            if not origin:
                return True
            try:
                op = urlparse(origin)
            except ValueError:
                return False
            if op.scheme not in ("http", "https"):
                return False
            if op.username is not None or op.password is not None:
                return False
            if op.path not in ("", "/") or op.query or op.fragment:
                return False
            return (op.hostname or "").lower() in ("127.0.0.1", "localhost", "::1")

        def _send_security_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
            )

        def do_GET(self):
            if not self._is_loopback_host() or not self._is_loopback_origin():
                self.send_response(403)
                self.end_headers()
                return
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self._send_security_headers()
                self.end_headers()

                # Send initial status
                init_data = json.dumps({"cwd": workspace_dir})
                client_q = broker.register(self.wfile)
                try:
                    self.wfile.write(f"event: status\ndata: {init_data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while watcher.running:
                        try:
                            frame = client_q.get(timeout=15.0)
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": heartbeat\n\n")
                            self.wfile.flush()
                except Exception:
                    pass
                finally:
                    broker.unregister(self.wfile)
                return

            if path == "/api/status":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._send_security_headers()
                self.end_headers()
                status_data = collect_status(workspace_dir)
                watch_dir = status_data.get("watch_dir") or workspace_dir
                status_data["awaiting_user"] = read_json(
                    os.path.join(watch_dir, "awaiting_user.json"), root=workspace_dir
                )
                status_data["answer"] = read_json(
                    os.path.join(watch_dir, "answer.json"), root=workspace_dir
                )
                self.wfile.write(json.dumps(status_data).encode("utf-8"))
                return

            # Serve UI static files strictly contained in real_static (resolved symlinks).
            if path == "/" or path == "":
                rel_path = "index.html"
            else:
                rel_path = path.lstrip("/")

            candidate = os.path.join(real_static, rel_path)
            if (not is_within_dir(real_static, candidate) or
                    not os.path.exists(candidate) or os.path.isdir(candidate)):
                self.send_response(404)
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(b"404 Not Found")
                return
            safe_path = os.path.realpath(candidate)

            mime_type, _ = mimetypes.guess_type(safe_path)
            self.send_response(200)
            self.send_header("Content-Type", mime_type or "application/octet-stream")
            self.send_header("Content-Length", str(os.path.getsize(safe_path)))
            self._send_security_headers()
            self.end_headers()
            with open(safe_path, "rb") as fh:
                self.wfile.write(fh.read())

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if not self._is_loopback_host() or not self._is_loopback_origin():
                self.send_response(403)
                self.end_headers()
                return

            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.send_response(400)
                self.end_headers()
                return
            if length < 0 or length > (1 << 20):
                self.send_response(413)
                self.end_headers()
                return
            body = self.rfile.read(length) if length > 0 else b"{}"

            if path == "/wake":
                if wake_token is not None:
                    qs = parse_qs(parsed.query)
                    supplied = (qs.get("token") or [""])[0] or self.headers.get("X-Piper-Token", "")
                    if not secrets.compare_digest(supplied, wake_token):
                        self.send_response(403)
                        self.end_headers()
                        return
                # Webhook wake endpoint for detached runs (--orch-webhook)
                try:
                    payload = json.loads(body.decode("utf-8"))
                    broker.broadcast("wake_event", payload)
                except Exception:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return

            self.send_response(404)
            self.end_headers()

    return VisualizerHTTPHandler


def write_wake_url_file(workspace_dir, wake_url):
    """Persist wake URL under .piper/orch_webhook with 0600 permissions."""
    root = os.path.abspath(workspace_dir)
    piper_dir = os.path.join(root, ".piper")
    if os.path.islink(piper_dir):
        raise OSError("refusing to write through symlinked .piper directory")
    os.makedirs(piper_dir, mode=0o700, exist_ok=True)
    try:
        os.chmod(piper_dir, 0o700)
    except OSError:
        pass
    path = os.path.join(piper_dir, "orch_webhook")
    if os.path.islink(path):
        raise OSError("refusing to overwrite symlinked orch_webhook")
    tmp = f"{path}.{os.getpid()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(wake_url.strip() + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def run_server(workspace_dir, port=8765, open_browser=True, log_path=None):
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "ui"))
    workspace_dir = os.path.abspath(workspace_dir)
    broker = EventBroker()
    watcher = WorkspaceWatcher(workspace_dir, broker, log_path=log_path)
    watcher.start()

    wake_token = secrets.token_hex(16)
    handler = make_handler(static_dir, workspace_dir, broker, watcher, wake_token=wake_token)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True

    url = f"http://127.0.0.1:{port}"
    wake_url = f"{url}/wake?token={wake_token}"
    wake_file = write_wake_url_file(workspace_dir, wake_url)
    print(f"┌────────────────────────────────────────────────────────┐")
    print(f"│  Piper Orchestration Visualizer                        │")
    print(f"│  Dashboard: {url:<43}│")
    print(f"│  Workspace: {workspace_dir:<43}│")
    print(f"│  Wake file: {wake_file:<43}│")
    print(f"│  (worker reads the file — do not copy the URL)         │")
    print(f"└────────────────────────────────────────────────────────┘")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Piper visualizer...")
    finally:
        watcher.running = False
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="Piper Orchestrator Visualizer Server")
    parser.add_argument("workspace", nargs="?", default=".", help="Workspace directory to monitor (default: current directory)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--log", type=str, default=None, help="Explicit path to lmp_events.jsonl")
    args = parser.parse_args()

    run_server(
        workspace_dir=args.workspace,
        port=args.port,
        open_browser=not args.no_open,
        log_path=args.log,
    )


if __name__ == "__main__":
    main()
