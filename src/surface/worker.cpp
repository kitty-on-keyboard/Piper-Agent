#include "src/surface/worker.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <limits.h>
#include <mach-o/dyld.h>
#include <string_view>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "src/platform/fs.hpp"
#include "src/tools/log_triage.hpp"
#include "src/tools/sandbox.hpp"

extern char** environ;

namespace lmp::surface::worker {
namespace {

constexpr const char* kSafeGitPrefix =
    "git -c core.fsmonitor=false -c core.hooksPath=/dev/null -c diff.external= "
    "-c core.pager=cat -c credential.helper= -c protocol.file.allow=user -c core.symlinks=false ";

bool contains_ascii_ci_worker(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    auto lower = [](char c) -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool ok = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            if (lower(haystack[i + j]) != lower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

std::string shell_sq_worker(std::string_view s) {
    std::string out = "'";
    for (const char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

bool run_git_sandboxed(const std::string& git_args, const std::string& cwd,
                       double timeout_s, int& exit_code, std::string& out) {
    tools::SeatbeltOptions sb;
    sb.read_only_workspace = true;
    sb.deny_network = true;
    const int sec = std::max(1, static_cast<int>(std::ceil(timeout_s)));
    const tools::ExecLimits limits{sec, sec, 2LL << 30, 256, 64, 8U << 20};
    const tools::ExecutionGrant grant = tools::grant_execution(tools::SandboxTier::T1_Seatbelt);

    std::string driver_flags;
    const platform::WorkspaceFs wfs(cwd, platform::ControlPathPolicy::AllowHost);
    bool need_probe = true;
    if (wfs.valid()) {
        const platform::FileContents cfg = wfs.read_file_whole(".git/config", 1U << 20);
        if (cfg.ok() && !contains_ascii_ci_worker(cfg.bytes, "filter") &&
            !contains_ascii_ci_worker(cfg.bytes, "diff") &&
            !contains_ascii_ci_worker(cfg.bytes, "include")) {
            need_probe = false;
        }
    }
    if (need_probe) {
        const tools::ExecOutcome probe = tools::run_sandboxed(
            grant,
            "git -c core.fsmonitor=false -c core.hooksPath=/dev/null config --local --name-only "
            "--get-regexp '^(filter|diff)\\..*\\.(clean|smudge|process|textconv|command)$' 2>/dev/null || true",
            cwd, cwd, limits, nullptr, &sb);
        std::size_t pos = 0;
        while (pos < probe.output.size()) {
            const std::size_t nl = probe.output.find('\n', pos);
            const std::size_t end = nl == std::string::npos ? probe.output.size() : nl;
            std::string_view key(probe.output.data() + pos, end - pos);
            while (!key.empty() && (key.back() == '\r' || key.back() == ' ')) {
                key.remove_suffix(1);
            }
            if (!key.empty() && key.find('\0') == std::string_view::npos) {
                driver_flags += " -c " + shell_sq_worker(std::string(key) + "=");
            }
            pos = nl == std::string::npos ? probe.output.size() : nl + 1;
        }
    }

    const std::string cmd = std::string(kSafeGitPrefix) + driver_flags + " " + git_args;
    const tools::ExecOutcome res =
        tools::run_sandboxed(grant, cmd, cwd, cwd, limits, nullptr, &sb);
    out = res.output;
    exit_code = res.exit_code;
    return res.status != tools::Status::Refused && res.status != tools::Status::Timeout;
}

bool is_valid_task_id(std::string_view id) {
    if (id.empty() || id.size() > 128) return false;
    if (id == "." || id == ".." || id.find("..") != std::string_view::npos) return false;
    for (const char c : id) {
        const auto uc = static_cast<unsigned char>(c);
        const bool ok = std::isalnum(uc) != 0 || c == '.' || c == '_' || c == '-' ||
                        c == ':' || c == '@';
        if (!ok) return false;
    }
    return true;
}

bool is_loopback_webhook_url(std::string_view url) {
    if (url.empty() || url.find_first_of(std::string_view("\r\n\0", 3)) != std::string_view::npos) {
        return false;
    }
    std::string_view rest;
    if (url.rfind("http://", 0) == 0) {
        rest = url.substr(7);
    } else if (url.rfind("https://", 0) == 0) {
        rest = url.substr(8);
    } else {
        return false;
    }
    const std::size_t stop = rest.find_first_of("/?#");
    const std::string_view authority =
        stop == std::string_view::npos ? rest : rest.substr(0, stop);
    if (authority.empty() || authority.find('@') != std::string_view::npos ||
        authority.find('\\') != std::string_view::npos) {
        return false;
    }
    std::string_view host;
    std::string_view port;
    if (authority.front() == '[') {
        const std::size_t close = authority.find(']');
        if (close == std::string_view::npos) return false;
        host = authority.substr(0, close + 1);
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') return false;
            port = authority.substr(close + 2);
        }
    } else {
        const std::size_t colon = authority.find(':');
        if (colon != std::string_view::npos) {
            host = authority.substr(0, colon);
            port = authority.substr(colon + 1);
        } else {
            host = authority;
        }
    }
    if (!port.empty()) {
        unsigned long pval = 0;
        for (const char c : port) {
            if (c < '0' || c > '9') return false;
            pval = pval * 10 + static_cast<unsigned long>(c - '0');
            if (pval > 65535) return false;
        }
        if (pval == 0) return false;
    }
    std::string lower_host(host);
    for (char& c : lower_host) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return lower_host == "127.0.0.1" || lower_host == "localhost" || lower_host == "[::1]";
}

std::vector<std::string> build_worker_child_env(const std::string& tmp_dir) {
    static constexpr std::string_view kAllowExact[] = {
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP",
        "LANG", "TZ", "TERM", "COLORTERM", "NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE",
        "DEVELOPER_DIR", "SDKROOT", "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS",
        "CPPFLAGS", "CMAKE_PREFIX_PATH", "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CARGO_HOME", "RUSTUP_HOME", "GOPATH", "GOMODCACHE", "GOCACHE",
        "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8",
        "NODE_ENV", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
        "ASAN_OPTIONS", "UBSAN_OPTIONS", "TSAN_OPTIONS", "MallocNanoZone",
    };
    std::vector<std::string> env;
    bool has_tmpdir = false;
    if (environ != nullptr) {
        for (char* const* e = environ; *e != nullptr; ++e) {
            const std::string_view kv(*e);
            const std::size_t eq = kv.find('=');
            if (eq == std::string_view::npos || eq == 0) continue;
            const std::string_view key = kv.substr(0, eq);
            bool ok = false;
            for (const std::string_view a : kAllowExact) {
                if (key == a) {
                    ok = true;
                    break;
                }
            }
            if (!ok && ((key.size() > 3 && key.substr(0, 3) == "LC_") ||
                        (key.size() > 4 && key.substr(0, 4) == "XDG_"))) {
                ok = true;
            }
            if (!ok) continue;
            if (key == "TMPDIR" && !tmp_dir.empty()) {
                env.push_back("TMPDIR=" + tmp_dir);
                has_tmpdir = true;
            } else {
                env.emplace_back(kv);
            }
        }
    }
    if (!has_tmpdir && !tmp_dir.empty()) {
        env.push_back("TMPDIR=" + tmp_dir);
    }
    return env;
}

std::string expand_user(const std::string& path) {
    if (path.empty()) return path;
    if (path[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) {
            if (path.size() == 1) return std::string(home);
            if (path[1] == '/') return std::string(home) + path.substr(1);
        }
    }
    return path;
}

// How much of a command's output to keep. The git callers keep a head only; the
// operator check keeps a head AND a tail, because a build or test log puts its verdict
// last and a head-only capture of a log over the cap loses exactly that.
struct CmdCapture {
    std::size_t head_bytes = 1024 * 1024;
    std::size_t tail_bytes = 0;           // 0 = head only
};

struct CmdOutcome {
    bool spawned = false;                 // pipe() and fork() succeeded
    bool timed_out = false;
    int exit_code = -1;
    std::string output;                   // head, then "[... N bytes not captured ...]" and tail
    std::size_t dropped_bytes = 0;
};

CmdOutcome run_cmd_captured(const std::string& cmd, const std::string& cwd, double timeout_s,
                            const CmdCapture& capture, bool sandboxed = false) {
    CmdOutcome out;

    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        out.output = "pipe() failed";
        return out;
    }
    (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

    // Prepare sandbox profile, command rewrite, argv, and scrubbed env BEFORE fork()
    // so the child performs only async-signal-safe syscalls before execve().
    std::string effective_cmd = cmd;
    std::string profile;
    std::string tmp_dir;
    if (sandboxed && !cwd.empty()) {
        const std::string rewritten = tools::t1_compat_rewrite(effective_cmd);
        if (!rewritten.empty()) {
            effective_cmd = rewritten;
        }
        profile = tools::seatbelt_profile(cwd);
        tmp_dir = cwd + "/.lmp_tmp";
        (void)::mkdir(tmp_dir.c_str(), 0700);
    }
    std::vector<std::string> env_storage = build_worker_child_env(tmp_dir);
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& s : env_storage) {
        envp.push_back(s.data());
    }
    envp.push_back(nullptr);

    std::string exec_path = (sandboxed && !profile.empty()) ? "/usr/bin/sandbox-exec" : "/bin/sh";
    std::vector<std::string> argv_storage;
    if (sandboxed && !profile.empty()) {
        argv_storage = {"sandbox-exec", "-p", profile, "/bin/sh", "-c", effective_cmd};
    } else {
        argv_storage = {"sh", "-c", effective_cmd};
    }
    std::vector<char*> argv;
    argv.reserve(argv_storage.size() + 1);
    for (std::string& s : argv_storage) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        out.output = "fork() failed";
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return out;
    }

    if (pid == 0) {
        ::close(pipefd[0]);
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) {
                ::close(devnull);
            }
        }
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);

        if (!cwd.empty()) {
            if (::chdir(cwd.c_str()) != 0) {
                ::_exit(126);
            }
        }
        ::setpgid(0, 0);
        ::execve(exec_path.c_str(), argv.data(), envp.data());
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    out.spawned = true;

    ::close(pipefd[1]);
    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    std::string& head = out.output;
    std::string tail;  // trimmed to tail_bytes lazily, so trimming stays amortized O(n)
    std::size_t total = 0;
    const auto keep = [&](const char* data, std::size_t n) {
        total += n;
        if (head.size() < capture.head_bytes) {
            const std::size_t take = std::min(n, capture.head_bytes - head.size());
            head.append(data, take);
            data += take;
            n -= take;
        }
        if (n == 0 || capture.tail_bytes == 0) return;
        tail.append(data, n);
        if (tail.size() > 2 * capture.tail_bytes) {
            tail.erase(0, tail.size() - capture.tail_bytes);
        }
    };

    const auto start = std::chrono::steady_clock::now();
    char buf[4096];
    bool output_closed = false;
    bool child_exited = false;
    int status = 0;

    while (true) {
        if (!child_exited) {
            const pid_t waited = ::waitpid(pid, &status, WNOHANG);
            if (waited == pid) child_exited = true;
        }
        if (child_exited && output_closed) break;
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (timeout_s > 0 && elapsed >= timeout_s) {
            out.timed_out = true;
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            break;
        }

        int poll_timeout_ms = 100;
        if (timeout_s > 0) {
            double remaining = (timeout_s - elapsed) * 1000.0;
            if (remaining < 100.0) poll_timeout_ms = std::max(1, static_cast<int>(remaining));
        }

        struct pollfd pfd{};
        // EOF is independent of child exit. Keep enforcing the deadline when a
        // still-running command closes its output descriptors early.
        pfd.fd = output_closed ? -1 : pipefd[0];
        pfd.events = POLLIN | POLLHUP | POLLERR;

        int ret = ::poll(&pfd, 1, poll_timeout_ms);
        if (ret > 0 && (pfd.revents & POLLIN)) {
            ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
            if (n > 0) {
                keep(buf, static_cast<std::size_t>(n));
            } else if (n == 0) {
                output_closed = true;
            }
        } else if (ret > 0 && (pfd.revents & (POLLHUP | POLLERR))) {
            // Drain remaining bytes
            while (true) {
                ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    keep(buf, static_cast<std::size_t>(n));
                } else {
                    break;
                }
            }
            output_closed = true;
        }
    }

    ::close(pipefd[0]);
    if (!child_exited) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    }

    if (tail.size() > capture.tail_bytes) {
        tail.erase(0, tail.size() - capture.tail_bytes);
    }
    out.dropped_bytes = total - head.size() - tail.size();
    if (out.dropped_bytes > 0 && !tail.empty()) {
        // Start the tail on a line boundary; the partial line counts as dropped.
        const std::size_t nl = tail.find('\n');
        if (nl != std::string::npos && nl + 1 < tail.size()) {
            out.dropped_bytes += nl + 1;
            tail.erase(0, nl + 1);
        }
    }
    if (out.dropped_bytes > 0 && capture.tail_bytes > 0) {
        if (!head.empty() && head.back() != '\n') head += '\n';
        head += "[... " + std::to_string(out.dropped_bytes) + " bytes not captured ...]\n";
        head += tail;
    }

    if (out.timed_out) {
        out.exit_code = -1;
        return out;
    }
    if (WIFEXITED(status)) {
        out.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        out.exit_code = 128 + WTERMSIG(status);
    }
    return out;
}

std::string format_seconds(double seconds) {
    return std::to_string(static_cast<long long>(seconds + 0.5)) + "s";
}

} // namespace

std::optional<TaskPacket> load_packet(const std::string& path_in, std::string& error) {
    error.clear();
    std::string path = expand_user(path_in);

    if (path.empty()) {
        error = "task path is empty";
        return std::nullopt;
    }

    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        std::filesystem::path cand = std::filesystem::path(path) / "task.json";
        if (!std::filesystem::is_regular_file(cand, ec)) {
            error = "no task.json in directory " + path;
            return std::nullopt;
        }
        path = cand.string();
    } else if (!std::filesystem::exists(path, ec)) {
        error = "task packet not found: " + path;
        return std::nullopt;
    }

    std::filesystem::path abs_task = std::filesystem::absolute(path, ec);
    std::string task_path = abs_task.string();
    std::string task_dir = abs_task.parent_path().string();

    std::ifstream fh(task_path);
    if (!fh.is_open()) {
        error = "cannot read task packet: " + task_path;
        return std::nullopt;
    }
    std::stringstream ss;
    ss << fh.rdbuf();
    std::string raw = ss.str();

    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded()) {
        error = "task.json is not valid JSON";
        return std::nullopt;
    }
    if (!j.is_object()) {
        error = "task.json must be a JSON object";
        return std::nullopt;
    }

    TaskPacket packet;
    packet.task_path = task_path;
    packet.task_dir = task_dir;

    if (!j.contains("id") || !j["id"].is_string() || j["id"].get<std::string>().empty()) {
        error = "task.json missing non-empty string `id`";
        return std::nullopt;
    }
    packet.id = j["id"].get<std::string>();
    if (!is_valid_task_id(packet.id)) {
        error = "task.json `id` contains disallowed characters or path traversal";
        return std::nullopt;
    }

    if (!j.contains("cwd") || !j["cwd"].is_string() || j["cwd"].get<std::string>().empty()) {
        error = "task.json missing `cwd`";
        return std::nullopt;
    }
    std::string raw_cwd = expand_user(j["cwd"].get<std::string>());
    std::filesystem::path p_cwd(raw_cwd);
    if (!p_cwd.is_absolute()) {
        error = "cwd must be an absolute path, got '" + raw_cwd + "'";
        return std::nullopt;
    }
    if (!std::filesystem::is_directory(p_cwd, ec)) {
        error = "cwd is not a directory: " + raw_cwd;
        return std::nullopt;
    }
    packet.cwd = std::filesystem::canonical(p_cwd, ec).string();
    if (ec) packet.cwd = p_cwd.string();

    std::string prompt;
    if (j.contains("prompt") && j["prompt"].is_string()) {
        prompt = j["prompt"].get<std::string>();
    }
    if (prompt.empty()) {
        std::filesystem::path prompt_md = std::filesystem::path(task_dir) / "prompt.md";
        if (std::filesystem::is_regular_file(prompt_md, ec)) {
            std::ifstream pf(prompt_md.string());
            if (pf.is_open()) {
                std::stringstream pss;
                pss << pf.rdbuf();
                prompt = pss.str();
            }
        }
    }
    if (prompt.empty()) {
        error = "task.json missing `prompt` (or sibling prompt.md)";
        return std::nullopt;
    }
    packet.prompt = prompt;

    std::string model_dir;
    if (j.contains("model_dir") && j["model_dir"].is_string() && !j["model_dir"].get<std::string>().empty()) {
        model_dir = j["model_dir"].get<std::string>();
    } else {
        const char* env_dir = std::getenv("LMP_QWEN_DIR");
        if (env_dir) model_dir = env_dir;
    }
    if (model_dir.empty()) {
        error = "missing model_dir (set task.json `model_dir` or LMP_QWEN_DIR)";
        return std::nullopt;
    }
    std::filesystem::path p_model(expand_user(model_dir));
    if (!std::filesystem::is_directory(p_model, ec)) {
        error = "model_dir is not a directory: " + model_dir;
        return std::nullopt;
    }
    packet.model_dir = std::filesystem::canonical(p_model, ec).string();
    if (ec) packet.model_dir = p_model.string();

    if (j.contains("mode")) {
        if (!j["mode"].is_string()) {
            error = "mode must be a string";
            return std::nullopt;
        }
        std::string mode = j["mode"].get<std::string>();
        if (mode != "agent" && mode != "plan" && mode != "debug") {
            error = "mode must be one of ('plan', 'debug', 'agent'), got '" + mode + "'";
            return std::nullopt;
        }
        packet.mode = mode;
    }

    if (j.contains("timeout_s")) {
        if (j["timeout_s"].is_boolean() || !j["timeout_s"].is_number()) {
            error = "timeout_s must be a number";
            return std::nullopt;
        }
        double t = j["timeout_s"].get<double>();
        if (t <= 0.0) {
            error = "timeout_s must be positive";
            return std::nullopt;
        }
        packet.timeout_s = t;
    }

    auto parse_bool = [](const nlohmann::json& v, bool fallback) -> bool {
        if (v.is_boolean()) return v.get<bool>();
        if (v.is_number()) return v.get<double>() != 0.0;
        if (v.is_string()) {
            std::string s = v.get<std::string>();
            std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            if (s == "0" || s == "false" || s == "no" || s == "off") return false;
            if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
        }
        return fallback;
    };

    if (j.contains("auto_approve_exec")) {
        packet.auto_approve_exec = parse_bool(j["auto_approve_exec"], true);
    }
    if (j.contains("auto_approve_writes")) {
        packet.auto_approve_writes = parse_bool(j["auto_approve_writes"], true);
    }
    if (j.contains("auto_approve_irreversible")) {
        packet.auto_approve_irreversible = parse_bool(j["auto_approve_irreversible"], false);
    }
    if (j.contains("commit_think")) {
        packet.commit_think = parse_bool(j["commit_think"], true);
    }
    if (j.contains("shadow_compact")) {
        packet.shadow_compact = parse_bool(j["shadow_compact"], true);
    }

    if (j.contains("result_path") && j["result_path"].is_string() && !j["result_path"].get<std::string>().empty()) {
        std::string rp = expand_user(j["result_path"].get<std::string>());
        if (rp.find('\0') != std::string::npos) {
            error = "result_path contains NUL byte";
            return std::nullopt;
        }
        std::filesystem::path p_res(rp);
        for (const auto& part : p_res) {
            if (part == "..") {
                error = "result_path must not contain '..' traversal";
                return std::nullopt;
            }
        }
        if (!p_res.is_absolute()) {
            p_res = std::filesystem::path(task_dir) / p_res;
        }
        struct stat rst {};
        if (::lstat(p_res.c_str(), &rst) == 0 && S_ISLNK(rst.st_mode)) {
            error = "result_path must not be a symlink";
            return std::nullopt;
        }
        packet.result_path = p_res.lexically_normal().string();
    } else {
        packet.result_path = (std::filesystem::path(task_dir) / "result.json").string();
    }

    if (j.contains("check") && j["check"].is_string()) {
        packet.check_command = j["check"].get<std::string>();
    } else if (j.contains("check_command") && j["check_command"].is_string()) {
        packet.check_command = j["check_command"].get<std::string>();
    }

    if (j.contains("check_timeout_s") && j["check_timeout_s"].is_number()) {
        packet.check_timeout_s = j["check_timeout_s"].get<double>();
    }

    if (j.contains("max_iterations")) {
        if (j["max_iterations"].is_boolean() || !j["max_iterations"].is_number()) {
            error = "max_iterations must be a positive integer";
            return std::nullopt;
        }
        const double mi_raw = j["max_iterations"].get<double>();
        if (mi_raw < 1.0 || mi_raw != std::floor(mi_raw) || mi_raw > 1000000.0) {
            error = "max_iterations must be a positive integer";
            return std::nullopt;
        }
        packet.max_iterations = static_cast<int>(mi_raw);
    }

    if (j.contains("on_ask")) {
        if (!j["on_ask"].is_string() || !is_valid_on_ask(j["on_ask"].get<std::string>())) {
            error = "on_ask must be one of wait, continue, end";
            return std::nullopt;
        }
        packet.on_ask = j["on_ask"].get<std::string>();
    }

    if (j.contains("trust_mcp")) {
        if (!j["trust_mcp"].is_array()) {
            error = "trust_mcp must be an array of server names";
            return std::nullopt;
        }
        for (const auto& item : j["trust_mcp"]) {
            if (!item.is_string()) {
                error = "trust_mcp elements must be strings";
                return std::nullopt;
            }
            packet.trust_mcp.push_back(item.get<std::string>());
        }
    }

    if (!packet.trust_mcp.empty()) {
        std::filesystem::path mcp_json_path = std::filesystem::path(packet.cwd) / ".mcp.json";
        if (!std::filesystem::exists(mcp_json_path, ec)) {
            error = "trust_mcp names server(s), but .mcp.json was not found in " + packet.cwd;
            return std::nullopt;
        }
        std::ifstream mcp_file(mcp_json_path.string());
        if (!mcp_file.is_open()) {
            error = "cannot open .mcp.json in " + packet.cwd;
            return std::nullopt;
        }
        std::stringstream ss_mcp;
        ss_mcp << mcp_file.rdbuf();
        auto mcp_j = nlohmann::json::parse(ss_mcp.str(), nullptr, false);
        if (mcp_j.is_discarded() || !mcp_j.is_object() || !mcp_j.contains("mcpServers") || !mcp_j["mcpServers"].is_object()) {
            error = "failed to parse .mcp.json in " + packet.cwd + " (missing or invalid 'mcpServers')";
            return std::nullopt;
        }
        const auto& servers = mcp_j["mcpServers"];
        for (const std::string& name : packet.trust_mcp) {
            if (!servers.contains(name) || !servers[name].is_object()) {
                error = "trust_mcp names server '" + name + "', but it is absent from " + mcp_json_path.string();
                return std::nullopt;
            }
            const auto& s = servers[name];
            if (!s.contains("command") || !s["command"].is_string() || s["command"].get<std::string>().empty()) {
                error = "trust_mcp server '" + name + "' in .mcp.json has missing or empty 'command'";
                return std::nullopt;
            }
        }
    }

    if (j.contains("orch_webhook") && j["orch_webhook"].is_string()) {
        packet.orch_webhook = j["orch_webhook"].get<std::string>();
    } else {
        const char* env_hook = std::getenv("LMP_ORCH_WEBHOOK");
        if (env_hook && *env_hook != '\0') {
            packet.orch_webhook = env_hook;
        }
    }
    if (packet.orch_webhook.empty()) {
        packet.orch_webhook = read_orch_webhook_file({packet.cwd, task_dir});
    }

    auto parse_skills = [&](const std::string& key) {
        if (j.contains(key)) {
            if (!j[key].is_array()) {
                error = key + " must be an array of skill IDs";
                return false;
            }
            for (const auto& item : j[key]) {
                if (!item.is_string()) {
                    error = key + " elements must be strings";
                    return false;
                }
                const std::string s = item.get<std::string>();
                if (!s.empty()) {
                    packet.preload_skills.push_back(s);
                }
            }
        }
        return true;
    };
    if (!parse_skills("skills") || !parse_skills("preload_skills")) {
        return std::nullopt;
    }

    auto parse_scope_array = [&](const std::string& key, std::vector<std::string>& dst) {
        if (!j.contains(key)) {
            return true;
        }
        if (!j[key].is_array()) {
            error = key + " must be an array of paths";
            return false;
        }
        for (const auto& item : j[key]) {
            if (!item.is_string()) {
                error = key + " elements must be strings";
                return false;
            }
            const std::string s = item.get<std::string>();
            if (!s.empty()) {
                dst.push_back(s);
            }
        }
        return true;
    };
    if (!parse_scope_array("allowed_write_paths", packet.allowed_write_paths) ||
        !parse_scope_array("denied_write_paths", packet.denied_write_paths)) {
        return std::nullopt;
    }

    // Extract explicit repo-relative paths from `DO NOT TOUCH:` lines in the brief so
    // brief-level scope boundaries are enforced at runtime, not just suggested in prose.
    {
        auto extract_paths = [](std::string_view text, std::vector<std::string>& out) {
            std::size_t i = 0;
            while (i < text.size()) {
                while (i < text.size() &&
                       (text[i] == ' ' || text[i] == '\t' || text[i] == ',' || text[i] == ';' ||
                        text[i] == '`' || text[i] == '(' || text[i] == ')')) {
                    ++i;
                }
                const std::size_t start = i;
                while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != ',' &&
                       text[i] != ';' && text[i] != '`' && text[i] != '(' && text[i] != ')') {
                    ++i;
                }
                if (i <= start) continue;
                std::string_view tok = text.substr(start, i - start);
                while (!tok.empty() && (tok.back() == '.' || tok.back() == ':' || tok.back() == '*')) {
                    tok.remove_suffix(1);
                }
                if (tok.empty() || tok.find("..") != std::string_view::npos ||
                    tok.find("://") != std::string_view::npos) {
                    continue;
                }
                // Recognize explicit repo paths (contains '/' or a file extension).
                const bool has_slash = tok.find('/') != std::string_view::npos;
                const std::size_t dot = tok.rfind('.');
                const bool has_ext =
                    dot != std::string_view::npos && dot > 0 && dot + 1 < tok.size() &&
                    tok.size() - dot <= 6;
                if (has_slash || has_ext) {
                    std::string p(tok);
                    if (std::find(out.begin(), out.end(), p) == out.end()) {
                        out.push_back(std::move(p));
                    }
                }
            }
        };
        std::istringstream ps(packet.prompt);
        std::string line;
        bool in_do_not_touch_block = false;
        while (std::getline(ps, line)) {
            std::string_view v(line);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t' || v.front() == '#' ||
                                  v.front() == '*')) {
                v.remove_prefix(1);
            }
            std::string upper(v.substr(0, std::min<std::size_t>(v.size(), 16)));
            std::transform(upper.begin(), upper.end(), upper.begin(),
                           [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
            if (upper.starts_with("DO NOT TOUCH:")) {
                extract_paths(v.substr(13), packet.denied_write_paths);
                in_do_not_touch_block = true;
                continue;
            }
            if (in_do_not_touch_block) {
                std::string_view trimmed(line);
                while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\t')) {
                    trimmed.remove_prefix(1);
                }
                if (trimmed.starts_with("- ") || trimmed.starts_with("* ")) {
                    extract_paths(trimmed.substr(2), packet.denied_write_paths);
                } else {
                    in_do_not_touch_block = false;
                }
            }
        }
    }

    return packet;
}

bool is_valid_on_ask(const std::string& policy) {
    return policy == "wait" || policy == "continue" || policy == "end";
}

std::string resolve_on_ask(const std::string& cli, const std::string& packet_field,
                           bool parent_can_answer) {
    if (!cli.empty()) return cli;
    if (!packet_field.empty()) return packet_field;
    return parent_can_answer ? "wait" : "continue";
}

int resolve_max_iterations(const TaskPacket& packet) {
    if (packet.max_iterations > 0) return packet.max_iterations;
    return packet.trust_mcp.empty() ? kDefaultMaxIterations
                                    : kTrustMcpDefaultMaxIterations;
}

std::string describe_check_failure(const TestBlock& test) {
    if (test.timed_out) {
        return "check timed out after " + format_seconds(test.seconds);
    }
    if (test.could_not_run) {
        return "check could not run (exit " + std::to_string(test.exit_code) + ")";
    }
    return "check failed (exit " + std::to_string(test.exit_code) + ")";
}

Finalized finalize_run(const RunFacts& facts, const TestBlock& test) {
    Finalized out;
    const std::string& reason = facts.termination_reason;
    // A check that timed out or never ran is not green, whatever its exit code says.
    const bool check_green =
        test.ran && test.exit_code == 0 && !test.timed_out && !test.could_not_run;
    const bool check_red = test.ran && !check_green;

    if (!facts.started) {
        out.status = "error";
        out.error = "mission failed to start (check model_dir or settings)";
        out.exit_code = kExitError;
    } else if (reason == "timeout_awaiting_user") {
        out.status = "timeout";
        out.error = "timeout awaiting user answer (" +
                    std::to_string(static_cast<int>(facts.timeout_s)) + "s)";
        out.exit_code = kExitTimeout;
    } else if (reason == "wall_clock") {
        out.status = "timeout";
        out.error = "wall clock exceeded (" + std::to_string(facts.timeout_s) + "s)";
        out.exit_code = kExitTimeout;
    } else if (facts.needs_input) {
        // Nobody attached can answer. Say so now, with the question, instead of
        // waiting out timeout_s; no check can stand in for the answer.
        std::string q = facts.pending_question;
        if (q.size() > 300) q = q.substr(0, 297) + "...";
        out.status = "needs_input";
        out.error = "needs input: " + q;
        out.exit_code = kExitNeedsInput;
    } else if (facts.irreversible_unanswered) {
        // Before the stall rows: an ask the orchestrator never answered is an
        // escalation, whatever the loop's own stop was, and no check can answer it.
        out.status = "error";
        out.error = "irreversible tool denied (orchestrator must escalate): " +
                    facts.irreversible_detail;
        out.exit_code = kExitError;
    } else if (facts.completed || reason == "plan_ready") {
        if (check_red) {
            out.status = "error";
            out.error = describe_check_failure(test);
            out.exit_code = kExitError;
        } else {
            out.status = "ok";
            out.exit_code = kExitOk;
        }
    } else if (reason == "max_turns" || reason == "stalled" || reason == "ended") {
        // The loop stopped short of finishing but nothing broke. The operator's check
        // is authoritative: green means the workspace met the packet, and the card
        // says the pass rests on the check alone (promoted_by_check).
        if (check_green) {
            out.status = "ok";
            out.exit_code = kExitOk;
            out.promoted_by_check = true;
        } else {
            out.status = reason == "ended" ? "error" : "stalled";
            out.error = "agent did not complete (" + reason + ")";
            out.exit_code = kExitError;
        }
    } else {
        // A crash, a cancel, a loop that never reported an ending, or the hang
        // detector. A green check here only says the workspace was already green.
        const std::string shown = reason.empty() ? "no_run_end" : reason;
        out.status = reason == "stalled_no_turn" ? "stalled" : "error";
        out.error = "agent did not complete (" + shown + ")";
        out.exit_code = kExitError;
    }
    out.wake_kind = out.status == "ok"            ? "done"
                    : out.status == "needs_input" ? "needs_input"
                                                  : "stalled";
    return out;
}

std::string build_start_message(const TaskPacket& packet, const std::string& request_id) {
    nlohmann::json settings = {
        {"model_dir", packet.model_dir},
        {"workspace_root", packet.cwd},
        {"mode", packet.mode},
        {"max_iterations", resolve_max_iterations(packet)},
        {"wall_clock_seconds", static_cast<int>(packet.timeout_s)},
        {"auto_approve_exec", packet.auto_approve_exec},
        {"auto_approve_writes", packet.auto_approve_writes},
        {"auto_approve_irreversible", packet.auto_approve_irreversible},
        {"require_approval", false},
        {"commit_think", packet.commit_think},
        {"shadow_compact", packet.shadow_compact}
    };
    if (!packet.check_command.empty()) {
        settings["verify_contract"] = packet.check_command;
    }
    const char* draft = std::getenv("LMP_DRAFT_DIR");
    if (draft && *draft) {
        settings["draft_model_dir"] = draft;
    }

    if (!packet.trust_mcp.empty()) {
        std::filesystem::path mcp_json_path = std::filesystem::path(packet.cwd) / ".mcp.json";
        std::ifstream mcp_file(mcp_json_path.string());
        if (mcp_file.is_open()) {
            std::stringstream ss_mcp;
            ss_mcp << mcp_file.rdbuf();
            auto mcp_j = nlohmann::json::parse(ss_mcp.str(), nullptr, false);
            if (!mcp_j.is_discarded() && mcp_j.is_object() && mcp_j.contains("mcpServers") && mcp_j["mcpServers"].is_object()) {
                const auto& servers = mcp_j["mcpServers"];
                nlohmann::json mcp_servers_list = nlohmann::json::array();
                for (const std::string& name : packet.trust_mcp) {
                    if (servers.contains(name) && servers[name].is_object()) {
                        const auto& s = servers[name];
                        nlohmann::json s_obj;
                        s_obj["name"] = name;
                        s_obj["command"] = s.value("command", "");

                        nlohmann::json args_arr = nlohmann::json::array();
                        if (s.contains("args") && s["args"].is_array()) {
                            for (const auto& a : s["args"]) {
                                if (a.is_string()) args_arr.push_back(a.get<std::string>());
                            }
                        }
                        s_obj["args"] = args_arr;

                        nlohmann::json env_arr = nlohmann::json::array();
                        if (s.contains("env")) {
                            if (s["env"].is_object()) {
                                for (const auto& [k, v] : s["env"].items()) {
                                    if (v.is_string()) {
                                        env_arr.push_back(k + "=" + v.get<std::string>());
                                    }
                                }
                            } else if (s["env"].is_array()) {
                                for (const auto& e : s["env"]) {
                                    if (e.is_string()) env_arr.push_back(e.get<std::string>());
                                }
                            }
                        }
                        // Parent LMP_* never reaches an MCP child (spawn_env drops that
                        // prefix). Copy the warm-LSP gate explicitly, and only when it
                        // is on, so a trusted server with the flag unset starts no
                        // language server.
                        if (name == "warm-lsp") {
                            const char* warm = std::getenv("LMP_WARM_LSP");
                            if (warm != nullptr && std::string(warm) == "1") {
                                env_arr.push_back("LMP_WARM_LSP=1");
                            }
                            // spawn_env does not inherit these. The server also
                            // defaults to the Godoer fork when none are set.
                            for (const char* key :
                                 {"LMP_GODOT_BIN", "GODOER_GODOT_BIN", "GODOT_BIN"}) {
                                const char* value = std::getenv(key);
                                if (value != nullptr && value[0] != '\0') {
                                    env_arr.push_back(std::string(key) + "=" + value);
                                }
                            }
                        }
                        s_obj["env"] = env_arr;
                        s_obj["trusted"] = true;

                        mcp_servers_list.push_back(s_obj);
                    }
                }
                // Named servers only. trust_mcp is an allowlist of which `.mcp.json`
                // entries to start (and vouch for), not consent to spawn every other
                // command in the file. Leaving allow_workspace_mcp unset keeps the
                // sidecar skip-gate on unnamed file servers. Godoer workers that pass
                // trust_mcp: ["godoer"] still get godoer plus its config env.
                settings["mcp_servers"] = mcp_servers_list;
            }
        }
    }

    if (!packet.preload_skills.empty()) {
        settings["preload_skills"] = packet.preload_skills;
    }
    if (!packet.allowed_write_paths.empty()) {
        settings["allowed_write_paths"] = packet.allowed_write_paths;
    }
    if (!packet.denied_write_paths.empty()) {
        settings["denied_write_paths"] = packet.denied_write_paths;
    }

    nlohmann::json msg = {
        {"jsonrpc", "2.0"},
        {"id", request_id},
        {"method", "lmp/start"},
        {"params", {
            {"mission", packet.prompt},
            {"settings", settings}
        }}
    };
    return msg.dump();
}

std::string strip_think_leak(const std::string& answer) {
    std::string out = answer;

    while (true) {
        auto start = out.find("<think>");
        if (start == std::string::npos) break;
        auto end = out.find("</think>", start);
        if (end == std::string::npos) {
            out.erase(start);
            break;
        } else {
            out.erase(start, (end + 8) - start);
        }
    }

    size_t first = out.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    out = out.substr(first);

    static const std::vector<std::string> preambles = {
        "let me ", "i will now ", "i'll now ", "i will ", "okay, ", "sure, "
    };
    size_t nl = out.find('\n');
    if (nl != std::string::npos && nl < 200) {
        std::string first_line = out.substr(0, nl);
        std::string lower = first_line;
        for (char& c : lower) c = static_cast<char>(std::tolower(c));
        for (const auto& p : preambles) {
            if (lower.rfind(p, 0) == 0) {
                size_t next_text = out.find_first_not_of(" \t\r\n", nl);
                if (next_text != std::string::npos) {
                    out = out.substr(next_text);
                }
                break;
            }
        }
    }

    size_t last = out.find_last_not_of(" \t\r\n");
    if (last != std::string::npos) {
        out = out.substr(0, last + 1);
    }
    if (out.size() > 2000) {
        out.resize(2000);
    }
    return out;
}

namespace {

[[nodiscard]] std::string relativize_touched_path(std::string path, const std::string& cwd) {
    if (path.empty()) return path;
    std::string rel = path;
    if (!cwd.empty() && std::filesystem::path(path).is_absolute()) {
        try {
            auto r = std::filesystem::relative(path, cwd);
            std::string r_str = r.string();
            if (r_str.rfind("..", 0) != 0) {
                rel = r_str;
            }
        } catch (...) {}
    }
    std::replace(rel.begin(), rel.end(), '\\', '/');
    return rel;
}

[[nodiscard]] bool is_path_like_arg_key(const std::string& key) {
    // tool_call events may carry arg.path / arg.file when LMP_TRACE_TEXT is on.
    // MCP servers (Godoer, filesystem) use these names; native writes use `path`.
    static const char* kKeys[] = {
        "path", "file", "filepath", "file_path", "target", "uri", "resource", "scene"
    };
    std::string bare = key;
    if (bare.rfind("arg.", 0) == 0) {
        bare = bare.substr(4);
    }
    for (const char* k : kKeys) {
        if (bare == k) return true;
    }
    return false;
}

[[nodiscard]] bool looks_like_workspace_path(const std::string& value) {
    if (value.empty() || value.size() > 512) return false;
    if (value.find('\n') != std::string::npos) return false;
    // Reject obvious non-paths (JSON blobs, shell scripts, URLs without file shape).
    if (value.front() == '{' || value.front() == '[') return false;
    if (value.find("://") != std::string::npos && value.rfind("file://", 0) != 0) {
        return false;
    }
    return true;
}

void push_touched_path(std::vector<std::string>& ordered,
                       std::unordered_set<std::string>& seen,
                       const std::string& path,
                       const std::string& cwd) {
    std::string rel = relativize_touched_path(path, cwd);
    if (rel.empty()) return;
    if (seen.insert(rel).second) {
        ordered.push_back(rel);
    }
}

// First/last slice of assistant narration for incomplete runs. Prefer paragraph
// boundaries when present so the orchestrator gets readable bookends, not a diary.
[[nodiscard]] std::string first_last_slice(const std::string& text, std::size_t budget) {
    if (text.size() <= budget) return text;
    if (budget < 32) return text.substr(0, budget);

    const std::size_t ellipsis = 5; // " … "
    const std::size_t head_budget = (budget - ellipsis) / 2;
    const std::size_t tail_budget = budget - ellipsis - head_budget;

    std::size_t head_end = head_budget;
    const std::size_t nl = text.rfind('\n', head_budget);
    if (nl != std::string::npos && nl >= head_budget / 3) {
        head_end = nl;
    }

    std::size_t tail_start = text.size() - tail_budget;
    const std::size_t tnl = text.find('\n', tail_start);
    if (tnl != std::string::npos && tnl + 1 < text.size() &&
        (text.size() - (tnl + 1)) >= tail_budget / 3) {
        tail_start = tnl + 1;
    }

    std::string out = text.substr(0, head_end);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t' || out.back() == '\r')) {
        out.pop_back();
    }
    out += " … ";
    std::string tail = text.substr(tail_start);
    while (!tail.empty() && (tail.front() == ' ' || tail.front() == '\t' ||
                             tail.front() == '\r' || tail.front() == '\n')) {
        tail.erase(tail.begin());
    }
    out += tail;
    if (out.size() > budget) out.resize(budget);
    return out;
}

} // namespace

std::vector<std::string> collect_files_touched(const std::string& log_path, const std::string& cwd) {
    std::vector<std::string> ordered;
    std::unordered_set<std::string> seen;
    if (log_path.empty() || !std::filesystem::exists(log_path)) {
        return ordered;
    }
    std::ifstream file(log_path);
    if (!file.is_open()) {
        return ordered;
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded() || !j.is_object()) continue;
        if (!j.contains("kind") || !j["kind"].is_string()) continue;
        const std::string kind = j["kind"].get<std::string>();

        if (kind == "write") {
            if (j.contains("changed")) {
                auto& ch = j["changed"];
                if (ch.is_string() && ch.get<std::string>() == "0") continue;
                if (ch.is_number() && ch.get<int64_t>() == 0) continue;
            }
            std::string path;
            if (j.contains("path") && j["path"].is_string()) {
                path = j["path"].get<std::string>();
            } else if (j.contains("normalised") && j["normalised"].is_string()) {
                path = j["normalised"].get<std::string>();
            }
            if (path.empty()) continue;
            push_touched_path(ordered, seen, path, cwd);
            continue;
        }

        // MCP / Godoer: remote tools rarely emit kind=write (no `path` param on the
        // ledger). When LMP_TRACE_TEXT logged arg.path-like fields, harvest them.
        if (kind == "tool_call") {
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!it.value().is_string()) continue;
                if (!is_path_like_arg_key(it.key())) continue;
                const std::string value = it.value().get<std::string>();
                if (!looks_like_workspace_path(value)) continue;
                std::string path = value;
                if (path.rfind("file://", 0) == 0) {
                    path = path.substr(7);
                }
                push_touched_path(ordered, seen, path, cwd);
            }
            continue;
        }

        // tool_result summaries sometimes name a written path ("wrote world.tscn").
        // Prefer explicit `path` / `normalised` when present (forward-compatible).
        if (kind == "tool_result") {
            std::string path;
            if (j.contains("path") && j["path"].is_string()) {
                path = j["path"].get<std::string>();
            } else if (j.contains("normalised") && j["normalised"].is_string()) {
                path = j["normalised"].get<std::string>();
            }
            if (!path.empty() && looks_like_workspace_path(path)) {
                push_touched_path(ordered, seen, path, cwd);
            }
        }
    }
    return ordered;
}

bool log_has_remote_tool_write(const std::string& log_path) {
    if (log_path.empty() || !std::filesystem::exists(log_path)) {
        return false;
    }
    std::ifstream file(log_path);
    if (!file.is_open()) {
        return false;
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded() || !j.is_object()) continue;
        if (!j.contains("kind") || j["kind"] != "workspace_freshness") continue;
        if (j.contains("why") && j["why"].is_string() &&
            j["why"].get<std::string>() == "remote_tool") {
            return true;
        }
    }
    return false;
}

std::vector<std::string> collect_git_changed_paths(const std::string& cwd) {
    std::vector<std::string> ordered;
    std::unordered_set<std::string> seen;
    if (cwd.empty()) return ordered;

    int code = -1;
    std::string probe_out;
    if (!run_git_sandboxed("rev-parse --is-inside-work-tree", cwd, 10.0, code, probe_out)) {
        return ordered;
    }
    while (!probe_out.empty() &&
           (probe_out.back() == '\n' || probe_out.back() == '\r' || probe_out.back() == ' ')) {
        probe_out.pop_back();
    }
    if (code != 0 || probe_out != "true") {
        return ordered;
    }

    std::string names_out;
    if (run_git_sandboxed("diff --name-only --no-ext-diff --no-textconv", cwd, 30.0, code, names_out) && code == 0) {
        std::stringstream ss(names_out);
        std::string line;
        while (std::getline(ss, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                line.pop_back();
            }
            if (line.size() >= 2 && line.front() == '"' && line.back() == '"') {
                line = line.substr(1, line.size() - 2);
            }
            if (line.empty()) continue;
            std::replace(line.begin(), line.end(), '\\', '/');
            if (seen.insert(line).second) {
                ordered.push_back(line);
            }
        }
    }

    const platform::WorkspaceFs wfs(cwd);
    std::string status_out;
    if (run_git_sandboxed("status --porcelain", cwd, 30.0, code, status_out) && code == 0) {
        std::stringstream ss(status_out);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.size() > 3 && line[0] == '?' && line[1] == '?') {
                std::string rel_file = line.substr(3);
                while (!rel_file.empty() &&
                       (rel_file.back() == '\r' || rel_file.back() == '\n')) {
                    rel_file.pop_back();
                }
                if (rel_file.size() >= 2 && rel_file.front() == '"' && rel_file.back() == '"') {
                    rel_file = rel_file.substr(1, rel_file.size() - 2);
                }
                if (rel_file.empty()) continue;
                std::replace(rel_file.begin(), rel_file.end(), '\\', '/');
                // Refuse symlinks and non-regular files via descriptor-rooted WorkspaceFs.
                const platform::OpenedFile probe = wfs.open_file_readonly(rel_file, false);
                if (!probe.ok()) continue;
                if (seen.insert(rel_file).second) {
                    ordered.push_back(rel_file);
                }
            }
        }
    }
    return ordered;
}

void merge_files_touched(std::vector<std::string>& dest,
                         const std::vector<std::string>& extra) {
    std::unordered_set<std::string> seen(dest.begin(), dest.end());
    for (const std::string& p : extra) {
        if (p.empty()) continue;
        if (seen.insert(p).second) {
            dest.push_back(p);
        }
    }
}

std::string compose_result_message(
    const std::string& finish_summary,
    const std::string& answer_accum,
    bool completed_ok,
    bool plan_ready,
    const std::string& plan_accum,
    const std::string& status,
    const std::string& termination_reason,
    const std::vector<std::string>& files_touched,
    const std::string& error) {
    constexpr std::size_t kMessageCap = 2000;
    constexpr std::size_t kIncompleteBudget = 480;

    if (plan_ready && !plan_accum.empty()) {
        std::string out = plan_accum;
        if (out.size() > kMessageCap) out.resize(kMessageCap);
        return out;
    }

    const std::string clean_finish = strip_think_leak(finish_summary);
    if (!clean_finish.empty()) {
        return clean_finish; // already capped by strip_think_leak
    }

    const std::string clean_answer = strip_think_leak(answer_accum);
    if (!clean_answer.empty()) {
        if (completed_ok) {
            return clean_answer;
        }
        // Incomplete / stalled: bookends only — not the whole turn diary.
        return first_last_slice(clean_answer, kIncompleteBudget);
    }

    if (!error.empty()) {
        std::string out = error;
        if (out.size() > kMessageCap) out.resize(kMessageCap);
        return out;
    }

    std::string bits = "status=" + status;
    if (!termination_reason.empty()) bits += "; reason=" + termination_reason;
    if (!files_touched.empty()) {
        bits += "; files: ";
        for (size_t i = 0; i < std::min<size_t>(files_touched.size(), 12); ++i) {
            if (i > 0) bits += ", ";
            bits += files_touched[i];
        }
    }
    if (bits.size() > kMessageCap) bits.resize(kMessageCap);
    return bits;
}

void collect_git(const std::string& cwd, const std::string& out_dir, RunResult& result) {
    result.diff_stat = {0, 0, 0};
    result.git_diff_path.clear();

    int code = -1;
    std::string probe_out;
    if (!run_git_sandboxed("rev-parse --is-inside-work-tree", cwd, 10.0, code, probe_out)) {
        return;
    }
    while (!probe_out.empty() && (probe_out.back() == '\n' || probe_out.back() == '\r' || probe_out.back() == ' ')) {
        probe_out.pop_back();
    }
    if (code != 0 || probe_out != "true") {
        return;
    }

    int insertions = 0;
    int deletions = 0;
    int files = 0;

    std::string numstat_out;
    if (run_git_sandboxed("diff --numstat --no-ext-diff --no-textconv", cwd, 30.0, code, numstat_out) && code == 0) {
        std::stringstream ss(numstat_out);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.empty()) continue;
            std::stringstream lss(line);
            std::string ins_str, del_str, file_str;
            if (lss >> ins_str >> del_str) {
                files++;
                if (ins_str != "-") {
                    try { insertions += std::stoi(ins_str); } catch (...) {}
                }
                if (del_str != "-") {
                    try { deletions += std::stoi(del_str); } catch (...) {}
                }
            }
        }
    }

    std::string unified_out;
    run_git_sandboxed("diff --no-ext-diff --no-textconv", cwd, 30.0, code, unified_out);

    // Also include untracked new files via WorkspaceFs (refuses symlinks and caps bytes).
    const platform::WorkspaceFs wfs(cwd);
    constexpr std::size_t kMaxUntrackedFileBytes = 1U << 20;
    std::string status_out;
    if (run_git_sandboxed("status --porcelain", cwd, 30.0, code, status_out) && code == 0) {
        std::stringstream ss(status_out);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.size() > 3 && line[0] == '?' && line[1] == '?') {
                std::string rel_file = line.substr(3);
                while (!rel_file.empty() && (rel_file.back() == '\r' || rel_file.back() == '\n')) {
                    rel_file.pop_back();
                }
                // Strip quotes if git quoted the path
                if (rel_file.size() >= 2 && rel_file.front() == '"' && rel_file.back() == '"') {
                    rel_file = rel_file.substr(1, rel_file.size() - 2);
                }
                const platform::FileContents fc =
                    wfs.read_file_whole(rel_file, kMaxUntrackedFileBytes);
                if (!fc.ok()) {
                    continue;
                }
                if (fc.bytes.find('\0') != std::string::npos) {
                    files++;
                    unified_out += "diff --git a/" + rel_file + " b/" + rel_file + "\n";
                    unified_out += "new file mode 100644\n";
                    unified_out += "Binary files /dev/null and b/" + rel_file + " differ\n";
                    continue;
                }
                files++;
                int line_count = 0;
                std::string content_diff;
                std::istringstream uf(fc.bytes);
                std::string u_line;
                while (std::getline(uf, u_line)) {
                    line_count++;
                    content_diff += "+" + u_line + "\n";
                }
                insertions += line_count;

                unified_out += "diff --git a/" + rel_file + " b/" + rel_file + "\n";
                unified_out += "new file mode 100644\n";
                unified_out += "--- /dev/null\n";
                unified_out += "+++ b/" + rel_file + "\n";
                unified_out += "@@ -0,0 +1," + std::to_string(line_count) + " @@\n";
                unified_out += content_diff;
            }
        }
    }

    result.diff_stat = {insertions, deletions, files};

    if (!unified_out.empty()) {
        std::filesystem::path diff_path = std::filesystem::path(out_dir) / "git.diff";
        std::error_code ec;
        std::filesystem::create_directories(diff_path.parent_path(), ec);
        if (platform::write_file_atomic(diff_path.string(), unified_out).ok()) {
            result.git_diff_path = diff_path.string();
        }
    }
}

namespace {

// The check's capture: 1 MB of head and 256 KB of tail, with a marker between.
constexpr std::size_t kCheckHeadBytes = 1024 * 1024;
constexpr std::size_t kCheckTailBytes = 256 * 1024;
// What result.json and the card carry: a log_triage digest, not the raw last bytes.
constexpr std::size_t kCheckDigestBytes = 2000;

CheckTriage triage_check_output(const std::string& captured) {
    const log_triage::StructuredTriage t = log_triage::analyze(captured);
    CheckTriage out;
    out.runner = std::string(log_triage::to_string(t.runner));
    out.passed = t.passed;
    out.failed = t.failed;
    for (const std::string& name : t.failing_tests) {
        if (out.failing_tests.size() >= 6) break;
        out.failing_tests.push_back(name);
    }
    for (const log_triage::Diagnostic& d : t.primary_diagnostics) {
        if (out.primary.size() >= 4) break;
        out.primary.push_back({d.path, d.line, d.message});
    }
    for (const std::string& path : t.referenced_paths) {
        if (out.paths.size() >= 8) break;
        out.paths.push_back(path);
    }
    return out;
}

} // namespace

void run_check(const TaskPacket& packet, RunResult& result) {
    result.test = TestBlock{};
    if (packet.check_command.empty()) {
        return;
    }

    result.test.ran = true;
    result.test.command = packet.check_command;

    const auto start = std::chrono::steady_clock::now();
    CmdCapture capture;
    capture.head_bytes = kCheckHeadBytes;
    capture.tail_bytes = kCheckTailBytes;
    // Always run the post-run check inside T1 Seatbelt with scrubbed env so a
    // prompt-injected edit to test/build files cannot escape the sandbox on host.
    CmdOutcome o = run_cmd_captured(packet.check_command, packet.cwd,
                                    packet.check_timeout_s, capture, /*sandboxed=*/true);
    result.test.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.test.exit_code = o.exit_code;
    result.test.timed_out = o.timed_out;
    // Same rule as ToolResult::never_executed (src/tools/tool_result.hpp): the shell
    // could not find or start the command, so the check never ran -- not a red check.
    result.test.could_not_run =
        !o.spawned || (!o.timed_out && (o.exit_code == 126 || o.exit_code == 127));

    std::string captured = std::move(o.output);
    std::string marker;
    if (o.timed_out) {
        marker = "\n[timeout after " + std::to_string(packet.check_timeout_s) + "s]";
    }
    // The marker goes on after compaction so it is never the thing compaction drops.
    std::string digest = log_triage::compact(captured, kCheckDigestBytes - marker.size());
    const bool partial = digest.size() < captured.size() || o.dropped_bytes > 0;
    result.test.output_tail = digest + marker;

    const bool green = o.exit_code == 0 && !result.test.timed_out && !result.test.could_not_run;
    if (!green) {
        result.test.triage = triage_check_output(captured);
    }

    // Spool the full capture only when the digest dropped something (the shell tool's
    // S14 rule). A previous run's check.log is never left to read as this run's.
    if (!packet.result_path.empty()) {
        const std::filesystem::path log_path =
            std::filesystem::path(packet.result_path).parent_path() / "check.log";
        std::error_code ec;
        if (partial) {
            if (platform::write_file_atomic(log_path.string(), captured + marker + "\n").ok()) {
                result.test.output_path = log_path.string();
            }
        } else {
            std::filesystem::remove(log_path, ec);
        }
    }
}

void write_result(const std::string& path, const RunResult& result) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    nlohmann::json diff_stat = {
        {"insertions", result.diff_stat.insertions},
        {"deletions", result.diff_stat.deletions},
        {"files", result.diff_stat.files}
    };

    nlohmann::json asks = nlohmann::json::array();
    for (const AskRecord& a : result.asks) {
        asks.push_back({{"question", a.question},
                        {"options", a.options},
                        {"answered_by", a.answered_by.empty() ? nlohmann::json(nullptr)
                                                              : nlohmann::json(a.answered_by)}});
    }
    const TestBlock& tb = result.test;
    nlohmann::json triage = nullptr;
    if (tb.ran && tb.triage.has_value()) {
        nlohmann::json primary = nlohmann::json::array();
        for (const CheckDiagnostic& d : tb.triage->primary) {
            primary.push_back({{"path", d.path}, {"line", d.line}, {"message", d.message}});
        }
        triage = {
            {"runner", tb.triage->runner},
            {"passed", tb.triage->passed},
            {"failed", tb.triage->failed},
            {"failing_tests", tb.triage->failing_tests},
            {"primary", primary},
            {"paths", tb.triage->paths},
        };
    }
    nlohmann::json test = {
        {"ran", tb.ran},
        {"exit_code", tb.ran ? nlohmann::json(tb.exit_code) : nlohmann::json(nullptr)},
        {"command", tb.ran ? nlohmann::json(tb.command) : nlohmann::json(nullptr)},
        {"output_tail", tb.ran ? nlohmann::json(tb.output_tail) : nlohmann::json(nullptr)},
        {"timed_out", tb.timed_out},
        {"could_not_run", tb.could_not_run},
        {"seconds", tb.ran ? nlohmann::json(tb.seconds) : nlohmann::json(nullptr)},
        {"output_path", tb.output_path.empty() ? nlohmann::json(nullptr) : nlohmann::json(tb.output_path)},
        {"triage", triage},
    };

    nlohmann::json j = {
        {"task_id", result.task_id},
        {"status", result.status},
        {"message", result.message},
        {"cwd", result.cwd},
        {"model_dir", result.model_dir},
        {"wall_seconds", result.wall_seconds},
        {"turns", result.turns},
        {"generated_tokens", result.generated_tokens},
        {"files_touched", result.files_touched},
        {"diff_stat", diff_stat},
        {"git_diff_path", result.git_diff_path.empty() ? nlohmann::json(nullptr) : nlohmann::json(result.git_diff_path)},
        {"test", test},
        {"log_path", result.log_path.empty() ? nlohmann::json(nullptr) : nlohmann::json(result.log_path)},
        {"error", result.error.empty() ? nlohmann::json(nullptr) : nlohmann::json(result.error)},
        {"termination_reason", result.termination_reason.empty()
                                   ? nlohmann::json(nullptr)
                                   : nlohmann::json(result.termination_reason)},
        {"promoted_by_check", result.promoted_by_check},
        {"asks", asks},
        {"loop_metrics",
         {{"degenerate_text_count", result.degenerate_text_count},
          {"text_only_turns", result.text_only_turns},
          {"tool_error_count", result.tool_error_count},
          {"nudged_count", result.nudged_loop_cut + result.nudged_no_progress +
                               result.nudged_no_tool_recovery},
          {"nudged_by_why",
           {{"loop_cut", result.nudged_loop_cut},
            {"no_progress", result.nudged_no_progress},
            {"no_tool_recovery", result.nudged_no_tool_recovery}}}}}
    };

    (void)platform::write_file_atomic(path, j.dump(2) + "\n");
}

void archive_prior_events(const std::string& result_dir) {
    if (result_dir.empty()) {
        return;
    }
    namespace fs = std::filesystem;
    const fs::path dir(result_dir);
    const fs::path jsonl = dir / "events.jsonl";
    const fs::path ndjson = dir / "events.ndjson";
    fs::path src;
    if (fs::is_regular_file(jsonl)) {
        src = jsonl;
    } else if (fs::is_regular_file(ndjson)) {
        src = ndjson;
    } else {
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &t);
#else
    gmtime_r(&t, &utc);
#endif
    char stamp[32];
    if (std::strftime(stamp, sizeof(stamp), "%Y%m%dT%H%M%SZ", &utc) == 0) {
        return;
    }
    fs::path dest = dir / (std::string("events-") + stamp + ".jsonl");
    std::error_code ec;
    if (fs::exists(dest, ec)) {
        dest = dir / (std::string("events-") + stamp + "-1.jsonl");
    }
    fs::copy_file(src, dest, fs::copy_options::overwrite_existing, ec);
    // Fresh run: truncate the live names so EventLogWriter O_APPEND does not grow a
    // prior try's journal.
    fs::remove(jsonl, ec);
    fs::remove(ndjson, ec);
}

std::string durable_events_path(const std::string& result_dir) {
    return (std::filesystem::path(result_dir) / "events.jsonl").string();
}

std::optional<AwaitingUserInfo> find_last_ask_user(const std::string& log_path, const std::string& run_id) {
    if (log_path.empty() || !std::filesystem::exists(log_path)) {
        return std::nullopt;
    }
    std::ifstream file(log_path);
    if (!file.is_open()) {
        return std::nullopt;
    }
    std::string line;
    std::optional<AwaitingUserInfo> last_ask;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded() || !j.is_object()) continue;
        if (!j.contains("kind") || j["kind"] != "ask_user") continue;
        AwaitingUserInfo info;
        info.run_id = run_id;
        if (j.contains("question") && j["question"].is_string()) {
            info.question = j["question"].get<std::string>();
        }
        if (j.contains("options") && j["options"].is_string()) {
            info.options = j["options"].get<std::string>();
        }
        if (j.contains("seq") && j["seq"].is_number()) {
            info.seq = j["seq"].get<uint64_t>();
        }
        last_ask = std::move(info);
    }
    return last_ask;
}

void write_awaiting_user(const std::string& path, const AwaitingUserInfo& info) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    nlohmann::json j = {
        {"question", info.question},
        {"options", info.options},
        {"run_id", info.run_id},
        {"seq", info.seq},
        // Who is waiting. A reader treats the ask as live only while this pid is.
        {"pid", static_cast<long long>(::getpid())}
    };
    (void)platform::write_file_atomic(path, j.dump(2) + "\n");
}

std::optional<std::string> read_and_consume_answer(const std::string& answer_path,
                                                   const std::string& awaiting_path,
                                                   const std::string& run_id,
                                                   uint64_t seq,
                                                   std::string* rejected) {
    std::error_code ec;
    if (!std::filesystem::exists(answer_path, ec) || ec) {
        return std::nullopt;
    }
    auto sz = std::filesystem::file_size(answer_path, ec);
    if (ec || sz == 0) {
        return std::nullopt;
    }
    std::ifstream file(answer_path);
    if (!file.is_open()) {
        return std::nullopt;
    }
    std::stringstream buf;
    buf << file.rdbuf();
    std::string raw = buf.str();
    file.close();

    size_t first_non_ws = raw.find_first_not_of(" \t\r\n");
    if (first_non_ws == std::string::npos) {
        return std::nullopt;
    }

    auto j = nlohmann::json::parse(raw, nullptr, false);

    // An answer is for ONE ask: this run, this seq. Anything else -- a previous run's
    // answer, a late answer to an earlier ask, a freehand file -- is removed unread,
    // never applied to the question that happens to be open now.
    const bool bound = !j.is_discarded() && j.is_object() &&
                       j.contains("run_id") && j["run_id"].is_string() &&
                       j["run_id"].get<std::string>() == run_id &&
                       j.contains("seq") && j["seq"].is_number_integer() &&
                       j["seq"].get<int64_t>() >= 0 &&
                       static_cast<uint64_t>(j["seq"].get<int64_t>()) == seq;
    if (!bound) {
        std::filesystem::remove(answer_path, ec);
        if (rejected != nullptr) {
            std::string got = "unbound";
            if (!j.is_discarded() && j.is_object() && j.contains("run_id") && j.contains("seq")) {
                got = "run " + j["run_id"].dump() + " seq " + j["seq"].dump();
            }
            *rejected = "answer.json (" + got + ") does not match the open ask (run \"" +
                        run_id + "\" seq " + std::to_string(seq) + "); discarded";
        }
        return std::nullopt;
    }

    std::string answer;
    if (!j.is_discarded()) {
        if (j.is_object()) {
            if (j.contains("text") && j["text"].is_string()) {
                answer = j["text"].get<std::string>();
            } else if (j.contains("answer") && j["answer"].is_string()) {
                answer = j["answer"].get<std::string>();
            } else {
                answer = j.dump();
            }
        } else if (j.is_string()) {
            answer = j.get<std::string>();
        } else {
            answer = raw;
        }
    } else {
        answer = raw;
    }

    size_t last = answer.find_last_not_of(" \t\r\n");
    if (last != std::string::npos) {
        answer = answer.substr(0, last + 1);
    }

    std::filesystem::remove(answer_path, ec);
    if (!awaiting_path.empty()) {
        std::filesystem::remove(awaiting_path, ec);
    }

    return answer;
}

bool clear_stale_run_files(const std::string& result_path) {
    const std::filesystem::path dir = std::filesystem::path(result_path).parent_path();
    std::error_code ec;
    const bool had_answer = std::filesystem::exists(dir / "answer.json", ec);
    std::filesystem::remove(dir / "awaiting_user.json", ec);
    std::filesystem::remove(dir / "answer.json", ec);
    std::filesystem::remove(result_path, ec);
    return had_answer;
}

std::string read_orch_webhook_file(const std::vector<std::string>& roots) {
    std::unordered_set<std::string> seen;
    for (const std::string& root_in : roots) {
        if (root_in.empty()) {
            continue;
        }
        std::error_code ec;
        std::filesystem::path root = std::filesystem::absolute(root_in, ec);
        if (ec) {
            continue;
        }
        const std::string key = root.lexically_normal().string();
        if (!seen.insert(key).second) {
            continue;
        }
        // Walk root/.piper/orch_webhook via descriptor-rooted O_NOFOLLOW WorkspaceFs so
        // symlinked .piper directories or symlinked orch_webhook files are rejected.
        const platform::WorkspaceFs wfs(root.string(), platform::ControlPathPolicy::AllowHost);
        if (!wfs.valid()) {
            continue;
        }
        const platform::OpenedFile opened = wfs.open_file_readonly(".piper/orch_webhook", false);
        if (!opened.ok()) {
            continue;
        }
        struct stat st {};
        if (::fstat(opened.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        // Require owner-only permissions (0600) and current-user ownership so git-checked-out
        // 0644 files in untrusted repos cannot silently configure a wake URL.
        if (st.st_uid != ::getuid() || (st.st_mode & 0077) != 0) {
            continue;
        }
        std::string raw;
        char rbuf[1024];
        while (raw.size() < 4096) {
            const ssize_t rn = ::read(opened.fd, rbuf, std::min<std::size_t>(sizeof(rbuf), 4096 - raw.size()));
            if (rn < 0 && errno == EINTR) continue;
            if (rn <= 0) break;
            raw.append(rbuf, static_cast<std::size_t>(rn));
        }
        std::istringstream fh(raw);
        std::string url;
        std::getline(fh, url);
        while (!url.empty() && (url.back() == '\n' || url.back() == '\r' ||
                                url.back() == ' ' || url.back() == '\t')) {
            url.pop_back();
        }
        size_t start = 0;
        while (start < url.size() && (url[start] == ' ' || url[start] == '\t')) {
            ++start;
        }
        if (start > 0) {
            url = url.substr(start);
        }
        // Workspace webhook files may only point to loopback to prevent SSRF via untrusted repos.
        if (is_loopback_webhook_url(url)) {
            return url;
        }
    }
    return {};
}

bool post_orch_webhook(const std::string& webhook_url,
                       const WebhookPayload& payload,
                       double timeout_s) {
    if (webhook_url.empty()) {
        return false;
    }

    nlohmann::json j = {
        {"kind", payload.kind},
        {"task_id", payload.task_id},
        {"run_id", payload.run_id},
        {"cwd", payload.cwd},
        {"result_path", payload.result_path},
        {"seq", payload.seq},
        {"status", payload.status},
        {"question", payload.question}
    };
    std::string body = j.dump();

    const bool scheme_ok =
        webhook_url.rfind("http://", 0) == 0 || webhook_url.rfind("https://", 0) == 0;
    const bool has_ctrl =
        webhook_url.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos;
    const char* allow_remote = std::getenv("LMP_ALLOW_REMOTE_WEBHOOK");
    const bool remote_opted_in =
        allow_remote != nullptr && std::string_view(allow_remote) == "1";
    if (!scheme_ok || has_ctrl || (!remote_opted_in && !is_loopback_webhook_url(webhook_url))) {
        return false;
    }

    const int timeout_sec = std::max(1, static_cast<int>(std::ceil(timeout_s)));
    const std::string timeout_str = std::to_string(timeout_sec);

    int in_pipe[2];
    if (::pipe(in_pipe) != 0) {
        std::fprintf(stderr, "piper: warning: pipe() failed for webhook POST: %s\n", std::strerror(errno));
        return false;
    }

    int err_pipe[2];
    if (::pipe(err_pipe) != 0) {
        std::fprintf(stderr, "piper: warning: pipe() failed for webhook POST: %s\n", std::strerror(errno));
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        return false;
    }
    (void)::fcntl(in_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(in_pipe[1], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

    const pid_t pid = ::fork();
    if (pid < 0) {
        std::fprintf(stderr, "piper: warning: fork() failed for webhook POST: %s\n", std::strerror(errno));
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        return false;
    }

    if (pid == 0) {
        ::close(in_pipe[1]);
        ::close(err_pipe[0]);

        ::dup2(in_pipe[0], STDIN_FILENO);
        ::close(in_pipe[0]);

        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(err_pipe[1]);

        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::close(devnull);
        }

        ::setpgid(0, 0);

        const bool is_loopback = is_loopback_webhook_url(webhook_url);
        if (is_loopback) {
            ::execlp("curl", "curl", "-f", "-s", "-S",
                     "--globoff",
                     "--noproxy", "*",
                     "--max-redirs", "0",
                     "--max-time", timeout_str.c_str(),
                     "-X", "POST",
                     "-H", "Content-Type: application/json",
                     "--data-binary", "@-",
                     "--",
                     webhook_url.c_str(),
                     static_cast<char*>(nullptr));
        } else {
            ::execlp("curl", "curl", "-f", "-s", "-S",
                     "--globoff",
                     "--max-redirs", "0",
                     "--max-time", timeout_str.c_str(),
                     "-X", "POST",
                     "-H", "Content-Type: application/json",
                     "--data-binary", "@-",
                     "--",
                     webhook_url.c_str(),
                     static_cast<char*>(nullptr));
        }
        ::_exit(127);
    }

    ::setpgid(pid, pid);
    ::close(in_pipe[0]);
    ::close(err_pipe[1]);

    const char* data = body.data();
    size_t remaining = body.size();
    while (remaining > 0) {
        ssize_t n = ::write(in_pipe[1], data, remaining);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        data += n;
        remaining -= static_cast<size_t>(n);
    }
    ::close(in_pipe[1]);

    int flags = ::fcntl(err_pipe[0], F_GETFL, 0);
    ::fcntl(err_pipe[0], F_SETFL, flags | O_NONBLOCK);

    std::string err_out;
    const auto start = std::chrono::steady_clock::now();
    bool timed_out = false;

    while (true) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (timeout_s > 0 && elapsed >= timeout_s) {
            timed_out = true;
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            break;
        }

        int poll_timeout_ms = 100;
        if (timeout_s > 0) {
            double rem_ms = (timeout_s - elapsed) * 1000.0;
            if (rem_ms < 100.0) poll_timeout_ms = std::max(1, static_cast<int>(rem_ms));
        }

        struct pollfd pfd{};
        pfd.fd = err_pipe[0];
        pfd.events = POLLIN | POLLHUP | POLLERR;

        int ret = ::poll(&pfd, 1, poll_timeout_ms);
        if (ret > 0 && (pfd.revents & POLLIN)) {
            char buf[1024];
            ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
            if (n > 0) {
                err_out.append(buf, static_cast<size_t>(n));
            }
        }

        int status = 0;
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            char buf[1024];
            while (true) {
                ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                err_out.append(buf, static_cast<size_t>(n));
            }
            ::close(err_pipe[0]);
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                return true;
            }
            while (!err_out.empty() && (err_out.back() == '\n' || err_out.back() == '\r')) {
                err_out.pop_back();
            }
            std::string reason = err_out.empty() ? ("exit code " + std::to_string(WEXITSTATUS(status))) : err_out;
            std::fprintf(stderr, "piper: warning: failed to post '%s' wake event to %s: %s\n",
                         payload.kind.c_str(), webhook_url.c_str(), reason.c_str());
            return false;
        } else if (w < 0 && errno == ECHILD) {
            ::close(err_pipe[0]);
            return false;
        }
    }

    ::close(err_pipe[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (timed_out) {
        std::fprintf(stderr, "piper: warning: timed out posting '%s' wake event to %s (%.1fs)\n",
                     payload.kind.c_str(), webhook_url.c_str(), timeout_s);
    }
    return false;
}

bool is_detached_launch(bool cli_detach) {
    // Declared, never inferred. stdin=/dev/null and a regular-file stdout are what
    // every agent tool runner hands a foreground command, so reading detach from
    // them refused or orphaned attached runs.
    if (cli_detach) {
        return true;
    }
    const char* flag = std::getenv("LMP_DAEMONIZE");
    return flag != nullptr && std::string(flag) == "1";
}

bool parse_approval_answer(const std::string& raw) {
    std::string text = raw;
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (!j.is_discarded()) {
        if (j.is_object()) {
            if (j.contains("allow") && j["allow"].is_boolean()) {
                return j["allow"].get<bool>();
            }
            if (j.contains("approved") && j["approved"].is_boolean()) {
                return j["approved"].get<bool>();
            }
            if (j.contains("answer") && j["answer"].is_boolean()) {
                return j["answer"].get<bool>();
            }
            if (j.contains("text") && j["text"].is_string()) {
                text = j["text"].get<std::string>();
            } else if (j.contains("answer") && j["answer"].is_string()) {
                text = j["answer"].get<std::string>();
            }
        } else if (j.is_boolean()) {
            return j.get<bool>();
        } else if (j.is_string()) {
            text = j.get<std::string>();
        }
    }

    size_t start = text.find_first_not_of(" \t\r\n'\"`");
    if (start == std::string::npos) {
        return false;
    }
    size_t end = text.find_last_not_of(" \t\r\n'\"`");
    std::string s = text.substr(start, end - start + 1);
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    if (s == "allow" || s == "allowed" || s == "approve" || s == "approved" ||
        s == "yes" || s == "y" || s == "true" || s == "1") {
        return true;
    }
    return false;
}

std::string format_irreversible_question(const std::string& tool, const std::string& command_or_preview) {
    return tool + " " + command_or_preview + ": this call is irreversible and the orchestrator must allow or deny it";
}

IrreversibleAskResult handle_irreversible_ask(const IrreversibleAskParams& params) {
    std::string question = format_irreversible_question(params.tool, params.command_or_preview);

    AwaitingUserInfo info;
    info.question = question;
    info.options = "allow,deny";
    info.run_id = params.run_id;
    info.seq = params.seq;
    write_awaiting_user(params.awaiting_path, info);

    if (!params.orch_webhook.empty()) {
        WebhookPayload hook_payload;
        hook_payload.kind = "ask";
        hook_payload.task_id = params.task_id;
        hook_payload.run_id = params.run_id;
        hook_payload.cwd = params.cwd;
        hook_payload.result_path = params.result_path;
        hook_payload.seq = info.seq;
        hook_payload.status = "";
        hook_payload.question = info.question;
        post_orch_webhook(params.orch_webhook, hook_payload);
    } else {
        std::fprintf(stderr,
                     "piper: awaiting_user.json written for irreversible tool '%s' (%s). "
                     "No webhook configured; execution paused waiting for answer.json...\n",
                     params.tool.c_str(), params.command_or_preview.c_str());
        std::fflush(stderr);
    }

    // The ask file lives exactly as long as this wait. Left behind, it outranked the
    // run's result in `piper status` and answered the NEXT run's `piper await`.
    const auto close_ask = [&params]() {
        std::error_code ec;
        std::filesystem::remove(params.awaiting_path, ec);
    };
    auto last_heartbeat = std::chrono::steady_clock::now();
    while (true) {
        if (params.is_cancelled && params.is_cancelled()) {
            close_ask();
            return IrreversibleAskResult::Cancelled;
        }
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - params.wall_start).count();
        if (params.timeout_s > 0.0 && elapsed >= params.timeout_s) {
            close_ask();
            return IrreversibleAskResult::Timeout;
        }

        std::string rejected;
        auto ans = read_and_consume_answer(params.answer_path, params.awaiting_path,
                                           params.run_id, params.seq, &rejected);
        if (!rejected.empty()) {
            std::fprintf(stderr, "piper: %s\n", rejected.c_str());
            std::fflush(stderr);
        }
        if (ans.has_value()) {
            if (params.on_answer_received) {
                params.on_answer_received(*ans);
            }
            return parse_approval_answer(*ans) ? IrreversibleAskResult::Allowed
                                               : IrreversibleAskResult::Denied;
        }
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_heartbeat).count() >= 5) {
            last_heartbeat = now;
            std::fprintf(stderr,
                         "piper: awaiting_user.json written for irreversible tool '%s' (%s). "
                         "Waiting for answer.json...\n",
                         params.tool.c_str(), params.command_or_preview.c_str());
            std::fflush(stderr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

namespace {

bool is_parent_harness_command(std::string_view cmd) {
    return cmd == "packet" || cmd == "dispatch" || cmd == "answer" ||
           cmd == "progress" || cmd == "review" || cmd == "status" ||
           cmd == "await" || cmd == "mcp-list" || cmd == "wake-url" ||
           cmd == "init" || cmd == "ui" || cmd == "distill" || cmd == "self-test";
}

bool flag_takes_value(std::string_view arg) {
    return arg == "--task" || arg == "--orch-webhook" || arg == "--socket" ||
           arg == "--idle-timeout" || arg == "--dir";
}

std::optional<std::filesystem::path> parent_harness_script() {
    uint32_t size = PATH_MAX;
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) != 0) {
        buf.assign(size, '\0');
        if (_NSGetExecutablePath(buf.data(), &size) != 0) return std::nullopt;
    }
    buf.resize(std::char_traits<char>::length(buf.c_str()));
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::weakly_canonical(buf, ec);
    if (ec) dir = std::filesystem::path(buf);
    dir = dir.parent_path();
    for (int i = 0; i < 12; ++i) {
        std::filesystem::path candidate = dir / "scripts" / "piper_worker.py";
        if (std::filesystem::is_regular_file(candidate)) return candidate;
        std::filesystem::path parent = dir.parent_path();
        if (parent.empty() || parent == dir) break;
        dir = parent;
    }
    return std::nullopt;
}

} // namespace

std::optional<int> forward_parent_harness(int argc, char** argv) {
    if (argc <= 1 || argv == nullptr) return std::nullopt;
    bool forward = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i] ? argv[i] : "";
        if (arg == "--worker") return std::nullopt;
        if (flag_takes_value(arg)) {
            ++i;
            continue;
        }
        if (arg.empty() || arg[0] == '-') continue;
        if (arg == "worker") {
            if (i + 1 < argc && argv[i + 1] &&
                std::string_view(argv[i + 1]) == "init") {
                forward = true;
            }
            break;
        }
        forward = is_parent_harness_command(arg);
        break;
    }
    if (!forward) return std::nullopt;

    std::optional<std::filesystem::path> script = parent_harness_script();
    if (!script) {
        std::fprintf(stderr, "piper: parent harness not found (scripts/piper_worker.py)\n");
        return kExitError;
    }
    std::string script_s = script->string();
    std::vector<char*> args;
    args.reserve(static_cast<std::size_t>(argc) + 2);
    args.push_back(const_cast<char*>("python3"));
    args.push_back(script_s.data());
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && std::string_view(argv[i]) == "--worker") continue;
        args.push_back(argv[i]);
    }
    args.push_back(nullptr);
    ::execvp("python3", args.data());
    std::fprintf(stderr, "piper: failed to exec parent harness: %s\n", std::strerror(errno));
    return kExitError;
}

int init_project(const std::string& target_dir_in) {
    std::optional<std::filesystem::path> script = parent_harness_script();
    if (!script) {
        std::fprintf(stderr, "piper init: parent harness not found (scripts/piper_worker.py)\n");
        return kExitError;
    }
    std::string dir = target_dir_in.empty() ? "." : target_dir_in;
    std::string script_s = script->string();
    pid_t pid = ::fork();
    if (pid < 0) {
        std::fprintf(stderr, "piper init: fork failed: %s\n", std::strerror(errno));
        return kExitError;
    }
    if (pid == 0) {
        ::execlp("python3", "python3", script_s.c_str(), "init", dir.c_str(),
                 static_cast<char*>(nullptr));
        std::fprintf(stderr, "piper init: failed to exec parent harness: %s\n",
                     std::strerror(errno));
        ::_exit(127);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) {
        std::fprintf(stderr, "piper init: wait failed: %s\n", std::strerror(errno));
        return kExitError;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return kExitError;
}

double parse_idle_timeout_arg(const char* value, double fallback) {
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    try {
        return std::stod(value);
    } catch (...) {
        return fallback;
    }
}

} // namespace lmp::surface::worker
