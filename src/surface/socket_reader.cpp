#include "src/surface/socket_reader.hpp"

#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "src/surface/worker.hpp"

namespace lmp::surface::worker {
namespace {

std::string private_fallback_dir() {
    char buf[4096];
    const std::size_t n = ::confstr(_CS_DARWIN_USER_TEMP_DIR, buf, sizeof(buf));
    if (n > 0 && n <= sizeof(buf)) {
        std::string base(buf);
        while (base.size() > 1 && base.back() == '/') {
            base.pop_back();
        }
        return base + "/piper";
    }
    return "/tmp/piper-" + std::to_string(static_cast<unsigned long>(::getuid()));
}

std::string lock_path_for(const std::string& socket_path) {
    return socket_path + ".lock";
}

void unlink_if_stale_locked(const std::string& socket_path, const std::string& pid_path) {
    const std::string lp = lock_path_for(socket_path);
    const int lfd = ::open(lp.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (lfd < 0) {
        return;
    }
    if (::flock(lfd, LOCK_EX | LOCK_NB) == 0) {
        // Hold the lock across unlink so a concurrently starting daemon cannot bind
        // `socket_path` in the window between lock release and unlink.
        ::unlink(socket_path.c_str());
        ::unlink(pid_path.c_str());
    }
    ::close(lfd);
}

} // namespace

std::string default_socket_path() {
    const char* env = std::getenv("LMP_WORKER_SOCKET");
    if (env && *env) return env;
    const char* home = std::getenv("HOME");
    if (home && *home) {
        return std::string(home) + "/.piper/worker.sock";
    }
    return private_fallback_dir() + "/worker.sock";
}

std::string default_pid_path() {
    const char* home = std::getenv("HOME");
    if (home && *home) {
        return std::string(home) + "/.piper/worker.pid";
    }
    return private_fallback_dir() + "/worker.pid";
}

bool is_daemon_alive(const std::string& socket_path) {
    std::error_code ec;
    if (!std::filesystem::exists(socket_path, ec)) {
        return false;
    }

    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;

    if (socket_path.length() >= sizeof(addr.sun_path)) {
        ::close(fd);
        return false;
    }

    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        ::close(fd);
        // Only remove a stale socket if we can acquire the sibling flock (proving no
        // live daemon currently holds it). Otherwise a backlog-saturated daemon could
        // have its live socket unlinked out from under it.
        if (err == ECONNREFUSED) {
            const std::string pid_path =
                (socket_path == default_socket_path()) ? default_pid_path() : (socket_path + ".pid");
            unlink_if_stale_locked(socket_path, pid_path);
        }
        return false;
    }

    // Ping check
    std::string ping = "{\"method\":\"ping\"}\n";
    if (::write(fd, ping.data(), ping.size()) <= 0) {
        ::close(fd);
        return false;
    }

    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int polled;
    do {
        polled = ::poll(&pfd, 1, 2000);
    } while (polled < 0 && errno == EINTR);
    if (polled == 0) {
        // The daemon serves one mission at a time. A successful connection
        // whose ping is queued behind inference is busy, not absent. Returning
        // false would let worker_main load a second model (or serve unlink it).
        ::close(fd);
        return true;
    }
    if (polled < 0 || !(pfd.revents & POLLIN)) {
        ::close(fd);
        return false;
    }

    char buf[1024];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';

    auto j = nlohmann::json::parse(buf, nullptr, false);
    return !j.is_discarded() && j.value("status", "") == "ok";
}

std::optional<int> forward_to_daemon(
    const std::string& socket_path, const std::string& task_path, bool jsonl,
    bool auto_approve_irreversible, bool auto_approve_all,
    const std::string& on_ask, const std::string& on_ask_default,
    const std::string& orch_webhook) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return std::nullopt;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;

    if (socket_path.length() >= sizeof(addr.sun_path)) {
        ::close(fd);
        return std::nullopt;
    }

    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return std::nullopt;
    }

    nlohmann::json req = {
        {"method", "run"},
        {"task", task_path},
        {"jsonl", jsonl},
        {"auto_approve_irreversible", auto_approve_irreversible},
        {"auto_approve_all", auto_approve_all},
        {"on_ask", on_ask},
        {"on_ask_default", on_ask_default}
    };
    if (!orch_webhook.empty()) {
        req["orch_webhook"] = orch_webhook;
    }
    std::string req_str = req.dump() + "\n";
    size_t sent = 0;
    while (sent < req_str.size()) {
        const ssize_t n = ::write(fd, req_str.data() + sent, req_str.size() - sent);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ::close(fd);
            // Once connected, an uncertain submission is not permission to replay.
            std::fprintf(stderr, "piper: daemon submission failed; task was not retried\n");
            return kExitError;
        }
        sent += static_cast<size_t>(n);
    }

    std::string accum;
    char buf[4096];
    int exit_code = kExitError;
    bool saw_result = false;

    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (!accum.empty()) {
                auto j = nlohmann::json::parse(accum, nullptr, false);
                if (!j.is_discarded() && j.is_object() && j.contains("exit_code")) {
                    exit_code = j["exit_code"].get<int>();
                    saw_result = true;
                }
            }
            break;
        }
        accum.append(buf, static_cast<size_t>(n));

        size_t nl;
        while ((nl = accum.find('\n')) != std::string::npos) {
            std::string line = accum.substr(0, nl);
            accum.erase(0, nl + 1);
            if (line.empty()) continue;

            auto j = nlohmann::json::parse(line, nullptr, false);
            if (!j.is_discarded() && j.is_object()) {
                if (j.contains("exit_code")) {
                    exit_code = j["exit_code"].get<int>();
                    saw_result = true;
                    break;
                } else if (j.value("kind", "") == "ask") {
                    std::fprintf(stderr,
                                 "piper: awaiting_user.json written (seq %llu). Question: %s\n"
                                 "Waiting for answer.json...\n",
                                 static_cast<unsigned long long>(j.value("seq", 0ULL)),
                                 j.value("question", "").c_str());
                    std::fflush(stderr);
                    if (jsonl) {
                        std::fwrite(line.data(), 1, line.size(), stdout);
                        std::fputc('\n', stdout);
                        std::fflush(stdout);
                    }
                } else if (jsonl) {
                    std::fwrite(line.data(), 1, line.size(), stdout);
                    std::fputc('\n', stdout);
                    std::fflush(stdout);
                }
            }
        }
        if (saw_result) break;
    }

    ::close(fd);
    if (!saw_result) {
        std::fprintf(stderr,
                     "piper: daemon disconnected without a result; task may have run. "
                     "Inspect its result and workspace before retrying.\n");
    }
    return saw_result ? exit_code : kExitError;
}

DaemonListener::DaemonListener(DaemonConfig config)
    : config_(std::move(config)) {}

DaemonListener::~DaemonListener() {
    stop();
}

bool DaemonListener::start() {
    if (is_daemon_alive(config_.socket_path)) {
        return false;
    }

    std::error_code ec;
    std::filesystem::path parent = std::filesystem::path(config_.socket_path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        // Fail closed if the socket directory is symlinked or owned by another user.
        struct stat pst{};
        if (::lstat(parent.c_str(), &pst) != 0 || S_ISLNK(pst.st_mode) ||
            !S_ISDIR(pst.st_mode) || pst.st_uid != ::getuid()) {
            return false;
        }
        ::chmod(parent.c_str(), 0700);
    }

    // Hold an exclusive non-blocking flock for the daemon's lifetime so two daemons
    // cannot race on bind/unlink and clients never unlink an active listener socket.
    const std::string lp = lock_path_for(config_.socket_path);
    lock_fd_ = ::open(lp.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (lock_fd_ < 0 || ::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        if (lock_fd_ >= 0) {
            ::close(lock_fd_);
            lock_fd_ = -1;
        }
        return false;
    }

    ::unlink(config_.socket_path.c_str());

    listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }
    ::fcntl(listen_fd_, F_SETFD, FD_CLOEXEC);

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;

    if (config_.socket_path.length() >= sizeof(addr.sun_path)) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        ::close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }

    std::strncpy(addr.sun_path, config_.socket_path.c_str(), sizeof(addr.sun_path) - 1);

    const mode_t old_umask = ::umask(0077);
    const int bind_rc =
        ::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    ::umask(old_umask);
    if (bind_rc != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        ::close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }
    ::chmod(config_.socket_path.c_str(), 0600);

    if (::listen(listen_fd_, 16) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        ::unlink(config_.socket_path.c_str());
        ::close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }

    // Write PID file
    std::ofstream pid_file(config_.pid_path);
    if (pid_file.is_open()) {
        pid_file << ::getpid() << "\n";
    }

    bound_ = true;
    return true;
}

int DaemonListener::accept_client(const volatile std::sig_atomic_t* stop_flag) {
    if (listen_fd_ < 0) return -1;

    const auto deadline = config_.idle_timeout_s > 0
        ? std::chrono::steady_clock::now() +
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::duration<double>(config_.idle_timeout_s))
        : std::chrono::steady_clock::time_point::max();

    while (listen_fd_ >= 0) {
        if (stop_flag != nullptr && *stop_flag != 0) {
            return -1;
        }
        int timeout_ms = 250;
        if (config_.idle_timeout_s > 0) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if (rem.count() <= 0) {
                return -1;
            }
            timeout_ms = static_cast<int>(std::min<long long>(rem.count(), 250));
        }

        struct pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int ret = ::poll(&pfd, 1, timeout_ms);
        if (ret < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (ret == 0) {
            continue;
        }
        if (!(pfd.revents & POLLIN)) {
            return -1;
        }

        const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return -1;
        }
        ::fcntl(client_fd, F_SETFD, FD_CLOEXEC);

        // Authenticate peer UID so only the owning user (not other local accounts) can
        // submit tasks or toggle auto_approve_all.
        uid_t euid = static_cast<uid_t>(-1);
        gid_t egid = static_cast<gid_t>(-1);
        if (::getpeereid(client_fd, &euid, &egid) != 0 || euid != ::getuid()) {
            ::close(client_fd);
            continue;
        }
        return client_fd;
    }
    return -1;
}

void DaemonListener::stop() {
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (bound_) {
        ::unlink(config_.socket_path.c_str());
        ::unlink(config_.pid_path.c_str());
        bound_ = false;
    }
    if (lock_fd_ >= 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
}

} // namespace lmp::surface::worker
