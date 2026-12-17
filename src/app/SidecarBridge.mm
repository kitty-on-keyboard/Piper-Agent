#import "src/app/SidecarBridge.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

constexpr std::size_t kMaxStdoutLineBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaxStderrLineBytes = 1U * 1024U * 1024U;

int ensure_fd_above_stdio(int fd) {
    if (fd < 0 || fd >= 3) return fd;
    const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    ::close(fd);
    return moved;
}

std::filesystem::path app_stderr_log_path() {
    const char* home = std::getenv("HOME");
    if (home && *home) {
        std::filesystem::path dir = std::filesystem::path(home) / "Library" / "Logs" / "LM_Pipe";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        ::chmod(dir.c_str(), 0700);
        return dir / "app-sidecar-stderr.log";
    }
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("piper-logs-" + std::to_string(::getuid()));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    ::chmod(dir.c_str(), 0700);
    return dir / "app-sidecar-stderr.log";
}

int open_stderr_log_fd() {
    const std::filesystem::path p = app_stderr_log_path();
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd >= 0) {
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            return -1;
        }
    }
    return fd;
}

std::string resolve_sidecar_binary() {
    if (const char* override_bin = std::getenv("LMP_SIDECAR"); override_bin && *override_bin) {
        return override_bin;
    }
    NSString* execPath = [[NSBundle mainBundle] executablePath];
    if (execPath) {
        NSString* dir = [execPath stringByDeletingLastPathComponent];
        NSString* bundled = [dir stringByAppendingPathComponent:@"lmp_sidecar"];
        if ([[NSFileManager defaultManager] isExecutableFileAtPath:bundled]) {
            return [bundled UTF8String];
        }
    }
    return "lmp_sidecar";
}

struct SidecarState {
    std::atomic<bool> running{false};
    std::atomic<pid_t> pid{-1};
    std::mutex write_mu;
    int in_write_fd{-1};
    std::mutex stderr_mu;
    std::condition_variable stderr_cv;
    bool stderr_done{false};
    std::deque<std::string> stderr_tail;
    std::mutex cb_mu;
    void (^on_message)(NSString*) = nil;
    void (^on_exit)(int, NSArray<NSString*>*) = nil;
};

bool write_all_locked(int fd, const char* data, std::size_t len) {
    if (fd < 0) return false;
    std::size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

@implementation SidecarBridge {
    std::shared_ptr<SidecarState> _state;
    std::thread _stdoutThread;
    std::thread _stderrThread;
    std::thread _waitThread;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _state = std::make_shared<SidecarState>();
    }
    return self;
}

- (void)dealloc {
    {
        std::lock_guard<std::mutex> lock(_state->cb_mu);
        _state->on_message = nil;
        _state->on_exit = nil;
    }
    [self stopSidecar];
}

- (void (^)(NSString*))onMessage {
    std::lock_guard<std::mutex> lock(_state->cb_mu);
    return _state->on_message;
}

- (void)setOnMessage:(void (^)(NSString*))onMessage {
    std::lock_guard<std::mutex> lock(_state->cb_mu);
    _state->on_message = [onMessage copy];
}

- (void (^)(int, NSArray<NSString*>*))onExit {
    std::lock_guard<std::mutex> lock(_state->cb_mu);
    return _state->on_exit;
}

- (void)setOnExit:(void (^)(int, NSArray<NSString*>*))onExit {
    std::lock_guard<std::mutex> lock(_state->cb_mu);
    _state->on_exit = [onExit copy];
}

- (BOOL)running {
    return _state->running.load();
}

- (BOOL)startSidecarWithError:(NSString* _Nullable* _Nullable)errorOut {
    if (_state->running.load()) {
        return YES;
    }
    [self joinThreads];

    const std::string binary = resolve_sidecar_binary();
    if (binary.find('/') != std::string::npos &&
        ::access(binary.c_str(), X_OK) != 0) {
        if (errorOut) {
            *errorOut = [NSString stringWithFormat:@"lmp_sidecar not executable at %s", binary.c_str()];
        }
        return NO;
    }

    int inPipe[2] = {-1, -1};
    int outPipe[2] = {-1, -1};
    int errPipe[2] = {-1, -1};
    if (::pipe(inPipe) != 0 || ::pipe(outPipe) != 0 || ::pipe(errPipe) != 0) {
        for (int fd : {inPipe[0], inPipe[1], outPipe[0], outPipe[1], errPipe[0], errPipe[1]}) {
            if (fd >= 0) ::close(fd);
        }
        if (errorOut) {
            *errorOut = @"failed to create stdio pipes for lmp_sidecar";
        }
        return NO;
    }
    for (int* fdp : {&inPipe[0], &inPipe[1], &outPipe[0], &outPipe[1], &errPipe[0], &errPipe[1]}) {
        *fdp = ensure_fd_above_stdio(*fdp);
        if (*fdp >= 0) {
            ::fcntl(*fdp, F_SETFD, FD_CLOEXEC);
        }
    }
    if (inPipe[0] < 0 || inPipe[1] < 0 || outPipe[0] < 0 || outPipe[1] < 0 ||
        errPipe[0] < 0 || errPipe[1] < 0) {
        for (int fd : {inPipe[0], inPipe[1], outPipe[0], outPipe[1], errPipe[0], errPipe[1]}) {
            if (fd >= 0) ::close(fd);
        }
        if (errorOut) {
            *errorOut = @"failed to prepare stdio pipes for lmp_sidecar";
        }
        return NO;
    }

    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_adddup2(&actions, inPipe[0], STDIN_FILENO);
    ::posix_spawn_file_actions_adddup2(&actions, outPipe[1], STDOUT_FILENO);
    ::posix_spawn_file_actions_adddup2(&actions, errPipe[1], STDERR_FILENO);
    ::posix_spawn_file_actions_addclose(&actions, inPipe[0]);
    ::posix_spawn_file_actions_addclose(&actions, inPipe[1]);
    ::posix_spawn_file_actions_addclose(&actions, outPipe[0]);
    ::posix_spawn_file_actions_addclose(&actions, outPipe[1]);
    ::posix_spawn_file_actions_addclose(&actions, errPipe[0]);
    ::posix_spawn_file_actions_addclose(&actions, errPipe[1]);

    posix_spawnattr_t attr;
    ::posix_spawnattr_init(&attr);
    short flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    ::posix_spawnattr_setflags(&attr, flags);
    ::posix_spawnattr_setpgroup(&attr, 0);

    std::string argv0 = binary;
    char* argv[] = {argv0.data(), nullptr};
    pid_t pid = -1;
    const int rc = ::posix_spawnp(&pid, binary.c_str(), &actions, &attr, argv, environ);
    ::posix_spawnattr_destroy(&attr);
    ::posix_spawn_file_actions_destroy(&actions);

    ::close(inPipe[0]);
    ::close(outPipe[1]);
    ::close(errPipe[1]);

    if (rc != 0) {
        ::close(inPipe[1]);
        ::close(outPipe[0]);
        ::close(errPipe[0]);
        if (errorOut) {
            *errorOut = [NSString stringWithFormat:@"failed to spawn lmp_sidecar: %s", std::strerror(rc)];
        }
        return NO;
    }

    {
        std::lock_guard<std::mutex> lock(_state->stderr_mu);
        _state->stderr_tail.clear();
        _state->stderr_done = false;
    }
    {
        std::lock_guard<std::mutex> lock(_state->write_mu);
        if (_state->in_write_fd >= 0) {
            ::close(_state->in_write_fd);
        }
        _state->in_write_fd = inPipe[1];
    }
    _state->pid.store(pid);
    _state->running.store(true);

    std::shared_ptr<SidecarState> state = _state;
    const int stdoutFd = outPipe[0];
    const int stderrFd = errPipe[0];

    _stdoutThread = std::thread([state, stdoutFd]() {
        std::string acc;
        char buf[16384];
        bool drop_until_nl = false;
        for (;;) {
            const ssize_t n = ::read(stdoutFd, buf, sizeof(buf));
            if (n > 0) {
                if (drop_until_nl) {
                    const char* nl_ptr = static_cast<const char*>(std::memchr(buf, '\n', static_cast<std::size_t>(n)));
                    if (!nl_ptr) continue;
                    drop_until_nl = false;
                    const std::size_t after = static_cast<std::size_t>((nl_ptr - buf) + 1);
                    acc.append(buf + after, static_cast<std::size_t>(n) - after);
                } else {
                    acc.append(buf, static_cast<std::size_t>(n));
                }
                std::size_t nl = 0;
                while ((nl = acc.find('\n')) != std::string::npos) {
                    std::string line = acc.substr(0, nl);
                    acc.erase(0, nl + 1);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.empty()) continue;
                    NSString* nsLine = [[NSString alloc] initWithBytes:line.data()
                                                                length:line.size()
                                                              encoding:NSUTF8StringEncoding];
                    if (nsLine) {
                        void (^cb)(NSString*) = nil;
                        {
                            std::lock_guard<std::mutex> lock(state->cb_mu);
                            cb = state->on_message;
                        }
                        if (cb) {
                            dispatch_async(dispatch_get_main_queue(), ^{
                                cb(nsLine);
                            });
                        }
                    }
                }
                if (acc.size() > kMaxStdoutLineBytes) {
                    acc.clear();
                    drop_until_nl = true;
                }
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
        ::close(stdoutFd);
    });

    _stderrThread = std::thread([state, stderrFd]() {
        const int logFd = open_stderr_log_fd();
        std::string acc;
        char buf[8192];
        for (;;) {
            const ssize_t n = ::read(stderrFd, buf, sizeof(buf));
            if (n > 0) {
                if (logFd >= 0) {
                    (void)write_all_locked(logFd, buf, static_cast<std::size_t>(n));
                }
                acc.append(buf, static_cast<std::size_t>(n));
                std::size_t nl = 0;
                while ((nl = acc.find('\n')) != std::string::npos) {
                    std::string line = acc.substr(0, nl);
                    acc.erase(0, nl + 1);
                    std::lock_guard<std::mutex> lock(state->stderr_mu);
                    state->stderr_tail.push_back(std::move(line));
                    if (state->stderr_tail.size() > 80) state->stderr_tail.pop_front();
                }
                if (acc.size() > kMaxStderrLineBytes) {
                    acc.resize(kMaxStderrLineBytes);
                }
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
        if (!acc.empty()) {
            std::lock_guard<std::mutex> lock(state->stderr_mu);
            state->stderr_tail.push_back(std::move(acc));
            if (state->stderr_tail.size() > 80) state->stderr_tail.pop_front();
        }
        if (logFd >= 0) ::close(logFd);
        ::close(stderrFd);
        {
            std::lock_guard<std::mutex> lock(state->stderr_mu);
            state->stderr_done = true;
        }
        state->stderr_cv.notify_all();
    });

    _waitThread = std::thread([state, pid]() {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        int code = -1;
        if (WIFEXITED(status)) code = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) code = 128 + WTERMSIG(status);

        state->running.store(false);
        state->pid.store(-1);
        {
            std::lock_guard<std::mutex> lock(state->write_mu);
            if (state->in_write_fd >= 0) {
                ::close(state->in_write_fd);
                state->in_write_fd = -1;
            }
        }

        NSMutableArray<NSString*>* tailArr = [NSMutableArray array];
        {
            std::unique_lock<std::mutex> lock(state->stderr_mu);
            state->stderr_cv.wait_for(lock, std::chrono::milliseconds(500),
                                      [&state]() { return state->stderr_done; });
            for (const auto& s : state->stderr_tail) {
                NSString* item = [NSString stringWithUTF8String:s.c_str()];
                if (item) [tailArr addObject:item];
            }
        }
        void (^cb)(int, NSArray<NSString*>*) = nil;
        {
            std::lock_guard<std::mutex> lock(state->cb_mu);
            cb = state->on_exit;
        }
        if (cb) {
            NSArray<NSString*>* frozen = [tailArr copy];
            dispatch_async(dispatch_get_main_queue(), ^{
                cb(code, frozen);
            });
        }
    });

    return YES;
}

- (BOOL)sendRawJsonLine:(NSString*)jsonLine {
    if (!_state->running.load() || !jsonLine) {
        return NO;
    }
    NSData* data = [jsonLine dataUsingEncoding:NSUTF8StringEncoding];
    if (!data) return NO;
    std::string frame(static_cast<const char*>(data.bytes), data.length);
    if (frame.empty() || frame.back() != '\n') frame.push_back('\n');
    std::lock_guard<std::mutex> lock(_state->write_mu);
    if (_state->in_write_fd < 0) return NO;
    return write_all_locked(_state->in_write_fd, frame.data(), frame.size()) ? YES : NO;
}

- (void)stopSidecar {
    // Do NOT clear on_message / on_exit here: `host/restart_sidecar` calls `stopSidecar`
    // followed by `startSidecarWithError:` and expects registered callbacks to survive.
    // Callbacks are cleared in `dealloc`.
    const pid_t pid = _state->pid.load();
    {
        std::lock_guard<std::mutex> lock(_state->write_mu);
        if (_state->in_write_fd >= 0) {
            if (_state->running.load()) {
                const char shutdownReq[] =
                    "{\"jsonrpc\":\"2.0\",\"id\":\"__app_shutdown\",\"method\":\"lmp/shutdown\",\"params\":{}}\n";
                (void)write_all_locked(_state->in_write_fd, shutdownReq, sizeof(shutdownReq) - 1);
            }
            ::close(_state->in_write_fd);
            _state->in_write_fd = -1;
        }
    }

    if (pid > 0 && _state->running.load()) {
        for (int i = 0; i < 30 && _state->running.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (_state->running.load()) {
            ::kill(-pid, SIGTERM);
            for (int i = 0; i < 10 && _state->running.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        if (_state->running.load()) {
            ::kill(-pid, SIGKILL);
        }
    }

    [self joinThreads];
    _state->running.store(false);
    _state->pid.store(-1);
}

- (void)joinThreads {
    const auto self_id = std::this_thread::get_id();
    if (_stdoutThread.joinable()) {
        if (_stdoutThread.get_id() == self_id) _stdoutThread.detach();
        else _stdoutThread.join();
    }
    if (_stderrThread.joinable()) {
        if (_stderrThread.get_id() == self_id) _stderrThread.detach();
        else _stderrThread.join();
    }
    if (_waitThread.joinable()) {
        if (_waitThread.get_id() == self_id) _waitThread.detach();
        else _waitThread.join();
    }
}

@end
