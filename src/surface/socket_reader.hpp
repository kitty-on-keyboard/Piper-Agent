#pragma once
//
// Keep-warm daemon support: Unix domain socket listener and client forwarder.
// Allows lmp_sidecar --worker --serve to hold model weights resident in memory
// across multiple task slices, eliminating cold-load latency on Apple Silicon.
//
#include <csignal>
#include <optional>
#include <string>

namespace lmp::surface::worker {

struct DaemonConfig {
    std::string socket_path;
    std::string pid_path;
    double idle_timeout_s = 3600.0;
};

// Default socket path: ~/.piper/worker.sock (overridden by LMP_WORKER_SOCKET).
[[nodiscard]] std::string default_socket_path();

// Default pid path: ~/.piper/worker.pid.
[[nodiscard]] std::string default_pid_path();

// Probes whether a daemon is listening on socket_path, including a busy daemon
// that cannot answer a ping yet. Refused connections remove stale socket files.
[[nodiscard]] bool is_daemon_alive(const std::string& socket_path);

// Forward a task packet to the running daemon and wait for completion.
// Returns std::nullopt only if no connection could be made. After connecting,
// transport failure returns kExitError: the task may have run and must not replay.
// `on_ask` is the launcher's --on-ask (empty when not given); `on_ask_default` is what
// the launcher's attachment implies when neither it nor the packet chose.
[[nodiscard]] std::optional<int> forward_to_daemon(
    const std::string& socket_path, const std::string& task_path, bool jsonl,
    bool auto_approve_irreversible = false, bool auto_approve_all = false,
    const std::string& on_ask = "", const std::string& on_ask_default = "wait",
    const std::string& orch_webhook = "");

class DaemonListener {
  public:
    explicit DaemonListener(DaemonConfig config);
    ~DaemonListener();
    DaemonListener(const DaemonListener&) = delete;
    DaemonListener& operator=(const DaemonListener&) = delete;

    // Bind and listen on socket_path. Writes pid_path. Returns false on error.
    [[nodiscard]] bool start();

    // Accept next client connection with idle timeout (and optional async-signal stop flag).
    // Returns client fd >= 0, or -1 on idle timeout, stop flag, or error.
    [[nodiscard]] int accept_client(const volatile std::sig_atomic_t* stop_flag = nullptr);

    void stop();

    [[nodiscard]] const DaemonConfig& config() const noexcept { return config_; }

  private:
    DaemonConfig config_;
    int listen_fd_ = -1;
    int lock_fd_ = -1;
    bool bound_ = false;
};

} // namespace lmp::surface::worker
