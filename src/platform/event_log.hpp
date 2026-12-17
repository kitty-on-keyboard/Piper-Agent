#pragma once
//
// EventLog -- the single append-only stream (spec S8.1, S14).
//
// This one log is simultaneously the UI feed, the debugging trace, the replay input and
// the capture. It is not three formats that happen to agree; there is one writer and one
// serialisation, so a hand-found bug becomes a permanent test by replaying the file that
// was already being written when it happened.
//
// It is built in phase 0, before anything that emits into it, because the invariant that
// matters -- "every harness->model append emits an event" -- is what makes "did the model
// actually receive this?" an assertion instead of a guess (S19.2). An invariant added
// after the emitters exist is an invariant with holes.
//
// BYTE FAITHFULNESS. Token-level events carry byte fragments that are deliberately not
// valid standalone UTF-8: 944 of Qwen's ~248k tokens are such fragments (S5.3). JSON
// strings must be valid UTF-8, so a value that is not gets BOTH a lossy display form
// (invalid bytes -> U+FFFD) under its own key AND the exact original bytes under
// "<key>__b64". The replayer reads __b64 when present. Nothing is silently mangled, and
// nothing costs base64 in the common case.
//
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/clock.hpp"

namespace lmp::platform {

struct EventField {
    std::string key;
    std::string value;
};

struct Event {
    std::uint64_t seq = 0;
    std::int64_t wall_ns = 0;
    std::int64_t mono_us = 0;
    std::string kind;
    std::vector<EventField> fields;
};

// ---------------------------------------------------------------------------
// Pure core -- no I/O, no globals, no clock. Directly testable.
// ---------------------------------------------------------------------------

// Appends a complete JSON string literal (including the surrounding quotes) to `out`.
// Returns true if `in` was valid UTF-8. When it returns false, `out` received the lossy
// form and the caller is responsible for also emitting the __b64 sibling.
bool append_json_string(std::string& out, std::string_view in);

// True if `in` is well-formed UTF-8: no overlong encodings, no surrogate halves, no
// truncated sequences, nothing above U+10FFFF.
[[nodiscard]] bool is_valid_utf8(std::string_view in) noexcept;

[[nodiscard]] std::string base64_encode(std::string_view in);
// Returns false on any character outside the base64 alphabet or a bad length, leaving
// `out` unspecified.
//
// Used by parse_event_line when a field carries a __b64 sibling, and by the round-trip
// test that keeps base64_encode honest. An encoder without a decoder is how a trace
// quietly stops being replayable (S2.1.4).
bool base64_decode(std::string_view in, std::string& out);

// Best-effort linear-time secret redaction for logs, journals, and shell output.
// Replaces high-confidence credential literals (API keys, cloud keys, PEM private keys,
// Bearer tokens) with `[REDACTED:...]`. Never throws.
[[nodiscard]] std::string redact_secrets(std::string_view in);

// One JSONL line, newline-terminated. Deterministic: field order is exactly as given.
[[nodiscard]] std::string serialize_event(const Event& ev);

// Inverse of serialize_event for one JSONL line (trailing newline optional).
// Prefer "<key>__b64" over "<key>" when both are present so byte-faithful values win.
// Returns false on malformed JSON or a missing `kind`.
[[nodiscard]] bool parse_event_line(std::string_view line, Event& out);

// Reads every well-formed JSONL event from `path` in file order. Malformed lines are
// skipped (counted in `skipped`) rather than aborting the whole replay -- a partial
// trace is still useful for resume decisions. Returns false only when the file cannot
// be opened; `error` then explains why.
[[nodiscard]] bool read_event_log(const std::string& path, std::vector<Event>& out,
                                  std::size_t& skipped, std::string& error);

// ---------------------------------------------------------------------------
// Adapter -- owns a file descriptor, rotates, bounded.
// ---------------------------------------------------------------------------

struct EventLogOptions {
    // All three are required; there is no "sensible default" for how much of the user's
    // disk a background process may consume.
    std::string path;
    std::size_t max_bytes_per_file;
    std::size_t max_files; // includes the live file; must be >= 1
};

// Where a process should put its event log, given `$LMP_EVENT_LOG` and `$HOME` (either
// may be null or empty). PURE, and takes the environment as arguments rather than
// reading it, so the decision is testable without mutating the process's own env.
//
// It exists because the sidecar used to pass the bare relative path "lmp_events.jsonl",
// which resolves against THE CWD OF WHOEVER SPAWNED IT. From a terminal that is the repo
// and it looked correct for months; from an editor extension it is whatever the host
// inherited, and a packaged Antigravity/Cursor build hands its children `/`. The sidecar
// died on the first line of main() with `open failed: Read-only file system`, and the
// surface could only report `sidecar exited (code 1)`.
//
// Refusing to run without a log is still right (S13) -- it is the UI feed, the debugging
// trace and the replay input. Refusing because of a directory nobody chose is not. A
// location the process picks either works everywhere or fails for a stateable reason.
[[nodiscard]] std::string default_event_log_path(const char* pinned, const char* home);

struct OpenResult {
    bool ok = false;
    std::string error;
};

class EventLogWriter {
  public:
    EventLogWriter() = default;
    EventLogWriter(const EventLogWriter&) = delete;
    EventLogWriter& operator=(const EventLogWriter&) = delete;
    ~EventLogWriter();

    // Fails if another EventLogWriter in this process already holds `path`. "One
    // writer" is an enforced invariant, not a convention -- two writers interleaving
    // partial lines would corrupt the replay input, and the corruption would look like
    // a model bug.
    [[nodiscard]] OpenResult open(const EventLogOptions& opts);

    // Assigns the sequence number and both timestamps, then writes. `ev.seq`,
    // `ev.wall_ns` and `ev.mono_us` are OUTPUTS -- whatever the caller put there is
    // overwritten, so a caller cannot forge ordering.
    void append(Event& ev, const Clock& clock);

    void flush();
    void close();

    [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }
    // The raw descriptor, for a FATAL-SIGNAL HANDLER and nothing else. append() is not
    // async-signal-safe -- it allocates, formats and mutates the sequence counter -- so a
    // handler that called it could deadlock on a malloc lock the faulting thread already
    // holds, and lose the very report it exists to write. write(2) on this fd is safe.
    // Ordinary callers use append(); reaching for this anywhere else is a mistake.
    [[nodiscard]] int fd_for_signal_handler() const noexcept { return fd_; }
    void set_fd_observer(std::function<void(int)> cb) { fd_observer_ = std::move(cb); }
    [[nodiscard]] std::uint64_t events_written() const noexcept { return next_seq_ - 1; }
    [[nodiscard]] std::size_t bytes_in_current_file() const noexcept { return cur_bytes_; }
    [[nodiscard]] std::uint64_t rotations() const noexcept { return rotations_; }

    // Where this writer is actually writing. Exposed because the log is not only an
    // output: src/context/resume.cpp READS it back to rebuild a run, and the reader must
    // be pointed at the same file the writer chose. Recomputing the path at the read site
    // would mean two answers to "where is the log", and the one that matters is this one
    // -- default_event_log_path resolves LMP_EVENT_LOG and $HOME, and a caller that
    // re-derived it under a different environment would silently read an empty file.
    [[nodiscard]] const std::string& path() const noexcept { return path_; }

  private:
    void rotate();

    int fd_ = -1;
    std::string path_;
    std::size_t max_bytes_ = 0;
    std::size_t max_files_ = 0;
    std::size_t cur_bytes_ = 0;
    std::uint64_t next_seq_ = 1;
    std::uint64_t rotations_ = 0;
    std::function<void(int)> fd_observer_;
};

// `path` with ".<n>" inserted before the final extension: events.jsonl -> events.1.jsonl.
[[nodiscard]] std::string rotated_path(std::string_view path, std::size_t index);

} // namespace lmp::platform
