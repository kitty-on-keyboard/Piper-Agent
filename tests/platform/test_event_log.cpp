#include "src/platform/event_log.hpp"

#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tests/check.hpp"

using namespace lmp::platform;

namespace {

std::string escaped(std::string_view in) {
    std::string out;
    (void)append_json_string(out, in);
    return out;
}

std::string temp_dir() {
    const char* base = std::getenv("TMPDIR");
    std::string tmpl = std::string(base ? base : "/tmp") + "/lmp_evlog_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path, std::ios::binary);
    std::string line;
    while (std::getline(in, line)) {
        lines.push_back(line);
    }
    return lines;
}

} // namespace

// --- pure core -------------------------------------------------------------

TEST(json_escaping_covers_the_control_range) {
    CHECK_EQ(escaped("plain"), std::string("\"plain\""));
    CHECK_EQ(escaped("a\"b"), std::string("\"a\\\"b\""));
    CHECK_EQ(escaped("a\\b"), std::string("\"a\\\\b\""));
    CHECK_EQ(escaped("a\nb"), std::string("\"a\\nb\""));
    CHECK_EQ(escaped("a\tb"), std::string("\"a\\tb\""));
    CHECK_EQ(escaped(std::string("a\x01" "b")), std::string("\"a\\u0001b\""));
    CHECK_EQ(escaped(std::string("\x7f")), std::string("\"\x7f\""));
}

TEST(utf8_validator_rejects_the_three_classic_forgeries) {
    CHECK(is_valid_utf8("hello"));
    CHECK(is_valid_utf8("\xF0\x9F\x98\x80"));           // U+1F600, well formed
    CHECK(is_valid_utf8(""));

    CHECK(!is_valid_utf8(std::string("\xC0\xAF")));      // overlong '/'
    CHECK(!is_valid_utf8(std::string("\xED\xA0\x80")));  // U+D800, a surrogate half
    CHECK(!is_valid_utf8(std::string("\xF0\x9F\x98")));  // truncated 4-byte sequence
    CHECK(!is_valid_utf8(std::string("\xF5\x80\x80\x80")));  // beyond U+10FFFF
    CHECK(!is_valid_utf8(std::string("\x80")));          // lone continuation byte
}

TEST(a_codepoint_split_across_two_tokens_survives_as_bytes) {
    // This is the S5.3 scenario in miniature: 944 of Qwen's tokens are byte fragments
    // that are not valid standalone UTF-8, and an emoji routinely spans two of them.
    // v1's answer was a 231-line external decoder bolted on after the fact. The log's
    // job here is narrower and absolute: whatever bytes it was handed come back out.
    const std::string half1 = "\xF0\x9F"; // first half of U+1F600
    const std::string half2 = "\x98\x80"; // second half

    CHECK(!is_valid_utf8(half1));
    CHECK(!is_valid_utf8(half2));

    Event ev;
    ev.kind = "token";
    ev.fields = {{"piece", half1}};
    const std::string line = serialize_event(ev);

    // The display form is lossy and says so, U+FFFD.
    CHECK(line.find("\xEF\xBF\xBD") != std::string::npos);
    // The exact bytes are carried alongside it.
    CHECK(line.find("\"piece__b64\":") != std::string::npos);

    const std::string b64 = base64_encode(half1);
    CHECK(line.find(b64) != std::string::npos);

    std::string round;
    CHECK(base64_decode(b64, round));
    CHECK_EQ(round, half1);

    // And the two halves concatenate back to the original codepoint.
    std::string r1;
    std::string r2;
    CHECK(base64_decode(base64_encode(half1), r1));
    CHECK(base64_decode(base64_encode(half2), r2));
    CHECK(is_valid_utf8(r1 + r2));
    CHECK_EQ(r1 + r2, std::string("\xF0\x9F\x98\x80"));
}

TEST(valid_utf8_pays_no_base64_tax) {
    Event ev;
    ev.kind = "token";
    ev.fields = {{"piece", "\xF0\x9F\x98\x80"}};
    const std::string line = serialize_event(ev);
    CHECK(line.find("__b64") == std::string::npos);
    CHECK(line.find("\xF0\x9F\x98\x80") != std::string::npos);
}

TEST(base64_round_trips_every_byte_value) {
    std::string all;
    for (int i = 0; i < 256; ++i) {
        all.push_back(static_cast<char>(i));
    }
    for (std::size_t len = 0; len <= all.size(); ++len) {
        const std::string in = all.substr(0, len);
        std::string out;
        REQUIRE(base64_decode(base64_encode(in), out));
        if (out != in) {
            CHECK_EQ(out.size(), in.size());
            CHECK(false);
            return;
        }
    }
    CHECK(true);
}

TEST(base64_decode_rejects_garbage) {
    std::string out;
    CHECK(!base64_decode("abc", out));      // length not a multiple of 4
    CHECK(!base64_decode("ab*d", out));     // outside the alphabet
    CHECK(!base64_decode("a=cd", out));     // data after padding
}

TEST(serialize_event_is_deterministic_and_ordered) {
    Event a;
    a.seq = 7;
    a.wall_ns = 123;
    a.mono_us = 45;
    a.kind = "tool_result";
    a.fields = {{"tool", "read_file"}, {"status", "Ok"}};

    const std::string line = serialize_event(a);
    CHECK_EQ(line,
             std::string("{\"seq\":7,\"t_wall_ns\":123,\"t_mono_us\":45,"
                         "\"kind\":\"tool_result\",\"tool\":\"read_file\","
                         "\"status\":\"Ok\"}\n"));
    CHECK_EQ(serialize_event(a), line);
    CHECK_EQ(line.back(), '\n');
}

TEST(rotated_path_inserts_before_the_extension) {
    CHECK_EQ(rotated_path("events.jsonl", 1), std::string("events.1.jsonl"));
    CHECK_EQ(rotated_path("/a/b/events.jsonl", 3), std::string("/a/b/events.3.jsonl"));
    CHECK_EQ(rotated_path("events", 2), std::string("events.2"));
    // A dot in a directory name is not an extension.
    CHECK_EQ(rotated_path("/a.b/events", 1), std::string("/a.b/events.1"));
}

// --- adapter ---------------------------------------------------------------

TEST(writer_assigns_seq_and_timestamps_as_outputs) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string path = dir + "/events.jsonl";

    ManualClock clock;
    EventLogWriter w;
    const OpenResult r = w.open({path, 1 << 20, 3});
    REQUIRE(r.ok);

    Event ev;
    ev.seq = 999;       // a caller cannot forge ordering...
    ev.wall_ns = -1;    // ...or timestamps
    ev.kind = "first";
    clock.advance(std::chrono::seconds{5});
    w.append(ev, clock);
    CHECK_EQ(ev.seq, std::uint64_t{1});
    CHECK_EQ(ev.wall_ns, static_cast<std::int64_t>(5'000'000'000));

    Event ev2;
    ev2.kind = "second";
    w.append(ev2, clock);
    CHECK_EQ(ev2.seq, std::uint64_t{2});
    CHECK_EQ(w.events_written(), std::uint64_t{2});

    w.close();
    const std::vector<std::string> lines = read_lines(path);
    CHECK_EQ(lines.size(), std::size_t{2});
}

TEST(writer_refuses_a_second_writer_on_the_same_path) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string path = dir + "/events.jsonl";

    EventLogWriter a;
    EventLogWriter b;
    CHECK(a.open({path, 1 << 20, 2}).ok);

    const OpenResult second = b.open({path, 1 << 20, 2});
    // "One writer" is enforced, not documented. Two writers interleave partial lines and
    // the corrupted replay input reads as a model bug.
    CHECK(!second.ok);
    CHECK(second.error.find("already holds") != std::string::npos);

    a.close();
    CHECK(b.open({path, 1 << 20, 2}).ok); // released on close
}

TEST(writer_rotates_and_stays_bounded) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string path = dir + "/events.jsonl";

    ManualClock clock;
    EventLogWriter w;
    REQUIRE(w.open({path, 200, 3}).ok); // 3 files total: live + .1 + .2

    for (int i = 0; i < 200; ++i) {
        Event ev;
        ev.kind = "e";
        ev.fields = {{"i", std::to_string(i)}};
        w.append(ev, clock);
        clock.advance(std::chrono::milliseconds{1});
    }
    w.close();

    CHECK(w.rotations() > 0);
    CHECK(w.events_written() == std::uint64_t{200});

    // Bounded: the live file plus exactly two archives, and nothing beyond max_files.
    std::ifstream live(path);
    std::ifstream a1(rotated_path(path, 1));
    std::ifstream a2(rotated_path(path, 2));
    std::ifstream a3(rotated_path(path, 3));
    CHECK(live.good());
    CHECK(a1.good());
    CHECK(a2.good());
    CHECK(!a3.good());
}

TEST(appending_to_a_closed_writer_is_a_no_op_not_a_crash) {
    ManualClock clock;
    EventLogWriter w;
    Event ev;
    ev.kind = "orphan";
    w.append(ev, clock);
    CHECK_EQ(w.events_written(), std::uint64_t{0});
    CHECK(!w.is_open());
}

// --- where the log goes -----------------------------------------------------
//
// The sidecar used to pass the bare relative path "lmp_events.jsonl", which resolves
// against the CWD of whoever spawned it. From a terminal that is the repo, which is why
// it looked correct for months. From an editor extension it is whatever the host process
// inherited, and a packaged Antigravity build hands its children `/` -- so the sidecar
// died on the first line of main() with `open failed: Read-only file system`, and the
// only thing the surface could say was `sidecar exited (code 1)`.
//
// Nothing tested it because the old value was a literal, and a literal has no behaviour
// to test. These pin the behaviour it has now.

TEST(the_log_path_does_not_depend_on_the_working_directory) {
    // The property the bug violated: with a normal environment, the answer is absolute.
    // A relative path here means the launcher's CWD decides whether the sidecar lives.
    const std::string p = default_event_log_path(nullptr, "/Users/someone");
    CHECK(!p.empty());
    CHECK(p.front() == '/');
    CHECK(p == "/Users/someone/Library/Logs/LM_Pipe/events.jsonl");
}

TEST(an_explicit_log_path_wins_over_the_default) {
    // How a harness pins one run's trace to a file it chose.
    CHECK_EQ(default_event_log_path("/tmp/pinned.jsonl", "/Users/someone"),
             std::string("/tmp/pinned.jsonl"));
}

TEST(an_empty_env_var_is_not_an_explicit_path) {
    // getenv returns "" for `LMP_EVENT_LOG=` in the environment. Treating that as a
    // request to log to the empty string would refuse to start for an unstateable reason.
    CHECK_EQ(default_event_log_path("", "/Users/someone"),
             std::string("/Users/someone/Library/Logs/LM_Pipe/events.jsonl"));
}

TEST(no_home_falls_back_rather_than_refusing_to_start) {
    // A broken environment, not a supported one -- but dying here would trade a bad
    // default for no sidecar at all, so it lands where it always used to.
    CHECK_EQ(default_event_log_path(nullptr, nullptr), std::string("lmp_events.jsonl"));
    CHECK_EQ(default_event_log_path(nullptr, ""), std::string("lmp_events.jsonl"));
}

TEST(base64_decode_rejects_excessive_or_interior_padding) {
    std::string out;
    CHECK(!base64_decode("====", out));
    CHECK(!base64_decode("A===", out));
    CHECK(!base64_decode("AA==AAAA", out));
    CHECK(base64_decode("YQ==", out));
    CHECK_EQ(out, std::string("a"));
}

TEST(redact_secrets_scrubs_credentials_and_preserves_normal_text) {
    const std::string raw =
        "ok line\n"
        "key=sk-ant-api03-1234567890abcdefghijklmnop\n"
        "gh=ghp_1234567890abcdefghij1234567890\n"
        "aws=AKIAIOSFODNN7EXAMPLE\n"
        "auth=Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload\n"
        "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSi\n-----END PRIVATE KEY-----\n";
    const std::string safe = redact_secrets(raw);
    CHECK(safe.find("ok line") != std::string::npos);
    CHECK(safe.find("sk-ant-api03") == std::string::npos);
    CHECK(safe.find("ghp_123456") == std::string::npos);
    CHECK(safe.find("AKIAIOSFODNN7EXAMPLE") == std::string::npos);
    CHECK(safe.find("eyJhbGciOi") == std::string::npos);
    CHECK(safe.find("MIIEvAIBADAN") == std::string::npos);
    CHECK(safe.find("[REDACTED:API_KEY]") != std::string::npos);
    CHECK(safe.find("[REDACTED:GITHUB_TOKEN]") != std::string::npos);
    CHECK(safe.find("[REDACTED:AWS_KEY]") != std::string::npos);
    CHECK(safe.find("Bearer [REDACTED]") != std::string::npos);
    CHECK(safe.find("[REDACTED:PRIVATE_KEY]") != std::string::npos);
}
