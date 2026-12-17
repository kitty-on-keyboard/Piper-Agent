#include "src/surface/worker.hpp"
#include "src/surface/socket_reader.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "tests/check.hpp"

using namespace lmp::surface::worker;

TEST(strip_think_leak_removes_tags) {
    const std::string in = "<think>internal reasoning\nmore reasoning</think>All tasks finished.";
    CHECK_EQ(strip_think_leak(in), "All tasks finished.");

    const std::string unclosed = "<think>unclosed thought";
    CHECK_EQ(strip_think_leak(unclosed), "");

    const std::string clean = "Straight to the point.";
    CHECK_EQ(strip_think_leak(clean), "Straight to the point.");
}

TEST(strip_think_leak_removes_leading_preambles) {
    const std::string with_preamble = "Let me verify the file.\nHere is the summary of what changed.";
    CHECK_EQ(strip_think_leak(with_preamble), "Here is the summary of what changed.");

    const std::string will_now = "I will now proceed with testing.\nCompleted with 0 errors.";
    CHECK_EQ(strip_think_leak(will_now), "Completed with 0 errors.");
}

TEST(strip_think_leak_caps_at_limit) {
    std::string long_str(3000, 'x');
    CHECK_EQ(strip_think_leak(long_str).size(), std::size_t{2000});
}

TEST(load_packet_validates_json_and_fields) {
    std::string error;
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_packet";
    std::filesystem::create_directories(tmp_dir);

    // 1. Invalid JSON
    {
        std::ofstream f((tmp_dir / "task.json").string());
        f << "{not json}";
    }
    CHECK(!load_packet((tmp_dir / "task.json").string(), error).has_value());
    CHECK(error.find("valid JSON") != std::string::npos);

    // 2. Missing id
    {
        nlohmann::json j = {
            {"cwd", tmp_dir.string()},
            {"prompt", "do something"}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    CHECK(!load_packet((tmp_dir / "task.json").string(), error).has_value());
    CHECK(error.find("id") != std::string::npos);

    // 3. Valid with sibling prompt.md
    {
        nlohmann::json j = {
            {"id", "slice-01"},
            {"cwd", tmp_dir.string()},
            {"model_dir", tmp_dir.string()}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();

        std::ofstream pf((tmp_dir / "prompt.md").string());
        pf << "Do the task from prompt.md";
    }
    auto packet = load_packet((tmp_dir / "task.json").string(), error);
    CHECK(packet.has_value());
    if (packet) {
        CHECK_EQ(packet->id, "slice-01");
        CHECK_EQ(packet->prompt, "Do the task from prompt.md");
        CHECK_EQ(packet->mode, "agent");
        CHECK_EQ(packet->timeout_s, 900.0);
        CHECK(packet->auto_approve_exec);
    }

    // 4. Invalid mode
    {
        nlohmann::json j = {
            {"id", "slice-01"},
            {"cwd", tmp_dir.string()},
            {"model_dir", tmp_dir.string()},
            {"prompt", "hello"},
            {"mode", "invalid_mode"}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    CHECK(!load_packet((tmp_dir / "task.json").string(), error).has_value());
    CHECK(error.find("mode") != std::string::npos);

    // 5. Skills array
    {
        nlohmann::json j = {
            {"id", "slice-01"},
            {"cwd", tmp_dir.string()},
            {"model_dir", tmp_dir.string()},
            {"prompt", "hello"},
            {"skills", {"godoer", "swift"}}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    auto packet_skills = load_packet((tmp_dir / "task.json").string(), error);
    REQUIRE(packet_skills.has_value());
    REQUIRE(packet_skills->preload_skills.size() == std::size_t{2});
    CHECK_EQ(packet_skills->preload_skills[0], "godoer");
    CHECK_EQ(packet_skills->preload_skills[1], "swift");

    std::string start_msg = build_start_message(*packet_skills, "1");
    auto j_msg = nlohmann::json::parse(start_msg, nullptr, false);
    REQUIRE(!j_msg.is_discarded());
    REQUIRE(j_msg["params"]["settings"].contains("preload_skills"));
    CHECK_EQ(j_msg["params"]["settings"]["preload_skills"].size(), std::size_t{2});

    std::filesystem::remove_all(tmp_dir);
}

TEST(collect_files_touched_relative_path_fallback_and_normalization) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_rel_fallback";
    std::filesystem::create_directories(tmp_dir);
    std::string log_file = (tmp_dir / "events.jsonl").string();

    std::filesystem::path cwd_dir = tmp_dir / "workspace";
    std::filesystem::path outside_dir = tmp_dir / "outside";
    std::filesystem::create_directories(cwd_dir);
    std::filesystem::create_directories(outside_dir);

    std::string outside_abs = (outside_dir / "external.txt").string();

    {
        std::ofstream f(log_file);
        // 1. Outside absolute path: std::filesystem::relative will produce path starting with ".."
        // so it falls back to keeping path (with slashes normalized)
        f << "{\"kind\":\"write\",\"path\":\"" << outside_abs << "\",\"changed\":1}\n";
        // 2. Windows-style backslashes in relative path
        f << "{\"kind\":\"write\",\"path\":\"src\\\\win_file.cpp\",\"changed\":1}\n";
        // 3. Fallback to `normalised` key when `path` key is absent
        f << "{\"kind\":\"write\",\"normalised\":\"" << (cwd_dir / "norm.txt").string() << "\",\"changed\":1}\n";
    }

    // Pass cwd_dir as cwd
    auto touched = collect_files_touched(log_file, cwd_dir.string());
    std::string expected_outside = outside_abs;
    std::replace(expected_outside.begin(), expected_outside.end(), '\\', '/');

    CHECK_EQ(touched.size(), std::size_t{3});
    if (touched.size() == 3) {
        CHECK_EQ(touched[0], expected_outside);
        CHECK_EQ(touched[1], "src/win_file.cpp");
        CHECK_EQ(touched[2], "norm.txt");
    }

    // Empty cwd test: absolute paths remain absolute, backslashes replaced with slashes
    auto touched_no_cwd = collect_files_touched(log_file, "");
    CHECK_EQ(touched_no_cwd.size(), std::size_t{3});
    if (touched_no_cwd.size() == 3) {
        CHECK_EQ(touched_no_cwd[0], expected_outside);
        CHECK_EQ(touched_no_cwd[1], "src/win_file.cpp");
        std::string expected_norm = (cwd_dir / "norm.txt").string();
        std::replace(expected_norm.begin(), expected_norm.end(), '\\', '/');
        CHECK_EQ(touched_no_cwd[2], expected_norm);
    }

    std::filesystem::remove_all(tmp_dir);
}

TEST(build_start_message_formats_proper_jsonrpc) {
    TaskPacket packet;
    packet.id = "test-task";
    packet.cwd = "/tmp";
    packet.prompt = "Test prompt";
    packet.model_dir = "/tmp/model";
    packet.mode = "plan";
    packet.timeout_s = 300.0;
    packet.check_command = "npm test";

    std::string msg_str = build_start_message(packet, "42");
    auto j = nlohmann::json::parse(msg_str, nullptr, false);
    CHECK(!j.is_discarded());
    CHECK_EQ(j["id"].get<std::string>(), "42");
    CHECK_EQ(j["method"].get<std::string>(), "lmp/start");
    CHECK_EQ(j["params"]["mission"].get<std::string>(), "Test prompt");
    CHECK_EQ(j["params"]["settings"]["mode"].get<std::string>(), "plan");
    CHECK_EQ(j["params"]["settings"]["wall_clock_seconds"].get<int>(), 300);
    CHECK_EQ(j["params"]["settings"]["max_iterations"].get<int>(), kDefaultMaxIterations);
    CHECK_EQ(j["params"]["settings"]["verify_contract"].get<std::string>(), "npm test");
    CHECK_EQ(j["params"]["settings"]["auto_approve_writes"].get<bool>(), true);
    CHECK_EQ(j["params"]["settings"]["auto_approve_irreversible"].get<bool>(), false);
}

TEST(resolve_max_iterations_defaults_and_packet_override) {
    TaskPacket packet;
    CHECK_EQ(resolve_max_iterations(packet), kDefaultMaxIterations);

    packet.trust_mcp = {"godoer"};
    CHECK_EQ(resolve_max_iterations(packet), kTrustMcpDefaultMaxIterations);

    packet.max_iterations = 90;
    CHECK_EQ(resolve_max_iterations(packet), 90);

    packet.trust_mcp.clear();
    packet.max_iterations = 12;
    CHECK_EQ(resolve_max_iterations(packet), 12);
}

TEST(build_start_message_uses_packet_max_iterations_and_trust_mcp_default) {
    TaskPacket packet;
    packet.cwd = "/tmp";
    packet.prompt = "p";
    packet.model_dir = "/tmp/model";

    auto j_default = nlohmann::json::parse(build_start_message(packet, "1"), nullptr, false);
    CHECK_EQ(j_default["params"]["settings"]["max_iterations"].get<int>(), 30);

    packet.max_iterations = 75;
    auto j_override = nlohmann::json::parse(build_start_message(packet, "2"), nullptr, false);
    CHECK_EQ(j_override["params"]["settings"]["max_iterations"].get<int>(), 75);

    packet.max_iterations = 0;
    packet.trust_mcp = {"godoer"};
    // build_start_message only injects mcp_servers when .mcp.json exists; the
    // turn-budget default does not depend on that file.
    auto j_trust = nlohmann::json::parse(build_start_message(packet, "3"), nullptr, false);
    CHECK_EQ(j_trust["params"]["settings"]["max_iterations"].get<int>(),
             kTrustMcpDefaultMaxIterations);
}

TEST(collect_files_touched_parses_event_log) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_log";
    std::filesystem::create_directories(tmp_dir);
    std::string log_file = (tmp_dir / "events.jsonl").string();

    {
        std::ofstream f(log_file);
        f << "{\"kind\":\"turn\"}\n";
        f << "{\"kind\":\"write\",\"path\":\"" << (tmp_dir / "file1.txt").string() << "\",\"changed\":\"10\"}\n";
        f << "{\"kind\":\"write\",\"path\":\"" << (tmp_dir / "file1.txt").string() << "\",\"changed\":\"5\"}\n"; // duplicate
        f << "{\"kind\":\"write\",\"path\":\"" << (tmp_dir / "file2.txt").string() << "\",\"changed\":\"0\"}\n"; // unchanged
        f << "{\"kind\":\"write\",\"path\":\"" << (tmp_dir / "sub/file3.txt").string() << "\",\"changed\":25}\n";
    }

    auto touched = collect_files_touched(log_file, tmp_dir.string());
    CHECK_EQ(touched.size(), std::size_t{2});
    if (touched.size() == 2) {
        CHECK_EQ(touched[0], "file1.txt");
        CHECK_EQ(touched[1], "sub/file3.txt");
    }

    std::filesystem::remove_all(tmp_dir);
}

TEST(collect_files_touched_includes_mcp_tool_call_paths) {
    // P1: MCP/Godoer writes often skip kind=write; harvest path-like tool_call args.
    std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "test_worker_mcp_paths";
    std::filesystem::create_directories(tmp_dir);
    std::string log_file = (tmp_dir / "events.jsonl").string();

    {
        std::ofstream f(log_file);
        f << "{\"kind\":\"tool_call\",\"tool\":\"godot_world\",\"arg.file\":\"scenes/Main.tscn\"}\n";
        f << "{\"kind\":\"workspace_freshness\",\"why\":\"remote_tool\",\"tool\":\"godot_world\",\"writes\":\"1\"}\n";
        f << "{\"kind\":\"tool_result\",\"tool\":\"godot_world\",\"status\":\"ok\",\"path\":\"world/player.gd\"}\n";
        f << "{\"kind\":\"tool_call\",\"tool\":\"read_file\",\"arg.path\":\"scenes/Main.tscn\"}\n"; // dup
    }

    auto touched = collect_files_touched(log_file, tmp_dir.string());
    CHECK_EQ(touched.size(), std::size_t{2});
    if (touched.size() >= 1) {
        CHECK_EQ(touched[0], "scenes/Main.tscn");
    }
    if (touched.size() >= 2) {
        CHECK_EQ(touched[1], "world/player.gd");
    }
    CHECK(log_has_remote_tool_write(log_file));

    std::filesystem::remove_all(tmp_dir);
}

TEST(merge_files_touched_unions_git_paths_for_mcp) {
    // P1: when the write ledger is empty, union with git changed paths.
    std::vector<std::string> touched;
    merge_files_touched(touched, {"a.tscn", "b.gd", "a.tscn"});
    CHECK_EQ(touched.size(), std::size_t{2});
    CHECK_EQ(touched[0], "a.tscn");
    CHECK_EQ(touched[1], "b.gd");
    merge_files_touched(touched, {"b.gd", "c.json"});
    CHECK_EQ(touched.size(), std::size_t{3});
    CHECK_EQ(touched[2], "c.json");
}

TEST(compose_result_message_prefers_finish_and_trims_incomplete) {
    // P3: finish summary wins; incomplete runs get short first/last, not a diary.
    const std::string finish = "Shipped the validator and its unit test.";
    std::string diary;
    for (int i = 0; i < 16; ++i) {
        diary += "Turn narration line " + std::to_string(i) +
                 ": still poking at the scene and re-reading world JSON.\n";
    }
    diary += "Final narration before the turn budget expires.";
    CHECK(diary.size() > std::size_t{480});
    CHECK(diary.size() < std::size_t{2000});

    std::string with_finish = compose_result_message(
        finish, diary, /*completed_ok=*/false, /*plan_ready=*/false, "",
        "stalled", "max_turns", {"a.tscn"}, "agent did not complete (max_turns)");
    CHECK_EQ(with_finish, finish);

    std::string incomplete = compose_result_message(
        "", diary, /*completed_ok=*/false, /*plan_ready=*/false, "",
        "stalled", "max_turns", {"a.tscn"}, "agent did not complete (max_turns)");
    CHECK(incomplete.size() < diary.size());
    CHECK(incomplete.size() <= std::size_t{480});
    CHECK(incomplete.find("Turn narration line 0") != std::string::npos);
    CHECK(incomplete.find("Final narration") != std::string::npos);
    CHECK(incomplete.find(" … ") != std::string::npos);

    std::string complete = compose_result_message(
        "", "Done. All checks green.", /*completed_ok=*/true, /*plan_ready=*/false, "",
        "ok", "ended", {"a.tscn"}, "");
    CHECK_EQ(complete, "Done. All checks green.");

    std::string plan = compose_result_message(
        "", diary, false, /*plan_ready=*/true, "# Plan\n- do the thing",
        "ok", "plan_ready", {}, "");
    CHECK_EQ(plan, "# Plan\n- do the thing");
}

TEST(write_result_writes_atomic_json) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_result";
    std::filesystem::create_directories(tmp_dir);
    std::string res_file = (tmp_dir / "result.json").string();

    RunResult r;
    r.task_id = "t-1";
    r.status = "ok";
    r.message = "Clean message";
    r.cwd = tmp_dir.string();
    r.model_dir = "/models/qwen";
    r.wall_seconds = 12.5;
    r.turns = 3;
    r.generated_tokens = 450;
    r.files_touched = {"a.py", "b.py"};
    r.diff_stat = {15, 2, 2};
    r.test.ran = true;
    r.test.exit_code = 0;
    r.test.command = "pytest";
    r.test.output_tail = "tests passed";

    write_result(res_file, r);

    std::ifstream f(res_file);
    CHECK(f.is_open());
    auto j = nlohmann::json::parse(f, nullptr, false);
    CHECK(!j.is_discarded());
    CHECK_EQ(j["task_id"].get<std::string>(), "t-1");
    CHECK_EQ(j["status"].get<std::string>(), "ok");
    CHECK_EQ(j["message"].get<std::string>(), "Clean message");
    CHECK_EQ(j["wall_seconds"].get<double>(), 12.5);
    CHECK_EQ(j["turns"].get<int>(), 3);
    CHECK_EQ(j["generated_tokens"].get<int>(), 450);
    CHECK_EQ(j["files_touched"].size(), std::size_t{2});
    CHECK_EQ(j["diff_stat"]["insertions"].get<int>(), 15);
    CHECK_EQ(j["test"]["ran"].get<bool>(), true);
    CHECK_EQ(j["test"]["exit_code"].get<int>(), 0);

    std::filesystem::remove_all(tmp_dir);
}

TEST(archive_prior_events_copies_then_clears_live_journal) {
    std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "test_worker_archive_events";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const std::string dir = tmp_dir.string();
    const auto live = tmp_dir / "events.jsonl";
    {
        std::ofstream f(live);
        f << "{\"kind\":\"run_end\",\"seq\":1}\n";
    }
    archive_prior_events(dir);
    CHECK(!std::filesystem::exists(live));
    CHECK(!std::filesystem::exists(tmp_dir / "events.ndjson"));
    std::size_t archives = 0;
    for (const auto& e : std::filesystem::directory_iterator(tmp_dir)) {
        const auto name = e.path().filename().string();
        if (name.rfind("events-", 0) == 0 && name.size() > 12 &&
            name.find(".jsonl") != std::string::npos) {
            ++archives;
            std::ifstream in(e.path());
            std::string line;
            REQUIRE(static_cast<bool>(std::getline(in, line)));
            CHECK(line.find("run_end") != std::string::npos);
        }
    }
    CHECK_EQ(archives, std::size_t{1});
    CHECK_EQ(durable_events_path(dir), (tmp_dir / "events.jsonl").string());
    std::filesystem::remove_all(tmp_dir);
}

TEST(find_last_ask_user_finds_event_and_populates_fields) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_ask_user";
    std::filesystem::create_directories(tmp_dir);
    std::string log_file = (tmp_dir / "events.ndjson").string();

    {
        std::ofstream f(log_file);
        f << "{\"seq\":1,\"kind\":\"run_begin\"}\n";
        f << "{\"seq\":10,\"kind\":\"ask_user\",\"question\":\"First question?\",\"options\":\"1,2\"}\n";
        f << "{\"seq\":11,\"kind\":\"turn\"}\n";
        f << "{\"seq\":35,\"kind\":\"ask_user\",\"question\":\"Which scene format?\",\"options\":\"Option A\\nOption B\"}\n";
        f << "{\"seq\":36,\"kind\":\"turn\"}\n";
        f << "{\"seq\":37,\"kind\":\"run_end\",\"termination_reason\":\"awaiting_user\"}\n";
    }

    auto ask = find_last_ask_user(log_file, "r-12345");
    REQUIRE(ask.has_value());
    CHECK_EQ(ask->question, "Which scene format?");
    CHECK_EQ(ask->options, "Option A\nOption B");
    CHECK_EQ(ask->run_id, "r-12345");
    CHECK_EQ(ask->seq, uint64_t{35});

    std::filesystem::remove_all(tmp_dir);
}

TEST(write_awaiting_user_writes_valid_json) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_awaiting";
    std::filesystem::create_directories(tmp_dir);
    std::string awaiting_file = (tmp_dir / "awaiting_user.json").string();

    AwaitingUserInfo info;
    info.question = "Should we proceed?";
    info.options = "yes,no";
    info.run_id = "r-test";
    info.seq = 42;

    write_awaiting_user(awaiting_file, info);

    std::ifstream f(awaiting_file);
    CHECK(f.is_open());
    auto j = nlohmann::json::parse(f, nullptr, false);
    CHECK(!j.is_discarded());
    CHECK_EQ(j["question"].get<std::string>(), "Should we proceed?");
    CHECK_EQ(j["options"].get<std::string>(), "yes,no");
    CHECK_EQ(j["run_id"].get<std::string>(), "r-test");
    CHECK_EQ(j["seq"].get<uint64_t>(), uint64_t{42});
    // The waiting process, so `piper status` can tell a live ask from a dead one.
    CHECK_EQ(j["pid"].get<long long>(), static_cast<long long>(::getpid()));

    std::filesystem::remove_all(tmp_dir);
}

TEST(read_and_consume_answer_reads_formats_and_deletes_files) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_consume";
    std::filesystem::create_directories(tmp_dir);
    std::string ans_file = (tmp_dir / "answer.json").string();
    std::string await_file = (tmp_dir / "awaiting_user.json").string();

    // 1. Missing answer.json returns nullopt and rejects nothing
    std::string rejected;
    CHECK(!read_and_consume_answer(ans_file, await_file, "r-1", 4, &rejected).has_value());
    CHECK(rejected.empty());

    // 2. Bound object with "text"
    {
        std::ofstream af(await_file);
        af << "{\"question\":\"q\"}";
        std::ofstream f(ans_file);
        f << "{\"text\":\"Proceed with option A\",\"run_id\":\"r-1\",\"seq\":4}";
    }
    auto ans1 = read_and_consume_answer(ans_file, await_file, "r-1", 4);
    REQUIRE(ans1.has_value());
    CHECK_EQ(*ans1, "Proceed with option A");
    CHECK(!std::filesystem::exists(ans_file));
    CHECK(!std::filesystem::exists(await_file));

    // 3. Bound object with "answer"
    {
        std::ofstream af(await_file);
        af << "{\"question\":\"q\"}";
        std::ofstream f(ans_file);
        f << "{\"answer\":\"Proceed with option B\",\"run_id\":\"r-1\",\"seq\":4}";
    }
    auto ans2 = read_and_consume_answer(ans_file, await_file, "r-1", 4);
    REQUIRE(ans2.has_value());
    CHECK_EQ(*ans2, "Proceed with option B");
    CHECK(!std::filesystem::exists(ans_file));
    CHECK(!std::filesystem::exists(await_file));

    // 4. Unbound forms (a bare JSON string, plain text, an object with no run/seq)
    // are not this ask's answer: deleted unread, reported, the ask stays open.
    for (const char* body : {"\"Direct JSON string answer\"",
                             "Plain text reply from orchestrator\n",
                             "{\"text\":\"allow\"}"}) {
        {
            std::ofstream af(await_file);
            af << "{\"question\":\"q\"}";
            std::ofstream f(ans_file);
            f << body;
        }
        rejected.clear();
        CHECK(!read_and_consume_answer(ans_file, await_file, "r-1", 4, &rejected).has_value());
        CHECK(!rejected.empty());
        CHECK(!std::filesystem::exists(ans_file));
        CHECK(std::filesystem::exists(await_file));
    }

    std::filesystem::remove_all(tmp_dir);
}

// The stale-answer chain: an answer written for an earlier ask (or an earlier run)
// must never answer the question that happens to be open now.
TEST(read_and_consume_answer_ignores_an_answer_for_another_ask) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_consume_seq";
    std::filesystem::create_directories(tmp_dir);
    std::string ans_file = (tmp_dir / "answer.json").string();
    std::string await_file = (tmp_dir / "awaiting_user.json").string();

    for (const char* body : {"{\"text\":\"allow\",\"run_id\":\"r-1\",\"seq\":3}",
                             "{\"text\":\"allow\",\"run_id\":\"r-0\",\"seq\":4}"}) {
        {
            std::ofstream af(await_file);
            af << "{\"question\":\"q\",\"run_id\":\"r-1\",\"seq\":4}";
            std::ofstream f(ans_file);
            f << body;
        }
        std::string rejected;
        CHECK(!read_and_consume_answer(ans_file, await_file, "r-1", 4, &rejected).has_value());
        CHECK(rejected.find("does not match the open ask") != std::string::npos);
        CHECK(!std::filesystem::exists(ans_file));
        CHECK(std::filesystem::exists(await_file));
    }
    std::filesystem::remove_all(tmp_dir);
}

TEST(clear_stale_run_files_removes_the_previous_runs_ask_answer_and_result) {
    std::filesystem::path dir = std::filesystem::temp_directory_path() / "test_worker_stale_files";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string result = (dir / "result.json").string();
    CHECK(!clear_stale_run_files(result));
    for (const char* name : {"awaiting_user.json", "answer.json", "result.json", "events.jsonl"}) {
        std::ofstream((dir / name).string()) << "{}";
    }
    CHECK(clear_stale_run_files(result));
    CHECK(!std::filesystem::exists(dir / "awaiting_user.json"));
    CHECK(!std::filesystem::exists(dir / "answer.json"));
    CHECK(!std::filesystem::exists(dir / "result.json"));
    CHECK(std::filesystem::exists(dir / "events.jsonl"));  // archive_prior_events owns that
    std::filesystem::remove_all(dir);
}

TEST(find_last_ask_user_handles_missing_or_empty_log) {
    CHECK(!find_last_ask_user("", "r-1").has_value());
    CHECK(!find_last_ask_user("/no/such/path/events.ndjson", "r-1").has_value());

    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_no_ask";
    std::filesystem::create_directories(tmp_dir);
    std::string log_file = (tmp_dir / "events.ndjson").string();
    {
        std::ofstream f(log_file);
        f << "{\"seq\":1,\"kind\":\"run_begin\"}\n";
        f << "{\"seq\":2,\"kind\":\"turn\"}\n";
    }
    CHECK(!find_last_ask_user(log_file, "r-1").has_value());
    std::filesystem::remove_all(tmp_dir);
}

TEST(load_packet_validates_trust_mcp_against_mcp_json) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_trust_mcp";
    std::filesystem::create_directories(tmp_dir);
    std::string task_file = (tmp_dir / "task.json").string();
    std::string mcp_file = (tmp_dir / ".mcp.json").string();
    std::string error;

    // 1. trust_mcp not array
    {
        nlohmann::json j = {
            {"id", "t-1"}, {"cwd", tmp_dir.string()}, {"model_dir", tmp_dir.string()},
            {"prompt", "p"}, {"trust_mcp", "godoer"}
        };
        std::ofstream f(task_file);
        f << j.dump();
    }
    CHECK(!load_packet(task_file, error).has_value());
    CHECK(error.find("array") != std::string::npos);

    // 2. trust_mcp contains non-string
    {
        nlohmann::json j = {
            {"id", "t-1"}, {"cwd", tmp_dir.string()}, {"model_dir", tmp_dir.string()},
            {"prompt", "p"}, {"trust_mcp", {123}}
        };
        std::ofstream f(task_file);
        f << j.dump();
    }
    CHECK(!load_packet(task_file, error).has_value());
    CHECK(error.find("elements must be strings") != std::string::npos);

    // 3. trust_mcp names server but .mcp.json missing
    {
        nlohmann::json j = {
            {"id", "t-1"}, {"cwd", tmp_dir.string()}, {"model_dir", tmp_dir.string()},
            {"prompt", "p"}, {"trust_mcp", {"godoer"}}
        };
        std::ofstream f(task_file);
        f << j.dump();
        std::filesystem::remove(mcp_file);
    }
    CHECK(!load_packet(task_file, error).has_value());
    CHECK(error.find(".mcp.json was not found") != std::string::npos);

    // 4. trust_mcp names server absent from .mcp.json
    {
        nlohmann::json mcp_j = {
            {"mcpServers", {
                {"other_server", {{"command", "/bin/echo"}}}
            }}
        };
        std::ofstream mf(mcp_file);
        mf << mcp_j.dump();
    }
    CHECK(!load_packet(task_file, error).has_value());
    CHECK(error.find("absent from") != std::string::npos);

    // 5. trust_mcp names server with empty command
    {
        nlohmann::json mcp_j = {
            {"mcpServers", {
                {"godoer", {{"command", ""}}}
            }}
        };
        std::ofstream mf(mcp_file);
        mf << mcp_j.dump();
    }
    CHECK(!load_packet(task_file, error).has_value());
    CHECK(error.find("missing or empty 'command'") != std::string::npos);

    // 6. Valid trust_mcp matching server in .mcp.json
    {
        nlohmann::json mcp_j = {
            {"mcpServers", {
                {"godoer", {
                    {"command", "/opt/godoer"},
                    {"args", {"--headless"}},
                    {"env", {{"GODOT_BIN", "/bin/godot"}}}
                }}
            }}
        };
        std::ofstream mf(mcp_file);
        mf << mcp_j.dump();
    }
    auto packet = load_packet(task_file, error);
    REQUIRE(packet.has_value());
    CHECK_EQ(packet->trust_mcp.size(), std::size_t{1});
    CHECK_EQ(packet->trust_mcp[0], "godoer");

    std::filesystem::remove_all(tmp_dir);
}

TEST(build_start_message_includes_trusted_mcp_servers) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_start_msg";
    std::filesystem::create_directories(tmp_dir);
    std::string mcp_file = (tmp_dir / ".mcp.json").string();

    {
        nlohmann::json mcp_j = {
            {"mcpServers", {
                {"godoer", {
                    {"command", "/usr/bin/godoer"},
                    {"args", {"serve", "--port", "8000"}},
                    {"env", {{"VAR1", "VAL1"}, {"VAR2", "VAL2"}}}
                }},
                {"untrusted_srv", {
                    {"command", "/usr/bin/untrusted"}
                }}
            }}
        };
        std::ofstream mf(mcp_file);
        mf << mcp_j.dump();
    }

    TaskPacket packet;
    packet.id = "task-trust";
    packet.cwd = tmp_dir.string();
    packet.prompt = "test prompt";
    packet.model_dir = tmp_dir.string();
    packet.trust_mcp = {"godoer"};

    std::string msg_str = build_start_message(packet, "1");
    auto j = nlohmann::json::parse(msg_str, nullptr, false);
    CHECK(!j.is_discarded());
    const auto& settings = j["params"]["settings"];
    CHECK(settings.contains("mcp_servers"));
    const auto& servers = settings["mcp_servers"];
    CHECK_EQ(servers.size(), std::size_t{1});
    if (servers.size() == 1) {
        CHECK_EQ(servers[0]["name"].get<std::string>(), "godoer");
        CHECK_EQ(servers[0]["command"].get<std::string>(), "/usr/bin/godoer");
        CHECK(servers[0]["trusted"].get<bool>());
        CHECK_EQ(servers[0]["args"].size(), std::size_t{3});
        CHECK_EQ(servers[0]["args"][0].get<std::string>(), "serve");
        CHECK_EQ(servers[0]["env"].size(), std::size_t{2});
        bool has_var1 = false;
        for (const auto& e : servers[0]["env"]) {
            if (e.get<std::string>() == "VAR1=VAL1") has_var1 = true;
        }
        CHECK(has_var1);
    }
    // The unnamed file server must not ride in through the workspace-MCP gate.
    CHECK(!settings.contains("allow_workspace_mcp"));

    // Packet with empty trust_mcp has no mcp_servers
    packet.trust_mcp.clear();
    std::string msg_no_trust = build_start_message(packet, "2");
    auto j_no_trust = nlohmann::json::parse(msg_no_trust, nullptr, false);
    CHECK(!j_no_trust["params"]["settings"].contains("mcp_servers"));

    std::filesystem::remove_all(tmp_dir);
}

TEST(build_start_message_forwards_warm_lsp_flag_only_when_on) {
    std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "test_worker_warm_lsp";
    std::filesystem::create_directories(tmp_dir);
    {
        nlohmann::json mcp_j = {
            {"mcpServers",
             {{"warm-lsp",
               {{"command", "/opt/homebrew/bin/python3"},
                {"args", {"scripts/warm_lsp_mcp.py"}}}}}}};
        std::ofstream mf(tmp_dir / ".mcp.json");
        mf << mcp_j.dump();
    }

    TaskPacket packet;
    packet.cwd = tmp_dir.string();
    packet.prompt = "p";
    packet.model_dir = tmp_dir.string();
    packet.trust_mcp = {"warm-lsp"};

    const char* prev = std::getenv("LMP_WARM_LSP");
    const std::string saved = prev != nullptr ? prev : std::string();

    auto env_has_flag = [](const nlohmann::json& msg) {
        const auto& env = msg["params"]["settings"]["mcp_servers"][0]["env"];
        for (const auto& e : env) {
            if (e.get<std::string>() == "LMP_WARM_LSP=1") {
                return true;
            }
        }
        return false;
    };

    REQUIRE(setenv("LMP_WARM_LSP", "1", 1) == 0);
    auto on = nlohmann::json::parse(build_start_message(packet, "1"), nullptr, false);
    CHECK(env_has_flag(on));

    REQUIRE(setenv("LMP_WARM_LSP", "0", 1) == 0);
    auto off = nlohmann::json::parse(build_start_message(packet, "2"), nullptr, false);
    CHECK(!env_has_flag(off));

    if (prev != nullptr) {
        REQUIRE(setenv("LMP_WARM_LSP", saved.c_str(), 1) == 0);
    } else {
        unsetenv("LMP_WARM_LSP");
    }
    std::filesystem::remove_all(tmp_dir);
}

TEST(load_packet_parses_orch_webhook) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_orch_webhook";
    std::filesystem::create_directories(tmp_dir);
    std::string task_file = (tmp_dir / "task.json").string();
    std::string err;

    // 1. Packet with orch_webhook
    {
        nlohmann::json j = {
            {"id", "webhook-task"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()},
            {"orch_webhook", "https://api.example.com/wake"}
        };
        std::ofstream f(task_file);
        f << j.dump();
    }
    auto p1 = load_packet(task_file, err);
    CHECK(p1.has_value());
    if (p1) {
        CHECK_EQ(p1->orch_webhook, "https://api.example.com/wake");
    }

    // 2. Packet without orch_webhook, but env set
    ::setenv("LMP_ORCH_WEBHOOK", "https://env.example.com/wake", 1);
    {
        nlohmann::json j = {
            {"id", "webhook-task-env"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()}
        };
        std::ofstream f(task_file);
        f << j.dump();
    }
    auto p2 = load_packet(task_file, err);
    CHECK(p2.has_value());
    if (p2) {
        CHECK_EQ(p2->orch_webhook, "https://env.example.com/wake");
    }

    // 3. Unset env — no wake file yet
    ::unsetenv("LMP_ORCH_WEBHOOK");
    auto p3 = load_packet(task_file, err);
    CHECK(p3.has_value());
    if (p3) {
        CHECK_EQ(p3->orch_webhook, "");
    }

    // 4. `.piper/orch_webhook` file under cwd (loopback-only to prevent SSRF)
    {
        std::filesystem::create_directories(tmp_dir / ".piper");
        std::ofstream wf((tmp_dir / ".piper" / "orch_webhook").string());
        wf << "https://file.example.com/wake\n";
    }
    auto p4_remote = load_packet(task_file, err);
    CHECK(p4_remote.has_value());
    if (p4_remote) {
        CHECK_EQ(p4_remote->orch_webhook, "");
    }
    {
        const std::string wf_path = (tmp_dir / ".piper" / "orch_webhook").string();
        std::ofstream wf(wf_path);
        wf << "http://127.0.0.1:8765/wake\n";
        wf.close();
        // World/group-readable 0644 webhook file (e.g. git checkout) must be refused.
        ::chmod(wf_path.c_str(), 0644);
        auto p4_perm = load_packet(task_file, err);
        CHECK(p4_perm.has_value());
        if (p4_perm) {
            CHECK_EQ(p4_perm->orch_webhook, "");
        }
        // Owner-only 0600 webhook file is accepted.
        ::chmod(wf_path.c_str(), 0600);
    }
    auto p4 = load_packet(task_file, err);
    CHECK(p4.has_value());
    if (p4) {
        CHECK_EQ(p4->orch_webhook, "http://127.0.0.1:8765/wake");
    }

    std::filesystem::remove_all(tmp_dir);
}

TEST(post_orch_webhook_network_and_schema) {
    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(server_fd >= 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);

    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    CHECK_EQ(::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    CHECK_EQ(::listen(server_fd, 1), 0);

    socklen_t len = sizeof(addr);
    CHECK_EQ(::getsockname(server_fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
    int port = ntohs(addr.sin_port);

    std::vector<std::string> received_bodies;
    std::thread server_thread([server_fd, &received_bodies]() {
        for (int i = 0; i < 4; ++i) {
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            int client_fd = ::accept(server_fd, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
            if (client_fd >= 0) {
                char buf[4096];
                std::string req;
                ssize_t n = ::read(client_fd, buf, sizeof(buf));
                if (n > 0) {
                    req.assign(buf, static_cast<size_t>(n));
                    auto body_pos = req.find("\r\n\r\n");
                    if (body_pos != std::string::npos) {
                        received_bodies.push_back(req.substr(body_pos + 4));
                    }
                }
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                (void)::write(client_fd, resp.data(), resp.size());
                ::close(client_fd);
            }
        }
        ::close(server_fd);
    });

    std::string url = "http://127.0.0.1:" + std::to_string(port) + "/webhook";

    // 1. ask
    WebhookPayload ask_p;
    ask_p.kind = "ask";
    ask_p.task_id = "test-task-123";
    ask_p.run_id = "run-abc";
    ask_p.cwd = "/tmp/test";
    ask_p.result_path = "/tmp/test/result.json";
    ask_p.seq = 42;
    ask_p.status = "";
    ask_p.question = "Shall I proceed?";
    CHECK(post_orch_webhook(url, ask_p, 5.0));

    // 2. done
    WebhookPayload done_p;
    done_p.kind = "done";
    done_p.task_id = "test-task-123";
    done_p.run_id = "run-abc";
    done_p.cwd = "/tmp/test";
    done_p.result_path = "/tmp/test/result.json";
    done_p.seq = 0;
    done_p.status = "ok";
    done_p.question = "";
    CHECK(post_orch_webhook(url, done_p, 5.0));

    // 3. stalled
    WebhookPayload stalled_p;
    stalled_p.kind = "stalled";
    stalled_p.task_id = "test-task-123";
    stalled_p.run_id = "run-abc";
    stalled_p.cwd = "/tmp/test";
    stalled_p.result_path = "/tmp/test/result.json";
    stalled_p.seq = 0;
    stalled_p.status = "stalled";
    stalled_p.question = "";
    CHECK(post_orch_webhook(url, stalled_p, 5.0));

    // 4. died
    WebhookPayload died_p;
    died_p.kind = "died";
    died_p.task_id = "test-task-123";
    died_p.run_id = "";
    died_p.cwd = "/tmp/test";
    died_p.result_path = "/tmp/test/result.json";
    died_p.seq = 0;
    died_p.status = "";
    died_p.question = "";
    CHECK(post_orch_webhook(url, died_p, 5.0));

    server_thread.join();

    CHECK_EQ(received_bodies.size(), std::size_t{4});
    if (received_bodies.size() == 4) {
        auto j0 = nlohmann::json::parse(received_bodies[0], nullptr, false);
        CHECK_EQ(j0["kind"].get<std::string>(), "ask");
        CHECK_EQ(j0["seq"].get<uint64_t>(), uint64_t{42});
        CHECK_EQ(j0["question"].get<std::string>(), "Shall I proceed?");
        CHECK_EQ(j0["status"].get<std::string>(), "");

        auto j1 = nlohmann::json::parse(received_bodies[1], nullptr, false);
        CHECK_EQ(j1["kind"].get<std::string>(), "done");
        CHECK_EQ(j1["status"].get<std::string>(), "ok");
        CHECK_EQ(j1["seq"].get<uint64_t>(), uint64_t{0});
        CHECK_EQ(j1["question"].get<std::string>(), "");

        auto j2 = nlohmann::json::parse(received_bodies[2], nullptr, false);
        CHECK_EQ(j2["kind"].get<std::string>(), "stalled");
        CHECK_EQ(j2["status"].get<std::string>(), "stalled");
        CHECK_EQ(j2["seq"].get<uint64_t>(), uint64_t{0});
        CHECK_EQ(j2["question"].get<std::string>(), "");

        auto j3 = nlohmann::json::parse(received_bodies[3], nullptr, false);
        CHECK_EQ(j3["kind"].get<std::string>(), "died");
        CHECK_EQ(j3["run_id"].get<std::string>(), "");
        CHECK_EQ(j3["status"].get<std::string>(), "");
        CHECK_EQ(j3["seq"].get<uint64_t>(), uint64_t{0});
        CHECK_EQ(j3["question"].get<std::string>(), "");
    }

    bool dead_ok = post_orch_webhook("http://127.0.0.1:1/dead", ask_p, 1.0);
    CHECK(!dead_ok);
}

TEST(parse_approval_answer_handles_various_formats) {
    // True / Allow cases
    CHECK(parse_approval_answer("allow"));
    CHECK(parse_approval_answer("Allow"));
    CHECK(parse_approval_answer("ALLOWED"));
    CHECK(parse_approval_answer("approve"));
    CHECK(parse_approval_answer("Approved"));
    CHECK(parse_approval_answer("yes"));
    CHECK(parse_approval_answer("YES"));
    CHECK(parse_approval_answer("y"));
    CHECK(parse_approval_answer("true"));
    CHECK(parse_approval_answer("1"));
    CHECK(parse_approval_answer("\"allow\""));
    CHECK(parse_approval_answer("{\"text\":\"allow\"}"));
    CHECK(parse_approval_answer("{\"answer\":\"allow\"}"));
    CHECK(parse_approval_answer("{\"allow\":true}"));
    CHECK(parse_approval_answer("{\"approved\":true}"));
    CHECK(parse_approval_answer("{\"answer\":true}"));
    CHECK(parse_approval_answer("{\"text\":\"approved\"}"));

    // False / Deny cases
    CHECK(!parse_approval_answer("deny"));
    CHECK(!parse_approval_answer("Deny"));
    CHECK(!parse_approval_answer("DENIED"));
    CHECK(!parse_approval_answer("reject"));
    CHECK(!parse_approval_answer("Rejected"));
    CHECK(!parse_approval_answer("no"));
    CHECK(!parse_approval_answer("NO"));
    CHECK(!parse_approval_answer("n"));
    CHECK(!parse_approval_answer("false"));
    CHECK(!parse_approval_answer("0"));
    CHECK(!parse_approval_answer("{\"text\":\"deny\"}"));
    CHECK(!parse_approval_answer("{\"answer\":\"denied\"}"));
    CHECK(!parse_approval_answer("{\"allow\":false}"));
    CHECK(!parse_approval_answer("{\"approved\":false}"));
    CHECK(!parse_approval_answer("{\"answer\":false}"));

    // Fallback / unrecognized
    CHECK(!parse_approval_answer(""));
    CHECK(!parse_approval_answer("   "));
    CHECK(!parse_approval_answer("something random"));
    CHECK(!parse_approval_answer("{not json"));
}

TEST(format_irreversible_question_contains_tool_and_command) {
    std::string q = format_irreversible_question("bash", "cat > /tmp/floor_spec.json << 'EOF'");
    CHECK(q.find("bash") != std::string::npos);
    CHECK(q.find("cat > /tmp/floor_spec.json << 'EOF'") != std::string::npos);
    CHECK(q.find("irreversible") != std::string::npos);
    CHECK(q.find("allow or deny") != std::string::npos);
}

TEST(handle_irreversible_ask_allow_path) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_ask_allow";
    std::filesystem::create_directories(tmp_dir);
    std::string await_file = (tmp_dir / "awaiting_user.json").string();
    std::string ans_file = (tmp_dir / "answer.json").string();

    // Pre-populate answer.json so handle_irreversible_ask consumes it immediately
    {
        std::ofstream f(ans_file);
        f << "{\"text\":\"allow\",\"run_id\":\"r-test-allow\",\"seq\":7}\n";
    }

    IrreversibleAskParams params;
    params.tool = "bash";
    params.command_or_preview = "cat > /tmp/test.txt";
    params.run_id = "r-test-allow";
    params.task_id = "task-allow-1";
    params.cwd = tmp_dir.string();
    params.result_path = (tmp_dir / "result.json").string();
    params.awaiting_path = await_file;
    params.answer_path = ans_file;
    params.seq = 7;
    params.timeout_s = 5.0;
    params.wall_start = std::chrono::steady_clock::now();

    IrreversibleAskResult res = handle_irreversible_ask(params);
    CHECK(res == IrreversibleAskResult::Allowed);

    // Both files must have been consumed
    CHECK(!std::filesystem::exists(ans_file));
    CHECK(!std::filesystem::exists(await_file));

    std::filesystem::remove_all(tmp_dir);
}

TEST(handle_irreversible_ask_deny_path) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_ask_deny";
    std::filesystem::create_directories(tmp_dir);
    std::string await_file = (tmp_dir / "awaiting_user.json").string();
    std::string ans_file = (tmp_dir / "answer.json").string();

    {
        std::ofstream f(ans_file);
        f << "{\"answer\":\"deny\",\"run_id\":\"r-test-deny\",\"seq\":10}\n";
    }

    IrreversibleAskParams params;
    params.tool = "bash";
    params.command_or_preview = "rm -rf /tmp/test";
    params.run_id = "r-test-deny";
    params.task_id = "task-deny-1";
    params.cwd = tmp_dir.string();
    params.result_path = (tmp_dir / "result.json").string();
    params.awaiting_path = await_file;
    params.answer_path = ans_file;
    params.seq = 10;
    params.timeout_s = 5.0;
    params.wall_start = std::chrono::steady_clock::now();

    IrreversibleAskResult res = handle_irreversible_ask(params);
    CHECK(res == IrreversibleAskResult::Denied);

    CHECK(!std::filesystem::exists(ans_file));
    CHECK(!std::filesystem::exists(await_file));

    std::filesystem::remove_all(tmp_dir);
}

TEST(handle_irreversible_ask_timeout_path) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_ask_timeout";
    std::filesystem::create_directories(tmp_dir);
    std::string await_file = (tmp_dir / "awaiting_user.json").string();
    std::string ans_file = (tmp_dir / "answer.json").string();

    IrreversibleAskParams params;
    params.tool = "bash";
    params.command_or_preview = "cat > /tmp/spec.json";
    params.run_id = "r-test-timeout";
    params.task_id = "task-timeout-1";
    params.cwd = tmp_dir.string();
    params.result_path = (tmp_dir / "result.json").string();
    params.awaiting_path = await_file;
    params.answer_path = ans_file;
    params.seq = 12;
    params.timeout_s = 0.05; // 50ms timeout
    params.wall_start = std::chrono::steady_clock::now();

    IrreversibleAskResult res = handle_irreversible_ask(params);
    CHECK(res == IrreversibleAskResult::Timeout);

    // The ask ends with the wait: a timed-out ask must not survive to outrank the
    // run's result in `piper status` or answer the next run's `piper await`.
    CHECK(!std::filesystem::exists(await_file));

    std::filesystem::remove_all(tmp_dir);
}

TEST(handle_irreversible_ask_cancelled_path) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_worker_ask_cancel";
    std::filesystem::create_directories(tmp_dir);
    std::string await_file = (tmp_dir / "awaiting_user.json").string();
    std::string ans_file = (tmp_dir / "answer.json").string();

    IrreversibleAskParams params;
    params.tool = "bash";
    params.command_or_preview = "cat > /tmp/spec.json";
    params.run_id = "r-test-cancel";
    params.task_id = "task-cancel-1";
    params.cwd = tmp_dir.string();
    params.result_path = (tmp_dir / "result.json").string();
    params.awaiting_path = await_file;
    params.answer_path = ans_file;
    params.seq = 15;
    params.timeout_s = 10.0;
    params.wall_start = std::chrono::steady_clock::now();
    params.is_cancelled = []() { return true; };

    IrreversibleAskResult res = handle_irreversible_ask(params);
    CHECK(res == IrreversibleAskResult::Cancelled);
    CHECK(!std::filesystem::exists(await_file));

    std::filesystem::remove_all(tmp_dir);
}

TEST(repeated_denied_command_caching_behavior) {
    std::unordered_set<std::string> denied_commands;
    std::string cmd = "cat > /tmp/floor_spec.json << 'EOF'";

    // First call: not denied yet
    CHECK_EQ(denied_commands.count(cmd), std::size_t{0});

    // Simulate denial recorded by worker approver
    denied_commands.insert(cmd);

    // Second call with same command: denied immediately
    CHECK_EQ(denied_commands.count(cmd), std::size_t{1});

    // Different command: not denied
    CHECK_EQ(denied_commands.count("cat > /tmp/other.json"), std::size_t{0});
}

TEST(detached_launch_detection_and_gating) {
    // 1. cli_detach flag forces true
    CHECK(is_detached_launch(true));

    // 2. LMP_DAEMONIZE=1 forces true even if cli_detach is false
    ::setenv("LMP_DAEMONIZE", "1", 1);
    CHECK(is_detached_launch(false));

    // 3. LMP_DAEMONIZE=0 forces false even if stdin/stdout are redirected
    ::setenv("LMP_DAEMONIZE", "0", 1);
    CHECK(!is_detached_launch(false));

    // 4. Unset: stdin=/dev/null (what every agent tool runner hands a foreground
    // command) is NOT a request to detach. Inferring it refused attached runs.
    ::unsetenv("LMP_DAEMONIZE");
    const int saved_stdin = ::dup(STDIN_FILENO);
    REQUIRE(saved_stdin >= 0);
    const int devnull = ::open("/dev/null", O_RDONLY);
    REQUIRE(devnull >= 0);
    REQUIRE(::dup2(devnull, STDIN_FILENO) >= 0);
    ::close(devnull);
    CHECK(!is_detached_launch(false));
    CHECK(is_detached_launch(true));
    ::dup2(saved_stdin, STDIN_FILENO);
    ::close(saved_stdin);
}

TEST(init_project_creates_files_and_preserves_godoer) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_piper_init";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // Pre-populate Godoer briefs and game directory
    const std::string agents_content = "# Agent Godoer Instructions\nDo not overwrite.";
    const std::string gemini_content = "system instruction for gemini";
    const std::string claude_content = "claude instructions";
    const std::string mcp_content = "{\"mcpServers\":{\"db\":{\"command\":\"sqlite\"}}}";

    {
        std::ofstream f((tmp_dir / "AGENTS.md").string());
        f << agents_content;
    }
    {
        std::ofstream f((tmp_dir / "GEMINI.md").string());
        f << gemini_content;
    }
    {
        std::ofstream f((tmp_dir / "CLAUDE.md").string());
        f << claude_content;
    }
    {
        std::ofstream f((tmp_dir / ".mcp.json").string());
        f << mcp_content;
    }
    std::filesystem::create_directories(tmp_dir / "game");
    {
        std::ofstream f((tmp_dir / "game" / "main.cpp").string());
        f << "int main() { return 0; }";
    }

    // Call init_project
    int code = init_project(tmp_dir.string());
    CHECK_EQ(code, kExitOk);

    // Verify PIPER.md exists and contains the orchestrator guide and wake standard
    std::filesystem::path piper_md = tmp_dir / "PIPER.md";
    CHECK(std::filesystem::exists(piper_md));
    std::ifstream pf(piper_md.string());
    std::string piper_text((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    CHECK(piper_text.find("Piper worker wake standard") != std::string::npos);
    CHECK(piper_text.find("Cloud directs, local writes") != std::string::npos);
    CHECK(piper_text.find("task.json") != std::string::npos);
    CHECK(piper_text.find("result.json") != std::string::npos);

    // Verify .cursor/rules/piper-parent.mdc exists and has frontmatter and orchestrator instructions
    std::filesystem::path cursor_rule = tmp_dir / ".cursor" / "rules" / "piper-parent.mdc";
    CHECK(std::filesystem::exists(cursor_rule));
    std::ifstream cf(cursor_rule.string());
    std::string cursor_text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    CHECK(cursor_text.find("alwaysApply: true") != std::string::npos);
    CHECK(cursor_text.find("piper: you are the parent.") != std::string::npos);
    CHECK(cursor_text.find("Cloud directs, local writes") != std::string::npos);
    CHECK(cursor_text.find("task.json") != std::string::npos);
    CHECK(cursor_text.find("piper packet") != std::string::npos);
    CHECK(cursor_text.find("piper dispatch") != std::string::npos);
    CHECK(cursor_text.find("Write a packet file") == std::string::npos);
    CHECK(cursor_text.find("piper run --task") != std::string::npos);

    // Verify Godoer briefs remain completely intact
    auto read_file = [](const std::filesystem::path& p) -> std::string {
        std::ifstream f(p.string());
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    CHECK_EQ(read_file(tmp_dir / "AGENTS.md"), agents_content);
    CHECK_EQ(read_file(tmp_dir / "GEMINI.md"), gemini_content);
    CHECK_EQ(read_file(tmp_dir / "CLAUDE.md"), claude_content);
    CHECK_EQ(read_file(tmp_dir / ".mcp.json"), mcp_content);
    CHECK_EQ(read_file(tmp_dir / "game" / "main.cpp"), "int main() { return 0; }");

    // Idempotency: run init_project again
    int code2 = init_project(tmp_dir.string());
    CHECK_EQ(code2, kExitOk);
    CHECK_EQ(read_file(piper_md), piper_text);
    CHECK_EQ(read_file(cursor_rule), cursor_text);
    CHECK_EQ(read_file(tmp_dir / "AGENTS.md"), agents_content);

    std::filesystem::remove_all(tmp_dir);
}

TEST(load_packet_parses_auto_approve_irreversible) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_load_auto_irr";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    std::string err;

    // 1. Default when omitted: auto_approve_writes=true, auto_approve_irreversible=false
    {
        nlohmann::json j = {
            {"id", "test-default"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    auto p1 = load_packet((tmp_dir / "task.json").string(), err);
    CHECK(p1.has_value());
    CHECK(p1->auto_approve_writes);
    CHECK(!p1->auto_approve_irreversible);

    // 2. Explicit true
    {
        nlohmann::json j = {
            {"id", "test-irr-true"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()},
            {"auto_approve_irreversible", true}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    auto p2 = load_packet((tmp_dir / "task.json").string(), err);
    CHECK(p2.has_value());
    CHECK(p2->auto_approve_irreversible);

    // 3. String "true" and "1"
    {
        nlohmann::json j = {
            {"id", "test-irr-str"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()},
            {"auto_approve_irreversible", "true"}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    auto p3 = load_packet((tmp_dir / "task.json").string(), err);
    CHECK(p3.has_value());
    CHECK(p3->auto_approve_irreversible);

    // 4. Explicit false
    {
        nlohmann::json j = {
            {"id", "test-irr-false"},
            {"cwd", tmp_dir.string()},
            {"prompt", "hello"},
            {"model_dir", tmp_dir.string()},
            {"auto_approve_irreversible", false}
        };
        std::ofstream f((tmp_dir / "task.json").string());
        f << j.dump();
    }
    auto p4 = load_packet((tmp_dir / "task.json").string(), err);
    CHECK(p4.has_value());
    CHECK(!p4->auto_approve_irreversible);

    std::filesystem::remove_all(tmp_dir);
}

namespace {
std::string g_forwarded_request;
} // namespace

TEST(forward_to_daemon_exits_on_result_without_hanging) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_fwd_daemon";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    std::string sock_path = (tmp_dir / "test.sock").string();
    int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(listen_fd >= 0);

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    CHECK(sock_path.length() < sizeof(addr.sun_path));
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    CHECK_EQ(::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);
    CHECK_EQ(::listen(listen_fd, 1), 0);

    std::thread server_thread([listen_fd]() {
        int client = ::accept(listen_fd, nullptr, nullptr);
        if (client < 0) return;

        // Read request
        char buf[1024];
        ssize_t n = ::read(client, buf, sizeof(buf));
        if (n > 0) {
            g_forwarded_request.assign(buf, static_cast<std::size_t>(n));
        }

        // Send intermediate jsonl line then final result with exit_code: 0
        std::string line1 = "{\"kind\":\"status\",\"step\":1}\n";
        (void)::write(client, line1.data(), line1.size());

        std::string line2 = "{\"status\":\"ok\",\"exit_code\":0,\"result_path\":\"/tmp/r.json\"}\n";
        (void)::write(client, line2.data(), line2.size());

        // Intentionally keep client socket open for 500ms to verify client does NOT block waiting for EOF!
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        ::shutdown(client, SHUT_RDWR);
        ::close(client);
    });

    auto start_t = std::chrono::steady_clock::now();
    auto res = forward_to_daemon(sock_path, "/tmp/task.json", false, false, false, "end", "continue");
    auto end_t = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_t - start_t).count();

    CHECK(res.has_value());
    CHECK_EQ(*res, 0);
    // The daemon gets the launcher's on_ask and what its attachment implies.
    const auto req = nlohmann::json::parse(g_forwarded_request, nullptr, false);
    CHECK(!req.is_discarded());
    CHECK_EQ(req.value("on_ask", std::string()), "end");
    CHECK_EQ(req.value("on_ask_default", std::string()), "continue");
    // Client should have returned immediately upon reading exit_code, well before the 500ms delay!
    CHECK(elapsed_ms < 350.0);

    server_thread.join();
    ::close(listen_fd);
    ::unlink(sock_path.c_str());
    std::filesystem::remove_all(tmp_dir);
}

TEST(forward_to_daemon_handles_clean_eof_and_exit_code) {
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "test_fwd_eof";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    std::string sock_path = (tmp_dir / "test_eof.sock").string();
    int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(listen_fd >= 0);

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    CHECK(sock_path.length() < sizeof(addr.sun_path));
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    CHECK_EQ(::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);
    CHECK_EQ(::listen(listen_fd, 1), 0);

    std::thread server_thread([listen_fd]() {
        int client = ::accept(listen_fd, nullptr, nullptr);
        if (client < 0) return;

        char buf[1024];
        (void)::read(client, buf, sizeof(buf));

        std::string line = "{\"status\":\"error\",\"exit_code\":2,\"error\":\"failed\"}\n";
        (void)::write(client, line.data(), line.size());
        ::shutdown(client, SHUT_RDWR);
        ::close(client);
    });

    auto res = forward_to_daemon(sock_path, "/tmp/task.json", false);
    CHECK(res.has_value());
    CHECK_EQ(*res, 2);

    server_thread.join();
    ::close(listen_fd);
    ::unlink(sock_path.c_str());
    std::filesystem::remove_all(tmp_dir);
}

TEST(forward_to_daemon_disconnect_after_submission_must_not_allow_replay) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_fwd_disconnect_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "worker.sock").string();
    int listener = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(listener >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    CHECK(path.length() < sizeof(addr.sun_path));
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    CHECK_EQ(::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    CHECK_EQ(::listen(listener, 1), 0);
    std::string received;
    std::thread server([&]() {
        int client = ::accept(listener, nullptr, nullptr);
        if (client < 0) return;
        char ch;
        while (::read(client, &ch, 1) == 1) {
            received += ch;
            if (ch == '\n') break;
        }
        // The task may already have changed files when the transport dies.
        ::close(client);
    });
    const auto result = forward_to_daemon(path, "/tmp/non-idempotent-task.json", false);
    server.join();
    CHECK(received.find("non-idempotent-task.json") != std::string::npos);
    // nullopt tells worker_main to execute the same task again locally.
    CHECK(result.has_value());
    if (result) CHECK_EQ(*result, kExitError);
    ::close(listener);
    std::filesystem::remove_all(dir);
}

TEST(parse_idle_timeout_arg_handles_invalid_conversions) {
    // Gate covers the catch without linking sidecar's worker_main.
    CHECK_EQ(parse_idle_timeout_arg("abc", 3600.0), 3600.0);
    CHECK_EQ(parse_idle_timeout_arg("", 3600.0), 3600.0);
    CHECK_EQ(parse_idle_timeout_arg(nullptr, 3600.0), 3600.0);
    CHECK_EQ(parse_idle_timeout_arg("1e999", 3600.0), 3600.0);
    CHECK_EQ(parse_idle_timeout_arg("120.5", 3600.0), 120.5);
    CHECK_EQ(parse_idle_timeout_arg("0", 3600.0), 0.0);
}

TEST(collect_git_returns_zero_stats_for_non_git_dir) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_collect_git_nongit_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);

    RunResult res;
    collect_git(dir.string(), dir.string(), res);

    CHECK_EQ(res.diff_stat.insertions, 0);
    CHECK_EQ(res.diff_stat.deletions, 0);
    CHECK_EQ(res.diff_stat.files, 0);
    CHECK(res.git_diff_path.empty());

    std::filesystem::remove_all(dir);
}

TEST(collect_git_numstat_string_to_int_fallback) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_collect_git_fallback_" + std::to_string(::getpid()));
    const auto bin_dir = dir / "bin";
    std::filesystem::create_directories(bin_dir);

    // Mock git script returning non-numeric, overflow, and partially invalid strings
    std::filesystem::path mock_git = bin_dir / "git";
    {
        std::ofstream f(mock_git.string());
        f << "#!/bin/sh\n"
          << "while [ \"$1\" = \"-c\" ]; do shift 2; done\n"
          << "if [ \"$1\" = \"rev-parse\" ]; then\n"
          << "  echo \"true\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"diff\" ] && ( [ \"$2\" = \"--numstat\" ] || [ \"$3\" = \"--numstat\" ] ); then\n"
          << "  echo \"abc def file_invalid_both.txt\"\n"
          << "  echo \"15 invalid_del file_invalid_del.txt\"\n"
          << "  echo \"invalid_ins 20 file_invalid_ins.txt\"\n"
          << "  echo \"9999999999999999999999 5 file_overflow_ins.txt\"\n"
          << "  echo \"3 9999999999999999999999 file_overflow_del.txt\"\n"
          << "  echo \"- - binary_file.bin\"\n"
          << "  echo \"12 8 valid_file.txt\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"diff\" ]; then\n"
          << "  echo \"diff --git a/valid_file.txt b/valid_file.txt\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"status\" ]; then\n"
          << "  exit 0\n"
          << "fi\n"
          << "exit 1\n";
    }
    std::filesystem::permissions(mock_git,
                                 std::filesystem::perms::owner_read |
                                 std::filesystem::perms::owner_write |
                                 std::filesystem::perms::owner_exec);

    const char* old_path_cstr = std::getenv("PATH");
    // Copy before setenv: setenv may realloc the environ block and invalidate getenv.
    const std::string old_path = old_path_cstr ? old_path_cstr : "";
    std::string new_path = bin_dir.string() + ":" + old_path;
    ::setenv("PATH", new_path.c_str(), 1);

    RunResult res;
    collect_git(dir.string(), dir.string(), res);

    if (!old_path.empty()) {
        ::setenv("PATH", old_path.c_str(), 1);
    } else {
        ::unsetenv("PATH");
    }

    // 7 files in numstat output
    CHECK_EQ(res.diff_stat.files, 7);
    // Valid insertions: 15 (file_invalid_del) + 3 (file_overflow_del) + 12 (valid_file) = 30
    CHECK_EQ(res.diff_stat.insertions, 30);
    // Valid deletions: 20 (file_invalid_ins) + 5 (file_overflow_ins) + 8 (valid_file) = 33
    CHECK_EQ(res.diff_stat.deletions, 33);

    std::filesystem::remove_all(dir);
}

TEST(collect_git_handles_numstat_invalid_integers_and_untracked) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_collect_git_mock_" + std::to_string(::getpid()));
    const auto bin_dir = dir / "bin";
    std::filesystem::create_directories(bin_dir);

    // Create a mock git script that returns invalid integer strings in --numstat
    std::filesystem::path mock_git = bin_dir / "git";
    {
        std::ofstream f(mock_git.string());
        f << "#!/bin/sh\n"
          << "while [ \"$1\" = \"-c\" ]; do shift 2; done\n"
          << "if [ \"$1\" = \"rev-parse\" ]; then\n"
          << "  echo \"true\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"diff\" ] && ( [ \"$2\" = \"--numstat\" ] || [ \"$3\" = \"--numstat\" ] ); then\n"
          << "  echo \"abc def invalid_file.txt\"\n"
          << "  echo \"10 5 valid_file.txt\"\n"
          << "  echo \"- - binary_file.bin\"\n"
          << "  echo \"9999999999999999999999 9999999999999999999999 overflow.txt\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"diff\" ]; then\n"
          << "  echo \"diff --git a/valid_file.txt b/valid_file.txt\"\n"
          << "  exit 0\n"
          << "elif [ \"$1\" = \"status\" ]; then\n"
          << "  exit 0\n"
          << "fi\n"
          << "exit 1\n";
    }
    std::filesystem::permissions(mock_git,
                                 std::filesystem::perms::owner_read |
                                 std::filesystem::perms::owner_write |
                                 std::filesystem::perms::owner_exec);

    // Set PATH to use mock git first
    const char* old_path_cstr = std::getenv("PATH");
    const std::string old_path = old_path_cstr ? old_path_cstr : "";
    std::string new_path = bin_dir.string() + ":" + old_path;
    ::setenv("PATH", new_path.c_str(), 1);

    RunResult res;
    collect_git(dir.string(), dir.string(), res);

    if (!old_path.empty()) {
        ::setenv("PATH", old_path.c_str(), 1);
    } else {
        ::unsetenv("PATH");
    }

    CHECK_EQ(res.diff_stat.files, 4);
    CHECK_EQ(res.diff_stat.insertions, 10);
    CHECK_EQ(res.diff_stat.deletions, 5);
    CHECK(!res.git_diff_path.empty());

    std::filesystem::remove_all(dir);
}

TEST(worker_check_timeout_survives_early_output_close) {
    TaskPacket packet;
    packet.cwd = std::filesystem::temp_directory_path().string();
    packet.check_command = "exec 1>&- 2>&-; sleep 2";
    packet.check_timeout_s = 0.1;
    RunResult result;
    result.status = "ok";
    const auto start = std::chrono::steady_clock::now();
    run_check(packet, result);
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    CHECK(seconds < 1.0);
    CHECK(result.test.ran);
    CHECK(result.test.exit_code != 0);
    CHECK(result.test.output_tail.find("timeout") != std::string::npos);
    // run_check reports; it never decides the status.
    CHECK_EQ(result.status, "ok");
}

TEST(worker_check_retains_output_and_exit_status) {
    TaskPacket packet;
    packet.cwd = std::filesystem::temp_directory_path().string();
    packet.check_timeout_s = 2.0;
    for (const int exit_code : {0, 7}) {
        packet.check_command = "printf check-output; exit " + std::to_string(exit_code);
        RunResult result;
        result.status = "stalled";
        result.error = "agent did not complete (max_turns)";
        run_check(packet, result);
        CHECK(result.test.ran);
        CHECK_EQ(result.test.exit_code, exit_code);
        CHECK_EQ(result.test.output_tail, "check-output");
        CHECK_EQ(result.status, "stalled");
        CHECK_EQ(result.error, "agent did not complete (max_turns)");
    }
}

TEST(worker_check_without_command_does_not_run) {
    TaskPacket packet;
    packet.cwd = std::filesystem::temp_directory_path().string();
    RunResult result;
    run_check(packet, result);
    CHECK(!result.test.ran);
    CHECK_EQ(result.test.exit_code, -1);
}

namespace {

enum class Check { None, Green, Red };

TestBlock check_block(Check c) {
    TestBlock t;
    if (c == Check::None) return t;
    t.ran = true;
    t.command = "make test";
    t.exit_code = c == Check::Green ? 0 : 1;
    return t;
}

struct FinalizeRow {
    const char* reason;
    bool completed;
    bool started;
    Check check;
    const char* status;
    int exit_code;
    bool promoted;
};

} // namespace

// lt-004 was the motivating case: max_turns with a green check came back STALLED
// because promotion keyed on an error string the sidecar no longer wrote, while a
// backend crash on an already-green workspace came back PASS. Every row here is a
// path execute_task_packet can take; the irreversible flag is crossed with all of
// them below.
TEST(finalize_run_decides_status_exit_wake_and_promotion_in_one_place) {
    const FinalizeRow rows[] = {
        // Not started: nothing ran, so nothing can pass.
        {"", false, false, Check::None, "error", kExitError, false},
        {"", false, false, Check::Green, "error", kExitError, false},
        // Timeouts are never promoted.
        {"wall_clock", false, true, Check::None, "timeout", kExitTimeout, false},
        {"wall_clock", false, true, Check::Green, "timeout", kExitTimeout, false},
        {"wall_clock", false, true, Check::Red, "timeout", kExitTimeout, false},
        {"timeout_awaiting_user", false, true, Check::Green, "timeout", kExitTimeout, false},
        // Completed: ok unless the check is red.
        {"ended", true, true, Check::None, "ok", kExitOk, false},
        {"ended", true, true, Check::Green, "ok", kExitOk, false},
        {"ended", true, true, Check::Red, "error", kExitError, false},
        {"plan_ready", false, true, Check::None, "ok", kExitOk, false},
        {"plan_ready", false, true, Check::Red, "error", kExitError, false},
        // Incomplete loop stops: a green check promotes, and says so.
        {"max_turns", false, true, Check::None, "stalled", kExitError, false},
        {"max_turns", false, true, Check::Green, "ok", kExitOk, true},
        {"max_turns", false, true, Check::Red, "stalled", kExitError, false},
        {"stalled", false, true, Check::None, "stalled", kExitError, false},
        {"stalled", false, true, Check::Green, "ok", kExitOk, true},
        {"stalled", false, true, Check::Red, "stalled", kExitError, false},
        {"ended", false, true, Check::None, "error", kExitError, false},
        {"ended", false, true, Check::Green, "ok", kExitOk, true},
        {"ended", false, true, Check::Red, "error", kExitError, false},
        // Crashes, cancels and the hang detector are never promoted.
        {"backend_error", false, true, Check::None, "error", kExitError, false},
        {"backend_error", false, true, Check::Green, "error", kExitError, false},
        {"cancelled", false, true, Check::Green, "error", kExitError, false},
        {"loop_exit", false, true, Check::Green, "error", kExitError, false},
        {"", false, true, Check::Green, "error", kExitError, false},
        {"stalled_no_turn", false, true, Check::None, "stalled", kExitError, false},
        {"stalled_no_turn", false, true, Check::Green, "stalled", kExitError, false},
    };
    for (const FinalizeRow& row : rows) {
        for (const bool irreversible : {false, true}) {
            RunFacts facts;
            facts.termination_reason = row.reason;
            facts.completed = row.completed;
            facts.started = row.started;
            facts.irreversible_unanswered = irreversible;
            facts.irreversible_detail = "rm -rf build";
            facts.timeout_s = 600.0;
            const Finalized f = finalize_run(facts, check_block(row.check));

            // An unanswered irreversible ask outranks every loop stop but not a
            // start failure or a timeout, and a check never answers it.
            const bool escalated = irreversible && row.started &&
                std::string(row.reason) != "wall_clock" &&
                std::string(row.reason) != "timeout_awaiting_user";
            const std::string want_status = escalated ? "error" : row.status;
            const int want_exit = escalated ? kExitError : row.exit_code;
            const bool want_promoted = escalated ? false : row.promoted;
            if (f.status != want_status || f.exit_code != want_exit ||
                f.promoted_by_check != want_promoted) {
                std::fprintf(stderr, "  row reason=%s completed=%d started=%d check=%d irr=%d -> %s/%d/%d\n",
                             row.reason, row.completed, row.started, static_cast<int>(row.check),
                             irreversible, f.status.c_str(), f.exit_code, f.promoted_by_check);
            }
            CHECK_EQ(f.status, want_status);
            CHECK_EQ(f.exit_code, want_exit);
            CHECK_EQ(f.promoted_by_check, want_promoted);
            CHECK_EQ(f.wake_kind, std::string(want_status == "ok" ? "done" : "stalled"));
            CHECK_EQ(f.error.empty(), want_status == "ok");
            if (escalated) {
                CHECK(f.error.find("irreversible") != std::string::npos);
                CHECK(f.error.find("rm -rf build") != std::string::npos);
            }
        }
    }
}

TEST(finalize_run_error_text_names_the_cause) {
    RunFacts facts;
    facts.timeout_s = 600.0;

    facts.termination_reason = "max_turns";
    CHECK_EQ(finalize_run(facts, check_block(Check::Red)).error,
             "agent did not complete (max_turns)");

    facts.termination_reason = "";
    CHECK_EQ(finalize_run(facts, check_block(Check::None)).error,
             "agent did not complete (no_run_end)");

    facts.termination_reason = "timeout_awaiting_user";
    CHECK_EQ(finalize_run(facts, check_block(Check::None)).error,
             "timeout awaiting user answer (600s)");

    facts.termination_reason = "ended";
    facts.completed = true;
    TestBlock red = check_block(Check::Red);
    red.exit_code = 7;
    CHECK_EQ(finalize_run(facts, red).error, "check failed (exit 7)");

    facts.started = false;
    facts.termination_reason = "";
    facts.completed = false;
    CHECK_EQ(finalize_run(facts, check_block(Check::Green)).error,
             "mission failed to start (check model_dir or settings)");
}

// A check that timed out or never ran is not a green check and not an ordinary red one:
// it can never promote, and the error names what happened.
TEST(finalize_run_never_promotes_a_timed_out_or_never_run_check) {
    RunFacts facts;
    facts.termination_reason = "max_turns";

    TestBlock timed_out;
    timed_out.ran = true;
    timed_out.exit_code = 0;  // whatever the code says, the deadline killed it
    timed_out.timed_out = true;
    timed_out.seconds = 300.2;
    Finalized f = finalize_run(facts, timed_out);
    CHECK_EQ(f.status, "stalled");
    CHECK(!f.promoted_by_check);

    facts.termination_reason = "ended";
    facts.completed = true;
    f = finalize_run(facts, timed_out);
    CHECK_EQ(f.status, "error");
    CHECK_EQ(f.error, "check timed out after 300s");

    TestBlock never;
    never.ran = true;
    never.exit_code = 127;
    never.could_not_run = true;
    f = finalize_run(facts, never);
    CHECK_EQ(f.status, "error");
    CHECK_EQ(f.error, "check could not run (exit 127)");
}

namespace {

std::filesystem::path check_scratch(const char* tag) {
    const auto dir = std::filesystem::temp_directory_path() /
        (std::string("test_worker_check_") + tag + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

} // namespace

// The corpus log whose primary locator a raw 2000-byte tail loses: the digest keeps it,
// triage names it, and the full capture is spooled because the digest dropped bytes.
TEST(run_check_digests_a_red_build_log_with_log_triage) {
    const char* root = std::getenv("LMP_REPO_ROOT");
    REQUIRE(root != nullptr);
    const std::string log =
        std::string(root) + "/tests/testdata/log_triage/logs/build_missing_semi_early.log";
    REQUIRE(std::filesystem::is_regular_file(log));

    const auto dir = check_scratch("triage");
    TaskPacket packet;
    packet.cwd = dir.string();
    packet.result_path = (dir / "result.json").string();
    packet.check_command = "cat '" + log + "'; exit 2";
    packet.check_timeout_s = 10.0;
    RunResult result;
    run_check(packet, result);

    CHECK_EQ(result.test.exit_code, 2);
    CHECK(!result.test.timed_out);
    CHECK(!result.test.could_not_run);
    CHECK(result.test.output_tail.size() <= 2000);
    CHECK(result.test.output_tail.find("config.cpp:4:21") != std::string::npos);
    REQUIRE(result.test.triage.has_value());
    bool located = false;
    for (const CheckDiagnostic& d : result.test.triage->primary) {
        if (d.path.find("config.cpp") != std::string::npos && d.line == 4) located = true;
    }
    CHECK(located);
    CHECK_EQ(result.test.output_path, (dir / "check.log").string());
    CHECK(std::filesystem::file_size(dir / "check.log") > 20000);
    std::filesystem::remove_all(dir);
}

// Past the 1 MB head the verdict line used to be gone from every artifact.
TEST(run_check_keeps_the_last_error_of_an_output_over_the_head_cap) {
    const auto dir = check_scratch("bigout");
    TaskPacket packet;
    packet.cwd = dir.string();
    packet.result_path = (dir / "result.json").string();
    packet.check_command =
        "i=0; while [ $i -lt 30000 ]; do echo \"noise line $i of the build output padding\"; "
        "i=$((i+1)); done; echo 'src/x.cpp:7:3: error: use of undeclared identifier boom'; exit 1";
    packet.check_timeout_s = 60.0;
    RunResult result;
    run_check(packet, result);

    CHECK_EQ(result.test.exit_code, 1);
    CHECK(result.test.output_tail.find("undeclared identifier boom") != std::string::npos);
    REQUIRE(!result.test.output_path.empty());
    std::ifstream in(result.test.output_path);
    const std::string spooled((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(spooled.find("bytes not captured") != std::string::npos);
    CHECK(spooled.find("undeclared identifier boom") != std::string::npos);
    std::filesystem::remove_all(dir);
}

TEST(run_check_names_a_timeout_and_a_command_that_never_ran) {
    const auto dir = check_scratch("taxonomy");
    TaskPacket packet;
    packet.cwd = dir.string();
    packet.result_path = (dir / "result.json").string();

    packet.check_command = "sleep 2";
    packet.check_timeout_s = 1.0;
    RunResult slow;
    run_check(packet, slow);
    CHECK(slow.test.timed_out);
    CHECK(!slow.test.could_not_run);
    CHECK(slow.test.output_tail.find("[timeout after") != std::string::npos);
    CHECK(describe_check_failure(slow.test).rfind("check timed out after ", 0) == 0);

    packet.check_command = "exit 127";
    packet.check_timeout_s = 5.0;
    RunResult never;
    run_check(packet, never);
    CHECK(never.test.could_not_run);
    CHECK(!never.test.timed_out);
    CHECK_EQ(describe_check_failure(never.test), "check could not run (exit 127)");

    // Green and short: no triage, no spool, and a stale check.log is not left behind.
    { std::ofstream((dir / "check.log").string()) << "stale\n"; }
    packet.check_command = "printf ok";
    RunResult green;
    run_check(packet, green);
    CHECK(!green.test.triage.has_value());
    CHECK(green.test.output_path.empty());
    CHECK(!std::filesystem::exists(dir / "check.log"));
    std::filesystem::remove_all(dir);
}

TEST(post_run_check_shares_the_in_loop_shell_clock) {
    TaskPacket packet;
    CHECK_EQ(packet.check_timeout_s, static_cast<double>(lmp::tools::kShellWallClockSeconds));
}

// on_ask: the launcher's flag, then the packet, then attachment. Never the wake URL.
TEST(resolve_on_ask_prefers_flag_then_packet_then_attachment) {
    CHECK(is_valid_on_ask("wait"));
    CHECK(is_valid_on_ask("continue"));
    CHECK(is_valid_on_ask("end"));
    CHECK(!is_valid_on_ask(""));
    CHECK(!is_valid_on_ask("ask"));
    CHECK_EQ(resolve_on_ask("end", "wait", true), "end");
    CHECK_EQ(resolve_on_ask("", "end", false), "end");
    CHECK_EQ(resolve_on_ask("", "", true), "wait");       // detached, or a --jsonl reader
    CHECK_EQ(resolve_on_ask("", "", false), "continue");  // plain attached: nobody can answer
}

TEST(finalize_run_ends_a_question_nobody_can_answer_as_needs_input) {
    RunFacts facts;
    facts.termination_reason = "awaiting_user";
    facts.needs_input = true;
    facts.pending_question = "Which config file should I edit?";
    for (const Check c : {Check::None, Check::Green, Check::Red}) {
        const Finalized f = finalize_run(facts, check_block(c));
        CHECK_EQ(f.status, "needs_input");
        CHECK_EQ(f.exit_code, kExitNeedsInput);
        CHECK_EQ(f.wake_kind, "needs_input");
        CHECK(!f.promoted_by_check);
        CHECK_EQ(f.error, "needs input: Which config file should I edit?");
    }
    // The run's own clock still wins: a timeout is a timeout.
    facts.termination_reason = "wall_clock";
    CHECK_EQ(finalize_run(facts, check_block(Check::None)).status, "timeout");
}

TEST(load_packet_parses_and_validates_on_ask) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_worker_on_ask_" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "cwd");
    std::filesystem::create_directories(dir / "model");
    const auto write = [&](const nlohmann::json& extra) {
        nlohmann::json j = {{"id", "oa"}, {"cwd", (dir / "cwd").string()},
                            {"model_dir", (dir / "model").string()}, {"prompt", "x"}};
        j.update(extra);
        std::ofstream((dir / "task.json").string()) << j.dump();
    };
    std::string error;
    write(nlohmann::json::object());
    auto none = load_packet((dir / "task.json").string(), error);
    REQUIRE(none.has_value());
    CHECK(none->on_ask.empty());
    write({{"on_ask", "end"}});
    auto end = load_packet((dir / "task.json").string(), error);
    REQUIRE(end.has_value());
    CHECK_EQ(end->on_ask, "end");
    write({{"on_ask", "sometimes"}});
    CHECK(!load_packet((dir / "task.json").string(), error).has_value());
    CHECK(error.find("on_ask") != std::string::npos);
    std::filesystem::remove_all(dir);
}

TEST(write_result_records_every_ask_and_who_answered) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_worker_asks_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "result.json").string();
    RunResult result;
    result.status = "needs_input";
    result.asks = {{"Use tabs?", "", "unattended"}, {"Which file?", "a,b", ""}};
    write_result(path, result);
    std::ifstream in(path);
    const nlohmann::json j = nlohmann::json::parse(in);
    REQUIRE(j.at("asks").is_array());
    REQUIRE(j.at("asks").size() == 2);
    CHECK_EQ(j["asks"][0]["answered_by"].get<std::string>(), "unattended");
    CHECK(j["asks"][1]["answered_by"].is_null());
    CHECK_EQ(j["asks"][1]["options"].get<std::string>(), "a,b");
    std::filesystem::remove_all(dir);
}

TEST(unattended_reply_matches_the_eval_harness) {
    // scripts/agent_eval.py pins its copy against this header; this pins the text.
    CHECK(std::string(kUnattendedReply).rfind("(unattended run) No operator is available", 0) == 0);
}

TEST(write_result_records_termination_reason_and_promotion) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_worker_promotion_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "result.json").string();

    RunResult result;
    result.task_id = "promo";
    result.status = "ok";
    result.termination_reason = "max_turns";
    result.promoted_by_check = true;
    write_result(path, result);

    std::ifstream in(path);
    const nlohmann::json j = nlohmann::json::parse(in);
    CHECK_EQ(j.at("termination_reason").get<std::string>(), "max_turns");
    CHECK(j.at("promoted_by_check").get<bool>());
    std::filesystem::remove_all(dir);
}

TEST(load_packet_parses_max_iterations) {
    std::string error;
    std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "test_worker_max_iterations";
    std::filesystem::create_directories(tmp_dir);
    std::filesystem::create_directories(tmp_dir / "cwd");
    std::filesystem::create_directories(tmp_dir / "model");

    {
        nlohmann::json j = {
            {"id", "m1"},
            {"cwd", (tmp_dir / "cwd").string()},
            {"model_dir", (tmp_dir / "model").string()},
            {"prompt", "do the thing"},
            {"max_iterations", 45}
        };
        std::ofstream((tmp_dir / "task.json").string()) << j.dump();
    }
    auto packet = load_packet((tmp_dir / "task.json").string(), error);
    CHECK(packet.has_value());
    CHECK_EQ(error, "");
    CHECK_EQ(packet->max_iterations, 45);

    {
        nlohmann::json j = {
            {"id", "m2"},
            {"cwd", (tmp_dir / "cwd").string()},
            {"model_dir", (tmp_dir / "model").string()},
            {"prompt", "do the thing"},
            {"max_iterations", 0}
        };
        std::ofstream((tmp_dir / "task.json").string()) << j.dump();
    }
    CHECK(!load_packet((tmp_dir / "task.json").string(), error).has_value());
    CHECK(error.find("max_iterations") != std::string::npos);

    std::filesystem::remove_all(tmp_dir);
}

TEST(busy_daemon_is_not_mistaken_for_absent_worker) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_busy_daemon_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "worker.sock").string();
    int listener = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(listener >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    CHECK(path.length() < sizeof(addr.sun_path));
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    CHECK_EQ(::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    CHECK_EQ(::listen(listener, 1), 0);
    // A serial daemon cannot answer its next ping until the current task ends.
    // The kernel still accepts the connection into its backlog.
    CHECK(is_daemon_alive(path));
    CHECK(std::filesystem::exists(path));
    ::close(listener);
    std::filesystem::remove_all(dir);
}

TEST(daemon_listener_binds_socket_with_0600_mode_and_private_parent) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("test_daemon_perms_" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    DaemonConfig cfg;
    cfg.socket_path = (dir / "sub" / "worker.sock").string();
    cfg.pid_path = (dir / "sub" / "worker.pid").string();
    cfg.idle_timeout_s = 1.0;

    CHECK(!is_daemon_alive(cfg.socket_path));
    DaemonListener listener(cfg);
    REQUIRE(listener.start());

    struct stat pst{};
    REQUIRE(::stat((dir / "sub").c_str(), &pst) == 0);
    CHECK_EQ(pst.st_mode & 0777, mode_t{0700});

    struct stat sst{};
    REQUIRE(::stat(cfg.socket_path.c_str(), &sst) == 0);
    CHECK_EQ(sst.st_mode & 0777, mode_t{0600});

    // Start a tiny client thread that connects so accept_client() succeeds on peer UID match.
    std::thread client([sock_path = cfg.socket_path] {
        int cfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (cfd < 0) return;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            const char* ping = "{\"method\":\"ping\"}\n";
            (void)::write(cfd, ping, std::strlen(ping));
        }
        ::close(cfd);
    });
    const int accepted = listener.accept_client();
    CHECK(accepted >= 0);
    if (accepted >= 0) ::close(accepted);
    client.join();
    listener.stop();
    std::filesystem::remove_all(dir);
}

TEST(run_check_is_sandboxed_to_workspace) {
    const auto dir = check_scratch("sandbox");
    const auto outside = std::filesystem::temp_directory_path() /
        ("test_worker_outside_" + std::to_string(::getpid()) + ".txt");
    std::filesystem::remove(outside);

    TaskPacket packet;
    packet.cwd = dir.string();
    packet.result_path = (dir / "result.json").string();
    packet.check_command = "echo pwn > '" + outside.string() + "'";
    packet.check_timeout_s = 10.0;
    RunResult result;
    run_check(packet, result);

    CHECK(result.test.ran);
    CHECK(result.test.exit_code != 0);
    CHECK(!std::filesystem::exists(outside));
    std::filesystem::remove(outside);
    std::filesystem::remove_all(dir);
}

TEST(load_packet_extracts_do_not_touch_scope_from_brief) {
    const auto dir = check_scratch("scope");
    const auto model = dir / "fake_model";
    std::filesystem::create_directories(model);
    const auto task = dir / "task.json";
    {
        std::ofstream f(task);
        f << R"({
            "id": "scope-test",
            "cwd": ")" << dir.string() << R"(",
            "model_dir": ")" << model.string() << R"(",
            "allowed_write_paths": ["src/app"],
            "prompt": "Fix bug.\nDO NOT TOUCH: src/security/blast_radius.hpp, CMakeLists.txt\n- docs/spec.md\n"
        })";
    }
    std::string err;
    const auto packet = load_packet(task.string(), err);
    REQUIRE(packet.has_value());
    CHECK_EQ(packet->allowed_write_paths.size(), std::size_t{1});
    CHECK_EQ(packet->allowed_write_paths[0], std::string("src/app"));
    CHECK(std::find(packet->denied_write_paths.begin(), packet->denied_write_paths.end(),
                    "src/security/blast_radius.hpp") != packet->denied_write_paths.end());
    CHECK(std::find(packet->denied_write_paths.begin(), packet->denied_write_paths.end(),
                    "CMakeLists.txt") != packet->denied_write_paths.end());
    CHECK(std::find(packet->denied_write_paths.begin(), packet->denied_write_paths.end(),
                    "docs/spec.md") != packet->denied_write_paths.end());

    const std::string start_msg = build_start_message(*packet);
    CHECK(start_msg.find("allowed_write_paths") != std::string::npos);
    CHECK(start_msg.find("src/security/blast_radius.hpp") != std::string::npos);
    std::filesystem::remove_all(dir);
}
