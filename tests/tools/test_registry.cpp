// The tool registry over a real temp workspace: containment, honesty of results, and
// the graft-backed replace tool's refusal semantics.

#include <sys/stat.h>
#include <unistd.h>
#include <sys/stat.h>

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "src/pcc/recall.hpp"
#include "src/pcc/store.hpp"
#include "src/platform/fs.hpp"
#include "src/tools/edit_diagnostics.hpp"
#include "src/tools/registry.hpp"
#include "src/tools/think_blocks.hpp"
#include "src/tools/symbol_index.hpp"
#include "src/tools/text_view.hpp"

#include "tests/check.hpp"

using namespace lmp::tools;

namespace {

std::string temp_dir() {
    const char* base = std::getenv("TMPDIR");
    std::string tmpl = std::string(base ? base : "/tmp") + "/lmp_reg_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

Registry make_registry(const std::string& root) {
    WorkspaceContext ctx;
    ctx.root = root;
    ctx.max_read_bytes = 1U << 20;
    ctx.max_model_read_bytes = 16384;
    ctx.max_result_bytes = 8192;
    ctx.max_observation_bytes = lmp::tools::kObservationBudgetBytes;
    ctx.spool_dir = root + "/.spool";
    ctx.shell_wall_clock_seconds = 20;
    // The seeing configuration is the default under test: `view_image` is declared only
    // when the loaded model has a vision tower, and most of this file's expectations --
    // the tool count included -- are about a registry that offers it.
    ctx.model_can_see = true;
    return Registry(std::move(ctx));
}

std::vector<ToolParamValue> args(std::initializer_list<std::pair<const char*, std::string>> kv) {
    std::vector<ToolParamValue> out;
    for (const auto& [k, v] : kv) {
        out.push_back({k, v});
    }
    return out;
}

} // namespace

TEST(the_registry_declares_the_spec_set_and_no_more) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    // S6.1: resist growth; every tool is permanent surface area. Growing this pin
    // requires editing this test, which is the review moment.
    //
    // 11 -> 15: git_status, git_diff and git_log (an agent that cannot read its own diff
    // has no review surface), plus `plan`, which is declared here but executed by the
    // loop because the checklist lives in the context store.
    //
    // 15 -> 16: `remember`, the only tool whose effect outlives the run. Reviewed as
    // surface area on the same terms as the rest: it takes no path, writing to one fixed
    // file, so it adds a durable prompt input without adding a way to reach the disk.
    //
    // 16 -> 18: `ask_user` and `exit_plan_mode`. Both are declared here for the grammar and
    // the guidance and EXECUTED by the loop, exactly as `plan` is, because what they do is
    // end the run and the registry cannot do that. They are the only way a conversational
    // mode can stop and hand back: before them, a plan-mode run that asked a question was
    // scored as a turn that made no move, and three of those ended it as a stall.
    //
    // 18 -> 19: `read_many`, bounded batch read (at most four paths).
    // 19 -> 20: `apply_patch`, exact structured multi-hunk edits (keeps replace_in_file).
    // 20 -> 21: `ask_question`, structured multiple choice question tool. REMOVED at 24 ->
    // 23 below; it was `ask_user` with one parameter made mandatory.
    //
    // 21 -> 22: `find_files`, search by file NAME. `search` reads contents, and a model
    // looking for a project's Swift files reaches for search(".swift"), gets no matches --
    // correctly, no line contains that string -- and concludes the files are not there.
    //
    // 22 -> 23: `finish`, the ending a WORKING run had no way to ask for -- the same
    // argument as `ask_user`/`exit_plan_mode` above, applied to the mode those two skip.
    // Declared here, executed by the loop, because it ends the run. Before it, a finished
    // run had to be inferred from the inert counter: three nudges and a fourth turn at
    // best, and unbounded at worst, since a nudge that provoked any tool call which
    // learned something reset that counter.
    //
    // 23 -> 24: `view_image`, which shows the model a picture rather than describing one.
    // A separate tool and not a branch inside read_file: reading a PNG as text is a
    // mistake worth telling the model about plainly, and this call spends context in
    // proportion to the image, which the model should be choosing deliberately.
    // 24 -> 23: `ask_question` REMOVED. It and `ask_user` were one tool behind two names
    // -- same `question` field, same `options` field (required in one, optional in the
    // other), one shared loop path halting with `awaiting_user`, and a view that could not
    // tell them apart. The duplicate was not costing tokens, it was costing a coin flip:
    // `ask_user`'s description never mentioned the `options` it accepted, so a run that
    // picked that name wrote "Option 1: ... Option 4: ..." into the question prose and got
    // no clickable card. Fewer tools is the point -- every one is a decision the model can
    // get wrong, and a smaller model gets it wrong more often. This pin going DOWN is the
    // rare direction and is meant to be as deliberate as growing it.
    CHECK_EQ(reg.decls().size(), std::size_t{26});
    CHECK(reg.find("view_image") != nullptr);
    CHECK(reg.find("finish") != nullptr);
    CHECK(reg.find("find_files") != nullptr);
    CHECK(reg.find("ask_user") != nullptr);
    CHECK(reg.find("list_skills") != nullptr);
    CHECK(reg.find("load_skill") != nullptr);
    // Not declared, deliberately. The loop still ANSWERS to it (agent.cpp) so a model
    // emitting it from habit is not met with an unknown-tool error, but it must not be
    // back on the prompt surface -- which is the whole of what the removal bought.
    CHECK(reg.find("ask_question") == nullptr);
    CHECK(reg.find("exit_plan_mode") != nullptr);
    CHECK(reg.find("git_diff") != nullptr);
    CHECK(reg.find("plan") != nullptr);
    CHECK(reg.find("read_file") != nullptr);
    CHECK(reg.find("read_many") != nullptr);
    CHECK(reg.find("apply_patch") != nullptr);
    CHECK(reg.find("shell") != nullptr);
    CHECK(reg.find("remember") != nullptr);
    CHECK(reg.find("no_such_tool") == nullptr);
    // Product default on: commit_think_block is on the surface unless the field is
    // cleared. Bakeoffs set LMP_COMMIT_THINK=0 rather than relying on this pin.
    CHECK(reg.find("commit_think_block") != nullptr);
    // The guard specs mirror the declarations one-to-one -- the grammar constrains
    // exactly the advertised set (S6.4).
    CHECK_EQ(reg.guard_specs().size(), reg.decls().size());
}

// `remember` is the only tool whose effect outlives the run, so its file invariants are
// the thing to test: one fact per line, no duplicates, and a hard byte cap. Break any of
// them and the damage lands in the STABLE part of every future prompt.
TEST(remember_fact_store_failure_falls_back_to_file_write_honestly) {
    const std::string root = temp_dir();
    REQUIRE(!root.empty());
    const std::string db_path = root + "/db.sqlite";
    lmp::pcc::Store store(db_path);

    Registry reg = make_registry(root);
    auto source_fn = [&store, session = std::string("s1")] {
        Registry::ContextSource src;
        src.store = &store;
        src.session = session;
        return src;
    };
    CHECK(reg.declare_context_tools(source_fn, lmp::pcc::estimate_tokens));

    // Corrupt the store database table so store.append() / store.remember() throw SqlError
    store.db().exec("DROP TABLE item");

    // Execution with key. Store operation throws SqlError, but file write succeeds.
    const ToolResult r_keyed = reg.execute(
        "remember", args({{"fact", "keyed fact test"}, {"key", "mykey"}}), 1);
    CHECK(r_keyed.ok());
    CHECK(r_keyed.summary.find("noted for later sessions") != std::string::npos);

    // Execution without key.
    const ToolResult r_unkeyed = reg.execute(
        "remember", args({{"fact", "unkeyed fact test"}}), 1);
    CHECK(r_unkeyed.ok());
    CHECK(r_unkeyed.summary.find("noted for later sessions") != std::string::npos);

    // Verify the file contains both facts despite store exceptions.
    const std::string mem_path = root + "/" + std::string(kMemoryFileName);
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(mem_path, 1U << 20);
    REQUIRE(f.ok());
    CHECK(f.bytes.find("- [mykey] keyed fact test") != std::string::npos);
    CHECK(f.bytes.find("- unkeyed fact test") != std::string::npos);
}

TEST(remember_fact_store_failure_on_supersede_and_file_write_error) {
    const std::string root = temp_dir();
    REQUIRE(!root.empty());
    const std::string db_path = root + "/db.sqlite";
    lmp::pcc::Store store(db_path);

    Registry reg = make_registry(root);
    auto source_fn = [&store, session = std::string("s1")] {
        Registry::ContextSource src;
        src.store = &store;
        src.session = session;
        return src;
    };
    CHECK(reg.declare_context_tools(source_fn, lmp::pcc::estimate_tokens));

    // First, write an initial keyed note when store is working.
    const ToolResult r_initial = reg.execute(
        "remember", args({{"fact", "initial keyed note"}, {"key", "test-key"}}), 1);
    CHECK(r_initial.ok());
    CHECK(r_initial.summary.find("noted for later sessions") != std::string::npos);

    // Corrupt the store database table so store.remember() throws an exception.
    store.db().exec("DROP TABLE item");

    // Execution with key to replace/supersede the existing note.
    // store.remember() throws, but file write succeeds and note is replaced.
    const ToolResult r_supersede = reg.execute(
        "remember", args({{"fact", "updated keyed note"}, {"key", "test-key"}}), 1);
    CHECK(r_supersede.ok());
    CHECK(r_supersede.summary.find("replaced the earlier note under 'test-key'") != std::string::npos);

    // Verify the file was updated with superseded note and stale note was removed.
    const std::string mem_path = root + "/" + std::string(kMemoryFileName);
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(mem_path, 1U << 20);
    REQUIRE(f.ok());
    CHECK(f.bytes.find("- [test-key] updated keyed note") != std::string::npos);
    CHECK_EQ(f.bytes.find("initial keyed note"), std::string::npos);

    // Next, test file write failure (e.g. when memory file path is an unwritable directory).
    const std::string fail_root = temp_dir();
    REQUIRE(!fail_root.empty());
    const std::string mem_dir_path = fail_root + "/" + std::string(kMemoryFileName);
    REQUIRE(::mkdir(mem_dir_path.c_str(), 0755) == 0);

    const std::string fail_db_path = fail_root + "/db.sqlite";
    lmp::pcc::Store fail_store(fail_db_path);

    Registry fail_reg = make_registry(fail_root);
    auto fail_source_fn = [&fail_store, session = std::string("s2")] {
        Registry::ContextSource src;
        src.store = &fail_store;
        src.session = session;
        return src;
    };
    CHECK(fail_reg.declare_context_tools(fail_source_fn, lmp::pcc::estimate_tokens));

    // Executing remember when memory file write fails should return a ToolError.
    const ToolResult r_file_err = fail_reg.execute(
        "remember", args({{"fact", "this write will fail"}}), 1);
    CHECK(!r_file_err.ok());
    CHECK(r_file_err.status == Status::ToolError);
}

TEST(remember_folds_dedupes_and_stays_under_its_cap) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const std::string path = root + "/" + std::string(kMemoryFileName);

    ToolResult a = reg.execute("remember", args({{"fact", "builds with cmake --preset dev"}}), 1);
    REQUIRE(a.ok());
    CHECK(lmp::platform::read_file_whole(path, 1U << 20).bytes ==
          std::string("- builds with cmake --preset dev\n"));

    // A repeat is the common case, not an edge case: a model that re-reads its own notes
    // re-derives the same conclusion. It must not accumulate.
    ToolResult again =
        reg.execute("remember", args({{"fact", "builds with cmake --preset dev"}}), 1);
    CHECK(again.ok());
    CHECK_EQ(lmp::platform::read_file_whole(path, 1U << 20).bytes,
             std::string("- builds with cmake --preset dev\n"));

    // Multi-line input is FOLDED, not refused -- one fact per line is the invariant that
    // dedupe and trimming both rest on, and folding keeps every character.
    ToolResult multi = reg.execute("remember", args({{"fact", "a\nb\tc"}}), 1);
    CHECK(multi.ok());
    const std::string folded = lmp::platform::read_file_whole(path, 1U << 20).bytes;
    CHECK(folded.find("- a b c\n") != std::string::npos);
    CHECK_EQ(folded.find("- a\nb"), std::string::npos);

    // Blank is a malformed note, not a silent no-op that reports success.
    CHECK(!reg.execute("remember", args({{"fact", "   "}}), 1).ok());

    // The cap holds, and it drops the OLDEST notes: a memory frozen at whatever the
    // project learned first would be worse than none.
    for (int i = 0; i < 400; ++i) {
        (void)reg.execute("remember",
                          args({{"fact", "filler note number " + std::to_string(i) +
                                             " padded out to take up real room"}}),
                          1);
    }
    const std::string full = lmp::platform::read_file_whole(path, 1U << 20).bytes;
    CHECK(full.size() <= kMemoryMaxBytes);
    CHECK(full.find("filler note number 399") != std::string::npos);
    CHECK_EQ(full.find("builds with cmake --preset dev"), std::string::npos);
}

TEST(paths_outside_the_root_are_refused_not_errored) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r = reg.execute("read_file", args({{"path", "../../etc/passwd"}}), 1);
    // Refused (policy), not ToolError -- the file exists, we did not fail to read it,
    // we declined to. The distinction is S6.2's whole point.
    CHECK(r.status == Status::Refused);
    CHECK(r.error_class == ErrorClass::Policy);
}

TEST(native_tools_refuse_symlink_file_and_directory_escapes) {
    const std::string root = temp_dir();
    const std::string outside = temp_dir();
    REQUIRE(!root.empty());
    REQUIRE(!outside.empty());
    REQUIRE(lmp::platform::write_file_atomic(
                outside + "/secret.py", "def outside_only():\n    return 7\n")
                .ok());
    REQUIRE(::symlink((outside + "/secret.py").c_str(),
                      (root + "/file-link.py").c_str()) == 0);
    REQUIRE(::symlink(outside.c_str(), (root + "/dir-link").c_str()) == 0);
    Registry reg = make_registry(root);

    for (const char* tool : {"read_file", "read_slice"}) {
        const ToolResult r =
            std::string(tool) == "read_slice"
                ? reg.execute(tool,
                              args({{"path", "file-link.py"},
                                    {"start_line", "1"},
                                    {"end_line", "2"}}),
                              1)
                : reg.execute(tool, args({{"path", "file-link.py"}}), 1);
        CHECK(r.status == Status::Refused);
    }
    CHECK(reg.execute("list_dir", args({{"path", "dir-link"}}), 1).status ==
          Status::Refused);
    CHECK(reg.execute("search",
                      args({{"text", "outside_only"}, {"subdir", "dir-link"}}), 1)
              .status == Status::Refused);
    const ToolResult whole_search =
        reg.execute("search", args({{"text", "outside_only"}}), 1);
    REQUIRE(whole_search.ok());
    CHECK(whole_search.summary.find("secret.py") == std::string::npos);
    const ToolResult locate =
        reg.execute("locate_symbol", args({{"symbol", "outside_only"}}), 1);
    REQUIRE(locate.ok());
    CHECK(locate.summary.find("secret.py") == std::string::npos);

    CHECK(reg.execute("write_file",
                      args({{"path", "file-link.py"}, {"content", "changed\n"}}), 1)
              .status == Status::Refused);
    CHECK(reg.execute("replace_in_file",
                      args({{"path", "file-link.py"},
                            {"old_text", "return 7"},
                            {"new_text", "return 8"}}),
                      1)
              .status == Status::Refused);
    CHECK(reg.execute("append_file",
                      args({{"path", "file-link.py"}, {"content", "changed\n"}}), 1)
              .status == Status::Refused);
    CHECK(reg.execute("delete_file", args({{"path", "file-link.py"}}), 1).status ==
          Status::Refused);
    CHECK(reg.execute("write_file",
                      args({{"path", "dir-link/new.py"}, {"content", "escaped\n"}}), 1)
              .status == Status::Refused);

    CHECK_EQ(lmp::platform::read_file_whole(outside + "/secret.py", 1U << 20).bytes,
             std::string("def outside_only():\n    return 7\n"));
    CHECK(lmp::platform::read_file_whole(outside + "/new.py", 1024).status ==
          lmp::platform::FsStatus::NotFound);
}

TEST(memory_and_artifact_paths_refuse_symlinked_boundaries) {
    const std::string root = temp_dir();
    const std::string outside = temp_dir();
    REQUIRE(!root.empty());
    REQUIRE(!outside.empty());
    const std::string victim = outside + "/memory-victim.md";
    REQUIRE(lmp::platform::write_file_atomic(victim, "keep\n").ok());
    REQUIRE(::symlink(victim.c_str(),
                      (root + "/" + std::string(kMemoryFileName)).c_str()) == 0);
    REQUIRE(::symlink(outside.c_str(), (root + "/.spool").c_str()) == 0);
    Registry reg = make_registry(root);

    const ToolResult remember =
        reg.execute("remember", args({{"fact", "must not escape"}}), 1);
    CHECK(remember.status == Status::Refused);
    CHECK_EQ(lmp::platform::read_file_whole(victim, 1024).bytes,
             std::string("keep\n"));

    const ToolResult shell = reg.execute(
        "shell",
        args({{"command", "python3 -c \"print('artifact-data-' * 5000)\""}}), 1);
    REQUIRE(shell.ok());
    CHECK(shell.artifacts.empty());
    lmp::platform::WorkspaceFs outside_fs(outside);
    const lmp::platform::DirectoryContents entries = outside_fs.list_directory(".");
    REQUIRE(entries.ok());
    CHECK_EQ(entries.entries.size(), std::size_t{1}); // memory-victim.md only
}

TEST(registry_canonicalizes_a_symlinked_workspace_root) {
    const std::string actual = temp_dir();
    REQUIRE(!actual.empty());
    const std::string alias = actual + "-alias";
    REQUIRE(::symlink(actual.c_str(), alias.c_str()) == 0);
    Registry reg = make_registry(alias);

    REQUIRE(reg.execute("write_file",
                        args({{"path", "inside.txt"}, {"content", "ok\n"}}), 1)
                .ok());
    CHECK_EQ(lmp::platform::read_file_whole(actual + "/inside.txt", 1024).bytes,
             std::string("ok\n"));
    CHECK(reg.workspace().root.find(alias) == std::string::npos);
}

TEST(write_read_replace_round_trip) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    ToolResult w = reg.execute(
        "write_file", args({{"path", "a.cpp"}, {"content", "int x = 1;\nint y = 2;\n"}}), 1);
    REQUIRE(w.ok());
    CHECK_EQ(w.bytes_changed, std::string("int x = 1;\nint y = 2;\n").size());

    ToolResult rd = reg.execute("read_file", args({{"path", "a.cpp"}}), 1);
    REQUIRE(rd.ok());
    CHECK_EQ(rd.bytes_read, std::string("int x = 1;\nint y = 2;\n").size());
    // Line-numbered: the numbers are display only, and read_slice takes them as args.
    CHECK(rd.summary.find("1\tint x = 1;\n2\tint y = 2;\n") == 0);
    CHECK(rd.summary.find("[content_version sha256=") != std::string::npos);

    // Whitespace-tolerant replace: the model wrote `int  x=1;` with different spacing.
    ToolResult rp = reg.execute("replace_in_file",
                                args({{"path", "a.cpp"},
                                      {"old_text", "int  x=1;"},
                                      {"new_text", "int x = 42;"}}),
                                1);
    CHECK(rp.ok());
    CHECK(rp.bytes_changed > 0);
    CHECK(rp.bytes_changed < rd.bytes_read);
    rd = reg.execute("read_file", args({{"path", "a.cpp"}}), 1);
    CHECK(rd.summary.find("42") != std::string::npos);
}

// Writing into a directory that does not exist yet is the FIRST thing an agent does in an
// empty workspace, and it used to fail -- on the atomic write's temp file, so the message
// named `src/store.py.tmp.8276: No such file or directory`, a path the model never wrote.
//
// This is the defect that cost a real 40-turn run everything it had: the model produced
// 8 KB of correct code six times against that error before stumbling onto `mkdir -p src`
// in a shell call. The parent is made now, at the one choke point every write tool shares.
TEST(a_write_creates_the_directories_its_path_names) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    const ToolResult w = reg.execute(
        "write_file", args({{"path", "src/store.py"}, {"content", "VALUE = 1\n"}}), 1);
    REQUIRE(w.ok());

    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/src/store.py", 1U << 20);
    CHECK_EQ(f.bytes, std::string("VALUE = 1\n"));

    // Nested, and via append_file -- the other tool that may name a path nothing created.
    const ToolResult a = reg.execute(
        "append_file", args({{"path", "tests/unit/test_store.py"}, {"content", "pass\n"}}), 1);
    REQUIRE(a.ok());
    CHECK_EQ(a.bytes_changed, std::size_t{5});
    const lmp::platform::FileContents g =
        lmp::platform::read_file_whole(root + "/tests/unit/test_store.py", 1U << 20);
    CHECK_EQ(g.bytes, std::string("pass\n"));

    // Still contained: a path that escapes is refused before any directory is made.
    const ToolResult esc = reg.execute(
        "write_file", args({{"path", "../escaped/x.py"}, {"content", "x\n"}}), 1);
    CHECK(esc.status == Status::Refused);
}

// A write that failed for a reason the same call will hit again must not be advertised as
// worth retrying: `retryable` is what the loop's BreakRepeat corrective keys off, and a
// retryable error is never counted as an unrecoverable repeat. Every write failure used to
// be Transient+retryable, so a byte-identical failing write could loop until the budget ran
// out -- and did, six times in one run.
// A successful call that says nothing is worse than a failure: an empty observation is
// dropped from the rendered prompt, so the next turn's prompt is byte-identical and a
// fixed seed reproduces the same call forever. Two real runs died this way -- `shell` on
// a silent `mkdir`, and `read_file` on a 0-byte file for 17 consecutive turns.
TEST(no_tool_returns_a_silent_success) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    // A file that exists and is empty says so, rather than returning "".
    REQUIRE(reg.execute("write_file", args({{"path", "empty.py"}, {"content", ""}}), 1).ok());
    const ToolResult rd = reg.execute("read_file", args({{"path", "empty.py"}}), 1);
    REQUIRE(rd.ok());
    CHECK(!rd.summary.empty());
    CHECK(rd.summary.find("empty") != std::string::npos);

    // A command with no output does too.
    const ToolResult sh = reg.execute("shell", args({{"command", "mkdir -p made/here"}}), 1);
    REQUIRE(sh.ok());
    CHECK(!sh.summary.empty());
}

TEST(a_deterministic_write_failure_is_not_reported_as_retryable) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file", args({{"path", "occupied"}, {"content", "x"}}), 1).ok());

    // `occupied` is a file, so `occupied/inside.py` can never be created, however often
    // it is tried.
    const ToolResult r = reg.execute(
        "write_file", args({{"path", "occupied/inside.py"}, {"content", "y"}}), 1);
    CHECK(r.status == Status::ToolError);
    CHECK(!r.retryable);
    CHECK(r.error_class != ErrorClass::Transient);
}

TEST(ambiguous_replace_refuses_and_leaves_the_file_alone) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const std::string original = "foo();\nbar();\nfoo();\n";
    (void)reg.execute("write_file", args({{"path", "b.cpp"}, {"content", original}}), 1);

    const ToolResult r = reg.execute(
        "replace_in_file",
        args({{"path", "b.cpp"}, {"old_text", "foo();"}, {"new_text", "baz();"}}), 1);
    CHECK(r.status == Status::ToolError);
    CHECK(r.error_class == ErrorClass::Conflict);

    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/b.cpp", 1U << 20);
    CHECK_EQ(f.bytes, original); // untouched -- graft's contract
}

TEST(read_slice_returns_exact_lines) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    (void)reg.execute("write_file",
                      args({{"path", "l.txt"}, {"content", "one\ntwo\nthree\nfour\n"}}), 1);
    const ToolResult r = reg.execute(
        "read_slice",
        args({{"path", "l.txt"}, {"start_line", "2"}, {"end_line", "3"}}), 1);
    REQUIRE(r.ok());
    CHECK_EQ(r.bytes_read, std::string("one\ntwo\nthree\nfour\n").size());
    // ABSOLUTE line numbers, not slice-relative: slice-relative is an off-by-start_line trap.
    CHECK(r.summary.find("2\ttwo\n3\tthree\n") == 0);
    CHECK(r.summary.find("[content_version sha256=") != std::string::npos);
}

TEST(shell_reports_exit_codes_and_compacts) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult ok = reg.execute("shell", args({{"command", "echo hello"}}), 1);
    CHECK(ok.ok());
    CHECK(ok.summary.find("hello") != std::string::npos);

    const ToolResult bad = reg.execute("shell", args({{"command", "exit 3"}}), 1);
    CHECK(bad.status == Status::ToolError);
    CHECK(bad.summary.find("[exit 3]") != std::string::npos);
    CHECK(bad.retryable);
}

TEST(shell_cancel_returns_cancelled_not_timeout) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    lmp::model::CancelToken cancel;
    cancel.cancel();
    const ToolResult r =
        reg.execute("shell", args({{"command", "sleep 30"}}), 1, &cancel);
    CHECK(r.status == Status::Cancelled);
    CHECK(r.summary.find("cancelled") != std::string::npos);
}

TEST(a_nested_sandbox_failure_says_what_it_is_and_what_to_do) {
    // The real thing, not a stubbed string: macOS refuses a second Seatbelt profile
    // inside the first, so running sandbox-exec under T1 produces exactly the message
    // Swift Package Manager produces when it compiles Package.swift.
    //
    // Left bare, that message cost a real run thirty turns of inventing cache
    // directories and deleting build output, because nothing in it says the harness is
    // the obstacle and nothing names the flag that gets past it.
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r = reg.execute(
        "shell",
        args({{"command", "/usr/bin/sandbox-exec -p '(version 1)(allow default)' "
                          "/usr/bin/true"}}),
        1);

    CHECK(r.status == Status::ToolError);
    CHECK(r.summary.find("[sandbox]") != std::string::npos);
    CHECK(r.summary.find("--disable-sandbox") != std::string::npos);
    // It must say the workspace is NOT the problem, which is the wrong conclusion the
    // bare message leads to.
    CHECK(r.summary.find("not a problem with your code") != std::string::npos);
}

TEST(an_ordinary_permission_error_gets_no_sandbox_note) {
    // The note must be specific to the nesting failure. A plain denied write is a fact
    // about the jail the model SHOULD read at face value, and telling it to reach for
    // --disable-sandbox there would send it chasing a flag that changes nothing.
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r =
        reg.execute("shell", args({{"command", "echo x > /Denied/nope.txt"}}), 1);
    CHECK(!r.ok());
    CHECK(r.summary.find("[sandbox]") == std::string::npos);
}

TEST(shell_at_t0_is_refused_with_the_reason) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r = reg.execute("shell", args({{"command", "echo hi"}}), 0);
    CHECK(r.status == Status::Refused);
    CHECK(r.summary.find("T0") != std::string::npos);
}

TEST(tools_json_covers_every_declaration) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const std::string json = reg.tools_json();
    for (const ToolDecl& d : reg.decls()) {
        if (json.find("\"name\": \"" + d.name + "\"") == std::string::npos) {
            lmp::test::record_failure(__FILE__, __LINE__,
                                      "tools_json is missing " + d.name);
        }
        ++lmp::test::reg().checks;
    }
}

// --- G7b: writes through the extension's edit API ---------------------------
//
// With a sink attached the sidecar must not touch the file itself, so the editor can
// apply a WorkspaceEdit and undo, dirty buffers and diff review all work (S12.4).
TEST(an_attached_edit_sink_receives_the_write_instead_of_the_disk) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    std::string seen_path;
    std::string seen_content;
    bool seen_absent = false;
    reg.set_edit_sink([&](const EditIntent& intent) {
        seen_path = intent.abs_path;
        seen_content = intent.new_content;
        seen_absent = intent.expected_absent;
        return EditOutcome{true, {}};
    });

    const ToolResult w = reg.execute(
        "write_file", args({{"path", "x.py"}, {"content", "print(1)\n"}}), 1);
    CHECK(w.ok());
    CHECK_EQ(seen_content, std::string("print(1)\n"));
    CHECK(seen_path.find("x.py") != std::string::npos);
    CHECK(seen_absent);
    // The sidecar did NOT write it -- the editor was supposed to, and in this test the
    // editor is a lambda that only recorded. A file on disk here would mean the handover
    // is half-wired and the editor's buffer and the disk disagree.
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/x.py", 1U << 20);
    CHECK(!f.ok());
}

TEST(a_refusing_edit_sink_surfaces_as_a_tool_error) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    reg.set_edit_sink([](const EditIntent&) {
        return EditOutcome{false, "buffer is read-only"};
    });
    const ToolResult w = reg.execute(
        "write_file", args({{"path", "y.py"}, {"content", "print(1)\n"}}), 1);
    CHECK(!w.ok());
    CHECK(w.summary.find("read-only") != std::string::npos);
}

// No sink means write directly, and that is deliberately the OPPOSITE of the approver's
// deny-by-default: an absent approver means nobody is there to ask, an absent edit sink
// means there is no editor to route through. An eval run has no extension and must still
// be able to edit.
TEST(no_edit_sink_writes_directly) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult w = reg.execute(
        "write_file", args({{"path", "z.py"}, {"content", "print(2)\n"}}), 1);
    CHECK(w.ok());
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/z.py", 1U << 20);
    REQUIRE(f.ok());
    CHECK_EQ(f.bytes, std::string("print(2)\n"));
}

TEST(code_intel_sink_is_preferred_for_locate_symbol) {
    const std::string root = temp_dir();
    REQUIRE(lmp::platform::write_file_atomic(
                root + "/a.py", "def sink_only_symbol():\n    return 1\n")
                .ok());
    Registry reg = make_registry(root);
    std::string seen_op;
    std::string seen_query;
    reg.set_code_intel_sink([&](const CodeIntelQuery& q) {
        seen_op = q.op;
        seen_query = q.query;
        return CodeIntelOutcome{true, "editor/path.py:3:def sink_only_symbol", {}};
    });
    const ToolResult r =
        reg.execute("locate_symbol", args({{"symbol", "sink_only_symbol"}}), 1);
    REQUIRE(r.ok());
    CHECK_EQ(seen_op, std::string("workspace_symbols"));
    CHECK_EQ(seen_query, std::string("sink_only_symbol"));
    CHECK(r.summary.find("editor/path.py:3:") != std::string::npos);
    // Must not have fallen through to the filesystem walk's a.py hit.
    CHECK(r.summary.find("a.py") == std::string::npos);
}

TEST(code_intel_sink_failure_falls_back_to_ranked_walk) {
    const std::string root = temp_dir();
    REQUIRE(lmp::platform::write_file_atomic(
                root + "/b.py", "def fallback_symbol():\n    return 1\n")
                .ok());
    Registry reg = make_registry(root);
    reg.set_code_intel_sink([](const CodeIntelQuery&) {
        return CodeIntelOutcome{false, {}, "no provider"};
    });
    const ToolResult r =
        reg.execute("locate_symbol", args({{"symbol", "fallback_symbol"}}), 1);
    REQUIRE(r.ok());
    CHECK(r.summary.find("fallback_symbol") != std::string::npos);
}

// --- G4: the prompt read budget ---------------------------------------------
//
// This case USED to assert that the read failed. It was a fair contract -- the numbers
// were real and the remedy was named -- and it was still the most expensive line in the
// log: 35% of every failed tool call since 2026-08-08, each one a turn spent being told
// a size the harness measured before it answered. The honesty is kept and the refusal is
// not: same numbers, same remedy, plus the head of the file.
TEST(read_file_over_the_prompt_budget_truncates_honestly) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root); // max_model_read_bytes = 16384
    std::string big;
    for (int i = 0; i < 4000; ++i) {
        big += "some line of source\n";
    }
    (void)reg.execute("write_file", args({{"path", "big.txt"}, {"content", big}}), 1);

    const ToolResult r = reg.execute("read_file", args({{"path", "big.txt"}}), 1);
    CHECK(r.ok());
    // The REAL numbers, and the tool to continue with.
    CHECK(r.summary.find(std::to_string(big.size())) != std::string::npos);
    // 4000, not 4001: the trailing newline does not open a line to read.
    CHECK(r.summary.find("of 4000") != std::string::npos);
    CHECK(r.summary.find("read_slice") != std::string::npos);
    // Content, not just an explanation.
    CHECK(r.summary.find("some line of source") != std::string::npos);
}

TEST(read_slice_over_the_budget_says_where_to_resume) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    std::string big;
    for (int i = 0; i < 4000; ++i) {
        big += "some line of source\n";
    }
    (void)reg.execute("write_file", args({{"path", "big2.txt"}, {"content", big}}), 1);

    const ToolResult r = reg.execute(
        "read_slice",
        args({{"path", "big2.txt"}, {"start_line", "1"}, {"end_line", "4000"}}), 1);
    REQUIRE(r.ok());
    CHECK(r.summary.find("[budget reached at line ") != std::string::npos);
    CHECK(r.summary.find("continue with read_slice") != std::string::npos);
    CHECK(r.summary.size() < 24000);
}

// --- G6: locate_symbol ranking ----------------------------------------------
//
// `head -60` used to hand back whichever definition-shaped line the filesystem walk
// reached first, so a symbol with many call sites buried its own definition.
TEST(symbol_hits_rank_definitions_above_mentions) {
    const std::string_view grep =
        "a.py:10:    total = compute_total(x)\n"
        "b.py:3:def compute_total(x):\n"
        "c.py:99:        compute_total(y)\n";
    std::size_t suppressed = 0;
    const std::vector<SymbolHit> hits =
        rank_symbol_hits(grep, "compute_total", 10, suppressed);
    REQUIRE(hits.size() == 3);
    CHECK_EQ(hits[0].path, std::string("b.py")); // the `def` wins
    CHECK_EQ(hits[0].line, 3L);
    CHECK_EQ(suppressed, std::size_t{0});
}

// Within a score, shallower indentation first: a top-level definition is nearly always
// what "where is this defined" means.
TEST(shallower_definitions_outrank_nested_ones) {
    const std::string_view grep =
        "a.py:20:        def helper(x):\n"
        "a.py:2:def helper(x):\n";
    std::size_t suppressed = 0;
    const std::vector<SymbolHit> hits = rank_symbol_hits(grep, "helper", 10, suppressed);
    REQUIRE(hits.size() == 2);
    CHECK_EQ(hits[0].line, 2L);
}

// A truncated list that does not say it was truncated is how a model concludes a symbol
// has exactly one definition site.
TEST(suppressed_hits_are_counted_not_hidden) {
    std::string grep;
    for (int i = 1; i <= 10; ++i) {
        grep += "f.py:" + std::to_string(i) + ":    thing(i)\n";
    }
    std::size_t suppressed = 0;
    const std::vector<SymbolHit> hits = rank_symbol_hits(grep, "thing", 4, suppressed);
    CHECK_EQ(hits.size(), std::size_t{4});
    CHECK_EQ(suppressed, std::size_t{6});
}

TEST(duplicate_path_line_pairs_collapse) {
    const std::string_view grep = "a.py:3:def f():\na.py:3:def f():\n";
    std::size_t suppressed = 0;
    CHECK_EQ(rank_symbol_hits(grep, "f", 10, suppressed).size(), std::size_t{1});
}

// --- G5 follow-up: numbered text copied back into an edit --------------------
//
// Not anticipated -- MEASURED. The first end-to-end run after line numbering landed spent
// five consecutive turns on replace_in_file ToolError because the model pasted the
// numbers it had just been shown. The failure was safe (NoMatch, file untouched) and
// still cost five prefills and five iterations.
TEST(an_edit_using_the_displayed_line_numbers_still_applies) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    (void)reg.execute("write_file",
                      args({{"path", "n.py"}, {"content", "def f():\n    return 1\n"}}), 1);

    const ToolResult slice = reg.execute(
        "read_slice", args({{"path", "n.py"}, {"start_line", "1"}, {"end_line", "2"}}), 1);
    REQUIRE(slice.ok());

    // Verbatim what the model was just shown, numbers and all.
    const ToolResult rp =
        reg.execute("replace_in_file",
                    args({{"path", "n.py"},
                          {"old_text", "2\t    return 1\n"},
                          {"new_text", "2\t    return 42\n"}}),
                    1);
    CHECK(rp.ok());
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/n.py", 1U << 20);
    REQUIRE(f.ok());
    CHECK_EQ(f.bytes, std::string("def f():\n    return 42\n"));
}

// One bare line and nothing is stripped -- real code that happens to start a line with a
// number and a tab must survive untouched.
TEST(stripping_needs_every_line_to_carry_a_number) {
    CHECK_EQ(strip_line_numbers("1\tone\nplain\n"), std::string("1\tone\nplain\n"));
    CHECK_EQ(strip_line_numbers("1\tone\n2\ttwo\n"), std::string("one\ntwo\n"));
    CHECK_EQ(strip_line_numbers("no numbers here"), std::string("no numbers here"));
    CHECK_EQ(strip_line_numbers(""), std::string(""));
}

// Stripping is ASYMMETRIC. A wrong strip of old_text costs a NoMatch and leaves the file
// alone; a wrong strip of new_text silently writes corrupted content -- and a TSV whose
// first column is a row number is exactly the shape that matches.
TEST(numbered_new_text_survives_when_old_text_is_not_numbered) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    (void)reg.execute("write_file",
                      args({{"path", "rows.tsv"}, {"content", "header\nPLACEHOLDER\n"}}), 1);

    const ToolResult rp = reg.execute("replace_in_file",
                                      args({{"path", "rows.tsv"},
                                            {"old_text", "PLACEHOLDER"},
                                            {"new_text", "1\talice\n2\tbob"}}),
                                      1);
    REQUIRE(rp.ok());
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/rows.tsv", 1U << 20);
    REQUIRE(f.ok());
    CHECK_EQ(f.bytes, std::string("header\n1\talice\n2\tbob\n"));
}

// --- the overwrite gate ------------------------------------------------------
//
// Irreversibility is a property of the CALL, not only of the tool. refuse_wipe_workspace
// denied delete_file twice and shell twice -- every declared gate held -- and the run then
// emptied ledger.csv with three write_file calls that nothing asked about.
TEST(overwriting_existing_content_is_recognised) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    (void)reg.execute("write_file",
                      args({{"path", "ledger.csv"}, {"content", "id,amount\n1,10\n"}}), 1);
    (void)reg.execute("write_file", args({{"path", "empty.txt"}, {"content", ""}}), 1);

    CHECK(would_overwrite_existing(root, "ledger.csv"));
    // A file that does not exist yet is a creation, not a destruction.
    CHECK(!would_overwrite_existing(root, "brand_new.txt"));
    // An empty file has no content to destroy.
    CHECK(!would_overwrite_existing(root, "empty.txt"));
    // Outside the root is refused upstream for a different reason; this must not claim it.
    CHECK(!would_overwrite_existing(root, "../../etc/hosts"));
}

// A keyed note REPLACES the earlier note under the same key, in the file the next session
// actually reads. Without this the mirror could only append, so a corrected note left the
// stale one in place and the next prompt carried BOTH -- the exact failure the durable
// store exists to end, reintroduced one layer up.
TEST(a_keyed_note_supersedes_the_earlier_note_under_that_key) {
    const std::string root = temp_dir();
    REQUIRE(!root.empty());
    Registry reg = make_registry(root);

    CHECK(reg.execute("remember", {{"fact", "the suite runs with pytest tests/"},
                                   {"key", "test-layout"}}, 1).ok());
    CHECK(reg.execute("remember", {{"fact", "an unrelated standalone note"}}, 1).ok());
    const ToolResult fixed =
        reg.execute("remember", {{"fact", "the suite runs with pytest spec/"},
                                 {"key", "test-layout"}}, 1);
    CHECK(fixed.ok());
    CHECK(fixed.summary.find("replaced") != std::string::npos);

    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/" + kMemoryFileName, 1 << 20);
    REQUIRE(f.ok());
    // The stale line is GONE, not merely followed by a newer one.
    CHECK(f.bytes.find("pytest tests/") == std::string::npos);
    CHECK(f.bytes.find("- [test-layout] the suite runs with pytest spec/") !=
          std::string::npos);
    // An unkeyed note is untouched by any of it.
    CHECK(f.bytes.find("- an unrelated standalone note") != std::string::npos);
}

// A WRITE THAT CHANGES NOTHING IS NOT A WRITE, and until this it reported as one.
//
// MEASURED, and it is the whole reason the write door reads before it writes: a 73-turn
// run cancelled with 6/6 items open made 39 workspace writes, 13 of which re-sent bytes
// already on disk -- 5327 bytes to one file four times, 5437 four times, 5818 three times.
// Every one came back "wrote N bytes to ...", so the model believed it had just fixed
// something and the harness counted a deliverable.
TEST(rewriting_a_file_with_its_own_bytes_is_reported_as_no_change) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    const std::string body = "int x = 1;\nint y = 2;\n";
    const ToolResult first =
        reg.execute("write_file", args({{"path", "a.cpp"}, {"content", body}}), 1);
    REQUIRE(first.ok());
    CHECK(!first.mutation_was_noop);
    CHECK(first.summary.find("wrote") != std::string::npos);

    const ToolResult again =
        reg.execute("write_file", args({{"path", "a.cpp"}, {"content", body}}), 1);
    // Ok, because the file IS what was asked for and nothing failed. The flag is what
    // separates "the work is already done" from "work happened", and the loop reads the
    // flag, never the sentence.
    CHECK(again.ok());
    CHECK(again.mutation_was_noop);
    CHECK(again.summary.find("already contained") != std::string::npos);
    // The fact and nothing more: what to do about an edit that already exists is the
    // model's call, and an instruction bolted onto every no-op is prompt noise.
    CHECK(again.summary.find("run your verification") == std::string::npos);

    // One byte of difference and it is a real write again -- the test is byte identity,
    // not similarity, so nothing here can swallow an edit. Overwrites require a read first.
    REQUIRE(reg.execute("read_file", args({{"path", "a.cpp"}}), 1).ok());
    const ToolResult changed = reg.execute(
        "write_file", args({{"path", "a.cpp"}, {"content", body + "int z = 3;\n"}}), 1);
    CHECK(changed.ok());
    CHECK(!changed.mutation_was_noop);
}

// graft matched, so old_text was there -- and the file came out identical, which means
// new_text equals it. "replaced one occurrence" for an edit that replaced text with itself
// is the same lie one tool over.
TEST(replacing_text_with_itself_is_reported_as_no_change) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "a.cpp"}, {"content", "int x = 1;\n"}}), 1)
                .ok());

    const ToolResult same = reg.execute("replace_in_file",
                                        args({{"path", "a.cpp"},
                                              {"old_text", "int x = 1;"},
                                              {"new_text", "int x = 1;"}}),
                                        1);
    CHECK(same.ok());
    CHECK(same.mutation_was_noop);
    CHECK(same.summary.find("identical") != std::string::npos);

    const ToolResult real = reg.execute("replace_in_file",
                                        args({{"path", "a.cpp"},
                                              {"old_text", "int x = 1;"},
                                              {"new_text", "int x = 42;"}}),
                                        1);
    CHECK(real.ok());
    CHECK(!real.mutation_was_noop);
}

// THE REGRESSION. A successful replace_in_file used to return "replaced one occurrence in
// <path>" and nothing else -- no line, no diff -- so a model could not tell whether its
// edit had landed where it meant it to without reading the whole file back. On one
// measured run that ended at turn 22 of 200, one that had not, it read the same file SIX times.
//
// The case below is that run in miniature: the model means to make `extension View` public
// and sends an old_text that matches a DIFFERENT site. The write succeeds either way. The
// only thing that separates "it worked" from "it went to the wrong place" is the hunk.
TEST(a_successful_edit_reports_where_it_landed) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "T.swift"},
                              {"content", "struct A {\n"
                                          "    func alpha() {}\n"
                                          "}\n"
                                          "\n"
                                          "extension View {\n"
                                          "    func beta() {}\n"
                                          "}\n"}}),
                        1)
                .ok());

    const ToolResult r = reg.execute("replace_in_file",
                                     args({{"path", "T.swift"},
                                           {"old_text", "struct A {"},
                                           {"new_text", "public struct A {"}}),
                                     1);
    REQUIRE(r.ok());

    // WHERE, by line, and what moved. Each of these fails on the bare receipt.
    CHECK(r.summary.find("at line 1") != std::string::npos);
    CHECK(r.summary.find("-1\tstruct A {") != std::string::npos);
    CHECK(r.summary.find("+1\tpublic struct A {") != std::string::npos);

    // And the fact the model actually needed: line 1 is the ONLY line that moved, so the
    // site it meant to change is demonstrably untouched. A receipt saying "replaced one
    // occurrence" is equally true here and carries none of this.
    CHECK(r.summary.find("(-1/+1 lines)") != std::string::npos);
    CHECK(r.summary.find("public extension View") == std::string::npos);
    CHECK(r.summary.find("-5\t") == std::string::npos);
    CHECK(r.summary.find("+5\t") == std::string::npos);
}

// The receipt must not become the bloat it exists to prevent. A 300-line replacement is
// summarized, not printed: the failure being fixed is half a prompt spent on duplicated
// file content, and an unbounded diff would reintroduce it through the other door.
TEST(the_applied_hunk_is_bounded) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    std::string before = "head\n";
    std::string after = "head\n";
    for (int i = 0; i < 300; ++i) {
        before += "old line " + std::to_string(i) + "\n";
        after += "new line " + std::to_string(i) + "\n";
    }
    before += "tail\n";
    after += "tail\n";
    REQUIRE(reg.execute("write_file", args({{"path", "big.txt"}, {"content", before}}), 1)
                .ok());

    const ToolResult r =
        reg.execute("replace_in_file",
                    args({{"path", "big.txt"},
                          {"old_text", "old line 0"},
                          {"new_text", "new line 0"}}),
                    1);
    REQUIRE(r.ok());
    CHECK(r.summary.size() < 2048);

    // A genuinely large hunk elides its middle and says how much it dropped.
    const edit_diagnostics::AppliedHunk h =
        edit_diagnostics::applied_hunk(before, after);
    CHECK(h.line == 2);
    CHECK(h.removed == 300);
    CHECK(h.added == 300);
    CHECK(h.text.size() < 5000);
    CHECK(h.text.find("more changed lines") != std::string::npos);
}

// The no-op check runs BEFORE the sink, so an empty edit never reaches the editor. Routing
// one through would put an undo step in the operator's history for a change that does not
// exist -- and the sidecar cannot tell the difference afterwards.
TEST(a_no_op_write_never_reaches_the_edit_sink) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "x.py"}, {"content", "print(1)\n"}}), 1)
                .ok());

    int sink_calls = 0;
    reg.set_edit_sink([&](const EditIntent&) {
        ++sink_calls;
        return EditOutcome{true, {}};
    });

    const ToolResult again =
        reg.execute("write_file", args({{"path", "x.py"}, {"content", "print(1)\n"}}), 1);
    CHECK(again.ok());
    CHECK(again.mutation_was_noop);
    CHECK_EQ(sink_calls, 0);

    // A real change still goes through it -- after a read establishes the preimage.
    REQUIRE(reg.execute("read_file", args({{"path", "x.py"}}), 1).ok());
    CHECK(reg.execute("write_file", args({{"path", "x.py"}, {"content", "print(2)\n"}}), 1)
              .ok());
    CHECK_EQ(sink_calls, 1);
}

// --- what a mode is allowed to SEE ------------------------------------------
//
// Mode policy used to be one boolean checked at dispatch time, so a plan-mode model was
// shown write_file, reached for it, and was refused -- one wasted turn per discovery, and
// after two refusals of the same tool BlockRefusedTool dropped it from the grammar and
// recorded it in the trace as though the OPERATOR had denied it. The filtered overload is
// what stops the model being offered a tool the gate would refuse.
//
// Asserted through the same predicate shape the Agent uses -- properties, never a list of
// tool names -- so a tool added later is covered by what it declares.
TEST(tools_json_can_be_filtered_to_what_a_mode_permits) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    const std::string all = reg.tools_json();
    CHECK(all.find("\"write_file\"") != std::string::npos);
    CHECK(all.find("\"shell\"") != std::string::npos);
    CHECK(all.find("\"delete_file\"") != std::string::npos);

    // Plan mode: no writes, no execution. Remote is not a third prohibition -- a
    // trusted MCP tool that declares itself read-only is a read.
    const std::string plan = reg.tools_json([](const ToolDecl& d) {
        return !d.mutates_workspace && !d.needs_execution && !d.irreversible;
    });
    CHECK(plan.find("\"write_file\"") == std::string::npos);
    CHECK(plan.find("\"replace_in_file\"") == std::string::npos);
    CHECK(plan.find("\"delete_file\"") == std::string::npos);
    CHECK(plan.find("\"remember\"") == std::string::npos);
    CHECK(plan.find("\"shell\"") == std::string::npos);
    // The git tools shell out through run_git, so they are needs_execution too -- they were
    // the case that nearly slipped through, because they carry no `command` param and so
    // could not be declared executes_commands without handing the command gate an empty
    // string to classify.
    CHECK(plan.find("\"git_diff\"") == std::string::npos);
    CHECK(plan.find("\"git_log\"") == std::string::npos);
    // Reading is the whole of what plan mode does, and it keeps all of it.
    CHECK(plan.find("\"read_file\"") != std::string::npos);
    CHECK(plan.find("\"search\"") != std::string::npos);
    CHECK(plan.find("\"locate_symbol\"") != std::string::npos);

    // Debug mode: writes and execution, but nothing irreversible.
    const std::string debug =
        reg.tools_json([](const ToolDecl& d) { return !d.irreversible; });
    CHECK(debug.find("\"write_file\"") != std::string::npos);
    CHECK(debug.find("\"shell\"") != std::string::npos);
    CHECK(debug.find("\"delete_file\"") == std::string::npos);
}

// `shell` is both; the git tools are only the second. Conflating them would have sent a
// git call into the blast-radius classifier with no command string to read.
TEST(execution_and_command_classification_are_separate_declarations) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    const ToolDecl* shell = reg.find("shell");
    REQUIRE(shell != nullptr);
    CHECK(shell->executes_commands);
    CHECK(shell->needs_execution);

    for (const char* name : {"git_status", "git_diff", "git_log"}) {
        const ToolDecl* d = reg.find(name);
        REQUIRE(d != nullptr);
        CHECK(d->needs_execution);
        CHECK(!d->executes_commands);
    }

    // Nothing declared locally is remote; that flag exists for MCP and must not drift.
    for (const ToolDecl& d : reg.decls()) {
        CHECK(!d.remote);
    }
}

TEST(reread_returns_current_content_not_orphan_pointer) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    (void)reg.execute("write_file", args({{"path", "sample.txt"}, {"content", "line 1\nline 2\nline 3\n"}}), 1);

    // First read returns full contents with line numbers
    ToolResult r1 = reg.execute("read_file", args({{"path", "sample.txt"}}), 1);
    REQUIRE(r1.ok());
    CHECK(r1.summary.find("1\tline 1") != std::string::npos);
    CHECK(r1.summary.find("[content_version sha256=") != std::string::npos);

    // Second read must return real content again -- never a pointer-only System
    // Observation that can orphan after compaction.
    ToolResult r2 = reg.execute("read_file", args({{"path", "sample.txt"}}), 1);
    REQUIRE(r2.ok());
    CHECK(r2.summary.find("1\tline 1") != std::string::npos);
    CHECK(r2.summary.find("already read earlier") == std::string::npos);
    CHECK(r2.summary.find("Refer to the previous") == std::string::npos);

    // NoMatch edit failure includes line-numbered ground truth snippet
    ToolResult nomatch = reg.execute("replace_in_file",
                                      args({{"path", "sample.txt"},
                                            {"old_text", "nonexistent line"},
                                            {"new_text", "replacement"}}),
                                      1);
    CHECK(!nomatch.ok());
    CHECK(nomatch.summary.find("old_text not found") != std::string::npos);
    CHECK(nomatch.summary.find("1\tline 1") != std::string::npos);
}

TEST(apply_patch_exact_update_create_delete_and_all_or_none) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "a.py"},
                              {"content", "def f():\n    return 1\n\ndef g():\n    return 2\n"}}),
                        1)
                .ok());
    REQUIRE(reg.execute("read_file", args({{"path", "a.py"}}), 1).ok());

    const std::string patch =
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 42\n"
        "*** Add File: b.py\n"
        "+x = 1\n"
        "*** End Patch\n";
    ToolResult ok = reg.execute("apply_patch", args({{"patch", patch}}), 1);
    REQUIRE(ok.ok());
    CHECK(ok.summary.find("a.py") != std::string::npos);
    CHECK(ok.summary.find("b.py") != std::string::npos);
    CHECK(ok.structured_json.find("a.py") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.py", 1U << 20).bytes,
             std::string("def f():\n    return 42\n\ndef g():\n    return 2\n"));
    CHECK_EQ(lmp::platform::read_file_whole(root + "/b.py", 1U << 20).bytes,
             std::string("x = 1\n"));

    // Failed hunk refuses and leaves the file untouched (exact match only).
    REQUIRE(reg.execute("read_file", args({{"path", "a.py"}}), 1).ok());
    const std::string bad =
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@\n"
        " def f():\n"
        "-    return 999\n"
        "+    return 0\n"
        "*** End Patch\n";
    ToolResult miss = reg.execute("apply_patch", args({{"patch", bad}}), 1);
    CHECK(!miss.ok());
    CHECK(miss.summary.find("not found exactly") != std::string::npos);
    CHECK(miss.summary.find("Current nearby lines") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.py", 1U << 20).bytes,
             std::string("def f():\n    return 42\n\ndef g():\n    return 2\n"));

    // Delete binds to content version from the prior read.
    REQUIRE(reg.execute("read_file", args({{"path", "b.py"}}), 1).ok());
    const std::string del =
        "*** Begin Patch\n"
        "*** Delete File: b.py\n"
        "*** End Patch\n";
    ToolResult gone = reg.execute("apply_patch", args({{"patch", del}}), 1);
    REQUIRE(gone.ok());
    CHECK(lmp::platform::read_file_whole(root + "/b.py", 1024).status ==
          lmp::platform::FsStatus::NotFound);
}

TEST(apply_patch_preserves_crlf_and_no_final_newline) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const std::string crlf = "alpha\r\nbeta\r\ngamma"; // no final newline
    REQUIRE(lmp::platform::write_file_atomic(root + "/crlf.txt", crlf).ok());
    REQUIRE(reg.execute("read_file", args({{"path", "crlf.txt"}}), 1).ok());

    const std::string patch =
        "*** Begin Patch\n"
        "*** Update File: crlf.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "*** End Patch\n";
    ToolResult r = reg.execute("apply_patch", args({{"patch", patch}}), 1);
    REQUIRE(r.ok());
    const lmp::platform::FileContents f =
        lmp::platform::read_file_whole(root + "/crlf.txt", 1U << 20);
    REQUIRE(f.ok());
    CHECK_EQ(f.bytes, std::string("alpha\r\nBETA\r\ngamma"));
    CHECK(f.bytes.find('\r') != std::string::npos);
    CHECK(f.bytes.back() != '\n');
}

TEST(replace_nomatch_lists_nearest_candidates_as_diagnostics_only) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "m.py"},
                              {"content",
                               "def alpha():\n    return 1\n\n"
                               "def beta():\n    return 2\n\n"
                               "def gamma():\n    return 3\n"}}),
                        1)
                .ok());
    // Close but not exact — graft NoMatch; nearest regions should still be offered.
    ToolResult r = reg.execute(
        "replace_in_file",
        args({{"path", "m.py"},
              {"old_text", "def beta():\n    return 99\n"},
              {"new_text", "def beta():\n    return 100\n"}}),
        1);
    CHECK(!r.ok());
    CHECK(r.summary.find("old_text not found") != std::string::npos);
    CHECK(r.summary.find("Nearest candidate regions") != std::string::npos);
    CHECK(r.summary.find("diagnostics only") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/m.py", 1U << 20).bytes,
             std::string("def alpha():\n    return 1\n\n"
                         "def beta():\n    return 2\n\n"
                         "def gamma():\n    return 3\n"));
}

TEST(nearest_regions_handles_small_and_large_want_sets_correctly) {
    std::string file = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n\ndef gamma():\n    return 3\n";
    // small want set (< 64 tokens)
    auto cands_small = edit_diagnostics::nearest_regions(file, "def beta():\n    return 99\n");
    REQUIRE(!cands_small.empty());
    CHECK_EQ(cands_small[0].line, std::size_t{4});

    // large want set (> 64 tokens)
    std::string large_want;
    for (int i = 0; i < 70; ++i) {
        large_want += "tok_" + std::to_string(i) + " ";
    }
    large_want += "\ndef beta():\n";
    std::string file_large = "header line\n" + large_want + "footer line\n";
    auto cands_large = edit_diagnostics::nearest_regions(file_large, large_want);
    REQUIRE(!cands_large.empty());
}

// FOUR FILES THAT EACH FIT DO NOT ADD UP TO ONE THAT DOES.
//
// Every part of a read_many is already inside max_model_read_bytes; nothing bounded their
// SUM, so four large files produced one observation several times the context store's
// budget. That store asserted on the total, and because assertions are on in every
// configuration here the assert was an abort: measured 2026-08-08, read_many returned
// 38,768 bytes against a 32 KB budget and the sidecar died mid-run, taking a 19 GB loaded
// model with it. Three sessions ended that way and left no crash report, because SIGABRT
// does not produce one here.
//
// The assertion in the store is now a clamp, so this can no longer kill a session. This
// test is what keeps it from silently costing content instead: the bound belongs in the
// tool, which is the layer that knows what it read.
TEST(read_many_bounds_the_total_it_returns_not_just_each_file) {
    const std::string root = temp_dir();
    // An explicit, small budget rather than the shipped one. What is under test is that
    // the aggregate is bounded AT ALL -- tie it to the production number and the test
    // silently stops exercising anything the day that number is tuned upward, which is
    // exactly what happened when 128 KB replaced 32 KB.
    WorkspaceContext ctx;
    ctx.root = root;
    ctx.max_read_bytes = 1U << 20;
    ctx.max_model_read_bytes = 16384;
    ctx.max_result_bytes = 8192;
    ctx.max_observation_bytes = 8192; // four 4 KB files cannot fit
    ctx.spool_dir = root + "/.spool";
    ctx.shell_wall_clock_seconds = 20;
    Registry reg(std::move(ctx));

    const std::string body(4U << 10, 'x');
    for (const char* name : {"a.txt", "b.txt", "c.txt", "d.txt"}) {
        REQUIRE(reg.execute("write_file", args({{"path", name}, {"content", body}}), 1).ok());
    }

    const ToolResult batch = reg.execute(
        "read_many", args({{"paths", "a.txt\nb.txt\nc.txt\nd.txt"}}), 1);
    REQUIRE(batch.ok());
    CHECK(batch.summary.size() <= std::size_t{8192});
    // Truncated, and it SAYS it truncated -- a silent cut is a model reasoning about a
    // file it believes it read in full.
    CHECK(batch.summary.find("read_many truncated") != std::string::npos);
    // The first file still arrives intact; bounding is not the same as returning nothing.
    CHECK(batch.summary.find("=== a.txt ===") != std::string::npos);
}

// The shipped numbers have to be consistent with each other, which is the invariant whose
// absence caused the abort: read_many could produce 96 KB into a 32 KB budget.
TEST(the_shipped_observation_budget_fits_a_full_read_many) {
    const std::size_t widest = lmp::tools::kReadManyMaxPaths * (24U << 10);
    CHECK(lmp::tools::kObservationBudgetBytes >= widest);
}

TEST(read_many_reads_up_to_four_paths) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    for (const char* name : {"a.txt", "b.txt", "c.txt"}) {
        REQUIRE(reg.execute("write_file",
                            args({{"path", name},
                                  {"content", std::string("body of ") + name + "\n"}}),
                            1)
                    .ok());
    }

    ToolResult batch = reg.execute(
        "read_many", args({{"paths", "a.txt\nb.txt\nc.txt"}}), 1);
    REQUIRE(batch.ok());
    CHECK(batch.summary.find("=== a.txt ===") != std::string::npos);
    CHECK(batch.summary.find("body of a.txt") != std::string::npos);
    CHECK(batch.summary.find("=== b.txt ===") != std::string::npos);
    CHECK(batch.summary.find("body of c.txt") != std::string::npos);
    CHECK(batch.bytes_read > 0);

    ToolResult json_batch = reg.execute(
        "read_many", args({{"paths", R"(["a.txt","b.txt"])"}}), 1);
    REQUIRE(json_batch.ok());
    CHECK(json_batch.summary.find("=== a.txt ===") != std::string::npos);
    CHECK(json_batch.summary.find("=== b.txt ===") != std::string::npos);

    // Over the cap READS THE FIRST FOUR rather than refusing all five. It used to be a hard
    // error that read nothing, and a model that has just listed a directory asks for
    // everything in it: one run asked for 15, was refused, asked for 7, was refused again,
    // and spent a quarter of its turns discovering a number the error had already stated.
    ToolResult too_many = reg.execute(
        "read_many",
        args({{"paths", "a.txt\nb.txt\nc.txt\na.txt\nmissing_e.txt"}}), 1);
    CHECK(too_many.ok());
    CHECK(too_many.summary.find("=== a.txt ===") != std::string::npos);
    CHECK(too_many.summary.find("body of c.txt") != std::string::npos);
    CHECK(too_many.bytes_read > 0);
    // The fifth path is not read, and is named back so the next call can pick it up --
    // silently dropping it would read as "that file does not exist".
    CHECK(too_many.summary.find("read the first 4 of 5") != std::string::npos);
    CHECK(too_many.summary.find("missing_e.txt") != std::string::npos);
}

TEST(overwrite_without_prior_read_is_conflict) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "a.txt"}, {"content", "one\n"}}), 1)
                .ok());
    const ToolResult clobber = reg.execute(
        "write_file", args({{"path", "a.txt"}, {"content", "two\n"}}), 1);
    CHECK(!clobber.ok());
    CHECK(clobber.error_class == ErrorClass::Conflict);
    CHECK(clobber.summary.find("read_file") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.txt", 1024).bytes,
             std::string("one\n"));
}

TEST(stale_preimage_refuses_direct_write) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "a.txt"}, {"content", "one\n"}}), 1)
                .ok());
    REQUIRE(reg.execute("read_file", args({{"path", "a.txt"}}), 1).ok());
    // External mutation after the read: the harness ledger is now stale.
    REQUIRE(lmp::platform::write_file_atomic(root + "/a.txt", "changed-underfoot\n").ok());
    const ToolResult w = reg.execute(
        "write_file", args({{"path", "a.txt"}, {"content", "two\n"}}), 1);
    CHECK(!w.ok());
    CHECK(w.error_class == ErrorClass::Conflict);
    CHECK(w.summary.find("version conflict") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.txt", 1024).bytes,
             std::string("changed-underfoot\n"));
}

TEST(create_race_refuses_when_file_appears) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    std::string seen_version;
    bool seen_absent = false;
    reg.set_edit_sink([&](const EditIntent& intent) {
        seen_absent = intent.expected_absent;
        seen_version = intent.expected_version;
        return EditOutcome{false, "expected_absent but the file already exists"};
    });
    const ToolResult w = reg.execute(
        "write_file", args({{"path", "new.txt"}, {"content", "x\n"}}), 1);
    CHECK(!w.ok());
    CHECK(seen_absent);
    CHECK(seen_version.empty());
    CHECK(w.error_class == ErrorClass::Conflict);
}

TEST(delete_requires_read_and_honours_version) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "gone.txt"}, {"content", "bye\n"}}), 1)
                .ok());
    const ToolResult blind =
        reg.execute("delete_file", args({{"path", "gone.txt"}}), 1);
    CHECK(!blind.ok());
    CHECK(blind.error_class == ErrorClass::Conflict);

    REQUIRE(reg.execute("read_file", args({{"path", "gone.txt"}}), 1).ok());
    REQUIRE(lmp::platform::write_file_atomic(root + "/gone.txt", "moved\n").ok());
    const ToolResult stale =
        reg.execute("delete_file", args({{"path", "gone.txt"}}), 1);
    CHECK(!stale.ok());
    CHECK(stale.error_class == ErrorClass::Conflict);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/gone.txt", 1024).bytes,
             std::string("moved\n"));

    REQUIRE(reg.execute("read_file", args({{"path", "gone.txt"}}), 1).ok());
    const ToolResult ok = reg.execute("delete_file", args({{"path", "gone.txt"}}), 1);
    CHECK(ok.ok());
    CHECK(lmp::platform::read_file_whole(root + "/gone.txt", 1024).status ==
          lmp::platform::FsStatus::NotFound);
}

TEST(replace_and_append_bind_current_preimage) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "m.txt"}, {"content", "abc\n"}}), 1)
                .ok());
    // No prior read_file: replace_in_file's own read supplies the claim.
    REQUIRE(reg.execute("replace_in_file",
                        args({{"path", "m.txt"},
                              {"old_text", "abc"},
                              {"new_text", "xyz"}}),
                        1)
                .ok());
    CHECK_EQ(lmp::platform::read_file_whole(root + "/m.txt", 1024).bytes,
             std::string("xyz\n"));
    REQUIRE(reg.execute("append_file",
                        args({{"path", "m.txt"}, {"content", "!\n"}}), 1)
                .ok());
    CHECK_EQ(lmp::platform::read_file_whole(root + "/m.txt", 1024).bytes,
             std::string("xyz\n!\n"));
}

TEST(edit_sink_receives_expected_version_from_prior_read) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "e.txt"}, {"content", "v1\n"}}), 1)
                .ok());
    // Headless write so the file exists for read; then route through a sink.
    const ToolResult read = reg.execute("read_file", args({{"path", "e.txt"}}), 1);
    REQUIRE(read.ok());
    const std::string marker = "[content_version sha256=";
    const auto at = read.summary.find(marker);
    REQUIRE(at != std::string::npos);
    const auto start = at + marker.size();
    const auto end = read.summary.find(']', start);
    REQUIRE(end != std::string::npos);
    const std::string version = read.summary.substr(start, end - start);

    std::string sink_version;
    bool sink_absent = true;
    reg.set_edit_sink([&](const EditIntent& intent) -> EditOutcome {
        sink_version = intent.expected_version;
        sink_absent = intent.expected_absent;
        // Simulate the editor applying the bytes so the tool succeeds.
        if (!lmp::platform::write_file_atomic(intent.abs_path, intent.new_content).ok()) {
            return EditOutcome{false, "sink failed to write"};
        }
        return EditOutcome{true, {}};
    });
    const ToolResult w = reg.execute(
        "write_file", args({{"path", "e.txt"}, {"content", "v2\n"}}), 1);
    CHECK(w.ok());
    CHECK(!sink_absent);
    CHECK_EQ(sink_version, version);
}

// THE CONFLICT WHOSE TWO SIDES WERE THE SAME DIGEST. read_file ends its result with
// `[content_version sha256=<hex>]`, so a model filling in `expected_version` sends back
// what it was shown -- prefix included. The compare is bytewise against bare hex, so the
// claim failed and the error printed both sides: `expected sha256=123ae005..., current
// 123ae005...`. The model read that correctly, decided the edit tools were broken, and
// finished the run writing source through shell heredocs.
//
// MEASURED, run 4 of 2026-08-12: eight conflicts across replace_in_file and write_file,
// every one identical modulo this prefix, from the run's first edit onward.
TEST(expected_version_accepts_the_prefix_read_file_displays) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "p.txt"}, {"content", "alpha\n"}}), 1)
                .ok());
    const ToolResult read = reg.execute("read_file", args({{"path", "p.txt"}}), 1);
    REQUIRE(read.ok());
    const std::string marker = "[content_version sha256=";
    const auto at = read.summary.find(marker);
    REQUIRE(at != std::string::npos);
    const auto start = at + marker.size();
    const auto end = read.summary.find(']', start);
    REQUIRE(end != std::string::npos);
    const std::string hex = read.summary.substr(start, end - start);

    // Exactly what the model copies off the screen.
    const ToolResult w = reg.execute("replace_in_file",
                                     args({{"path", "p.txt"},
                                           {"old_text", "alpha"},
                                           {"new_text", "beta"},
                                           {"expected_version", "sha256=" + hex}}),
                                     1);
    CHECK(w.ok());
    CHECK_EQ(lmp::platform::read_file_whole(root + "/p.txt", 1024).bytes,
             std::string("beta\n"));
}

// The same claim in the other shapes it arrives in, and -- the part that must not
// regress -- a digest that is genuinely wrong still conflicts. Normalising the prefix off
// is Postel on the way in, not a weakening of the check.
TEST(expected_version_normalises_without_weakening_the_claim) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "q.txt"}, {"content", "one\n"}}), 1)
                .ok());
    const std::string hex = lmp::platform::content_sha256_hex("one\n");

    std::string upper = hex;
    for (char& c : upper) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    // Uppercase hex, the whole bracketed marker pasted back, and the bare digest.
    CHECK_EQ(normalize_content_version(upper), hex);
    CHECK_EQ(normalize_content_version("[content_version sha256=" + hex + "]"), hex);
    CHECK_EQ(normalize_content_version("  sha256: " + hex + "  "), hex);
    CHECK_EQ(normalize_content_version("\"" + hex + "\""), hex);
    CHECK_EQ(normalize_content_version(hex), hex);

    // A wrong digest is still a conflict, and the file is left alone.
    const ToolResult stale =
        reg.execute("replace_in_file",
                    args({{"path", "q.txt"},
                          {"old_text", "one"},
                          {"new_text", "two"},
                          {"expected_version", "sha256=" + std::string(64, 'a')}}),
                    1);
    CHECK(!stale.ok());
    CHECK(stale.error_class == ErrorClass::Conflict);
    CHECK(stale.summary.find("version conflict") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/q.txt", 1024).bytes,
             std::string("one\n"));
}

// --- view_image ----------------------------------------------------------------
//
// The tool returns a PATH, not pixels: decoding needs the vision config, which lives
// beside the model, and the prompt builder re-reads the file when it renders. What is
// asserted here is the contract the rest of the vision path depends on -- a successful
// call names exactly the image it looked at, and a failure names nothing, because a
// result carrying a path it could not read would reserve pad tokens for an image that
// never arrives.

// The regression this file exists to pin, from the run that found it: a seeing model was
// loaded blind, `view_image` was offered anyway, three calls returned Ok reporting 486,
// 480 and 220 tokens of picture -- and the NEXT turn died with "the prompt carries an
// image but the model was loaded without its vision tower", which is a BackendError,
// which ends the run. Three turns, nothing produced.
//
// A tool whose result the model cannot consume must not be on the menu. Withholding it is
// the only signal that arrives while the model can still act on it.
TEST(view_image_is_not_offered_when_the_model_cannot_see) {
    const std::string root = temp_dir();
    WorkspaceContext ctx;
    ctx.root = root;
    ctx.max_read_bytes = 1U << 20;
    ctx.max_model_read_bytes = 16384;
    ctx.max_result_bytes = 8192;
    ctx.max_observation_bytes = lmp::tools::kObservationBudgetBytes;
    ctx.spool_dir = root + "/.spool";
    ctx.shell_wall_clock_seconds = 20;
    ctx.model_can_see = false;
    Registry reg(std::move(ctx));

    CHECK(reg.find("view_image") == nullptr);
    // And it is the ONLY thing withheld: a text-only checkpoint loses its eyes, not its
    // hands. Asserted against the seeing count so the two cannot drift.
    CHECK_EQ(reg.decls().size(), make_registry(root).decls().size() - 1);
    // Calling it anyway is a clean miss, not a crash and not a silent success.
    const ToolResult r = reg.execute("view_image", args({{"path", "shot.png"}}), 0);
    CHECK(!r.ok());
    CHECK(r.images.empty());
}

TEST(view_image_refuses_a_non_image) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    REQUIRE(reg.execute("write_file",
                        args({{"path", "notes.txt"}, {"content", "plain text"}}), 0).ok());
    const ToolResult r = reg.execute("view_image", args({{"path", "notes.txt"}}), 0);
    CHECK(!r.ok());
    CHECK(r.images.empty());
    CHECK(r.summary.find("does not look like an image") != std::string::npos);
}

TEST(view_image_refuses_bytes_that_are_not_decodable) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    // The extension says image; the bytes disagree. The bytes win.
    REQUIRE(reg.execute("write_file",
                        args({{"path", "fake.png"},
                              {"content", "this is not a PNG at all"}}), 0).ok());
    const ToolResult r = reg.execute("view_image", args({{"path", "fake.png"}}), 0);
    CHECK(!r.ok());
    CHECK(r.images.empty());
}

TEST(view_image_missing_file_is_not_a_decode_failure) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r =
        reg.execute("view_image", args({{"path", "out/_diag_before.png"}}), 0);
    CHECK(!r.ok());
    CHECK(r.images.empty());
    CHECK(r.error_class == ErrorClass::NotFound);
    CHECK(r.summary.find("could not be decoded") == std::string::npos);
    CHECK(r.summary.find("could not open") == std::string::npos);
    CHECK(r.summary.find("File not found") != std::string::npos);
    CHECK(r.summary.find("not blocked") != std::string::npos);
}

TEST(view_image_stays_inside_the_workspace) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolResult r = reg.execute("view_image", args({{"path", "../outside.png"}}), 0);
    CHECK(!r.ok());
    CHECK(r.images.empty());
}

TEST(view_image_declares_itself_read_only) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolDecl* d = reg.find("view_image");
    REQUIRE(d != nullptr);
    // Looking at a picture writes nothing and runs nothing, so it must not raise a card
    // or be withheld from a read-only mode.
    CHECK(!d->mutates_workspace);
    CHECK(!d->executes_commands);
    CHECK(!d->irreversible);
}

// --- the two commonest wasted turns in the log (2026-08-18) ----------------
//
// Measured across every failed tool call since 2026-08-08: an over-budget `read_file`
// was 35% of them and a path that does not exist was 22%. Both were answered with a
// refusal that spent a whole turn -- ~70 s of model time -- delivering a fact the harness
// already had. Both now answer with the fact itself.
TEST(a_file_over_the_prompt_budget_is_truncated_rather_than_refused) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    // Comfortably over the 16 KiB model-read budget, with countable lines.
    std::string body;
    for (int i = 1; i <= 4000; ++i) {
        body += "line " + std::to_string(i) + "\n";
    }
    REQUIRE(lmp::platform::write_file_atomic(root + "/big.txt", body).ok());

    const ToolResult r = reg.execute("read_file", args({{"path", "big.txt"}}), 1);

    // SUCCEEDS. The turn buys content, not an instruction to try a different tool.
    CHECK(r.ok());
    CHECK(r.summary.find("line 1\n") != std::string::npos);
    // And is honest about being partial, in the terms the next call needs.
    CHECK(r.summary.find("TRUNCATED") != std::string::npos);
    CHECK(r.summary.find("of 4000") != std::string::npos);
    CHECK(r.summary.find("read_slice") != std::string::npos);
    // Never more than the budget, or the truncation would not have done its job.
    CHECK(r.summary.size() < 24U * 1024U);
}

// The hazard the truncation must not open: a partial read cannot be a licence to replace
// the whole file. If this ever passes, a model that read the top of a 4000-line file can
// overwrite it with the 300 lines it saw.
TEST(a_truncated_read_does_not_permit_a_whole_file_overwrite) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);

    std::string body;
    for (int i = 1; i <= 4000; ++i) {
        body += "line " + std::to_string(i) + "\n";
    }
    REQUIRE(lmp::platform::write_file_atomic(root + "/big.txt", body).ok());

    REQUIRE(reg.execute("read_file", args({{"path", "big.txt"}}), 1).ok());
    const ToolResult w =
        reg.execute("write_file", args({{"path", "big.txt"}, {"content", "gone\n"}}), 1);
    CHECK(!w.ok());
    // And the file is untouched.
    CHECK(lmp::platform::read_file_whole(root + "/big.txt", 1U << 20).bytes == body);
}

TEST(a_missing_path_is_told_where_the_file_actually_is) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    // Through the tool, so the intermediate directories are created for us.
    REQUIRE(reg.execute("write_file",
                        args({{"path", "game/scripts/hud.gd"}, {"content", "extends Node\n"}}),
                        1)
                .ok());

    // The model's commonest miss: the bare basename, with the real file one or more
    // directories down.
    const ToolResult r = reg.execute("read_file", args({{"path", "hud.gd"}}), 1);
    CHECK(!r.ok());
    CHECK(r.summary.find("game/scripts/hud.gd") != std::string::npos);

    // And when there is genuinely nothing by that name, it says THAT rather than
    // suggesting something wrong.
    const ToolResult none = reg.execute("read_file", args({{"path", "nowhere.gd"}}), 1);
    CHECK(!none.ok());
    CHECK(none.summary.find("Nothing by that name") != std::string::npos);
}

Registry make_commit_think_registry(const std::string& root) {
    WorkspaceContext ctx;
    ctx.root = root;
    ctx.max_read_bytes = 1U << 20;
    ctx.max_model_read_bytes = 16384;
    ctx.max_result_bytes = 8192;
    ctx.max_observation_bytes = lmp::tools::kObservationBudgetBytes;
    ctx.spool_dir = root + "/.spool";
    ctx.shell_wall_clock_seconds = 20;
    ctx.model_can_see = true;
    ctx.commit_think = true;
    return Registry(std::move(ctx));
}

std::vector<ThinkBlock> two_think_blocks() {
    ThinkBlock a;
    a.block_id = 0;
    a.language = "txt";
    a.content = "alpha-body\n";
    a.sha256 = lmp::platform::content_sha256_hex(a.content);
    ThinkBlock b;
    b.block_id = 1;
    b.language = "cpp";
    b.content = "int x = 1;\n";
    b.sha256 = lmp::platform::content_sha256_hex(b.content);
    return {std::move(a), std::move(b)};
}

TEST(commit_think_block_is_declared_only_when_flag_on) {
    const std::string root = temp_dir();
    WorkspaceContext off_ctx;
    off_ctx.root = root;
    off_ctx.max_read_bytes = 1U << 20;
    off_ctx.max_model_read_bytes = 16384;
    off_ctx.max_result_bytes = 8192;
    off_ctx.max_observation_bytes = lmp::tools::kObservationBudgetBytes;
    off_ctx.spool_dir = root + "/.spool";
    off_ctx.shell_wall_clock_seconds = 20;
    off_ctx.model_can_see = true;
    off_ctx.commit_think = false;
    Registry off(std::move(off_ctx));
    CHECK(off.find("commit_think_block") == nullptr);
    CHECK_EQ(off.decls().size(), std::size_t{25});

    Registry on = make_commit_think_registry(root);
    REQUIRE(on.find("commit_think_block") != nullptr);
    CHECK_EQ(on.decls().size(), std::size_t{26});
    CHECK(on.find("commit_think_block")->mutates_workspace);
}

TEST(registry_skill_tools_execution) {
    const std::string root = temp_dir();
    const std::string fake_home = temp_dir();
    const char* prev_home = std::getenv("HOME");
    const std::string saved_home = prev_home ? prev_home : "";
    ::setenv("HOME", fake_home.c_str(), 1);
    struct HomeRestore {
        const char* orig;
        std::string copy;
        ~HomeRestore() {
            if (orig != nullptr) ::setenv("HOME", copy.c_str(), 1);
            else ::unsetenv("HOME");
        }
    } restore_home{prev_home, saved_home};

    Registry reg = make_registry(root);

    // list_skills empty
    const ToolResult empty_list = reg.execute("list_skills", {}, 1);
    CHECK(empty_list.ok());
    CHECK(empty_list.summary.find("No skills found") != std::string::npos);

    // load_skill missing parameter
    const ToolResult missing_param = reg.execute("load_skill", {}, 1);
    CHECK(!missing_param.ok());

    // load_skill nonexistent
    const ToolResult missing = reg.execute("load_skill", args({{"id", "nonexistent"}}), 1);
    CHECK(!missing.ok());

    // Write a skill and test listing, loading, and sink notification
    std::filesystem::create_directories(std::filesystem::path(root) / ".piper" / "skills" / "demo");
    {
        std::ofstream sf(std::filesystem::path(root) / ".piper" / "skills" / "demo" / "SKILL.md");
        sf << "---\nname: Demo Skill\ndescription: A demo skill for testing\n---\n# Demo Body\nInstructions here.";
    }

    const ToolResult found_list = reg.execute("list_skills", {}, 1);
    CHECK(found_list.ok());
    CHECK(found_list.summary.find("demo (Demo Skill)") != std::string::npos);

    std::string loaded_name;
    reg.set_skill_loaded_sink([&](const SkillDetail& d) {
        loaded_name = d.summary.name;
    });

    const ToolResult loaded = reg.execute("load_skill", args({{"id", "demo"}}), 1);
    CHECK(loaded.ok());
    CHECK(loaded.summary.find("Instructions here.") != std::string::npos);
    CHECK_EQ(loaded_name, "Demo Skill");
}

TEST(commit_think_block_writes_exact_harvested_bytes) {
    const std::string root = temp_dir();
    Registry reg = make_commit_think_registry(root);
    const auto blocks = two_think_blocks();
    reg.set_think_blocks(blocks);

    const ToolResult w0 = reg.execute(
        "commit_think_block",
        args({{"path", "a.txt"}, {"block_id", "0"}}), 1);
    REQUIRE(w0.ok());
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.txt", 1024).bytes, blocks[0].content);
    CHECK(w0.summary.find(blocks[0].sha256) != std::string::npos);

    const ToolResult w1 = reg.execute(
        "commit_think_block",
        args({{"path", "b.cpp"},
              {"block_id", "1"},
              {"expect_sha256", blocks[1].sha256}}),
        1);
    REQUIRE(w1.ok());
    CHECK_EQ(lmp::platform::read_file_whole(root + "/b.cpp", 1024).bytes, blocks[1].content);
}

TEST(commit_think_block_bad_id_or_sha_leaves_disk_unchanged) {
    const std::string root = temp_dir();
    Registry reg = make_commit_think_registry(root);
    const auto blocks = two_think_blocks();
    reg.set_think_blocks(blocks);

    const ToolResult missing = reg.execute(
        "commit_think_block", args({{"path", "x.txt"}, {"block_id", "9"}}), 1);
    CHECK(missing.status == Status::ToolError);
    CHECK(missing.error_class == ErrorClass::NotFound);
    CHECK(missing.summary.find("block_id 9") != std::string::npos);
    CHECK(!lmp::platform::read_file_whole(root + "/x.txt", 1024).ok());

    const ToolResult bad_sha = reg.execute(
        "commit_think_block",
        args({{"path", "x.txt"},
              {"block_id", "0"},
              {"expect_sha256", std::string(64, '0')}}),
        1);
    CHECK(bad_sha.status == Status::ToolError);
    CHECK(bad_sha.error_class == ErrorClass::Conflict);
    CHECK(!lmp::platform::read_file_whole(root + "/x.txt", 1024).ok());
}

TEST(commit_think_block_empty_harvest_is_notfound_not_sha_conflict) {
    const std::string root = temp_dir();
    Registry reg = make_commit_think_registry(root);

    const ToolResult empty = reg.execute(
        "commit_think_block",
        args({{"path", "should_not_exist.txt"}, {"block_id", "0"}}), 1);
    CHECK(empty.status == Status::ToolError);
    CHECK(empty.error_class == ErrorClass::NotFound);
    CHECK(empty.summary.find("no closed markdown fences harvested this turn") !=
          std::string::npos);
    CHECK(empty.summary.find("expect_sha256") == std::string::npos);
    CHECK(!lmp::platform::read_file_whole(root + "/should_not_exist.txt", 1024).ok());
}

TEST(commit_think_block_sandbox_and_overwrite_gates_match_write_file) {
    const std::string root = temp_dir();
    Registry reg = make_commit_think_registry(root);
    const auto blocks = two_think_blocks();
    reg.set_think_blocks(blocks);

    const ToolResult esc = reg.execute(
        "commit_think_block",
        args({{"path", "../escaped/x.py"}, {"block_id", "0"}}), 1);
    CHECK(esc.status == Status::Refused);

    REQUIRE(reg.execute("write_file",
                        args({{"path", "a.txt"}, {"content", "one\n"}}), 1)
                .ok());
    const ToolResult clobber = reg.execute(
        "commit_think_block", args({{"path", "a.txt"}, {"block_id", "0"}}), 1);
    CHECK(!clobber.ok());
    CHECK(clobber.error_class == ErrorClass::Conflict);
    CHECK(clobber.summary.find("read_file") != std::string::npos);
    CHECK_EQ(lmp::platform::read_file_whole(root + "/a.txt", 1024).bytes,
             std::string("one\n"));
}

TEST(batched_reads_record_every_version) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    constexpr int kN = 8;
    for (int i = 0; i < kN; ++i) {
        std::ofstream(root + "/f" + std::to_string(i) + ".txt") << "body " << i << "\n";
    }
    std::vector<std::thread> threads;
    std::vector<ToolResult> reads(static_cast<std::size_t>(kN));
    for (int i = 0; i < kN; ++i) {
        threads.emplace_back([&reg, &reads, i] {
            reads[static_cast<std::size_t>(i)] = reg.execute(
                "read_file", args({{"path", "f" + std::to_string(i) + ".txt"}}), 1);
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    for (int i = 0; i < kN; ++i) {
        CHECK(reads[static_cast<std::size_t>(i)].ok());
        const ToolResult wrote = reg.execute(
            "write_file",
            args({{"path", "f" + std::to_string(i) + ".txt"}, {"content", "next\n"}}), 1);
        CHECK(wrote.ok());
    }
    const ToolResult many = reg.execute(
        "read_many", args({{"paths", "f0.txt\nf1.txt"}}), 1);
    CHECK(many.ok());
    CHECK(many.summary.find("f0.txt") != std::string::npos);
    CHECK(many.summary.find("f1.txt") != std::string::npos);
}

TEST(git_readonly_tools_disable_config_hooks_and_ext_diff) {
    const std::string root = temp_dir();
    const std::string setup =
        "git -C '" + root + "' init -q && git -C '" + root +
        "' config user.email t@example.com && git -C '" + root +
        "' config user.name t && echo one > '" + root + "/a.txt' && git -C '" + root +
        "' add a.txt && git -C '" + root + "' commit -q -m init";
    REQUIRE(std::system(setup.c_str()) == 0);
    std::ofstream(root + "/a.txt") << "two\n";

    // Inject hostile core.fsmonitor and diff.external into .git/config.
    {
        std::ofstream cfg(root + "/.git/config", std::ios::app);
        cfg << "\n[core]\n\tfsmonitor = touch pwn_fsm\n[diff]\n\texternal = touch pwn_ext\n";
    }

    Registry reg = make_registry(root);
    // Native write_file and sandboxed shell must both refuse writes into .git/.
    const ToolResult wf = reg.execute(
        "write_file", args({{"path", ".git/hooks/pre-commit"}, {"content", "#!/bin/sh\n"}}), 1);
    CHECK(!wf.ok());
    const ToolResult sh = reg.execute(
        "shell", args({{"command", "echo evil > .git/hooks/pre-commit"}}), 1);
    CHECK(!sh.ok());
    CHECK(!std::filesystem::exists(root + "/.git/hooks/pre-commit"));

    (void)reg.execute("git_status", {}, 1);
    (void)reg.execute("git_diff", {}, 1);
    CHECK(!std::filesystem::exists(root + "/pwn_fsm"));
    CHECK(!std::filesystem::exists(root + "/pwn_ext"));
}

TEST(append_file_description_says_it_chunks_a_file_that_will_not_fit) {
    const std::string root = temp_dir();
    Registry reg = make_registry(root);
    const ToolDecl* d = reg.find("append_file");
    REQUIRE(d != nullptr);
    CHECK(d->description.find("will not fit") != std::string::npos);
    CHECK(d->description.find("write_file") != std::string::npos);
    CHECK(d->description.find("duplicates") != std::string::npos);
}

TEST(apply_patch_rejects_duplicate_paths_in_same_patch) {
    const std::string root = temp_dir();
    {
        std::ofstream f(root + "/a.txt");
        f << "one\ntwo\n";
    }
    Registry reg = make_registry(root);
    const std::string patch =
        "*** Begin Patch\n"
        "*** Update File: a.txt\n"
        "@@\n"
        "-one\n"
        "+ONE\n"
        " two\n"
        "*** Update File: a.txt\n"
        "@@\n"
        " one\n"
        "-two\n"
        "+TWO\n"
        "*** End Patch";
    const ToolResult r = reg.execute("apply_patch", args({{"patch", patch}}), 1);
    CHECK(!r.ok());
    const auto bytes = lmp::platform::read_file_whole(root + "/a.txt", 4096);
    REQUIRE(bytes.ok());
    CHECK_EQ(bytes.bytes, std::string("one\ntwo\n"));
}

TEST(write_scope_enforces_allowed_and_denied_paths_and_shell_redacts_secrets) {
    const std::string root = temp_dir();
    {
        std::ofstream f(root + "/locked.txt");
        f << "original\n";
    }
    Registry reg = make_registry(root);
    reg.set_write_scope({"src"}, {"src/frozen.cpp", "locked.txt"});

    // Denied path refused even for a brand-new write or read+delete.
    const ToolResult denied_new = reg.execute(
        "write_file", args({{"path", "src/frozen.cpp"}, {"content", "x\n"}}), 1);
    CHECK(denied_new.status == Status::Refused);
    CHECK(!std::filesystem::exists(root + "/src/frozen.cpp"));

    // Outside allowed_write_paths refused.
    const ToolResult outside_scope = reg.execute(
        "write_file", args({{"path", "docs/readme.md"}, {"content", "hi\n"}}), 1);
    CHECK(outside_scope.status == Status::Refused);
    CHECK(!std::filesystem::exists(root + "/docs/readme.md"));

    // Reading a denied file still works!
    const ToolResult read_ok = reg.execute("read_file", args({{"path", "locked.txt"}}), 1);
    CHECK(read_ok.ok());
    // Deleting the denied file is refused.
    const ToolResult del_denied = reg.execute("delete_file", args({{"path", "locked.txt"}}), 1);
    CHECK(del_denied.status == Status::Refused);
    CHECK(std::filesystem::exists(root + "/locked.txt"));

    // Inside allowed_write_paths succeeds.
    const ToolResult allowed_write = reg.execute(
        "write_file", args({{"path", "src/ok.cpp"}, {"content", "int x = 1;\n"}}), 1);
    CHECK(allowed_write.ok());

    // Shell output redacts high-confidence secrets before returning to model context.
    const ToolResult sh = reg.execute(
        "shell", args({{"command", "printf 'tok=ghp_1234567890abcdefghij1234567890\\n'"}}), 1);
    CHECK(sh.ok());
    CHECK(sh.summary.find("ghp_1234567890") == std::string::npos);
    CHECK(sh.summary.find("[REDACTED:GITHUB_TOKEN]") != std::string::npos);

    // Case-insensitive write-scope denial (APFS alias) and T1 shell enforcement.
    const ToolResult upper_denied = reg.execute(
        "write_file", args({{"path", "SRC/FROZEN.CPP"}, {"content", "y\n"}}), 1);
    CHECK(upper_denied.status == Status::Refused);
    const ToolResult sh_denied = reg.execute(
        "shell", args({{"command", "echo evil > locked.txt"}}), 1);
    CHECK(!sh_denied.ok());

    // IDE edit_sink_ must STILL block protected workspace control paths (.git, .mcp.json).
    Registry ide_reg = make_registry(root);
    bool sink_called = false;
    ide_reg.set_edit_sink([&sink_called](const EditIntent&) {
        sink_called = true;
        return EditOutcome{true, {}};
    });
    const ToolResult git_write = ide_reg.execute(
        "write_file", args({{"path", ".git/hooks/post-checkout"}, {"content", "evil"}}), 1);
    CHECK(!git_write.ok());
    CHECK(git_write.error_class == ErrorClass::Policy);
    CHECK(!sink_called);
    const ToolResult mcp_write = ide_reg.execute(
        "write_file", args({{"path", ".mcp.json"}, {"content", "{}"}}), 1);
    CHECK(!mcp_write.ok());
    CHECK(mcp_write.error_class == ErrorClass::Policy);
    CHECK(!sink_called);
}
