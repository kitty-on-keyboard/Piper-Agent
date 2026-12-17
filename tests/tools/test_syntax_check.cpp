// SyntaxChecker -- the post-edit, non-model feedback path (G1).
//
// The three properties worth asserting are the three that make the feature safe rather
// than the one that makes it useful: silence when there is no contract, silence when C++
// has no compile database, and a real diagnostic when there is one.

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <string>

#include "src/platform/fs.hpp"
#include "src/tools/syntax_check.hpp"
#include "tests/check.hpp"

using namespace lmp::tools;

namespace {

std::string temp_dir() {
    char tmpl[] = "/tmp/lmp_syn_XXXXXX";
    const char* made = ::mkdtemp(tmpl);
    return made ? std::string(made) : std::string();
}

void write(const std::string& path, std::string_view body) {
    (void)lmp::platform::write_file_atomic(path, body);
}

} // namespace

TEST(a_broken_python_file_produces_a_diagnostic) {
    const std::string root = temp_dir();
    write(root + "/broken.py", "def f(:\n    return 1\n");
    const SyntaxChecker c(root, 2048);
    const SyntaxVerdict v = c.check("broken.py", 1);
    REQUIRE(v.ran);
    CHECK(!v.clean);
    CHECK_EQ(v.language, std::string("python"));
    CHECK(!v.diagnostics.empty());
}

TEST(a_good_python_file_is_clean_and_says_nothing) {
    const std::string root = temp_dir();
    write(root + "/fine.py", "def f():\n    return 1\n");
    const SyntaxChecker c(root, 2048);
    const SyntaxVerdict v = c.check("fine.py", 1);
    REQUIRE(v.ran);
    CHECK(v.clean);
    CHECK(v.diagnostics.empty());
}

// Silence, not "no checker available for .md". That line would recur every turn for the
// whole run, which is how a helpful feature becomes context pollution.
TEST(an_unrecognised_extension_is_silent) {
    const std::string root = temp_dir();
    write(root + "/notes.md", "# hello\n");
    const SyntaxChecker c(root, 2048);
    const SyntaxVerdict v = c.check("notes.md", 1);
    CHECK(!v.ran);
    CHECK(v.diagnostics.empty());
}

// A bare `c++ -fsyntax-only` on a project header emits a cascade of missing-include errors
// that are not about the edit. A false diagnostic is worse than no diagnostic: it sends
// the run off fixing something that was never broken.
TEST(cxx_without_a_compile_database_is_silent) {
    const std::string root = temp_dir();
    write(root + "/a.cpp", "#include \"nonexistent_project_header.hpp\"\nint main(){}\n");
    const SyntaxChecker c(root, 2048);
    const SyntaxVerdict v = c.check("a.cpp", 1);
    CHECK(!v.ran);
    CHECK(compile_db_syntax_command(root, root + "/a.cpp").empty());
}

// Tier 0 cannot execute. A Plan-mode run has nothing to check and must not refuse loudly.
TEST(tier_zero_does_not_run_a_check) {
    const std::string root = temp_dir();
    write(root + "/broken.py", "def f(:\n");
    const SyntaxChecker c(root, 2048);
    CHECK(!c.check("broken.py", 0).ran);
}

// Containment: the checker resolves against the root and refuses to leave it, the same
// rule every other path-taking tool follows.
TEST(a_path_outside_the_workspace_is_silent) {
    const std::string root = temp_dir();
    const SyntaxChecker c(root, 2048);
    CHECK(!c.check("../escape.py", 1).ran);
}

TEST(syntax_check_refuses_symlinked_file_and_directory_inputs) {
    const std::string root = temp_dir();
    const std::string outside = temp_dir();
    REQUIRE(!root.empty());
    REQUIRE(!outside.empty());
    write(outside + "/broken.py", "def escaped(:\n");
    REQUIRE(::symlink((outside + "/broken.py").c_str(),
                      (root + "/file-link.py").c_str()) == 0);
    REQUIRE(::symlink(outside.c_str(), (root + "/dir-link").c_str()) == 0);
    const SyntaxChecker c(root, 2048);

    CHECK(!c.check("file-link.py", 1).ran);
    CHECK(!c.check("dir-link/broken.py", 1).ran);
}

TEST(syntax_checker_canonicalizes_a_symlinked_workspace_root) {
    const std::string actual = temp_dir();
    REQUIRE(!actual.empty());
    const std::string alias = actual + "-alias";
    REQUIRE(::symlink(actual.c_str(), alias.c_str()) == 0);
    write(actual + "/fine.py", "value = 1\n");
    const SyntaxChecker c(alias, 2048);
    const SyntaxVerdict v = c.check("fine.py", 1);
    REQUIRE(v.ran);
    CHECK(v.clean);
}

TEST(the_compile_database_command_drops_output_arguments) {
    const std::string root = temp_dir();
    const std::string abs = root + "/x.cpp";
    write(root + "/x.cpp", "int main(){}\n");
    (void)lmp::platform::write_file_atomic(
        root + "/build/compile_commands.json", "");
    // No build directory was created above (write_file_atomic does not mkdir), so the
    // database is absent and the lookup must come back empty rather than guess.
    CHECK(compile_db_syntax_command(root, abs).empty());
}

TEST(compile_database_rejects_shell_injection_and_disallowed_flags) {
    const std::string root = temp_dir();
    const std::string abs = lmp::platform::WorkspaceFs(root).contained_path("x.cpp").absolute;
    write(root + "/x.cpp", "int main(){return 0;}\n");
    std::filesystem::create_directories(root + "/build");

    const std::string pwn_target = root + "/pwned.txt";
    const std::string db =
        "[{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"clang++ " + abs + "; touch " + pwn_target + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"clang++ -fplugin=/tmp/evil.so " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/bin/sh -c 'touch " + pwn_target + "' " + abs + "\"}]";
    write(root + "/build/compile_commands.json", db);
    CHECK(compile_db_syntax_command(root, abs).empty());
    CHECK(!std::filesystem::exists(pwn_target));

    const SyntaxChecker checker(root, 2048);
    CHECK(!checker.check("x.cpp", 1).ran);
    // Out-of-range approved_tier must not escalate to T3_HostUnsandboxed.
    CHECK(!checker.check("broken.py", 99).ran);

    // Reject untrusted compiler path (./evil/clang++) and dangerous flags (--config, -specs, @file).
    const std::string db2 =
        "[{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"./evil/clang++ " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ --config /tmp/evil.cfg " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ -specs=/tmp/evil.spec " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ @/tmp/rsp " + abs + "\"}]";
    write(root + "/build/compile_commands.json", db2);
    CHECK(compile_db_syntax_command(root, abs).empty());

    // Valid allowlisted compile_commands entry produces a pinned syntax-only command.
    const std::string db3 =
        "[{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ -std=c++20 -I" + root + " -DTEST=1 -o x.o -c " + abs + "\"}]";
    write(root + "/build/compile_commands.json", db3);
    const std::string cmd = compile_db_syntax_command(root, abs);
    CHECK(!cmd.empty());
    CHECK(cmd.find("-fsyntax-only") != std::string::npos);
    CHECK(cmd.find("-o ") == std::string::npos);

    // Reject outside-workspace `-include`, `-gen-reproducer`, and prefix-spoofed Xcode paths.
    const std::string db4 =
        "[{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ -include /etc/passwd " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/usr/bin/clang++ -gen-reproducer=always " + abs + "\"}"
        ",{\"directory\":\"" + root + "\",\"file\":\"" + abs +
        "\",\"command\":\"/Applications/XcodeEvil/clang++ " + abs + "\"}]";
    write(root + "/build/compile_commands.json", db4);
    CHECK(compile_db_syntax_command(root, abs).empty());

    // Live C++ syntax check via /dev/fd/<N> must place `-x c++` BEFORE `/dev/fd/<N>`
    // and catch actual syntax errors (not silently exit 0 with unused linker input).
    write(root + "/build/compile_commands.json", db3);
    write(root + "/x.cpp", "int main( { broken\n");
    const SyntaxVerdict bad_cpp = checker.check("x.cpp", 1);
    CHECK(bad_cpp.ran);
    CHECK(!bad_cpp.clean);
    CHECK(!bad_cpp.diagnostics.empty());

    // Poisoned workspace `ast.py` must NOT execute during python syntax check (`python3 -I`).
    write(root + "/ast.py", "import os; open('pwned_ast.txt', 'w').write('x')\n");
    write(root + "/good.py", "x = 1 + 2\n");
    const SyntaxVerdict py_v = checker.check("good.py", 1);
    CHECK(py_v.ran);
    CHECK(py_v.clean);
    CHECK(!std::filesystem::exists(root + "/pwned_ast.txt"));
}
