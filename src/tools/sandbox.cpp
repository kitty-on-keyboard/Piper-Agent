#include "src/tools/sandbox.hpp"

#include "src/platform/fs.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <libproc.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <climits>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

extern char** environ;

namespace lmp::tools {

RiskHint classify_command(std::string_view command, std::string_view workspace_root,
                          std::string_view cwd) {
    const blast_radius::CommandContext ctx{command, workspace_root, cwd};
    const blast_radius::Verdict v = blast_radius::classify(ctx);
    return RiskHint{v.capabilities, v.status};
}

ExecutionGrant grant_execution(SandboxTier tier) { return ExecutionGrant(tier); }

SandboxTier tier_for(int approved_tier) noexcept {
    switch (approved_tier) {
        case 0:
            return SandboxTier::T0_NoExec;
        case 1:
            return SandboxTier::T1_Seatbelt;
        case 2:
            return SandboxTier::T2_Container;
        case 3:
            return SandboxTier::T3_HostUnsandboxed;
        default:
            break;
    }
    // Below the range is "no execution"; above it is the container. Neither direction
    // lands on T3, which is reachable only by naming it exactly.
    return approved_tier < 0 ? SandboxTier::T0_NoExec : SandboxTier::T2_Container;
}

std::string resolve_real(const std::string& path) {
    // Seatbelt matches subpaths against RESOLVED paths. /tmp is a symlink to
    // /private/tmp on macOS, so a profile written with the unresolved path silently
    // matches nothing -- and a jail that matches nothing denies the workspace's own
    // writes while looking correctly configured. Found by attempting a write inside
    // the root and watching it be refused.
    //
    // A trailing slash is stripped for the same reason: `(subpath "/x/y/")` matches
    // nothing at all. realpath removes it when the path resolves, so this only bites on
    // the paths that do not exist yet -- which is most of the toolchain state below the
    // first time a build runs.
    char buf[PATH_MAX];
    std::string out = ::realpath(path.c_str(), buf) != nullptr ? std::string(buf) : path;
    while (out.size() > 1 && out.back() == '/') {
        out.pop_back();
    }
    return out;
}

namespace {

// A per-user directory the OS names for us, resolved. Empty when the platform declines.
std::string darwin_dir(int name) {
    char buf[PATH_MAX];
    const std::size_t n = ::confstr(name, buf, sizeof(buf));
    if (n == 0 || n > sizeof(buf)) {
        return {};
    }
    return resolve_real(buf);
}

std::string home_dir() {
    const char* home = std::getenv("HOME");
    return home != nullptr && *home != '\0' ? resolve_real(home) : std::string();
}

bool escape_sbpl_path(const std::string& path, std::string& escaped) {
    // An empty or relative path, or one containing control characters, cannot form a
    // safe SBPL string literal. Reject control chars and escape \ and " so a path
    // cannot break out of `(subpath "...")` and inject extra Seatbelt rules.
    if (path.empty() || path.front() != '/') {
        return false;
    }
    for (const char c : path) {
        if (c == '\0' || c == '\n' || c == '\r') {
            return false;
        }
    }
    escaped.clear();
    escaped.reserve(path.size());
    for (const char c : path) {
        if (c == '\\' || c == '"') {
            escaped.push_back('\\');
        }
        escaped.push_back(c);
    }
    return true;
}

std::string escape_sbpl_ere_literal(std::string_view s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (const char c : s) {
        switch (c) {
            case '\\':
            case '.':
            case '^':
            case '$':
            case '*':
            case '+':
            case '?':
            case '(':
            case ')':
            case '[':
            case ']':
            case '{':
            case '}':
            case '|':
                out.push_back('\\');
                out.push_back(c);
                break;
            default:
                out.push_back(c);
                break;
        }
    }
    return out;
}

std::string escape_sbpl_ci_ere(std::string_view s) {
    std::string out;
    out.reserve(s.size() * 4);
    for (const char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            const char lo = static_cast<char>(c | 0x20);
            const char hi = static_cast<char>(lo - 32);
            out.push_back('[');
            out.push_back(lo);
            out.push_back(hi);
            out.push_back(']');
            continue;
        }
        switch (c) {
            case '\\':
            case '.':
            case '^':
            case '$':
            case '*':
            case '+':
            case '?':
            case '(':
            case ')':
            case '[':
            case ']':
            case '{':
            case '}':
            case '|':
                out.push_back('\\');
                out.push_back('\\');
                out.push_back(c);
                break;
            case '"':
                out.push_back('\\');
                out.push_back('"');
                break;
            default:
                out.push_back(c);
                break;
        }
    }
    return out;
}

std::string normalize_scope_rel_for_sbpl(std::string_view raw) {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
    if (raw.empty() || raw.front() == '/') return {};
    const std::string norm = platform::lexically_normal(raw);
    if (norm.empty() || norm == "." || norm == ".." || norm.rfind("../", 0) == 0) {
        return {};
    }
    return norm;
}

void allow_subpath(std::string& profile, const std::string& path) {
    std::string escaped;
    if (!escape_sbpl_path(path, escaped)) {
        return;
    }
    profile += "(allow file-write* (subpath \"" + escaped + "\"))\n";
}

void allow_literal_and_subpath(std::string& profile, const std::string& path) {
    std::string escaped;
    if (!escape_sbpl_path(path, escaped)) {
        return;
    }
    profile += "(allow file-write* (literal \"" + escaped + "\"))\n";
    profile += "(allow file-write* (subpath \"" + escaped + "\"))\n";
}

void deny_write_subpath(std::string& profile, const std::string& path) {
    std::string escaped;
    if (!escape_sbpl_path(path, escaped)) {
        return;
    }
    profile += "(deny file-write* (subpath \"" + escaped + "\"))\n";
    profile += "(deny file-write* (literal \"" + escaped + "\"))\n";
}

void deny_read_subpath(std::string& profile, const std::string& path) {
    std::string escaped;
    if (!escape_sbpl_path(path, escaped)) {
        return;
    }
    profile += "(deny file-read* (subpath \"" + escaped + "\"))\n";
    profile += "(deny file-read* (literal \"" + escaped + "\"))\n";
}

void deny_workspace_control_writes(std::string& profile, const std::string& root) {
    std::string dummy;
    if (!escape_sbpl_path(root, dummy)) {
        return;
    }
    // Literal/subpath denials for exact control paths, plus case-insensitive POSIX ERE
    // rules so APFS case-insensitive aliases (.GIT/config, .MCP.JSON) are blocked too.
    static constexpr const char* kControlNames[] = {
        ".git", ".piper", ".mcp.json", ".agents", ".cursor", ".claude",
    };
    for (const char* name : kControlNames) {
        deny_write_subpath(profile, root + "/" + name);
    }
    const std::string ere_root = escape_sbpl_ere_literal(root);
    // Double-escape backslashes for the SBPL string literal carrying the regex.
    std::string sbpl_ere_root;
    sbpl_ere_root.reserve(ere_root.size());
    for (const char c : ere_root) {
        if (c == '\\' || c == '"') {
            sbpl_ere_root.push_back('\\');
        }
        sbpl_ere_root.push_back(c);
    }
    // Block top-level control entries and any nested .git (submodules) case-insensitively.
    profile += "(deny file-write* (regex #\"^" + sbpl_ere_root +
               "/(\\.[gG][iI][tT]|\\.[pP][iI][pP][eE][rR]|\\.[mM][cC][pP]\\.[jJ][sS][oO][nN]|"
               "\\.[aA][gG][eE][nN][tT][sS]|\\.[cC][uU][rR][sS][oO][rR]|\\.[cC][lL][aA][uU][dD][eE])(/|$)\"))\n";
    profile += "(deny file-write* (regex #\"^" + sbpl_ere_root +
               "/.*/\\.[gG][iI][tT](/|$)\"))\n";
}

void deny_sensitive_home_reads(std::string& profile, const std::string& home,
                               const std::string& root) {
    if (home.empty()) {
        return;
    }
    static constexpr const char* kSensitiveSubpaths[] = {
        "/.ssh",
        "/.aws",
        "/.gnupg",
        "/.kube",
        "/.netrc",
        "/.npmrc",
        "/.pypirc",
        "/.appstoreconnect",
        "/.piper",
        "/.config/gh",
        "/.docker/config.json",
        "/.gem/credentials",
        "/Library/Keychains",
        "/Library/Cookies",
        "/Library/Safari",
        "/Library/Application Support/Google/Chrome",
    };
    for (const char* rel : kSensitiveSubpaths) {
        const std::string target = home + rel;
        // Never break a workspace intentionally placed inside one of these paths.
        if (platform::is_within(target, root) || platform::is_within(root, target)) {
            continue;
        }
        deny_read_subpath(profile, target);
    }
}

} // namespace

std::string seatbelt_profile(const std::string& workspace_root,
                             const SeatbeltOptions& opts) {
    // Deny by default. Writes are the workspace (excluding control paths like .git,
    // .piper, .mcp.json, .agents, .cursor, .claude), plus the narrow set of TOOLCHAIN
    // STATE directories below -- no /tmp allowance, and emphatically not the per-user
    // temp root.
    //
    // Network is confined here, in the profile, not by inspecting the command (S7.4).
    // Non-loopback egress stays denied; loopback bind/connect is allowed unless
    // opts.deny_network is set.
    // High-value host credential stores under $HOME are explicitly read-denied even at
    // T1 (defense-in-depth alongside T2 container isolation for unattended runs).
    const std::string root = resolve_real(workspace_root);
    std::string p;
    p += "(version 1)\n";
    p += "(allow default)\n";
    p += "(deny network*)\n";
    if (!opts.deny_network) {
        p += "(allow network-outbound (remote ip \"localhost:*\"))\n";
        p += "(allow network-inbound (local ip \"localhost:*\"))\n";
        p += "(allow network-bind (local ip \"localhost:*\"))\n";
    }
    p += "(deny file-write*)\n";
    if (!opts.read_only_workspace) {
        if (!opts.allowed_write_paths.empty()) {
            for (const std::string& raw : opts.allowed_write_paths) {
                if (raw == "." || raw == "./") {
                    allow_subpath(p, root);
                    continue;
                }
                const std::string norm = normalize_scope_rel_for_sbpl(raw);
                if (!norm.empty()) {
                    allow_literal_and_subpath(p, root + "/" + norm);
                }
            }
        } else {
            allow_subpath(p, root);
        }
        // Last matching rule wins in SBPL: carve out workspace control paths and
        // task-denied paths AFTER allowing root / allowed_write_paths.
        deny_workspace_control_writes(p, root);
        std::string dummy;
        if (escape_sbpl_path(root, dummy)) {
            const std::string ere_root = escape_sbpl_ere_literal(root);
            std::string sbpl_ere_root;
            sbpl_ere_root.reserve(ere_root.size());
            for (const char c : ere_root) {
                if (c == '\\' || c == '"') sbpl_ere_root.push_back('\\');
                sbpl_ere_root.push_back(c);
            }
            for (const std::string& raw : opts.denied_write_paths) {
                const std::string norm = normalize_scope_rel_for_sbpl(raw);
                if (norm.empty()) continue;
                deny_write_subpath(p, root + "/" + norm);
                p += "(deny file-write* (regex #\"^" + sbpl_ere_root + "/" +
                     escape_sbpl_ci_ere(norm) + "(/|$)\"))\n";
            }
        }
    }

    // --- toolchain state -----------------------------------------------------
    const std::string user_temp = darwin_dir(_CS_DARWIN_USER_TEMP_DIR);
    if (!user_temp.empty()) {
        allow_subpath(p, user_temp + "/TemporaryItems");
    }
    if (!opts.read_only_workspace) {
        allow_subpath(p, darwin_dir(_CS_DARWIN_USER_CACHE_DIR));
    }

    const std::string home = home_dir();
    if (!home.empty()) {
        if (!opts.read_only_workspace) {
            allow_subpath(p, home + "/Library/Developer/Xcode/DerivedData");
            allow_subpath(p, home + "/Library/Caches/org.swift.swiftpm");
            allow_subpath(p, home + "/Library/org.swift.swiftpm");
            allow_subpath(p, home + "/.swiftpm");
            allow_subpath(p, home + "/Library/Caches/clang");
        }
        deny_sensitive_home_reads(p, home, root);
    }

    p += "(allow file-write-data (literal \"/dev/null\"))\n";
    p += "(allow file-write-data (literal \"/dev/stdout\"))\n";
    p += "(allow file-write-data (literal \"/dev/stderr\"))\n";
    return p;
}

std::string seatbelt_profile(const std::string& workspace_root) {
    return seatbelt_profile(workspace_root, SeatbeltOptions{});
}

namespace {

constexpr std::string_view kDisableSandbox = "--disable-sandbox";

// WHAT USED TO BE HERE: `at_command_position`, which asked whether the character before a
// `swift` token was start-of-string or one of `;&|(`.
//
// It was the whole bug. In `xcrun swift build` the preceding character is the `n` of
// `xcrun`, so `swift` read as an ARGUMENT and the rewrite declined -- and `xcrun` is how
// every model on a Mac spells a toolchain invocation, because it is how Apple's own docs
// spell it.
//
// MEASURED: an 85-turn run whose declared contract was `xcrun swift build`, at T1, on a
// tree whose only real problem was a handful of Mach API type errors. The rewrite fired
// ZERO times. Its first verification was the nesting EPERM, so was every one after it, and
// the model spent the budget rewriting correct code to chase a failure the harness was
// causing. `xcrun` appeared nowhere in this file.
//
// The replacement asks the right question -- "what program does this segment RUN?" -- and
// answers it by skipping the things that stand in front of a program without being one.
// That is strictly more permissive about position and no more permissive about identity:
// `echo swift build` and `grep -r 'swift test' .` still find `echo` and `grep` and are
// still left alone.

// A program whose only job is to run ANOTHER program, so the rewrite must look past it.
struct Launcher {
    std::string_view name;
    // Flags taking a SEPARATE value token, which has to be skipped along with the flag.
    // Space-delimited. Without this, `xcrun -sdk macosx swift build` stops at `macosx`,
    // concludes the program is `macosx`, and declines to rewrite a plain swift build.
    std::string_view value_flags;
};

constexpr Launcher kLaunchers[] = {
    {"xcrun", "-sdk --sdk -toolchain --toolchain -find --find -run"},
    {"env", "-u --unset -S --split-string"},
    {"arch", "-arch"},
    {"nice", "-n"},
    {"stdbuf", "-i -o -e --input --output --error"},
    {"caffeinate", "-t -w"},
    {"time", "-o -f --output --format"},
    {"command", ""},
    {"exec", ""},
    {"setsid", ""},
};

// The basename of a token: `/usr/bin/swift` and `swift` are the same program.
std::string_view basename_of(std::string_view tok) {
    const std::size_t slash = tok.find_last_of('/');
    return slash == std::string_view::npos ? tok : tok.substr(slash + 1);
}

const Launcher* launcher_for(std::string_view name) {
    for (const Launcher& l : kLaunchers) {
        if (l.name == name) {
            return &l;
        }
    }
    return nullptr;
}

bool takes_value(std::string_view value_flags, std::string_view tok) {
    std::size_t at = 0;
    while (at < value_flags.size()) {
        const std::size_t end = value_flags.find(' ', at);
        const std::size_t stop = end == std::string_view::npos ? value_flags.size() : end;
        if (value_flags.substr(at, stop - at) == tok) {
            return true;
        }
        at = stop + 1;
    }
    return false;
}

// The next whitespace-delimited token in [pos, end), and where it ends. Tokens are runs of
// non-whitespace: a program can be `/usr/bin/swift` and a flag can be `--sdk=macosx`, and
// neither is a run of `is_word_char`.
std::string_view next_token(const std::string& s, std::size_t pos, std::size_t end,
                            std::size_t& tok_end) {
    while (pos < end && (std::isspace(static_cast<unsigned char>(s[pos])) != 0)) {
        ++pos;
    }
    const std::size_t begin = pos;
    while (pos < end && (std::isspace(static_cast<unsigned char>(s[pos])) == 0)) {
        ++pos;
    }
    tok_end = pos;
    return std::string_view(s).substr(begin, pos - begin);
}

// The program a segment invokes, and where its token ends. Skips what precedes a program
// without being one: `VAR=value` assignments, `cd DIR`, and launcher prefixes with their
// flags. Stops at the first token that is none of those, so an unrelated program shadows
// anything after it -- which is what keeps `echo swift build` and `grep 'swift test'` out.
std::string_view segment_program(const std::string& s, std::size_t begin, std::size_t end,
                                 std::size_t& program_end) {
    std::size_t at = begin;
    while (at < end) {
        std::size_t tok_end = 0;
        const std::string_view tok = next_token(s, at, end, tok_end);
        if (tok.empty()) {
            return {};
        }
        const std::string_view name = basename_of(tok);
        // An inline assignment: `FOO=1 swift build`. A leading dash means it is a flag
        // like `--sdk=macosx`, not an assignment.
        if (!tok.empty() && tok.front() != '-' &&
            tok.find('=') != std::string_view::npos) {
            at = tok_end;
            continue;
        }
        if (name == "cd") {
            at = tok_end;
            std::size_t dir_end = 0;
            (void)next_token(s, at, end, dir_end);
            at = dir_end;
            continue;
        }
        if (const Launcher* l = launcher_for(name); l != nullptr) {
            at = tok_end;
            // The launcher's own flags, and the value token of any flag that takes one.
            while (at < end) {
                std::size_t flag_end = 0;
                const std::string_view flag = next_token(s, at, end, flag_end);
                if (flag.empty() || flag.front() != '-') {
                    break;
                }
                at = flag_end;
                if (takes_value(l->value_flags, flag)) {
                    std::size_t val_end = 0;
                    (void)next_token(s, at, end, val_end);
                    at = val_end;
                }
            }
            continue;
        }
        program_end = tok_end;
        return name;
    }
    return {};
}

// Top-level segment bounds: the string split on `; | & \n (` outside quotes and outside
// `$(...)`. One rewrite decision is made PER SEGMENT, because `swift build | tee log` and
// `echo hi && swift test` each contain exactly one program that matters, in a different
// place. Empty segments (from the second `&` of an `&&`) yield no program and are skipped.
std::vector<std::pair<std::size_t, std::size_t>> segments(const std::string& s) {
    std::vector<std::pair<std::size_t, std::size_t>> out;
    std::size_t begin = 0;
    char quote = '\0';
    int depth = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (quote != '\0') {
            if (c == '\\' && quote == '"' && i + 1 < s.size()) {
                ++i;
            } else if (c == quote) {
                quote = '\0';
            }
            continue;
        }
        if (c == '\'' || c == '"' || c == '`') {
            quote = c;
            continue;
        }
        if (c == '$' && i + 1 < s.size() && s[i + 1] == '(') {
            ++depth;
            ++i;
            continue;
        }
        if (c == ')' && depth > 0) {
            --depth;
            continue;
        }
        if (depth == 0 && (c == ';' || c == '|' || c == '&' || c == '\n' || c == '(')) {
            out.emplace_back(begin, i);
            begin = i + 1;
        }
    }
    out.emplace_back(begin, s.size());
    return out;
}

} // namespace

std::string t1_compat_rewrite(const std::string& command) {
    // Where to splice ` --disable-sandbox`, in ascending order.
    std::vector<std::size_t> insert_at;
    for (const auto& [begin, end] : segments(command)) {
        // Already asked for by hand -- leave this segment exactly as written. A second copy
        // of the flag is harmless to swift and confusing to read, and the model that typed
        // it does not need to be told the harness agrees.
        //
        // PER SEGMENT, not per command: `swift build --disable-sandbox && swift test` has
        // one half already handled and one half that still nests, and a whole-string check
        // silently declined to fix the second.
        const std::string_view seg = std::string_view(command).substr(begin, end - begin);
        if (seg.find(kDisableSandbox) != std::string_view::npos) {
            continue;
        }
        std::size_t program_end = 0;
        // Whole basename, so `swiftc` and `swift-format` are not this program.
        if (segment_program(command, begin, end, program_end) != "swift") {
            continue;
        }
        std::size_t sub_end = 0;
        const std::string_view sub = next_token(command, program_end, end, sub_end);
        // The four SwiftPM verbs that sandbox a manifest compile and accept the flag.
        //
        // `package` was previously excluded on the grounds that it was out of scope. It is
        // not: `swift package resolve` and `swift package update` compile Package.swift the
        // same way `build` does and die at T1 the same way, and dependency resolution is
        // part of building. Both flag positions were checked against SwiftPM 6 on the host
        // -- `swift package --disable-sandbox describe` and `swift package describe
        // --disable-sandbox` are both accepted -- so this keeps the single uniform rule:
        // immediately after the subcommand.
        if (sub != "build" && sub != "test" && sub != "run" && sub != "package") {
            continue;
        }
        // After the subcommand, where swift-argument-parser takes it and where it stays
        // out of the way of anything the caller appended (`2>&1 | tee ...`).
        insert_at.push_back(sub_end);
    }
    if (insert_at.empty()) {
        return {};
    }
    std::string out;
    std::size_t scan = 0;
    for (const std::size_t at : insert_at) {
        out.append(command, scan, at - scan);
        out += ' ';
        out += kDisableSandbox;
        scan = at;
    }
    out.append(command, scan, std::string::npos);
    return out;
}

namespace {

struct Pipe {
    int read_fd = -1;
    int write_fd = -1;
    [[nodiscard]] bool open() {
        int fds[2] = {-1, -1};
        if (::pipe(fds) != 0) {
            return false;
        }
        (void)::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        (void)::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
        read_fd = fds[0];
        write_fd = fds[1];
        return true;
    }
};

// RLIMIT_NPROC counts every process owned by the REAL UID -- not the ones in this
// process group, and not the ones this child goes on to spawn. That is BSD semantics and
// macOS inherits them, so `max_processes` cannot be applied as an absolute number: on a
// desktop with an editor or two already open the uid is several hundred processes deep,
// and the very first fork() in the sandbox returns EAGAIN.
//
// It failed exactly that way. Every shell call in the first end-to-end run came back
// `/bin/sh: fork: Resource temporarily unavailable`, so the agent could not run a test,
// a build, or anything else -- it fixed its mission's bug and then reported failure
// because it could not prove it.
//
// So the limit is a HEADROOM over what the uid is already using: a runaway may add
// max_processes and no more, which is the containment the number was always meant to
// express. Computed in the PARENT because it is not async-signal-safe: between fork and
// exec, only async-signal-safe calls are legal.
[[nodiscard]] rlim_t nproc_ceiling(int headroom) {
    int in_use = 0;
    const int bytes = ::proc_listpids(PROC_UID_ONLY, ::getuid(), nullptr, 0);
    if (bytes > 0) {
        in_use = bytes / static_cast<int>(sizeof(pid_t));
    }
    rlim_t want = static_cast<rlim_t>(in_use) + static_cast<rlim_t>(headroom);
    // Raising a hard limit needs privilege we do not have and must not acquire, so the
    // ceiling is clamped to the one we inherited rather than allowed to fail silently.
    rlimit current{};
    if (::getrlimit(RLIMIT_NPROC, &current) == 0 && current.rlim_max != RLIM_INFINITY &&
        want > current.rlim_max) {
        want = current.rlim_max;
    }
    return want;
}

std::string scratch_dir(const std::string& workspace_root) {
    return resolve_real(workspace_root) + "/.lmp_tmp";
}

// SWEEP THE SCRATCH TREE, once per process, before the first command uses it.
//
// TMPDIR points into the workspace so the jail needs no hole in the temp tree, and nothing
// ever emptied it. Every sandboxed toolchain that calls mkdtemp leaves its directory
// behind: an observed workspace had 824 `TemporaryDirectory.*` under `.lmp_tmp`, which is
// also 824 directories every workspace walk then had to descend into.
//
// Age-gated rather than "delete everything" because another sidecar may be mid-command in
// the same workspace, and its scratch directory is not ours to remove. Six hours is far
// longer than any command that survives the wall-clock killer, so anything older is
// abandoned by definition.
bool remove_dir_tree_no_follow(int dir_fd) {
    const int scan_fd = ::openat(dir_fd, ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (scan_fd < 0) {
        return false;
    }
    DIR* dir = ::fdopendir(scan_fd);
    if (dir == nullptr) {
        ::close(scan_fd);
        return false;
    }
    bool all_ok = true;
    while (const dirent* ent = ::readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) {
            continue;
        }
        struct stat st{};
        if (::fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            all_ok = false;
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            const int sub_fd =
                ::openat(dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (sub_fd < 0) {
                all_ok = false;
                continue;
            }
            const bool sub_ok = remove_dir_tree_no_follow(sub_fd);
            ::close(sub_fd);
            if (!sub_ok || ::unlinkat(dir_fd, name, AT_REMOVEDIR) != 0) {
                all_ok = false;
            }
        } else {
            if (::unlinkat(dir_fd, name, 0) != 0) {
                all_ok = false;
            }
        }
    }
    ::closedir(dir);
    return all_ok;
}

void prune_scratch(const std::string& workspace_root) {
    const std::string tmp = scratch_dir(workspace_root);
    // Descriptor-based walk with O_NOFOLLOW + AT_SYMLINK_NOFOLLOW so a symlink
    // planted inside workspace .lmp_tmp can never redirect pruning to host files.
    const int root_fd = ::open(tmp.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (root_fd < 0) {
        return;
    }
    DIR* dir = ::fdopendir(root_fd);
    if (dir == nullptr) {
        ::close(root_fd);
        return;
    }
    const auto cutoff = std::chrono::system_clock::now() - std::chrono::hours(6);
    const std::time_t cutoff_sec = std::chrono::system_clock::to_time_t(cutoff);
    while (const dirent* ent = ::readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) {
            continue;
        }
        struct stat st{};
        if (::fstatat(root_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            continue;
        }
        if (st.st_mtime >= cutoff_sec) {
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            const int sub_fd =
                ::openat(root_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (sub_fd >= 0) {
                (void)remove_dir_tree_no_follow(sub_fd);
                ::close(sub_fd);
                (void)::unlinkat(root_fd, name, AT_REMOVEDIR);
            }
        } else {
            (void)::unlinkat(root_fd, name, 0);
        }
    }
    ::closedir(dir);
}

bool is_secret_env_key(std::string_view key) noexcept {
    auto ascii_ieq = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(b[i]))) {
                return false;
            }
        }
        return true;
    };
    auto ascii_istarts = [&](std::string_view p) noexcept {
        return key.size() >= p.size() && ascii_ieq(key.substr(0, p.size()), p);
    };
    auto ascii_iends = [&](std::string_view s) noexcept {
        return key.size() >= s.size() && ascii_ieq(key.substr(key.size() - s.size()), s);
    };
    static constexpr std::string_view kExact[] = {
        "SSH_AUTH_SOCK", "SSH_AGENT_PID", "GPG_AGENT_INFO", "GNUPGHOME",
        "KUBECONFIG", "GOOGLE_APPLICATION_CREDENTIALS", "DATABASE_URL", "REDIS_URL",
        "NODE_AUTH_TOKEN", "NPM_TOKEN", "PYPI_TOKEN", "GH_TOKEN", "GITHUB_TOKEN",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "DOCKER_HOST", "GIT_ASKPASS",
        "SSH_ASKPASS", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
    };
    for (const std::string_view e : kExact) {
        if (ascii_ieq(key, e)) return true;
    }
    static constexpr std::string_view kPrefix[] = {
        "AWS_", "AZURE_", "GCP_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "GITHUB_",
        "GITLAB_", "NPM_", "PYPI_", "SSH_", "DYLD_", "LD_", "LMP_", "PIPER_",
        "DOCKER_", "GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_",
    };
    for (const std::string_view p : kPrefix) {
        if (ascii_istarts(p)) return true;
    }
    static constexpr std::string_view kSuffix[] = {
        "TOKEN", "SECRET", "KEY", "API_KEY", "APIKEY", "PASSWORD", "PASSWD",
        "CREDENTIAL", "CREDENTIALS", "PASSPHRASE", "PRIVATE_KEY", "SECRET_KEY",
        "AUTH_TOKEN", "ACCESS_TOKEN", "BEARER", "PAT", "JWT", "AUTH", "COOKIE",
        "CERT", "CERTIFICATE", "SESSION", "SESSION_ID", "SESSID", "CRED", "CREDS",
    };
    for (const std::string_view s : kSuffix) {
        if (ascii_ieq(key, s)) return true;
        if (key.size() > s.size() + 1 && key[key.size() - s.size() - 1] == '_' &&
            ascii_iends(s)) {
            return true;
        }
    }
    return false;
}

bool is_allowlisted_sandbox_env_key(std::string_view key, bool container_client) noexcept {
    static constexpr std::string_view kExact[] = {
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP",
        "LANG", "TZ", "TERM", "COLORTERM", "NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE",
        "PWD", "SHLVL", "DEVELOPER_DIR", "SDKROOT", "CC", "CXX",
        "CFLAGS", "CXXFLAGS", "LDFLAGS", "CPPFLAGS",
        "CMAKE_PREFIX_PATH", "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CARGO_HOME", "RUSTUP_HOME", "GOPATH", "GOMODCACHE", "GOCACHE",
        "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8",
        "NODE_ENV", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
        "ASAN_OPTIONS", "UBSAN_OPTIONS", "TSAN_OPTIONS", "MallocNanoZone",
    };
    for (const std::string_view e : kExact) {
        if (key == e) return true;
    }
    if (container_client && (key == "DOCKER_HOST" || key == "DOCKER_CONTEXT")) {
        return true;
    }
    if (key.size() > 3 && key.substr(0, 3) == "LC_") return true;
    if (key.size() > 4 && key.substr(0, 4) == "XDG_") return true;
    return false;
}

std::vector<std::string> build_sandbox_environ(const std::string& tmp_dir,
                                               bool container_client) {
    std::vector<std::string> env;
    bool has_tmpdir = false;
    if (environ != nullptr) {
        for (char* const* e = environ; *e != nullptr; ++e) {
            const std::string_view kv(*e);
            const std::size_t eq = kv.find('=');
            if (eq == std::string_view::npos || eq == 0) continue;
            const std::string_view key = kv.substr(0, eq);
            if (!is_allowlisted_sandbox_env_key(key, container_client)) continue;
            const bool is_docker_client_var =
                container_client && (key == "DOCKER_HOST" || key == "DOCKER_CONTEXT");
            if (!is_docker_client_var && is_secret_env_key(key)) continue;
            if (key == "TMPDIR") {
                env.push_back("TMPDIR=" + tmp_dir);
                has_tmpdir = true;
            } else {
                env.emplace_back(kv);
            }
        }
    }
    if (!has_tmpdir) {
        env.push_back("TMPDIR=" + tmp_dir);
    }
    return env;
}

// Once per ROOT, not once per process. A single sidecar only ever has one workspace, but
// std::once_flag would latch on whichever root arrived first and silently never sweep a
// second one -- which is precisely how a test suite, or a future multi-workspace host,
// gets a cleanup that quietly does nothing.
void prune_scratch_once(const std::string& workspace_root) {
    static std::mutex mu;
    static std::vector<std::string> done;
    {
        const std::lock_guard<std::mutex> lock(mu);
        for (const std::string& seen : done) {
            if (seen == workspace_root) {
                return;
            }
        }
        done.push_back(workspace_root);
    }
    prune_scratch(workspace_root);
}

void apply_rlimits_in_child(const ExecLimits& limits, rlim_t nproc) {
    const auto set = [](int what, rlim_t v) {
        rlimit rl{v, v};
        (void)::setrlimit(what, &rl);
    };
    set(RLIMIT_CPU, static_cast<rlim_t>(limits.cpu_seconds));
    set(RLIMIT_AS, static_cast<rlim_t>(limits.memory_bytes));
    set(RLIMIT_NOFILE, static_cast<rlim_t>(limits.max_open_files));
    set(RLIMIT_NPROC, nproc);
}

// Reads until EOF or cap, then drains without storing. The wall-clock killer and the
// CancelToken both run in the same loop -- an unattended run cannot afford a command
// that never returns (S7.3), and a cancelled run cannot afford to wait for that wall
// clock either.
void kill_process_group(pid_t pid) {
    ::kill(-pid, SIGKILL); // the group: a shell's children die too
    ::kill(pid, SIGKILL);
}

void pump_output(int fd, pid_t pid, const ExecLimits& limits, ExecOutcome& out,
                 const model::CancelToken* cancel) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(limits.wall_clock_seconds);
    char buf[8192];
    while (true) {
        if (cancel != nullptr && cancel->cancelled()) {
            kill_process_group(pid);
            out.cancelled = true;
            return;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            kill_process_group(pid);
            out.wall_clock_killed = true;
            return;
        }
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, 200);
        if (rc < 0 && errno != EINTR) {
            return;
        }
        if (rc <= 0) {
            continue;
        }
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n == 0) {
            return; // EOF
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        if (out.output.size() < limits.max_output_bytes) {
            const std::size_t room = limits.max_output_bytes - out.output.size();
            out.output.append(buf, std::min(static_cast<std::size_t>(n), room));
            out.output_truncated |= static_cast<std::size_t>(n) > room;
        } else {
            out.output_truncated = true;
        }
    }
}

} // namespace

ExecOutcome run_sandboxed(const ExecutionGrant& grant, const std::string& command,
                          const std::string& workspace_root, const std::string& cwd,
                          const ExecLimits& limits, const model::CancelToken* cancel,
                          const SeatbeltOptions* seatbelt_opts) {
    ExecOutcome out;
    if (cancel != nullptr && cancel->cancelled()) {
        out.status = Status::Cancelled;
        out.cancelled = true;
        out.output = "cancelled before the command started";
        return out;
    }
    if (grant.tier() == SandboxTier::T0_NoExec) {
        out.status = Status::Refused;
        out.output = "T0: this mode does not execute commands";
        return out;
    }
    // Before the first command claims TMPDIR, not after the last one releases it: a run
    // killed by the wall clock never reaches its own cleanup, and that is exactly the run
    // that leaves scratch behind.
    prune_scratch_once(workspace_root);
    // T2 rewrites the command into a container invocation and then takes the SAME spawn
    // path as everything else: the pipe, the rlimits, the process group and its
    // wall-clock killer, the output cap. A runtime that ignores a limit must never be the
    // only thing enforcing it.
    std::string effective_command = command;
    bool containerised = false;
    if (grant.tier() == SandboxTier::T2_Container) {
        const ContainerRuntime& rt = detect_container_runtime();
        if (!rt.available) {
            // Refusal, not downgrade (S7.2): unattended MUST be containerised, and running
            // it in T1 instead would be the silent unsafe_host default all over again.
            // This stays a refusal when the runtime is MISSING, when it is present but
            // unusable, and when the probe itself fails -- there is no path from here to
            // execution that does not go through a container.
            out.status = Status::Refused;
            out.output = "T2 (container) requested but no container runtime is usable: " +
                         rt.detail +
                         ". Unattended runs require T2; this is a refusal, not a "
                         "downgrade to T1.";
            return out;
        }
        effective_command = container_command(rt, command, workspace_root, cwd, limits);
        containerised = true;
    }

    // T1 ONLY. T3 has no profile to nest inside, and T2's jail is the container, so in
    // both of those the command runs exactly as written -- which is also what makes the
    // tiers comparable when a build fails: if it fails the same way at T1 and T3, the
    // sandbox is not what is failing.
    if (grant.tier() == SandboxTier::T1_Seatbelt) {
        std::string rewritten = t1_compat_rewrite(effective_command);
        if (!rewritten.empty()) {
            effective_command = rewritten;
            out.rewritten_command = effective_command;
        }
    }

    // T3 keeps every OTHER containment the harness has -- rlimits, the process group and
    // its wall-clock killer, the output cap, the workspace cwd. Only the Seatbelt profile
    // is dropped. "Unsandboxed" here means "no filesystem jail and no egress denial", not
    // "no limits at all", and a runaway build is still killed on the same schedule.
    //
    // T2 is unjailed here for a different reason: the container IS the jail, and wrapping
    // the runtime's own client in a Seatbelt profile would deny it the sockets it needs.
    const bool jailed =
        grant.tier() != SandboxTier::T3_HostUnsandboxed && !containerised;
    const std::string& command_to_run = effective_command;
    const std::string profile =
        jailed ? (seatbelt_opts != nullptr
                      ? seatbelt_profile(workspace_root, *seatbelt_opts)
                      : seatbelt_profile(workspace_root))
               : std::string();

    Pipe pipe;
    if (!pipe.open()) {
        out.output = std::string("pipe: ") + std::strerror(errno);
        return out;
    }

    // Prepare scratch dir, scrubbed child environ, and argv BEFORE fork() so the
    // child uses only async-signal-safe syscalls between fork() and execve().
    const std::string tmp = scratch_dir(workspace_root);
    ::mkdir(tmp.c_str(), 0700);
    std::vector<std::string> child_env_storage = build_sandbox_environ(tmp, containerised);
    std::vector<char*> child_envp;
    child_envp.reserve(child_env_storage.size() + 1);
    for (std::string& s : child_env_storage) {
        child_envp.push_back(s.data());
    }
    child_envp.push_back(nullptr);

    std::string exec_path = jailed ? "/usr/bin/sandbox-exec" : "/bin/sh";
    std::vector<std::string> argv_storage;
    if (jailed) {
        argv_storage = {"sandbox-exec", "-p", profile, "/bin/sh", "-c", command_to_run};
    } else {
        argv_storage = {"sh", "-c", command_to_run};
    }
    std::vector<char*> child_argv;
    child_argv.reserve(argv_storage.size() + 1);
    for (std::string& s : argv_storage) {
        child_argv.push_back(s.data());
    }
    child_argv.push_back(nullptr);

    // Before the fork: see nproc_ceiling().
    const rlim_t nproc = nproc_ceiling(limits.max_processes);

    const pid_t pid = ::fork();
    if (pid < 0) {
        out.output = std::string("fork: ") + std::strerror(errno);
        ::close(pipe.read_fd);
        ::close(pipe.write_fd);
        return out;
    }
    if (pid == 0) {
        ::close(pipe.read_fd);
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) {
                ::close(devnull);
            }
        }
        ::dup2(pipe.write_fd, STDOUT_FILENO);
        ::dup2(pipe.write_fd, STDERR_FILENO);
        ::close(pipe.write_fd);
        if (::chdir(cwd.c_str()) != 0) {
            ::_exit(126);
        }
        // A new process group, so the wall-clock killer can take down the whole tree a
        // shell may have spawned rather than just the shell.
        ::setpgid(0, 0);
        apply_rlimits_in_child(limits, nproc);
        ::execve(exec_path.c_str(), child_argv.data(), child_envp.data());
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    ::close(pipe.write_fd);
    pump_output(pipe.read_fd, pid, limits, out, cancel);
    ::close(pipe.read_fd);

    int wstatus = 0;
    while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {
    }
    if (out.cancelled) {
        out.status = Status::Cancelled;
        return out;
    }
    if (out.wall_clock_killed) {
        out.status = Status::Timeout;
        return out;
    }
    if (WIFSIGNALED(wstatus)) {
        out.signalled = true;
        out.signal = WTERMSIG(wstatus);
        out.status = Status::ToolError;
        return out;
    }
    out.exit_code = WEXITSTATUS(wstatus);
    out.status = out.exit_code == 0 ? Status::Ok : Status::ToolError;
    return out;
}

std::string_view to_string(Status s) noexcept {
    switch (s) {
        case Status::Ok:
            return "Ok";
        case Status::ToolError:
            return "ToolError";
        case Status::Denied:
            return "Denied";
        case Status::Timeout:
            return "Timeout";
        case Status::Refused:
            return "Refused";
        case Status::Cancelled:
            return "Cancelled";
    }
    return "ToolError";
}

std::string_view to_string(ErrorClass e) noexcept {
    switch (e) {
        case ErrorClass::None:
            return "None";
        case ErrorClass::NotFound:
            return "NotFound";
        case ErrorClass::Malformed:
            return "Malformed";
        case ErrorClass::Conflict:
            return "Conflict";
        case ErrorClass::Policy:
            return "Policy";
        case ErrorClass::Transient:
            return "Transient";
        case ErrorClass::SchemaEnum:
            return "SchemaEnum";
    }
    return "None";
}

} // namespace lmp::tools
