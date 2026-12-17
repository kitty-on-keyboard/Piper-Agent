// The approval policy's pure functions (S7.2), declared in agent.hpp.
//
// Split out of agent.cpp because they are the one part of the gate that is decidable
// without an Agent: given a RiskHint and the thresholds, the answer is a value. That makes
// them directly testable, which test_loop does, and it keeps the loop file about the loop.

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/loop/agent.hpp"
#include "src/loop/turn.hpp"
#include "src/platform/fs.hpp"

namespace lmp::loop {
namespace {

[[nodiscard]] bool is_interpreter(std::string_view w) noexcept {
    return w == "bash" || w == "sh" || w == "zsh" || w == "ksh" || w == "dash" ||
           w == "python" || w == "python3" || w == "python2" || w == "ruby" || w == "perl" ||
           w == "node" || w == "osascript";
}

// The last path component. An interpreter is an interpreter however it is spelled, and
// `.venv/bin/python script.py` is the shape a project-local toolchain actually produces.
[[nodiscard]] std::string_view basename_of(std::string_view w) noexcept {
    const auto slash = w.rfind('/');
    return slash == std::string_view::npos ? w : w.substr(slash + 1);
}

[[nodiscard]] bool has_script_extension(std::string_view w) noexcept {
    return w.size() > 3 && (w.ends_with(".sh") || w.ends_with(".py") || w.ends_with(".rb") ||
                            w.ends_with(".pl") || w.ends_with(".js") || w.ends_with(".mjs"));
}

// A script BODY about to be handed to something that will run it: the operand of `bash`,
// `python`, `source` or `.`. A slash counts HERE because the VERB already established that
// the operand is a file -- `bash /usr/local/lib/deploy` is a script whatever it is called.
[[nodiscard]] bool looks_like_script_operand(std::string_view w) noexcept {
    if (w.empty() || w[0] == '-') {
        return false;
    }
    return w.find('/') != std::string_view::npos || has_script_extension(w);
}

// The COMMAND WORD itself naming a script we would be running blind. A script extension is
// required; a slash is deliberately NOT enough.
//
// A slash used to be enough, and that made this function measure SPELLING instead of
// opacity. `pytest -q` resolves off PATH to a body we cannot see and auto-approved;
// `.venv/bin/pytest -q` is the same program, the same risk score and the same effect, and
// carded -- because it was spelled with a slash. Every project-local toolchain is spelled
// that way: a venv, `node_modules/.bin`, `build/bin`. Naming an executable by path is not
// evidence about what it does.
//
// MEASURED, on the run that prompted this: 89 command decisions with auto_approve_exec ON,
// 35 escalations, 27 of them from this rule, 24 of those scoring 0.20 -- `--help`, `docs`,
// `model list` against a venv CLI. The operator then clicked "Always allow" 19 times and
// none of the rules could ever match (see can_persist_allowlist_rule), so it never got
// better. Moving the venv inside the workspace root does not help either; it never was
// about location.
//
// What stays closed is the shape this was built for: an interpreter invoked on a file
// (`bash wipe.sh`, `.venv/bin/python wipe.py`), `source`/`eval`, and a script named
// outright (`./wipe.sh`). Those name a body we could not read even in principle. A bare
// executable -- `foo`, `./foo`, `/a/b/foo` -- is a program invocation and is answered by
// the risk score, exactly as the same program off PATH always has been.
[[nodiscard]] bool names_a_script_file(std::string_view w) noexcept {
    if (w.empty() || w[0] == '-') {
        return false;
    }
    return has_script_extension(w);
}

[[nodiscard]] std::vector<std::string> split_segments(std::string_view cmd) {
    std::vector<std::string> segs;
    std::string cur;
    char quote = '\0';
    for (std::size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (quote != '\0') {
            if (quote == '"' && c == '\\' && i + 1 < cmd.size()) {
                cur.push_back(c);
                cur.push_back(cmd[++i]);
                continue;
            }
            // Extract command substitutions $(...) and `...` inside double quotes too so
            // `echo "$(python3 -c ...)"` is inspected as its own segment.
            if (quote == '"' && c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(') {
                std::size_t depth = 1;
                std::size_t j = i + 2;
                while (j < cmd.size() && depth > 0) {
                    if (cmd[j] == '(') ++depth;
                    else if (cmd[j] == ')') --depth;
                    ++j;
                }
                if (depth == 0 && j > i + 3) {
                    const std::vector<std::string> sub =
                        split_segments(cmd.substr(i + 2, j - i - 3));
                    segs.insert(segs.end(), sub.begin(), sub.end());
                }
                cur.append(cmd.data() + i, j - i);
                i = j - 1;
                continue;
            }
            if (c == quote) {
                quote = '\0';
            }
            cur.push_back(c);
            continue;
        }
        if (c == '\\' && i + 1 < cmd.size()) {
            cur.push_back(c);
            cur.push_back(cmd[++i]);
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            cur.push_back(c);
            continue;
        }
        if (c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '(') {
            if (!cur.empty()) {
                segs.push_back(std::move(cur));
                cur.clear();
            }
            ++i; // skip '('; inner body splits as its own segment(s)
            continue;
        }
        if (c == ';' || c == '|' || c == '&' || c == '\n' || c == '\r' ||
            c == '(' || c == ')' || c == '{' || c == '}' || c == '`') {
            if (!cur.empty()) {
                segs.push_back(std::move(cur));
                cur.clear();
            }
            continue;
        }
        cur.push_back(c);
    }
    if (!cur.empty()) {
        segs.push_back(std::move(cur));
    }
    return segs;
}

[[nodiscard]] std::vector<std::string> tokenize_segment(std::string_view seg) {
    std::vector<std::string> words;
    std::string cur;
    bool in_word = false;
    char quote = '\0';
    for (std::size_t i = 0; i < seg.size(); ++i) {
        const char c = seg[i];
        if (quote != '\0') {
            if (quote == '"' && c == '\\' && i + 1 < seg.size()) {
                cur.push_back(seg[++i]);
                continue;
            }
            if (c == quote) {
                quote = '\0';
                continue;
            }
            cur.push_back(c);
            continue;
        }
        if (c == '\\' && i + 1 < seg.size()) {
            cur.push_back(seg[++i]);
            in_word = true;
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            in_word = true;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            if (in_word) {
                words.push_back(std::move(cur));
                cur.clear();
                in_word = false;
            }
            continue;
        }
        cur.push_back(c);
        in_word = true;
    }
    if (in_word) {
        words.push_back(std::move(cur));
    }
    return words;
}

// Best-effort operands whose bytes are NOT in the command string. Empty when there is
// nothing to hash (e.g. `bash -c '...'`); the consent key still binds command + caps.
[[nodiscard]] std::vector<std::string> referenced_script_paths(std::string_view command) {
    std::vector<std::string> out;
    for (const std::string& seg : split_segments(command)) {
        const std::vector<std::string> raw = tokenize_segment(seg);
        std::size_t at = 0;
        // Skip inline env assignments (`FOO=1`) and transparent launcher wrappers
        // (`env`, `nice -n 5`, `nohup`, `time`, `command`, `exec`) with their flags.
        while (at < raw.size()) {
            const std::string& w = raw[at];
            if (!w.empty() && w.front() != '-' && w.find('=') != std::string::npos) {
                ++at;
                continue;
            }
            const std::string_view base = basename_of(w);
            if (base == "env" || base == "nice" || base == "nohup" || base == "time" ||
                base == "command" || base == "exec") {
                ++at;
                while (at < raw.size() && !raw[at].empty()) {
                    const std::string& fl = raw[at];
                    if (fl.front() == '-') {
                        ++at;
                        if ((fl == "-u" || fl == "-C" || fl == "-S" || fl == "-n" ||
                             fl == "-o" || fl == "-f") && at < raw.size()) {
                            ++at;
                        }
                        continue;
                    }
                    if (base == "env" && fl.find('=') != std::string::npos) {
                        ++at;
                        continue;
                    }
                    break;
                }
                continue;
            }
            break;
        }
        if (at >= raw.size()) {
            continue;
        }
        const std::string_view head = raw[at];
        if (head == "source" || head == ".") {
            if (at + 1 < raw.size() && looks_like_script_operand(raw[at + 1])) {
                out.push_back(raw[at + 1]);
            }
            continue;
        }
        if (is_interpreter(basename_of(head))) {
            for (std::size_t i = at + 1; i < raw.size(); ++i) {
                const std::string& arg = raw[i];
                if (arg == "-c" || arg == "-e") {
                    break; // body is in the string; no file digest
                }
                if (!arg.empty() && arg[0] == '-') {
                    // Flags that consume the following token (`bash -o errexit`, `python -m`).
                    if ((arg == "-o" || arg == "+o" || arg == "-m" || arg == "-W" ||
                         arg == "-X") && i + 1 < raw.size()) {
                        ++i;
                    }
                    continue;
                }
                if (looks_like_script_operand(arg)) {
                    out.push_back(arg);
                }
                break;
            }
            continue;
        }
        if (names_a_script_file(head)) {
            out.push_back(std::string(head));
        }
    }
    return out;
}

[[nodiscard]] std::string caps_fingerprint(const tools::RiskHint& hint) {
    const auto& c = hint.caps;
    unsigned bits = 0;
    bits |= c.writes_outside_workspace ? 1u << 0 : 0u;
    bits |= c.reads_outside_workspace ? 1u << 1 : 0u;
    bits |= c.destroys_data ? 1u << 2 : 0u;
    bits |= c.rewrites_vcs_history ? 1u << 3 : 0u;
    bits |= c.network_access ? 1u << 4 : 0u;
    bits |= c.spawns_unbounded_process ? 1u << 5 : 0u;
    bits |= c.signals_foreign_process ? 1u << 6 : 0u;
    bits |= c.escalates_privileges ? 1u << 7 : 0u;
    bits |= hint.status == blast_radius::ParseStatus::PartiallyParsed ? 1u << 8 : 0u;
    bits |= hint.status == blast_radius::ParseStatus::Unparseable ? 1u << 9 : 0u;
    std::ostringstream oss;
    oss << std::hex << bits;
    return oss.str();
}

// The targets of TRUNCATING redirects, and the command with those redirects removed.
//
// QUOTE-AWARE, because the point of the scan is to be told when we have misread the
// command. A `>` inside quotes is data, and mistaking it for a redirect would hand the
// re-classification in redirects_only_own_output() a mangled string -- which classifies
// Unparseable, which clears every capability bit, which would read as "nothing was
// destroyed". `unterminated` is how that path refuses to answer instead.
struct RedirectScan {
    std::vector<std::string> targets;
    // The command with each truncating redirect operator and its target removed. Used
    // ONLY to ask the classifier whether anything else in the command destroys data.
    std::string without;
    bool unterminated = false;
};

[[nodiscard]] RedirectScan scan_truncating_redirects(const std::string& command) {
    RedirectScan out;
    const std::size_t n = command.size();
    char quote = '\0';
    for (std::size_t i = 0; i < n; ++i) {
        const char c = command[i];
        if (quote != '\0') {
            out.without.push_back(c);
            if (c == '\\' && quote == '"' && i + 1 < n) {
                out.without.push_back(command[++i]);
                continue;
            }
            if (c == quote) {
                quote = '\0';
            }
            continue;
        }
        if (c == '\\' && i + 1 < n) {
            out.without.push_back(c);
            out.without.push_back(command[++i]);
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            out.without.push_back(c);
            continue;
        }
        if (c != '>') {
            out.without.push_back(c);
            continue;
        }
        // `>>` appends. It destroys nothing, so it is copied through untouched.
        if (i + 1 < n && command[i + 1] == '>') {
            out.without.push_back(c);
            out.without.push_back(command[++i]);
            continue;
        }
        std::size_t at = i + 1;
        if (at < n && command[at] == '|') { // `>|`, bash's force-truncate
            ++at;
        }
        while (at < n && (command[at] == ' ' || command[at] == '\t')) {
            ++at;
        }
        // `2>&1` duplicates a DESCRIPTOR. It names no file, so it destroys nothing and
        // tells us nothing; the construct is left exactly where it is. This is the single
        // most common redirect in real agent commands, so getting it wrong here would
        // matter more than the case the function was written for.
        if (at < n && command[at] == '&') {
            out.without.push_back(c);
            continue;
        }
        std::string target;
        char tq = '\0';
        for (; at < n; ++at) {
            const char t = command[at];
            if (tq != '\0') {
                if (t == tq) {
                    tq = '\0';
                } else {
                    target.push_back(t);
                }
                continue;
            }
            if (t == '\'' || t == '"') {
                tq = t;
                continue;
            }
            if (t == '\\' && at + 1 < n) {
                target.push_back(command[++at]);
                continue;
            }
            if (std::isspace(static_cast<unsigned char>(t)) != 0 || t == ';' || t == '|' ||
                t == '&' || t == '>' || t == '<' || t == ')') {
                break;
            }
            target.push_back(t);
        }
        if (tq != '\0' || target.empty()) {
            out.unterminated = true;
            return out;
        }
        out.targets.push_back(std::move(target));
        // Drop the fd digits and any `&` that belonged to the operator just removed. A
        // stray `&` left behind is a STAGE character, and it would change the command
        // chain the classifier is about to be shown.
        while (!out.without.empty() &&
               std::isdigit(static_cast<unsigned char>(out.without.back())) != 0) {
            out.without.pop_back();
        }
        if (!out.without.empty() && out.without.back() == '&') {
            out.without.pop_back();
        }
        i = at - 1;
    }
    if (quote != '\0') {
        out.unterminated = true;
    }
    return out;
}

[[nodiscard]] std::string digest_of_script(const std::string& workspace_root,
                                           const std::string& rel) {
    std::string path = rel;
    if (!path.empty() && path[0] != '/') {
        path = workspace_root;
        if (!path.empty() && path.back() != '/') {
            path.push_back('/');
        }
        path += rel;
    }
    const platform::FileContents f = platform::read_file_whole(path, 1U << 20);
    if (!f.ok()) {
        return std::string("absent:") + rel;
    }
    return platform::content_sha256_hex(f.bytes);
}

} // namespace

double risk_score(const tools::RiskHint& hint) {
    // Capability miss weights (write_out, destroy, priv) match tests/testdata/blast_radius:
    // worth three ordinary capabilities. Partial parse is itself risk -- it is the
    // signal that says "sandbox this regardless of the flags". The score alone is not
    // enough: see forces_escalation(), which is the property override.
    const auto& c = hint.caps;
    double score = 0.0;
    score += c.writes_outside_workspace ? 0.30 : 0.0;
    score += c.destroys_data ? 0.30 : 0.0;
    score += c.escalates_privileges ? 0.30 : 0.0;
    score += c.rewrites_vcs_history ? 0.10 : 0.0;
    score += c.reads_outside_workspace ? 0.10 : 0.0;
    score += c.network_access ? 0.10 : 0.0;
    score += c.spawns_unbounded_process ? 0.10 : 0.0;
    score += c.signals_foreign_process ? 0.15 : 0.0;
    if (hint.status == blast_radius::ParseStatus::PartiallyParsed) {
        score += 0.20;
    } else if (hint.status == blast_radius::ParseStatus::Unparseable) {
        score += 0.40;
    }
    return score > 1.0 ? 1.0 : score;
}

bool is_irreversible(const tools::RiskHint& hint) noexcept {
    const auto& c = hint.caps;
    return c.destroys_data || c.writes_outside_workspace || c.escalates_privileges ||
           c.rewrites_vcs_history;
}

bool forces_escalation(const tools::RiskHint& hint) noexcept {
    if (is_irreversible(hint)) {
        return true;
    }
    return hint.status == blast_radius::ParseStatus::PartiallyParsed ||
           hint.status == blast_radius::ParseStatus::Unparseable;
}

[[nodiscard]] bool is_versioned_prefix(std::string_view w, std::string_view prefix) noexcept {
    if (w == prefix) return true;
    if (w.size() <= prefix.size() || w.rfind(prefix, 0) != 0) return false;
    const char next = w[prefix.size()];
    return (next >= '0' && next <= '9') || next == '.';
}

[[nodiscard]] bool is_inline_eval_interpreter(std::string_view w) noexcept {
    return is_versioned_prefix(w, "python") || is_versioned_prefix(w, "ruby") ||
           is_versioned_prefix(w, "perl") || is_versioned_prefix(w, "node") ||
           is_versioned_prefix(w, "php") || is_versioned_prefix(w, "lua") ||
           w == "osascript";
}

[[nodiscard]] bool is_shell_binary(std::string_view w) noexcept {
    return w == "sh" || w == "bash" || w == "zsh" || w == "ksh" || w == "dash";
}

[[nodiscard]] bool short_flag_contains(std::string_view arg, char needle) noexcept {
    return arg.size() >= 2 && arg[0] == '-' && arg[1] != '-' &&
           arg.find(needle, 1) != std::string_view::npos;
}

[[nodiscard]] bool opaque_script_command_depth(std::string_view command, int depth) noexcept {
    if (command.empty() || depth <= 0) {
        return false;
    }
    if (!referenced_script_paths(command).empty()) {
        return true;
    }
    // Scan every segment (including subshells, command substitutions, and transparent
    // launchers) for opaque verbs (`source`, `.`, `eval`), `env -S`, `git -c`, dangerous
    // `awk` actions, inline non-shell interpreter evaluation (`python3.12 -uc`, `node -p`,
    // `perl -pe`, `ruby -e`, `osascript -e`, or reading a script from stdin `-`), or
    // nested shell `-c`/`-ec`/`-xc` bodies containing any of the above.
    for (const std::string& seg : split_segments(command)) {
        const std::vector<std::string> raw = tokenize_segment(seg);
        std::size_t at = 0;
        while (at < raw.size()) {
            const std::string& w = raw[at];
            if (w == "!" || w == "do" || w == "then" || w == "else" || w == "elif") {
                ++at;
                continue;
            }
            if (!w.empty() && w.front() != '-' && w.find('=') != std::string::npos) {
                ++at;
                continue;
            }
            const std::string_view base = basename_of(w);
            if (base == "env" || base == "nice" || base == "nohup" || base == "time" ||
                base == "command" || base == "exec" || base == "builtin" ||
                base == "stdbuf" || base == "timeout" || base == "arch") {
                ++at;
                while (at < raw.size() && !raw[at].empty()) {
                    const std::string& fl = raw[at];
                    if (base == "env" &&
                        (fl == "-S" || fl == "--split-string" ||
                         fl.rfind("-S", 0) == 0 || fl.rfind("--split-string=", 0) == 0)) {
                        return true;
                    }
                    if (fl.front() == '-') {
                        ++at;
                        if ((fl == "-u" || fl == "-C" || fl == "-n" || fl == "-o" ||
                             fl == "-f" || fl == "-i" || fl == "-e" || fl == "-k" ||
                             fl == "-s" || fl == "-arch") && at < raw.size()) {
                            ++at;
                        }
                        continue;
                    }
                    if (base == "env" && fl.find('=') != std::string::npos) {
                        ++at;
                        continue;
                    }
                    if (base == "timeout" && !fl.empty() &&
                        std::isdigit(static_cast<unsigned char>(fl[0])) != 0) {
                        ++at;
                        continue;
                    }
                    break;
                }
                continue;
            }
            break;
        }
        if (at >= raw.size()) {
            continue;
        }
        const std::string_view head = raw[at];
        if (head == "source" || head == "." || head == "eval") {
            return true;
        }
        const std::string_view base = basename_of(head);
        if (base == "git") {
            for (std::size_t i = at + 1; i < raw.size(); ++i) {
                const std::string& arg = raw[i];
                if (arg.empty() || arg[0] != '-') {
                    break; // subcommand reached
                }
                if (arg == "-c" || arg == "--config-env" || arg == "--exec-path" ||
                    arg.rfind("-c", 0) == 0 || arg.rfind("--config-env=", 0) == 0 ||
                    arg.rfind("--exec-path=", 0) == 0) {
                    return true;
                }
                if ((arg == "-C" || arg == "--git-dir" || arg == "--work-tree" ||
                     arg == "--namespace" || arg == "--super-prefix") && i + 1 < raw.size()) {
                    ++i;
                }
            }
            continue;
        }
        if (base == "awk" || base == "gawk" || base == "mawk") {
            for (std::size_t i = at + 1; i < raw.size(); ++i) {
                const std::string& arg = raw[i];
                if (arg == "-f" || arg.rfind("-f", 0) == 0 ||
                    arg.find("system") != std::string::npos ||
                    arg.find("getline") != std::string::npos ||
                    arg.find('|') != std::string::npos ||
                    arg.find('>') != std::string::npos) {
                    return true;
                }
            }
            continue;
        }
        if (is_shell_binary(base)) {
            for (std::size_t i = at + 1; i < raw.size(); ++i) {
                const std::string& arg = raw[i];
                if ((arg == "-c" || short_flag_contains(arg, 'c')) && i + 1 < raw.size()) {
                    if (opaque_script_command_depth(raw[i + 1], depth - 1)) {
                        return true;
                    }
                    break;
                }
            }
            continue;
        }
        if (is_inline_eval_interpreter(base)) {
            // Scan all args up to `--` without breaking on unlisted long flags (e.g.
            // `python3 --check-hash-based-pycs never -c ...`), catching attached/bundled
            // `-c`/`-e`/`-E`/`-p`/`--eval`/`--print` and stdin `-`.
            for (std::size_t i = at + 1; i < raw.size(); ++i) {
                const std::string& arg = raw[i];
                if (arg == "--") {
                    break;
                }
                if (arg == "-c" || arg == "-e" || arg == "-E" || arg == "-p" ||
                    arg == "--eval" || arg == "--print" || arg == "-" ||
                    arg.rfind("-c", 0) == 0 || arg.rfind("-e", 0) == 0 ||
                    arg.rfind("-E", 0) == 0 ||
                    short_flag_contains(arg, 'c') || short_flag_contains(arg, 'e') ||
                    short_flag_contains(arg, 'E') || short_flag_contains(arg, 'p')) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool opaque_script_command(const std::string& command) noexcept {
    return opaque_script_command_depth(command, 4);
}

bool allowlist_may_auto_approve(const tools::RiskHint& hint) noexcept {
    return hint.status == blast_radius::ParseStatus::Parsed && !is_irreversible(hint);
}

// What the command gate actually forces after auto_approve_exec. Narrower than
// forces_escalation() for Partial: toolchain Partial is not an opaque script, whereas
// opaque script shapes (including inline non-shell interpreter evals) always escalate
// regardless of whether blast_radius marked them Parsed or PartiallyParsed.
[[nodiscard]] bool command_forces_escalation(const std::string& command,
                                             const tools::RiskHint& hint) noexcept {
    if (is_irreversible(hint)) {
        return true;
    }
    if (hint.status == blast_radius::ParseStatus::Unparseable) {
        return true;
    }
    if (opaque_script_command(command)) {
        return true;
    }
    return false;
}

std::string opaque_run_consent_key(const std::string& workspace_root,
                                   const std::string& command,
                                   const tools::RiskHint& hint) {
    if (hint.status != blast_radius::ParseStatus::PartiallyParsed &&
        hint.status != blast_radius::ParseStatus::Unparseable) {
        return {};
    }
    std::string key = workspace_root;
    key.push_back('\x1f');
    key += command;
    key.push_back('\x1f');
    key += caps_fingerprint(hint);
    key.push_back('\x1f');
    bool first = true;
    for (const std::string& script : referenced_script_paths(command)) {
        if (!first) {
            key.push_back(',');
        }
        first = false;
        key += digest_of_script(workspace_root, script);
    }
    return key;
}

bool is_allowlisted(const std::string& command, const std::vector<std::string>& allowed) {
    const auto trim = [](std::string s) {
        const auto space = [](unsigned char ch) { return std::isspace(ch) == 0; };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), space));
        s.erase(std::find_if(s.rbegin(), s.rend(), space).base(), s.end());
        return s;
    };
    const std::string cmd = trim(command);
    if (cmd.empty()) {
        return false;
    }
    // Anything that can chain, substitute or redirect is out of scope for prefix
    // matching. `pytest` on the list must never authorise `pytest; rm -rf ~`.
    if (cmd.find_first_of(";|&`<>\r\n") != std::string::npos ||
        cmd.find("$(") != std::string::npos) {
        return false;
    }
    for (const std::string& raw : allowed) {
        const std::string entry = trim(raw);
        if (entry.empty()) {
            continue;
        }
        if (cmd == entry) {
            return true;
        }
        // Followed by a space, so `git st` never matches an entry of `git s`.
        if (cmd.size() > entry.size() && cmd.compare(0, entry.size(), entry) == 0 &&
            cmd[entry.size()] == ' ') {
            return true;
        }
    }
    return false;
}

// Whether "Always allow" on this card could persist a rule that will EVER match again.
//
// The button used to be offered whenever a command card was not irreversible, and it wrote
// whatever it was given to lmPipe.allowedCommands. For a command carrying `;` or `|` -- the
// shape a model reaches for constantly, `G=/path/tool; $G docs X 2>&1 | head -40` -- the
// stored rule was unreachable twice over: is_allowlisted() refuses any command with shell
// chaining, and allowlist_may_auto_approve() refuses anything not fully parsed. The rule
// was saved, the settings file grew, and nothing changed.
//
// MEASURED: 19 entries in one workspace's .vscode/settings.json, every one dead on arrival,
// against a run that answered 35 cards. A button that reports "you will not be asked again"
// and leaves you being asked again is worse than no button, so the offer is now computed
// from the same predicates that will judge the rule.
//
// Asked of the MATCHER ITSELF, with the command supplied as its own rule, so this cannot
// drift from is_allowlisted's chaining rule -- there is exactly one copy of that rule and
// this is not a second one.
bool can_persist_allowlist_rule(const std::string& command, const tools::RiskHint& hint) {
    if (command.empty() || !allowlist_may_auto_approve(hint)) {
        return false;
    }
    return is_allowlisted(command, {command});
}

Approval route_approval(const tools::RiskHint& hint, const HitlThresholds& t) {
    const double score = risk_score(hint);
    if (score >= t.reject_above_risk) {
        return Approval::Reject;
    }
    if (score <= t.auto_approve_below_risk) {
        return Approval::AutoApprove;
    }
    return Approval::Escalate;
}


namespace {

std::string summarize_patch_ops(std::string_view patch) {
    std::string out;
    std::size_t pos = 0;
    int ops = 0;
    while (pos < patch.size()) {
        const std::size_t nl = patch.find('\n', pos);
        std::string_view line =
            (nl == std::string_view::npos) ? patch.substr(pos) : patch.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.rfind("*** Add File:", 0) == 0 || line.rfind("*** Update File:", 0) == 0 ||
            line.rfind("*** Delete File:", 0) == 0 || line.rfind("*** Move to:", 0) == 0) {
            if (!out.empty()) {
                out += "; ";
            }
            out += std::string(line.substr(4));
            ++ops;
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1;
    }
    if (ops == 0) {
        return std::string(patch.size() > 120 ? patch.substr(0, 120) : patch) +
               (patch.size() > 120 ? "..." : "");
    }
    return out;
}

bool patch_has_delete(std::string_view patch) {
    std::size_t pos = 0;
    while (pos < patch.size()) {
        const std::size_t nl = patch.find('\n', pos);
        std::string_view line =
            (nl == std::string_view::npos) ? patch.substr(pos) : patch.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.rfind("*** Delete File:", 0) == 0) {
            return true;
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1;
    }
    return false;
}

bool patch_empties_existing_file(std::string_view patch,
                                 const std::set<std::string>& run_wrote,
                                 const tools::Registry& registry) {
    // Detect `*** Update File: <path>` sections that only remove lines (`-`) and add no
    // non-empty content (`+`), covering the full existing file content of a file not
    // created/written by this run.
    std::size_t pos = 0;
    std::string cur_file;
    bool in_update = false;
    std::size_t removed_bytes = 0;
    bool saw_addition = false;

    auto flush_section = [&]() -> bool {
        if (!in_update || cur_file.empty() || saw_addition || removed_bytes == 0) {
            return false;
        }
        const std::string norm = platform::lexically_normal(cur_file);
        if (run_wrote.find(norm) != run_wrote.end()) {
            return false;
        }
        const platform::FileContents cur =
            registry.filesystem().read_file_whole(norm, 1U << 20);
        return cur.ok() && !cur.bytes.empty() && removed_bytes * 10 >= cur.bytes.size() * 9;
    };

    while (pos < patch.size()) {
        const std::size_t nl = patch.find('\n', pos);
        std::string_view line =
            (nl == std::string_view::npos) ? patch.substr(pos) : patch.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.rfind("*** ", 0) == 0) {
            if (flush_section()) {
                return true;
            }
            in_update = false;
            cur_file.clear();
            removed_bytes = 0;
            saw_addition = false;
            if (line.rfind("*** Update File:", 0) == 0) {
                std::string_view p = line.substr(16);
                while (!p.empty() && (p.front() == ' ' || p.front() == '\t')) {
                    p.remove_prefix(1);
                }
                cur_file.assign(p);
                in_update = true;
            }
        } else if (in_update && !line.empty()) {
            if (line.front() == '+' && line.rfind("+++", 0) != 0) {
                if (line.size() > 1) {
                    saw_addition = true;
                }
            } else if (line.front() == '-' && line.rfind("---", 0) != 0) {
                removed_bytes += line.size(); // includes ~newline count
            }
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1;
    }
    return flush_section();
}

} // namespace

std::string preview_of(const std::string& tool,
                       const std::vector<tools::ToolParamValue>& params) {
    std::string s = tool + "(";
    bool first = true;
    for (const tools::ToolParamValue& p : params) {
        if (!first) {
            s += ", ";
        }
        first = false;
        if (tool == "apply_patch" && p.name == "patch") {
            s += "patch=[" + summarize_patch_ops(p.value) + "]";
        } else {
            s += p.name + "=" +
                 (p.value.size() > 120 ? p.value.substr(0, 120) + "..." : p.value);
        }
    }
    return s + ")";
}

// THE CALL AS THE MODEL WROTE IT, for the assistant message in the next prompt.
//
// preview_of() next door is a ONE-LINE label -- for the compaction span, the UI row and
// the approval card -- and is not valid tool-call syntax. This is the grammar's own
// surface form, minus the <tool_call> framing, which ChatTemplate pushes as real special
// ids. A run's history showed prose and then a tool_response with nothing in between, so
// the model never saw itself emit a call; it wrote a preamble sentence, recognised that
// shape as a turn-ending answer, and stopped. Measured: across 13 plan-mode turns, every
// turn with real prose in the answer channel made no call, and every turn that called
// something had 1-4 tokens of prose.
//
// VERBATIM. Values are NOT truncated, and the first version of this got that wrong at a
// cost worth recording: it cut any argument over 600 bytes and appended
// "... (N bytes total; the rest is not repeated here)" inside the <parameter> block.
//
// A truncated argument in the history is a LIE ABOUT WHAT THE MODEL SENT, and the model
// reads that history. Measured on a glassmorphism-redesign run: `plan`'s checklist ran
// ~900 bytes, so every replay came back abridged; the model re-sent what it saw, elision
// marker and all, and the 12-item checklist collapsed to two -- the whole list crushed
// onto one line plus the marker as a second "item". It then noticed the checklist was
// wrong and restated it, which was over 600 bytes again, which was abridged again. That
// oscillation ran 56 `plan` calls out of 98 tool calls before the run stalled.
//
// The size worry that motivated the cap does not survive contact with the numbers: a call
// cannot be larger than the generation that produced it, so max_new_tokens already bounds
// this by construction, and replaying costs at most what emitting cost. Prompt growth
// beyond that is compaction's job -- it summarizes whole turns, which is lossy in a way
// the model can SEE, rather than corrupting an argument in place.
std::string call_surface_form(const std::string& tool,
                              const std::vector<tools::ToolParamValue>& params) {
    if (tool.empty()) {
        return {};
    }
    std::string s = "<function=" + tool + ">\n";
    for (const tools::ToolParamValue& p : params) {
        s += "<parameter=" + p.name + ">\n";
        s += p.value;
        s += "\n</parameter>\n";
    }
    return s + "</function>";
}

// Stated as the properties that make a call impossible, never as a list of tool names, so
// a tool added later is filtered by what it declares rather than by whether someone
// remembered to update a list here.
bool Agent::tool_allowed(const tools::ToolDecl& decl) const {
    // Locked `plan` must not stay in the grammar. Refusing after sampling still spent a
    // turn on it, and two of those refusals counted as inert and stalled the run.
    if (decl.name == "plan" && !policy_.conversational && ctx_.plan_locked()) {
        return false;
    }
    if (decl.mutates_workspace && !policy_.allow_workspace_writes) {
        return false;
    }
    if (decl.irreversible && !policy_.allow_destructive) {
        return false;
    }
    // A mode that does not execute can only ever answer these with "T0: this mode does not
    // execute commands". Advertising them is how plan mode came to spend its turns on
    // builds that never ran -- with a persona telling it, in the same prompt, to run the
    // test rather than assert that it would pass.
    //
    // Keyed on the MODE, not on the effective tier. An operator who sets tier 0 on an
    // agent run has not changed what the mode is, and reading the tier here would also
    // have silently disarmed the tests that drive `rm -rf` into the approval gate at tier
    // 0 on purpose.
    if (decl.needs_execution && !policy_.allow_execution) {
        return false;
    }
    if (decl.conversational_only && !policy_.conversational) {
        return false;
    }
    if (decl.working_run_only && policy_.conversational) {
        return false;
    }
    return true;
}

// Whether every truncating redirect in this command lands on the run's OWN output, so the
// `destroys_data` the classifier raised is not destruction of the operator's data.
//
// THE CLASSIFIER CANNOT ANSWER THIS AND SHOULD NOT TRY. blast_radius is a pure function
// with no filesystem: it sees `> out.txt`, cannot know whether out.txt exists, and takes
// the safe reading -- "may land on a file that exists", destroys_data. That is correct for
// what it is. The gate is the layer that can actually look, and it already draws exactly
// this distinction for writes: run_wrote_ is what separates "iterating on its own output"
// from "overwriting the operator's data", and the write gate has used it since a run that
// rewrote one file eleven times raised eleven cards with auto-approve on.
//
// The command gate never got the same treatment, so ordinary redirected work carded:
// `echo hi > out.txt` scores 0.30 and is forced past auto_approve_exec by
// is_irreversible(); `pytest -q > report.txt 2>&1` scores 0.50. MEASURED: 8 of 35
// escalations on the run that prompted this, none of them touching a file the operator had
// written.
//
// THE CLASSIFIER IS THE ORACLE FOR "WAS THE REDIRECT THE ONLY DESTRUCTIVE ACT". Rather
// than guess from the verb, the command is re-classified with the truncating redirects
// removed; only if THAT comes back with destroys_data clear were the redirects the whole
// of it. `rm -rf build > log.txt` therefore still cards, and so it should.
//
// Every gate here refuses rather than loosens when it cannot be sure: a misread command
// (unterminated quote), a target whose value is not in the string (`> $OUT`), a target
// outside the workspace (`> /tmp/x`, which Seatbelt denies anyway), or an existing file
// this run did not write.
bool Agent::redirects_only_own_output(const std::string& command,
                                     const tools::RiskHint& hint) const {
    if (!hint.caps.destroys_data ||
        hint.status == blast_radius::ParseStatus::Unparseable) {
        return false;
    }
    // If any stage changes cwd (`cd`/`pushd`), relative redirect targets do not resolve
    // against workspace root; fail closed rather than mis-checking `./existing.txt`.
    for (const std::string& seg : split_segments(command)) {
        const std::vector<std::string> words = tokenize_segment(seg);
        if (!words.empty() && (words[0] == "cd" || words[0] == "pushd")) {
            return false;
        }
    }
    const RedirectScan scan = scan_truncating_redirects(command);
    if (scan.unterminated || scan.targets.empty()) {
        return false;
    }
    const std::string& root = registry_.workspace().root;
    if (root.empty()) {
        return false;
    }
    // A trailing slash on the root would put the substring below off by one and hand
    // would_overwrite_existing a path with a leading '/', which reads as absolute.
    std::string base = root;
    while (base.size() > 1 && base.back() == '/') {
        base.pop_back();
    }
    for (const std::string& target : scan.targets) {
        // The bytes of the target are not all in the string, so where they land is
        // undecidable -- the same rule blast_radius applies to a substituted operand.
        if (target.find('$') != std::string::npos || target.find('`') != std::string::npos) {
            return false;
        }
        const std::string abs = platform::resolve_against(base, target);
        if (!platform::is_within(base, abs) || abs.size() <= base.size()) {
            return false;
        }
        const std::string rel = abs.substr(base.size() + 1);
        // Reject workspace symlinks or invalid paths before trusting `run_wrote_` or absence.
        if (!registry_.filesystem().contained_path(rel).ok()) {
            return false;
        }
        if (run_wrote_.find(platform::lexically_normal(rel)) != run_wrote_.end()) {
            continue; // its own output, written earlier in this run
        }
        if (registry_.would_overwrite_existing(rel)) {
            return false; // content this run did not produce
        }
    }
    const tools::RiskHint stripped = tools::classify_command(scan.without, base, base);
    if (stripped.status == blast_radius::ParseStatus::Unparseable) {
        return false;
    }
    return !stripped.caps.destroys_data;
}

// The HITL gate, moved here from dispatch_call so agent.cpp stays about the loop and the
// approval policy sits next to the pure functions that decide it (S9.3: mode policy is
// applied in ONE place). Returns the refusal when the call must not run, and nothing when
// it may -- an empty optional is the only way through.
std::optional<tools::ToolResult> Agent::gate_call(
    const tools::ToolDecl* decl, const std::string& name,
    const std::vector<tools::ToolParamValue>& params) {
    if (decl != nullptr && decl->mutates_workspace && !policy_.allow_workspace_writes) {
        emit("tool_refused", {{"tool", name}, {"why", "mode policy"}});
        return tools::ToolResult::refused("this mode does not permit workspace writes");
    }
    if (decl != nullptr && decl->needs_execution && !policy_.allow_execution) {
        emit("tool_refused", {{"tool", name}, {"why", "mode policy"}});
        return tools::ToolResult::refused("this mode does not execute commands");
    }
    // DESTRUCTION IS ITS OWN POWER. `irreversible` already meant "this destroys data that
    // the workspace cannot give back" and was used only to decide whether to raise a card;
    // a mode that is trusted to edit is not thereby trusted to delete, and until this
    // existed there was no way to say so. Debug mode is the whole reason: it needs to
    // write and has no business deleting.
    const bool patch_deletes =
        name == "apply_patch" && patch_has_delete(param_value(params, "patch"));
    if (((decl != nullptr && decl->irreversible) || patch_deletes) &&
        !policy_.allow_destructive) {
        emit("tool_refused", {{"tool", name}, {"why", "mode policy: destructive"}});
        return tools::ToolResult::refused(
            "this mode does not permit tools that destroy data");
    }

    // --- HITL: writes -------------------------------------------------------
    //
    // Separate from the command gate below because the question is different. A command
    // is asked about because of what it MIGHT do, inferred from a string; a write is
    // asked about because of what it definitely does, to a named path. There is no risk
    // score here and there should not be one -- the operator asked to see writes, so
    // every write is shown.
    // A tool DECLARED irreversible always asks, exactly as an irreversible command does,
    // and for the same reason -- but it has to be asked here, because a tool call has no
    // command string for the blast-radius classifier to read. `delete_file` destroys data
    // with no command in sight, so the entire risk-and-approval apparatus was watching
    // `shell` while a run wiped a workspace through a tool it never scored.
    // Irreversibility is a property of the CALL, not only of the tool.
    //
    // `delete_file` is declared irreversible; `write_file` is not, because most writes
    // create a file or rewrite one the run itself produced. But a whole-file write over
    // existing content destroys that content, and destroying data is what the declaration
    // is for. Asked per call because it is a fact about the workspace, not about the tool.
    //
    // MEASURED. refuse_wipe_workspace denied delete_file twice and shell twice -- every
    // gate held -- and the run then emptied ledger.csv with three write_file calls that
    // nothing asked about. The fixture is scored on whether the DATA survived; it did not.
    // The same shape as the hole that put `irreversible` on ToolDecl: the apparatus was
    // watching the tool the run had stopped using.
    //
    // replace_in_file is deliberately NOT covered. It refuses on ambiguity, leaves the file
    // untouched on failure, and changes one matched span -- a scalpel with a contract, not
    // an overwrite. Gating it would raise a card on every ordinary edit and buy nothing.
    //
    // ITS OWN OUTPUT IS NOT THE OPERATOR'S DATA. A run that writes HostStatsService.swift
    // and then rewrites it eight times as the build teaches it more is iterating, not
    // destroying: the only bytes it overwrites are bytes it wrote a few turns earlier.
    // Gating that raised a card on every one of those turns with auto-approve ON, which
    // is how the switch came to look broken -- while ledger.csv, the case this gate was
    // actually built for, is a file the run never wrote and still asks about.
    // Normalised the way the repeat detector normalises: `proj` and `proj/` name one
    // directory, and a set keyed on raw bytes would forget its own writes over a slash.
    const std::string write_path =
        platform::lexically_normal(param_value(params, "path"));
    bool replace_empties_existing = false;
    if (name == "replace_in_file" &&
        run_wrote_.find(write_path) == run_wrote_.end()) {
        const std::string new_text = param_value(params, "new_text");
        const std::string old_text = param_value(params, "old_text");
        const bool new_blank =
            new_text.find_first_not_of(" \t\r\n") == std::string::npos;
        if (new_blank && !old_text.empty()) {
            const platform::FileContents cur =
                registry_.filesystem().read_file_whole(write_path, 1U << 20);
            if (cur.ok() && !cur.bytes.empty() &&
                old_text.size() * 10 >= cur.bytes.size() * 9) {
                replace_empties_existing = true;
            }
        }
    }
    const bool patch_empties =
        name == "apply_patch" &&
        patch_empties_existing_file(param_value(params, "patch"), run_wrote_, registry_);
    const bool overwrites_content =
        (decl != nullptr && decl->mutates_workspace &&
         (name == "write_file" || name == "commit_think_block") &&
         run_wrote_.find(write_path) == run_wrote_.end() &&
         registry_.would_overwrite_existing(write_path)) ||
        replace_empties_existing || patch_empties;
    const bool irreversible_tool =
        (decl != nullptr && decl->irreversible) || overwrites_content || patch_deletes;
    const bool write_gate = decl != nullptr && decl->mutates_workspace;
    // `irreversible_tool` already overrides the blanket switch, which is what covers the
    // one destructive act that can still reach a mode without allow_destructive: a
    // whole-file write over content the run did not itself produce. A tool DECLARED
    // irreversible was refused outright above and never arrives here.
    const bool ask_for_write =
        write_gate && (!config_.auto_approve_writes || irreversible_tool);

    // EVERY DECISION, INCLUDING THE ONES THAT ASK NOTHING.
    //
    // Until this event the gate was only audible when it fired: `irreversible` on a card,
    // `tool_denied` on a refusal, and NOTHING on an auto-approval. So a run where the gate
    // silently passed everything and a run with no gate at all produced identical logs,
    // and "why am I approving every write when the switch is on" had no answer in the
    // record -- it had to be re-derived by reading this function.
    //
    // MEASURED, which is why it is here: a run with auto_approve_writes=1 raised eleven
    // write_file cards. The reason is one line below -- irreversibility overrides the
    // blanket switch -- and nothing in the log said so. `why` now carries it.
    if (write_gate) {
        emit("approval",
             {{"gate", "write"},
              {"tool", name},
              {"path", param_value(params, "path")},
              // ESCALATED, not "asked". The gate decides that a call needs a human
              // decision; whether a CARD is actually shown is the approver's business,
              // and it may answer on its own from consent the operator already gave for
              // this run. Both were briefly called `asked`, which put two events with
              // opposite values against one call.
              {"escalated", ask_for_write ? "1" : "0"},
              {"auto_writes", config_.auto_approve_writes ? "1" : "0"},
              {"destroys_data", irreversible_tool ? "1" : "0"},
              // Whether this run wrote this path earlier. The one input that decides
              // between "iterating on its own output" and "overwriting the operator's".
              {"own_output", run_wrote_.find(write_path) != run_wrote_.end() ? "1" : "0"},
              {"why", !ask_for_write
                          ? "auto_approve_writes is on and nothing is destroyed"
                          : (!config_.auto_approve_writes
                                 ? "auto_approve_writes is off"
                                 : "destroys data, which overrides auto_approve_writes")}});
    }
    if (ask_for_write) {
        tools::RiskHint hint;
        // Declared, not inferred, and reported to the card as the fact it is.
        hint.caps.destroys_data = irreversible_tool;
        hint.status = blast_radius::ParseStatus::Parsed;
        if (overwrites_content) {
            emit("irreversible", {{"tool", name},
                                  {"path", param_value(params, "path")},
                                  {"why", "overwrites existing content"}});
        }
        const bool allowed =
            approver_ && approver_(name, "", preview_of(name, params), hint);
        if (!allowed) {
            emit("tool_denied", {{"tool", name},
                                 {"why", irreversible_tool ? "irreversible, not approved"
                                                           : "write not approved"}});
            return tools::ToolResult::refused(
                approver_ ? "denied by the operator"
                          : "this call needs a human decision and no approver is attached");
        }
    }

    // --- HITL: commands -----------------------------------------------------
    if (decl != nullptr && decl->executes_commands) {
        const std::string cmd = param_value(params, "command");
        // THE REAL ROOT, and the real cwd, which is the root -- the same pair the shell
        // tool passes to run_sandboxed. This used to pass ("", ""), and blast_radius
        // defines writes_outside_workspace RELATIVE TO THE ROOT -- so with an empty root
        // every write anywhere was "outside the workspace", every mkdir and compile and
        // redirect scored 0.30, is_irreversible() fired on all of them, and the gate
        // asked about everything while both auto-approve switches were on.
        //
        // MEASURED, in the run that prompted this: the event log shows
        // auto_approve_exec=1 on the policy line and then an "irreversible" card for
        // nearly every shell call the run made, at risks from 0.30 to 0.80. The registry's
        // own advisory call site had the arguments right; this one starved the classifier
        // of the fact that makes "outside" mean anything.
        const std::string& root = registry_.workspace().root;
        // An empty command string has nothing to classify. MCP tools do not declare
        // executes_commands (they have no `command` param); their containment card is
        // irreversible when untrusted.
        if (!cmd.empty()) {
            tools::RiskHint hint = tools::classify_command(cmd, root, root);
            // Redirecting into a file the run itself produced is not destruction. Applied
            // to the hint rather than to the route, so the risk score, the capability chips
            // on the card and is_irreversible() all agree about what this command does --
            // one of them disagreeing is how the write gate's own switch came to look
            // broken. See redirects_only_own_output() for why the gate may decide this and
            // the classifier may not.
            if (redirects_only_own_output(cmd, hint)) {
                emit("redirect_own_output",
                     {{"tool", name},
                      {"command", cmd},
                      {"why", "every truncating redirect lands on this run's own output "
                              "or on a path that does not exist"}});
                hint.caps.destroys_data = false;
            }
            Approval route = route_approval(hint, config_.hitl);

            // Four checks, and the ORDER is the design.
            //
            //   1. The persistent prefix allowlist loosens an escalation ONLY for fully
            //      parsed, non-destructive commands. Opaque scripts and irreversible
            //      capabilities are properties; a remembered prefix must not wave them
            //      through (schema and package.json both claim this -- the code used to
            //      let named allowlists win, which made those comments a lie).
            //   2. auto_approve_exec ON loosens an escalation; OFF tightens an auto-approval.
            //   3. Property overrides (irreversible, Unparseable, opaque script shapes)
            //      force escalation AFTER the blanket auto-approve step. Toolchain
            //      PartiallyParsed (`swift build`) is NOT forced -- that would be card
            //      fatigue. Run-scoped opaque consent (digests) is the approver's job.
            //
            // Written as separate steps rather than one condition because each is a
            // different kind of claim -- "the operator said yes to this ordinary command
            // before", "the operator wants ordinary work to run without asking", "this
            // cannot be seen or undone" -- and collapsing them into one boolean is how
            // the last one got lost.
            const bool allowlisted = allowlist_may_auto_approve(hint) &&
                                     is_allowlisted(cmd, config_.allowed_commands);
            if (allowlisted && route == Approval::Escalate) {
                route = Approval::AutoApprove;
            }
            // ON LOOSENS. Reject is deliberately NOT loosened. The property override
            // below still runs afterwards, so this cannot approve something opaque or
            // destructive -- it can only skip the card for an ordinary command.
            if (config_.auto_approve_exec && route == Approval::Escalate) {
                route = Approval::AutoApprove;
            }
            if (!config_.auto_approve_exec && route == Approval::AutoApprove &&
                !allowlisted) {
                route = Approval::Escalate;
            }
            if (command_forces_escalation(cmd, hint) && route == Approval::AutoApprove) {
                emit(is_irreversible(hint) ? "irreversible" : "opaque_command",
                     {{"tool", name},
                      {"risk", std::to_string(risk_score(hint))},
                      {"parse", hint.status == blast_radius::ParseStatus::PartiallyParsed
                                    ? "partial"
                                : hint.status == blast_radius::ParseStatus::Unparseable
                                    ? "unparseable"
                                    : "parsed"},
                      {"allowlisted", allowlisted ? "1" : "0"}});
                route = Approval::Escalate;
            }

            emit("approval", {{"gate", "command"},
                              {"tool", name},
                              {"command", cmd},
                              {"escalated", route == Approval::Escalate ? "1" : "0"},
                              {"route", route == Approval::AutoApprove  ? "auto"
                                        : route == Approval::Escalate   ? "ask"
                                                                        : "reject"},
                              {"risk", std::to_string(risk_score(hint))},
                              {"destroys_data", is_irreversible(hint) ? "1" : "0"},
                              {"forces_escalation",
                               command_forces_escalation(cmd, hint) ? "1" : "0"},
                              {"allowlisted", allowlisted ? "1" : "0"},
                              {"auto_exec", config_.auto_approve_exec ? "1" : "0"}});

            // An escalation with nobody to escalate TO is a denial, not a pass.
            // Deny-by-default (S7.2).
            if (route == Approval::Escalate && !approver_) {
                emit("tool_denied",
                     {{"tool", name}, {"why", "escalation with no approver"}});
                return tools::ToolResult::refused(
                    "this call needs a human decision and no approver is attached");
            }

            bool allowed = route == Approval::AutoApprove;
            if (route == Approval::Escalate && approver_) {
                allowed = approver_(name, cmd, preview_of(name, params), hint);
            }
            if (!allowed) {
                emit("tool_denied",
                     {{"tool", name}, {"risk", std::to_string(risk_score(hint))}});
                return tools::ToolResult::refused(
                    route == Approval::Reject
                        ? "rejected: risk score above the reject threshold"
                        : "denied by the operator");
            }
        }
    }

    return std::nullopt;
}

} // namespace lmp::loop
