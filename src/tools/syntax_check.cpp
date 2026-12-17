#include "src/tools/syntax_check.hpp"

#include <simdjson.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>

#include "src/platform/fs.hpp"
#include "src/tools/log_triage.hpp"
#include "src/tools/sandbox.hpp"

namespace lmp::tools {
namespace {

namespace fsx = lmp::platform;

// A check must not become the thing that ends the turn. Fifteen seconds is generous for
// every contract below and short enough that a hung one costs less than a token cap.
constexpr int kWallClockSeconds = 15;

std::string quote(std::string_view s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out += "'";
    return out;
}

std::string extension_of(std::string_view path) {
    const std::size_t slash = path.find_last_of('/');
    const std::string_view base =
        slash == std::string_view::npos ? path : path.substr(slash + 1);
    const std::size_t dot = base.find_last_of('.');
    if (dot == std::string_view::npos || dot == 0) {
        return {};
    }
    std::string ext(base.substr(dot));
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

const SyntaxContract* contract_for(std::string_view rel_path) {
    const std::string ext = extension_of(rel_path);
    if (ext.empty()) {
        return nullptr;
    }
    for (const SyntaxContract& c : syntax_contracts()) {
        if (std::find(c.extensions.begin(), c.extensions.end(), ext) != c.extensions.end()) {
            return &c;
        }
    }
    return nullptr;
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
    if (from.empty()) {
        return;
    }
    std::size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
}

} // namespace

const std::vector<SyntaxContract>& syntax_contracts() {
    // Every command here is a SYNTAX check, and each one's description says so. None of
    // them type-checks, and claiming otherwise in a tool description is the lie the
    // tool-honesty ratchet exists to catch.
    static const std::vector<SyntaxContract> kContracts = {
        // ast.parse rather than py_compile: py_compile writes a __pycache__ beside the
        // file, and a check that MUTATES the workspace to report on it is the wrong shape
        // -- it also fails outright wherever the sandbox denies that write, which is where
        // this first showed up.
        {"python",
         {".py"},
         "python3 -I -c \"import ast,sys;ast.parse(open(sys.argv[1]).read(),sys.argv[1])\" "
         "{file}",
         false},
        {"json",
         {".json"},
         "python3 -I -c \"import json,sys;json.load(open(sys.argv[1]))\" {file}",
         false},
        {"javascript", {".js", ".mjs", ".cjs"}, "node --check {file}", false},
        // Deliberately last and deliberately gated: see rule 2 in the header.
        {"cxx", {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx"}, "", true},
    };
    return kContracts;
}

bool split_shell_command_safe(std::string_view cmd, std::vector<std::string>& argv) {
    argv.clear();
    std::string cur;
    bool in_tok = false;
    char quote = '\0';
    for (std::size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (c == '\0' || c == '\n' || c == '\r') {
            return false;
        }
        if (quote != '\0') {
            if (quote == '\'' ) {
                if (c == '\'') {
                    quote = '\0';
                } else {
                    cur.push_back(c);
                }
                continue;
            }
            // Double-quoted: reject unescaped expansions/subshells inside compile DB.
            if (c == '$' || c == '`') {
                return false;
            }
            if (c == '\\' && i + 1 < cmd.size()) {
                cur.push_back(cmd[++i]);
                continue;
            }
            if (c == '"') {
                quote = '\0';
                continue;
            }
            cur.push_back(c);
            continue;
        }
        if (c == ';' || c == '|' || c == '&' || c == '`' || c == '>' || c == '<' ||
            c == '$' || c == '(' || c == ')') {
            return false;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            in_tok = true;
            continue;
        }
        if (c == '\\' && i + 1 < cmd.size()) {
            cur.push_back(cmd[++i]);
            in_tok = true;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            if (in_tok) {
                argv.push_back(std::move(cur));
                cur.clear();
                in_tok = false;
            }
            continue;
        }
        cur.push_back(c);
        in_tok = true;
    }
    if (quote != '\0') {
        return false;
    }
    if (in_tok) {
        argv.push_back(std::move(cur));
    }
    return !argv.empty();
}

bool is_allowed_compiler_basename(std::string_view base) {
    if (base == "clang" || base == "clang++" || base == "cc" || base == "c++" ||
        base == "gcc" || base == "g++") {
        return true;
    }
    auto has_digit_suffix = [&](std::string_view prefix) {
        if (base.size() <= prefix.size() || base.rfind(prefix, 0) != 0) {
            return false;
        }
        for (std::size_t i = prefix.size(); i < base.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(base[i]))) {
                return false;
            }
        }
        return true;
    };
    return has_digit_suffix("clang-") || has_digit_suffix("clang++-") ||
           has_digit_suffix("gcc-") || has_digit_suffix("g++-");
}

bool has_dot_dot_component(std::string_view p) {
    std::size_t pos = 0;
    while (pos <= p.size()) {
        const std::size_t slash = p.find('/', pos);
        const std::size_t len =
            (slash == std::string_view::npos) ? (p.size() - pos) : (slash - pos);
        if (p.substr(pos, len) == "..") {
            return true;
        }
        if (slash == std::string_view::npos) {
            break;
        }
        pos = slash + 1;
    }
    return false;
}

// Resolve a compile_commands.json argv[0] exclusively to a trusted system/toolchain
// compiler path. Rejects workspace-relative paths (e.g. `./evil/clang++`), traversal
// components, and non-system directories so untrusted repos cannot redirect syntax checks.
std::string resolve_trusted_compiler(std::string_view tok) {
    if (tok.empty() || has_dot_dot_component(tok)) {
        return {};
    }
    const std::size_t slash = tok.find_last_of('/');
    const std::string_view base =
        slash == std::string_view::npos ? tok : tok.substr(slash + 1);
    if (!is_allowed_compiler_basename(base)) {
        return {};
    }
    if (slash == std::string_view::npos) {
        // Bare compiler name: pin to /usr/bin/<name> if present, else /opt/homebrew/bin.
        const std::string usr_bin = "/usr/bin/" + std::string(base);
        if (::access(usr_bin.c_str(), X_OK) == 0) {
            return usr_bin;
        }
        const std::string hb_bin = "/opt/homebrew/bin/" + std::string(base);
        if (::access(hb_bin.c_str(), X_OK) == 0) {
            return hb_bin;
        }
        return {};
    }
    if (tok.front() != '/') {
        return {};
    }
    static constexpr std::string_view kTrustedPrefixes[] = {
        "/usr/bin/",
        "/usr/local/bin/",
        "/opt/homebrew/bin/",
        "/opt/homebrew/opt/llvm/bin/",
        "/Library/Developer/CommandLineTools/",
        "/Applications/Xcode.app/",
    };
    bool trusted = false;
    for (const std::string_view prefix : kTrustedPrefixes) {
        if (tok.rfind(prefix, 0) == 0) {
            trusted = true;
            break;
        }
    }
    if (!trusted && tok.rfind("/Applications/Xcode", 0) == 0) {
        // Allow versioned Xcode bundles (/Applications/Xcode-16.app/Contents/Developer/...)
        // without admitting arbitrary prefixes like /Applications/XcodeEvil/...
        const std::size_t app_pos = tok.find(".app/Contents/Developer/", 19);
        const std::size_t next_slash = tok.find('/', 19);
        if (app_pos != std::string_view::npos &&
            (next_slash == std::string_view::npos || next_slash > app_pos)) {
            trusted = true;
        }
    }
    if (!trusted) {
        return {};
    }
    return std::string(tok);
}

bool is_disallowed_compiler_arg(std::string_view tok) {
    if (tok.empty()) return true;
    if (tok.front() == '@') return true; // response file
    return tok == "-Xclang" || tok == "-Xpreprocessor" || tok == "-Xassembler" ||
           tok == "-Xlinker" || tok == "-load" || tok == "-B" || tok == "-wrapper" ||
           tok == "--specs" || tok == "-specs" || tok == "--config" ||
           tok == "-save-temps" || tok == "--save-temps" || tok == "--analyze" ||
           tok.rfind("-fplugin", 0) == 0 || tok.rfind("-fpass-plugin", 0) == 0 ||
           tok.rfind("-B", 0) == 0 || tok.rfind("--specs=", 0) == 0 ||
           tok.rfind("-specs=", 0) == 0 || tok.rfind("--config=", 0) == 0 ||
           tok.rfind("-save-temps=", 0) == 0 || tok.rfind("-Wl,", 0) == 0 ||
           tok.rfind("-Wa,", 0) == 0 || tok.rfind("-Wp,", 0) == 0;
}

bool is_safe_f_flag(std::string_view tok) {
    static constexpr std::string_view kExact[] = {
        "-fPIC", "-fpic", "-fPIE", "-fpie",
        "-fexceptions", "-fno-exceptions", "-frtti", "-fno-rtti",
        "-fobjc-arc", "-fno-objc-arc", "-fobjc-exceptions", "-fobjc-weak",
        "-fmodules", "-fno-modules", "-fcxx-modules", "-fno-cxx-modules",
        "-fvisibility-inlines-hidden", "-fstrict-aliasing", "-fno-strict-aliasing",
        "-fomit-frame-pointer", "-fno-omit-frame-pointer",
        "-fcolor-diagnostics", "-fno-color-diagnostics",
        "-fshort-enums", "-funsigned-char", "-fsigned-char",
        "-fms-extensions", "-fblocks", "-fcoroutines", "-fcxx-exceptions",
        "-fstack-protector", "-fstack-protector-strong", "-fstack-protector-all",
        "-fno-common", "-ffast-math", "-fno-math-errno",
        "-fdiagnostics-color", "-fno-diagnostics-color",
    };
    for (const std::string_view e : kExact) {
        if (tok == e) return true;
    }
    return tok.rfind("-fvisibility=", 0) == 0 ||
           tok.rfind("-fdiagnostics-", 0) == 0 ||
           tok.rfind("-fsanitize=", 0) == 0 ||
           tok.rfind("-fno-sanitize", 0) == 0 ||
           tok.rfind("-fmacro-prefix-map=", 0) == 0 ||
           tok.rfind("-ffile-prefix-map=", 0) == 0;
}

bool is_flag_taking_value(std::string_view tok) {
    return tok == "-I" || tok == "-isystem" || tok == "-iquote" || tok == "-F" ||
           tok == "-iframework" || tok == "-isysroot" || tok == "-arch" ||
           tok == "-target" || tok == "-x" || tok == "-D" || tok == "-U" ||
           tok == "-include";
}

bool is_dropped_flag_taking_value(std::string_view tok) {
    return tok == "-o" || tok == "-MF" || tok == "-MT" || tok == "-MQ";
}

bool is_dropped_standalone_flag(std::string_view tok) {
    return tok == "-c" || tok == "-MD" || tok == "-MMD" || tok == "-MP" ||
           tok == "-MG" || tok.rfind("-MF", 0) == 0 || tok.rfind("-MT", 0) == 0 ||
           tok.rfind("-MQ", 0) == 0 || tok.rfind("-o", 0) == 0;
}

bool is_safe_debug_flag(std::string_view tok) {
    return tok == "-g" || tok == "-g0" || tok == "-g1" || tok == "-g2" || tok == "-g3" ||
           tok == "-ggdb" || tok == "-ggdb0" || tok == "-ggdb1" || tok == "-ggdb2" ||
           tok == "-ggdb3" || tok == "-gdwarf" || tok == "-gdwarf-2" || tok == "-gdwarf-3" ||
           tok == "-gdwarf-4" || tok == "-gdwarf-5" || tok == "-gline-tables-only";
}

bool is_allowed_standalone_compiler_flag(std::string_view tok) {
    if (tok.size() < 2 || tok.front() != '-') return false;
    if (tok == "-w" || tok == "-pthread" || tok == "-pedantic" ||
        tok == "-pedantic-errors" || tok == "-ansi" || tok == "-pipe" ||
        tok == "-Qunused-arguments" || tok == "-ObjC" || tok == "-ObjC++") {
        return true;
    }
    if (is_safe_debug_flag(tok)) {
        return true;
    }
    if (tok.rfind("-I", 0) == 0 || tok.rfind("-isystem", 0) == 0 ||
        tok.rfind("-iquote", 0) == 0 || tok.rfind("-F", 0) == 0 ||
        tok.rfind("-D", 0) == 0 || tok.rfind("-U", 0) == 0 ||
        tok.rfind("-W", 0) == 0 || tok.rfind("-O", 0) == 0 ||
        tok.rfind("-std=", 0) == 0 ||
        tok.rfind("-stdlib=", 0) == 0 || tok.rfind("--target=", 0) == 0 ||
        tok.rfind("--sysroot=", 0) == 0 || tok.rfind("-mmacosx-version-min=", 0) == 0 ||
        tok.rfind("-mcpu=", 0) == 0 || tok.rfind("-march=", 0) == 0 ||
        tok.rfind("-mtune=", 0) == 0 || tok == "-m64" || tok == "-m32" ||
        tok == "-mfma" || tok == "-mneon" || tok.rfind("-msse", 0) == 0 ||
        tok.rfind("-mavx", 0) == 0) {
        return true;
    }
    if (tok.rfind("-f", 0) == 0) {
        return is_safe_f_flag(tok);
    }
    return false;
}

static std::string compile_db_syntax_command(const fsx::WorkspaceFs& workspace,
                                             const std::string& abs_path) {
    const fsx::FileContents f =
        workspace.read_file_whole("build/compile_commands.json", 64U << 20);
    if (!f.ok()) {
        return {};
    }
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(f.bytes).get(doc) != simdjson::SUCCESS) {
        return {};
    }
    simdjson::dom::array entries;
    if (doc.get_array().get(entries) != simdjson::SUCCESS) {
        return {};
    }
    for (simdjson::dom::element e : entries) {
        std::string_view file;
        if (e["file"].get_string().get(file) != simdjson::SUCCESS || file != abs_path) {
            continue;
        }
        std::vector<std::string> raw_argv;
        simdjson::dom::array args_arr;
        std::string_view command;
        if (e["arguments"].get_array().get(args_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element arg_el : args_arr) {
                std::string_view sv;
                if (arg_el.get_string().get(sv) != simdjson::SUCCESS ||
                    sv.find('\0') != std::string_view::npos) {
                    return {};
                }
                raw_argv.emplace_back(sv);
            }
        } else if (e["command"].get_string().get(command) == simdjson::SUCCESS) {
            if (!split_shell_command_safe(command, raw_argv)) {
                return {};
            }
        } else {
            return {};
        }
        if (raw_argv.empty()) {
            return {};
        }
        const std::string compiler = resolve_trusted_compiler(raw_argv[0]);
        if (compiler.empty()) {
            return {};
        }

        // Strict allowlist over compiler flags: drop output/depfile flags, reject all
        // plugin/config/specs/response-file/unknown flags, and quote every surviving token.
        std::string out = quote(compiler);
        bool saw_target_file = false;
        for (std::size_t i = 1; i < raw_argv.size(); ++i) {
            const std::string& tok = raw_argv[i];
            if (is_disallowed_compiler_arg(tok)) {
                return {};
            }
            if (is_dropped_flag_taking_value(tok)) {
                if (i + 1 < raw_argv.size()) ++i;
                continue;
            }
            if (is_dropped_standalone_flag(tok)) {
                continue;
            }
            if (is_flag_taking_value(tok)) {
                if (i + 1 >= raw_argv.size()) {
                    return {};
                }
                const std::string& val = raw_argv[++i];
                if (val.empty() || val.front() == '@') {
                    return {};
                }
                // -include causes clang to read and emit diagnostics from an arbitrary
                // file; confine it strictly to the workspace so an untrusted
                // compile_commands.json cannot leak host files via syntax errors.
                if (tok == "-include" && !workspace.contained_path(val).ok()) {
                    return {};
                }
                out += ' ';
                out += quote(tok);
                out += ' ';
                out += quote(val);
                continue;
            }
            if (tok == abs_path) {
                saw_target_file = true;
                out += ' ';
                out += quote(tok);
                continue;
            }
            if (is_allowed_standalone_compiler_flag(tok)) {
                out += ' ';
                out += quote(tok);
                continue;
            }
            // Unknown positional argument or unallowlisted flag: refuse fail-closed.
            return {};
        }
        if (!saw_target_file) {
            return {};
        }
        out += " -fsyntax-only";
        return out;
    }
    return {};
}

std::string compile_db_syntax_command(const std::string& root,
                                      const std::string& abs_path) {
    const fsx::WorkspaceFs workspace(root);
    return compile_db_syntax_command(workspace, abs_path);
}

SyntaxChecker::SyntaxChecker(std::string root, std::size_t budget_bytes)
    : root_(std::move(root)), workspace_fs_(root_), budget_(budget_bytes) {
    if (workspace_fs_.valid()) {
        root_ = workspace_fs_.root();
    }
}

SyntaxVerdict SyntaxChecker::check(const std::string& rel_path, int approved_tier) const {
    SyntaxVerdict v;
    if (approved_tier <= 0) {
        return v; // no execution granted; a Plan-mode run has nothing to check
    }
    const SyntaxContract* c = contract_for(rel_path);
    if (c == nullptr) {
        return v;
    }
    const fsx::ContainedPath path = workspace_fs_.contained_path(rel_path);
    if (!path.ok()) {
        return v;
    }
    fsx::OpenedFile source =
        workspace_fs_.open_file_readonly(path.relative, approved_tier != 2);
    if (!source.ok()) {
        return v;
    }

    std::string command;
    if (c->needs_compile_db) {
        command = compile_db_syntax_command(workspace_fs_, path.absolute);
        if (command.empty()) {
            return v; // no entry: stay silent rather than emit a false cascade
        }
        if (approved_tier != 2) {
            // The compiler gets the already-open source descriptor. Place `-x c`/`-x c++`
            // IMMEDIATELY BEFORE `/dev/fd/<N>` (Clang treats `-x` positionally: trailing
            // `-x` is ignored and `/dev/fd/<N>` is treated as an unused linker input!).
            const std::string fd_path = "/dev/fd/" + std::to_string(source.fd);
            const std::string lang_flag =
                extension_of(rel_path) == ".c" ? "-x c " : "-x c++ ";
            const std::string quoted_abs = quote(path.absolute);
            const std::string replacement = lang_flag + quote(fd_path);
            if (command.find(quoted_abs) != std::string::npos) {
                replace_all(command, quoted_abs, replacement);
            } else if (command.find(path.absolute) != std::string::npos) {
                replace_all(command, path.absolute, replacement);
            } else {
                return v; // cannot bind an unknown command shape safely
            }
            const std::size_t slash = path.absolute.find_last_of('/');
            const std::string parent =
                slash == std::string::npos ? root_ : path.absolute.substr(0, slash);
            command += " -iquote " + quote(parent);
        }
    } else {
        command = c->command;
        const std::size_t at = command.find("{file}");
        if (at == std::string::npos) {
            return v;
        }
        const std::string input =
            approved_tier == 2
                ? path.absolute
                : "/dev/fd/" + std::to_string(source.fd);
        command.replace(at, 6, quote(input));
    }

    // Never run automatic syntax checks unsandboxed at T3: clamp T3 down to T1_Seatbelt,
    // while preserving T2_Container (and out-of-range refusal via tier_for).
    SandboxTier effective_tier = tier_for(approved_tier);
    if (effective_tier == SandboxTier::T3_HostUnsandboxed) {
        effective_tier = SandboxTier::T1_Seatbelt;
    }
    const ExecutionGrant grant = grant_execution(effective_tier);
    const ExecLimits limits{kWallClockSeconds, kWallClockSeconds, 4LL << 30, 256, 64,
                            budget_ * 4};
    SeatbeltOptions sb_opts;
    sb_opts.read_only_workspace = true;
    sb_opts.deny_network = true;
    const ExecOutcome o =
        run_sandboxed(grant, command, root_, root_, limits, nullptr, &sb_opts);
    if (o.status == Status::Refused) {
        return v; // the sandbox said no; that is not a fact about the edit
    }

    v.ran = true;
    v.language = c->language;
    v.clean = o.exit_code == 0 && !o.signalled && !o.wall_clock_killed;
    if (!v.clean) {
        v.diagnostics = log_triage::compact(o.output, budget_);
    }
    return v;
}

} // namespace lmp::tools
