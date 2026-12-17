#include "src/surface/context_journal.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>
#include <vector>

#include "src/platform/event_log.hpp"
#include "src/platform/fs.hpp"

namespace lmp::surface {
namespace {

// The prompt-facing summary keeps one truncated anchor line per turn. This keeps the
// whole thing -- what was said, what ran, and the full observation -- because the detail a
// later question needs is exactly the part the anchor had to cut.
std::string turn_body(const context::TurnRecord& turn) {
    std::string body;
    if (!turn.user_text.empty()) {
        body += "you were told: " + turn.user_text + "\n";
    }
    if (!turn.assistant_text.empty()) {
        body += turn.assistant_text + "\n";
    }
    if (!turn.tool_name.empty()) {
        // The two producers of tool_args_summary do not agree on format. A turn's own
        // call gets preview_of(), which ALREADY names the tool -- "read_file(path=x)" --
        // while the extra calls batched behind it get a bare path or command. Prepending
        // the name unconditionally is right for the second and produced
        // "read_file(read_file(path=x))" for the first, in every row of the first real
        // run through this store. Cosmetic in a log; not cosmetic here, where this text
        // is what BM25 ranks on and what a recall spends its budget carrying.
        if (turn.tool_args_summary.rfind(turn.tool_name + "(", 0) == 0) {
            body += turn.tool_args_summary;
        } else {
            body += turn.tool_name;
            if (!turn.tool_args_summary.empty()) {
                body += "(" + turn.tool_args_summary + ")";
            }
        }
        body += turn.observation_is_error ? " FAILED\n" : "\n";
    }
    if (!turn.observation.empty()) {
        body += turn.observation;
    }
    return body;
}

// Every write from here is best-effort. A throw would propagate out of add_turn() or
// compact_oldest() and abort a turn that was otherwise fine; journalling is an
// enhancement, and losing it is strictly better than losing the run.
void try_append(pcc::Store& store, pcc::Record rec) {
    try {
        store.append(std::move(rec));
    } catch (const std::exception&) {
        // Deliberately swallowed. The failure that matters -- the store not opening at
        // all -- is reported by open() and logged by the caller; a single row lost to a
        // transient SQLITE_BUSY is not worth a dead run.
    }
}

// Keeps the store out of the user's `git status` without touching a tracked file.
//
// WHY .git/info/exclude AND NOT .gitignore. `.gitignore` is the user's file: it is
// tracked, it shows up in their next diff, and it would travel to their colleagues in a
// commit they did not write. `.git/info/exclude` is the per-clone, never-tracked
// equivalent that exists for exactly this -- a local tool wanting a local file ignored.
// Deleting the line undoes it completely.
//
// Best effort throughout. A workspace that is not a git repository, a read-only .git, a
// worktree whose .git is a FILE rather than a directory (its exclude file lives in the
// common directory, which is more indirection than a courtesy write deserves) -- all of
// them simply do nothing. Failing to write an ignore rule is never a reason to fail a run.
bool ensure_git_excludes_store(const std::string& workspace_root) {
    const std::string git_dir = workspace_root + "/.git";
    // Refuse symlinked .git so an untrusted repo cannot redirect exclude writes outside
    // the workspace.
    struct ::stat st {};
    if (::lstat(git_dir.c_str(), &st) != 0 || S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) {
        return false;
    }
    const int git_fd = ::open(git_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (git_fd < 0) {
        return false;
    }
    (void)::mkdirat(git_fd, "info", 0755);
    struct ::stat info_st {};
    if (::fstatat(git_fd, "info", &info_st, AT_SYMLINK_NOFOLLOW) != 0 ||
        S_ISLNK(info_st.st_mode) || !S_ISDIR(info_st.st_mode)) {
        ::close(git_fd);
        return false;
    }
    const int info_fd =
        ::openat(git_fd, "info", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    ::close(git_fd);
    if (info_fd < 0) {
        return false;
    }

    std::string body;
    struct ::stat ex_st {};
    if (::fstatat(info_fd, "exclude", &ex_st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (S_ISLNK(ex_st.st_mode) || !S_ISREG(ex_st.st_mode)) {
            ::close(info_fd);
            return false;
        }
        const int rfd =
            ::openat(info_fd, "exclude", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (rfd >= 0) {
            constexpr std::size_t kMaxExclude = 1U << 20;
            char buf[4096];
            while (body.size() < kMaxExclude) {
                const ssize_t n = ::read(rfd, buf, sizeof(buf));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                body.append(buf, static_cast<std::size_t>(n));
            }
            ::close(rfd);
        }
    }

    std::vector<std::string> missing;
    for (const char* pattern : kGitExcludePatterns) {
        if (body.find(pattern) == std::string::npos) {
            missing.emplace_back(pattern);
        }
    }
    if (missing.empty()) {
        ::close(info_fd);
        return false;
    }
    if (!body.empty() && body.back() != '\n') {
        body += '\n';
    }
    body += "\n# LM_Pipe's own scratch: a SQLite context store and two working\n";
    body += "# directories. Local-only -- your tracked .gitignore is untouched, and\n";
    body += "# deleting these lines undoes this completely.\n";
    for (const std::string& pattern : missing) {
        body += pattern;
        body += "\n";
    }

    const std::string tmp_name = ".exclude.lmp-tmp." + std::to_string(static_cast<long>(::getpid()));
    (void)::unlinkat(info_fd, tmp_name.c_str(), 0);
    const int wfd = ::openat(info_fd, tmp_name.c_str(),
                             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (wfd < 0) {
        ::close(info_fd);
        return false;
    }
    std::size_t off = 0;
    bool ok = true;
    while (off < body.size()) {
        const ssize_t n = ::write(wfd, body.data() + off, body.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        off += static_cast<std::size_t>(n);
    }
    if (ok) {
        (void)::fsync(wfd);
    }
    ::close(wfd);
    if (ok) {
        ok = ::renameat(info_fd, tmp_name.c_str(), info_fd, "exclude") == 0;
    }
    if (!ok) {
        (void)::unlinkat(info_fd, tmp_name.c_str(), 0);
    }
    ::close(info_fd);
    return ok;
}

} // namespace

ContextJournal::Result ContextJournal::open(const std::string& workspace_root,
                                            const std::string& session_id,
                                            context::ContextStore& ctx) {
    Result out;
    const platform::WorkspaceFs workspace(workspace_root);
    if (!workspace.valid()) {
        out.error = workspace.error();
        return out;
    }
    const platform::ContainedPath database =
        workspace.contained_path(kContextDbName);
    if (!database.ok()) {
        out.error = database.error;
        return out;
    }
    try {
        // Not make_unique: the constructor is private, deliberately, so the only way to
        // get one is through the path that also attaches the sinks.
        out.journal.reset(
            new ContextJournal(database.absolute, session_id));
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }

    // Only once the store is real. Writing an ignore rule for a database that failed to
    // open would leave a line in the user's repository referring to a file that does not
    // exist.
    out.git_exclude_written = ensure_git_excludes_store(workspace.root());

    // Captures the raw store, not the unique_ptr: the journal owns the store and outlives
    // the ContextStore it is attached to, because the session destroys the context first.
    pcc::Store* store = &out.journal->store_;
    const std::string session = out.journal->session_;

    // EVERY TURN, AS IT HAPPENS -- not only the ones a trim is about to destroy.
    //
    // This used to be attached as the compaction sink alone, which meant nothing was
    // persisted until the prompt crossed the compaction threshold. Long runs add little
    // per turn and often never cross it, so the store stayed empty through complete
    // 80-turn runs (measured 2026-08-03; see ContextStore::set_turn_sink). Writing here
    // makes the store a record of the run rather than a record of its trims.
    ctx.set_turn_sink([store, session](const context::TurnRecord& turn) {
        std::string body = turn_body(turn);
        // A turn with nothing in it is FTS noise: it can never match a query and it
        // still costs a row and an index entry. The loop guarantees a non-empty
        // observation for anything it executed, so this only ever drops genuinely
        // contentless records.
        if (body.empty()) {
            return;
        }
        pcc::Record rec;
        rec.session = session;
        rec.kind = pcc::kind::kTurn;
        rec.title = turn.tool_name;
        rec.body = platform::redact_secrets(body);
        // rehydrate() keys on this range, and it is what makes the "events 40-91"
        // pointer in a compacted summary resolvable.
        rec.first_event = turn.first_event_seq;
        rec.last_event = turn.last_event_seq;
        try_append(*store, std::move(rec));
    });

    // Compaction now writes the SUMMARY, and only the summary: the turns behind it are
    // already rows by the time a trim sees them, and appending them again here would
    // double every compacted turn in the store and in every recall that matched one.
    //
    // The span is worth its own row rather than being derivable: it is the cheap,
    // already-condensed answer to "what happened earlier in that run", where the turns it
    // covers can be thousands of tokens. A budgeted recall can afford the span when it
    // cannot afford the span's contents.
    ctx.set_compaction_sink([store, session](const std::vector<context::TurnRecord>& dropped,
                                             std::size_t span_index,
                                             std::string_view summary) {
        if (dropped.empty() || summary.empty()) {
            return;
        }
        pcc::Record rec;
        rec.session = session;
        rec.kind = pcc::kind::kSpan;
        rec.title = "compacted span " + std::to_string(span_index + 1);
        rec.body = platform::redact_secrets(summary);
        // The range the span itself prints, so events_between() reaches the turns it was
        // made from through exactly the numbers the model reads in the prompt.
        rec.first_event = dropped.front().first_event_seq;
        rec.last_event = dropped.back().last_event_seq;
        try_append(*store, std::move(rec));
    });

    // THE MISSION, which no sink can see.
    //
    // ContextStore takes the opening mission through its CONSTRUCTOR, so it never passes
    // through add_turn() and the turn sink above will never be handed it. That leaves the
    // one row a later session most wants -- "what was this run asked to do" -- as the only
    // part of the conversation not in the store.
    pcc::Record mission;
    mission.session = session;
    mission.kind = pcc::kind::kTurn;
    // The shared constant, because recall() recognises this row too -- it suppresses the
    // LIVE session's mission, which is already T0 of the prompt. Two literals would drift.
    mission.title = pcc::title::kMission;
    mission.body = "you were told: " + platform::redact_secrets(ctx.mission());
    // Event range left at 0, which events_between() excludes explicitly (`first_event >
    // 0`). The mission predates every logged event, so a rehydrate of an early range
    // must not pick it up as though it were a turn inside that range. Search still finds
    // it -- that is the path that matters for "what was I asked to do last time".
    try_append(*store, std::move(mission));

    return out;
}

} // namespace lmp::surface
