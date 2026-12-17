// The sidecar: one process, one model, the loop (spec S4.1, S12.3).
//
// The extension spawns exactly one of these. It owns the model and the loop, speaks
// lmp/* over stdio, and exits on stdin EOF so a dead parent never orphans a process
// holding ~19 GB of weights.

#include <execinfo.h>
#include <unistd.h>
#include <sys/socket.h>

#include <algorithm>
#include <csignal>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/context/resume.hpp"
#include "src/loop/agent.hpp"
#include "src/model/family_traits.hpp"
#include "src/model/mlx_backend.hpp"
#include "src/model/model_limits.hpp"
// The recall tools' token counter is built here, so this file needs the estimator it
// falls back to when no model is loaded.
#include "src/pcc/recall.hpp"
#include "src/platform/event_log.hpp"
#include "src/platform/fs.hpp"
#include "src/surface/protocol_generated.hpp"
#include "src/surface/mcp_settings.hpp"
#include "src/tools/skills.hpp"
#include "src/context/resume.hpp"
#include "src/surface/run_id.hpp"
#include "src/surface/transcript.hpp"
#include "src/surface/session.hpp"
#include "src/surface/transport.hpp"
#include "src/surface/wire.hpp"
#include "src/surface/worker.hpp"
#include "src/surface/socket_reader.hpp"

namespace {

using namespace lmp;
using surface::wire::json_escape;
using surface::wire::notify;
using surface::wire::reply_error;
using surface::wire::reply_result;

[[nodiscard]] std::string canonical_existing(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::canonical(path, ec);
    return ec ? path : c.string();
}

// Leaves WITHOUT joining the reader thread.
//
// That thread is parked in read() on stdin and only EOF releases it, so a client that
// asks for shutdown and keeps the pipe open would hang forever in reader.join() -- alive,
// idle, and holding ~19 GB of weights. That is the precise outcome the "exit on EOF" rule
// exists to prevent (S12.3), reached through the front door. Observed: the first
// end-to-end run replied {"ok":true} to lmp/shutdown and then sat at 35% of system memory
// until its parent was killed.
//
// The model is already unloaded by the time anything calls this -- the backend dies with
// the run -- so the only state left worth caring about is the log.
[[noreturn]] void exit_now(platform::EventLogWriter& log) {
    log.close();
    std::fflush(nullptr);
    ::_exit(0);
}

// RiskHint -> the wire's capability chips. The parse status travels ALONGSIDE the flags
// rather than being folded into the risk number: "the full effect depends on bytes that
// are not in this string" is the single most useful thing the card can tell a human, and
// a scalar cannot say it.
protocol::CapabilityChips chips_of(const tools::RiskHint& hint) {
    protocol::CapabilityChips c;
    c.writes_outside_workspace = hint.caps.writes_outside_workspace;
    c.reads_outside_workspace = hint.caps.reads_outside_workspace;
    c.destroys_data = hint.caps.destroys_data;
    c.rewrites_vcs_history = hint.caps.rewrites_vcs_history;
    c.network_access = hint.caps.network_access;
    c.spawns_unbounded_process = hint.caps.spawns_unbounded_process;
    c.signals_foreign_process = hint.caps.signals_foreign_process;
    c.escalates_privileges = hint.caps.escalates_privileges;
    switch (hint.status) {
        case blast_radius::ParseStatus::Parsed:
            c.parse_status = "parsed";
            break;
        case blast_radius::ParseStatus::PartiallyParsed:
            c.parse_status = "partially_parsed";
            break;
        case blast_radius::ParseStatus::Unparseable:
            c.parse_status = "unparseable";
            break;
    }
    return c;
}

// The one run_end a run gets when it fails before the loop ever turns.
void end_run(const std::string& id, const std::string& reason) {
    protocol::RunEndNotification end;
    end.run_id = id;
    end.termination_reason = reason;
    end.iterations = 0;
    end.completed = false;
    end.unfinished_items = 0;
    notify(end);
}

// EVERY parameter the call was made with, as a JSON object.
//
// This used to send `tool_params[0].value` -- the first parameter's raw text and nothing
// else. For the tools whose whole point is a second parameter that was a hole with a UI
// on the other side of it: `ask_question` carries `question` AND `options`, the view
// JSON.parse()s this field to find them, and what arrived was bare text that threw. The
// options never reached the card, so the card that renders selectable items could not
// render them for any call, however well formed.
//
// A JSON object rather than a positional list because the view asks for parameters by
// NAME, and the order the model happened to emit them in is not a contract.
[[nodiscard]] std::string tool_args_json(const std::vector<tools::ToolParamValue>& params) {
    if (params.empty()) {
        return {};
    }
    std::string out = "{";
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (i > 0) {
            out += ',';
        }
        // json_escape() RETURNS THE QUOTES. Adding another pair here produces ""name"" --
        // invalid JSON, which the view's JSON.parse rejects, which lands it right back on
        // the "no named arguments" path this function exists to get it off.
        out += json_escape(params[i].name);
        out += ':';
        out += json_escape(params[i].value);
    }
    out += '}';
    return out;
}

// The UI feed for one run. Every notification is serialized by the GENERATED code for
// its type, so a schema change the sidecar has not caught up with is a compile error
// rather than a field the extension silently reads as its default (S4.4).
loop::Observer make_observer(const std::string& id) {
    loop::Observer obs;
    obs.on_token = [id](const std::string& channel, const std::string& text) {
        protocol::TokenNotification n;
        n.run_id = id;
        n.channel = channel;
        n.text = text;
        notify(n);
    };
    obs.on_turn = [id](const loop::TurnResult& t, double duration_ms) {
        protocol::TurnNotification n;
        n.run_id = id;
        n.outcome = std::string(loop::to_string(t.outcome));
        n.tool_name = t.tool_name;
        n.tool_args = tool_args_json(t.tool_params);
        // ToolResult defaults to ToolError. A text-only turn never ran a tool, so
        // copying that default made every TextOnly row print as `(text) ToolError`
        // (high-churn tool storms). Empty means no tool ran.
        n.tool_status = t.tool_name.empty()
                            ? std::string{}
                            : std::string(tools::to_string(t.tool_result.status));
        n.summary = t.tool_result.summary;
        n.duration_ms = duration_ms;
        n.think_tokens = static_cast<std::int64_t>(t.think_tokens);
        n.text_tokens = static_cast<std::int64_t>(t.text_tokens);
        n.tool_tokens = static_cast<std::int64_t>(t.tool_tokens);
        n.batch_index = static_cast<std::int64_t>(t.batch_index);
        n.batch_count = static_cast<std::int64_t>(t.batch_count);
        n.read_bytes = static_cast<std::int64_t>(t.tool_result.bytes_read);
        n.edit_bytes = static_cast<std::int64_t>(t.tool_result.bytes_changed);
        n.cap_phase = t.cap_phase;
        notify(n);
    };
    obs.on_verification = [id](const context::CheckResult& v) {
        protocol::VerificationNotification n;
        n.run_id = id;
        n.contract = v.command;
        n.ran = v.ran;
        n.passed = v.passed;
        n.detail = v.detail;
        notify(n);
    };
    obs.on_checklist = [id](const std::vector<context::ChecklistItem>& items) {
        protocol::ChecklistNotification n;
        n.run_id = id;
        n.items_json = "[";
        for (std::size_t i = 0; i < items.size(); ++i) {
            n.items_json += i == 0 ? "" : ",";
            n.items_json += R"({"text":)" + json_escape(items[i].text) + R"(,"done":)" +
                            (items[i].done ? "true" : "false") + "}";
        }
        n.items_json += "]";
        notify(n);
    };
    obs.on_plan_ready = [id](const std::string& plan) {
        protocol::PlanReadyNotification n;
        n.run_id = id;
        n.plan = plan;
        notify(n);
    };
    obs.on_perf = [id](const model::GenResult& g, std::size_t used, std::size_t max,
                       std::size_t compactions) {
        protocol::PerfNotification n;
        n.run_id = id;
        n.sample.ttft_ms = g.ttft_ms;
        n.sample.prefill_tok_per_s = g.prefill_tok_per_s;
        n.sample.decode_tok_per_s = g.decode_tok_per_s;
        n.sample.context_used = static_cast<std::int64_t>(used);
        n.sample.context_max = static_cast<std::int64_t>(max);
        n.sample.tokens_generated = g.tokens_generated;
        n.sample.prefill_reused_tokens =
            static_cast<std::int64_t>(g.prefill_reused_tokens);
        n.sample.compactions = static_cast<std::int64_t>(compactions);
        notify(n);
    };
    return obs;
}

// The inbox of a run that is already in flight: approvals (S7.2) and steering (S4.5).
//
// Both are the same problem wearing different clothes -- the human said something while
// the model was working -- so they are one class over one channel. The run thread is
// already the channel's only consumer; handing either job to a second consumer would
// break the SPSC invariant to no purpose.
//
// The two differ only in urgency. An approval BLOCKS: nothing can proceed until the human
// answers. Steering does not block anything; it accumulates and is collected at the next
// turn boundary, which is why `take_messages` never waits.
//
// Deny-by-default survives intact. An `approved: true` carrying the request_id of the
// card still on screen is the ONLY path that returns true from ask(); a denial, a stale
// card, a cancel, a shutdown, a malformed reply and a dead parent all return false.
class RunInbox {
  public:
    RunInbox(platform::SpscChannel<std::string>& inbox, std::string run_id,
             std::string workspace_root, model::CancelToken& cancel)
        : inbox_(inbox), run_id_(std::move(run_id)),
          workspace_root_(std::move(workspace_root)), cancel_(cancel) {}

    // Everything the user has said since the last call, oldest first. Non-blocking: the
    // run is mid-flight and has work to get back to.
    std::vector<std::string> take_messages() {
        std::string msg;
        while (inbox_.try_pop(msg)) {
            (void)handle(msg, nullptr, nullptr);
        }
        std::vector<std::string> out;
        out.swap(steering_);
        return out;
    }

    // Whether the operator has already consented to this run's remaining whole-file
    // writes. See the `allow_writes_for_run` comment in protocol/schema.json for why this
    // is run-scoped rather than an allowlist of paths.
    [[nodiscard]] bool writes_allowed_for_run() const noexcept {
        return allow_writes_for_run_;
    }

    // Whether the operator clicked "Always allow" on this command earlier in this run.
    // Fully-parsed commands match VERBATIM. Opaque (PartiallyParsed / Unparseable)
    // commands match a key of workspace + command + classifier caps + script digests, so
    // approving `bash build.sh` does not survive a rewrite of build.sh.
    [[nodiscard]] bool command_allowed_for_run(const std::string& command,
                                               const tools::RiskHint& hint) const {
        const std::string opaque =
            loop::opaque_run_consent_key(workspace_root_, command, hint);
        if (!opaque.empty()) {
            return std::find(run_opaque_keys_.begin(), run_opaque_keys_.end(), opaque) !=
                   run_opaque_keys_.end();
        }
        return std::find(run_allowed_commands_.begin(), run_allowed_commands_.end(),
                         command) != run_allowed_commands_.end();
    }

    bool ask(const std::string& tool, const std::string& command,
             const std::string& preview, const tools::RiskHint& hint) {
        const std::string request_id = run_id_ + "/" + std::to_string(++seq_);
        protocol::ApprovalRequestNotification req;
        req.request_id = request_id;
        req.run_id = run_id_;
        req.tool_name = tool;
        req.preview = preview;
        req.command = command;
        // Sent rather than re-derived in the view from the chips, so the UI and the gate
        // cannot disagree about which calls are unwaivable.
        req.irreversible = loop::is_irreversible(hint);
        // Whether a persisted rule could ever match this command again. The view used to
        // decide this from `irreversible` alone and offered "Always allow" on chained
        // commands, whose stored rules the matcher can never hit.
        req.can_remember = loop::can_persist_allowlist_rule(command, hint);
        req.risk = loop::risk_score(hint);
        req.capabilities = chips_of(hint);
        // Held so the answer can name what it consented TO. `lmp/approve` carries a
        // request_id and a flag, not the command -- and taking the command from the reply
        // would let a malformed one grant consent for something the card never showed.
        pending_command_ = command;
        pending_hint_ = hint;
        notify(req);

        bool answer = false;
        std::string msg;
        while (true) {
            if (cancel_.cancelled()) {
                // The reader thread already flipped the token; leave without pinning the
                // run on a card nobody will answer.
                return false;
            }
            if (inbox_.drained()) {
                // The parent is gone, so there is nobody left to ask. Deny, rather than
                // block forever on a dead pipe holding 19 GB of weights.
                return false;
            }
            if (!inbox_.wait_pop(msg, std::chrono::milliseconds(10))) {
                continue;
            }
            if (handle(msg, &request_id, &answer)) {
                return answer;
            }
        }
    }

    // The workspace edit round trip (S12.4). Structurally identical to ask(): send a
    // request, block on the run thread for the matching reply, treat a dead parent as a
    // refusal rather than waiting forever.
    //
    // It BLOCKS for the same reason a card does. The tool result has to say whether the
    // bytes landed -- an edit reported as applied while the editor never wrote it would
    // leave the model reasoning about a file that does not exist, which is the silent
    // failure this whole path is meant to remove.
    tools::EditOutcome apply_edit(const tools::EditIntent& intent) {
        const std::string request_id = run_id_ + "/edit/" + std::to_string(++seq_);
        // edit_begin/edit_end bracket the blocking wait so crash-safe resume can refuse
        // auto-resume when an edit was in flight (P2 §11).
        if (log_ != nullptr && clock_ != nullptr) {
            platform::Event begin;
            begin.kind = "edit_begin";
            begin.fields = {{"run_id", run_id_},
                            {"request_id", request_id},
                            {"path", intent.abs_path}};
            log_->append(begin, *clock_);
        }
        protocol::EditNotification req;
        req.request_id = request_id;
        req.run_id = run_id_;
        req.path = intent.abs_path;
        req.new_content = intent.new_content;
        req.expected_version = intent.expected_version;
        req.expected_absent = intent.expected_absent;
        notify(req);

        std::string msg;
        while (true) {
            if (cancel_.cancelled()) {
                emit_edit_end(request_id, false, "cancelled");
                return {false, "cancelled"};
            }
            if (inbox_.drained()) {
                emit_edit_end(request_id, false, "the editor is gone");
                return {false, "the editor is gone"};
            }
            if (!inbox_.wait_pop(msg, std::chrono::milliseconds(10))) {
                continue;
            }
            if (handle_edit_reply(msg, request_id)) {
                emit_edit_end(request_id, edit_answer_.applied, edit_answer_.error);
                return edit_answer_;
            }
        }
    }

    void set_event_log(platform::EventLogWriter* log, const platform::Clock* clock) {
        log_ = log;
        clock_ = clock;
    }

    tools::CodeIntelOutcome apply_code_intel(const tools::CodeIntelQuery& query) {
        const std::string request_id = run_id_ + "/intel/" + std::to_string(++seq_);
        protocol::CodeIntelNotification req;
        req.request_id = request_id;
        req.run_id = run_id_;
        req.op = query.op;
        req.query = query.query;
        req.path = query.path;
        req.line = query.line;
        req.character = query.character;
        notify(req);

        std::string msg;
        while (true) {
            if (cancel_.cancelled()) {
                return {false, {}, "cancelled"};
            }
            if (inbox_.drained()) {
                return {false, {}, "the editor is gone"};
            }
            if (!inbox_.wait_pop(msg, std::chrono::milliseconds(10))) {
                continue;
            }
            if (handle_code_intel_reply(msg, request_id)) {
                return code_intel_answer_;
            }
        }
    }

    // True when a shutdown arrived mid-run: acknowledged there, but only actionable once
    // the run has unwound.
    [[nodiscard]] bool shutdown_requested() const noexcept { return shutdown_; }

  private:
    // Services one message while an edit is outstanding. Returns true only when it
    // ANSWERED that edit; everything else falls through to the ordinary routing, so
    // steering typed while a write was in flight is queued rather than lost.
    bool handle_edit_reply(const std::string& msg, const std::string& awaiting) {
        const std::string method = surface::method_of(msg);
        if (method == "lmp/edit_applied") {
            const std::string id = surface::string_field(msg, "id");
            if (surface::string_field(msg, "request_id") == awaiting) {
                reply_result(id, R"({"accepted":true})");
                edit_answer_.applied = surface::bool_field(msg, "applied");
                edit_answer_.error = surface::string_field(msg, "error");
                return true;
            }
            // An answer to an edit this run has already moved past. Say so rather than
            // letting it decide the CURRENT write.
            reply_result(id, R"({"accepted":false})");
            return false;
        }
        // Cancel / shutdown under an edit must unblock the wait the same way they do
        // under a card. handle() with a null awaiting only ACKs them; without this the
        // edit wait could pin 19 GB until the parent drained.
        if (method == "lmp/cancel" || method == "lmp/shutdown") {
            bool ignored = false;
            (void)handle(msg, &awaiting, &ignored);
            edit_answer_ = {false, method == "lmp/cancel" ? "cancelled" : "shutdown"};
            return true;
        }
        (void)handle(msg, nullptr, nullptr);
        return false;
    }

    bool handle_code_intel_reply(const std::string& msg, const std::string& awaiting) {
        const std::string method = surface::method_of(msg);
        if (method == "lmp/code_intel_result") {
            const std::string id = surface::string_field(msg, "id");
            if (surface::string_field(msg, "request_id") == awaiting) {
                reply_result(id, R"({"accepted":true})");
                code_intel_answer_.ok = surface::bool_field(msg, "ok");
                code_intel_answer_.error = surface::string_field(msg, "error");
                code_intel_answer_.result_text = surface::string_field(msg, "result_text");
                return true;
            }
            reply_result(id, R"({"accepted":false})");
            return false;
        }
        if (method == "lmp/cancel" || method == "lmp/shutdown") {
            bool ignored = false;
            (void)handle(msg, &awaiting, &ignored);
            code_intel_answer_ = {false, {},
                                  method == "lmp/cancel" ? "cancelled" : "shutdown"};
            return true;
        }
        (void)handle(msg, nullptr, nullptr);
        return false;
    }

    // Services one message. Returns true only when it ANSWERED the approval named by
    // `awaiting` -- so the same routing serves the blocking and non-blocking paths, and a
    // message cannot mean one thing at a turn boundary and another under a card.
    bool handle(const std::string& msg, const std::string* awaiting, bool* answer) {
        const std::string method = surface::method_of(msg);
        const std::string id = surface::string_field(msg, "id");

        if (method == "lmp/message") {
            const std::string text = surface::string_field(msg, "text");
            if (text.empty()) {
                reply_error(id, "lmp/message requires a non-empty 'text'");
                return false;
            }
            // Collected, not applied. The model is generating; the instruction lands at
            // the next turn boundary, where the run can actually act on it. This holds
            // even when a card is on screen -- steering typed while the human was
            // deciding is queued, not dropped, and not mistaken for the answer.
            steering_.push_back(text);
            reply_result(id, R"({"accepted":true,"run_id":")" + run_id_ +
                                 R"(","started_run":false})");
            return false;
        }
        if (method == "lmp/approve") {
            if (awaiting != nullptr && surface::string_field(msg, "request_id") == *awaiting) {
                reply_result(id, R"({"accepted":true})");
                *answer = surface::bool_field(msg, "approved");
                // Only latch run-scoped write consent on an APPROVED write-tool card
                // (never on a denial or a command approval card).
                if (*answer && pending_command_.empty() &&
                    surface::bool_field(msg, "allow_writes_for_run")) {
                    allow_writes_for_run_ = true;
                }
                // Same latch, the command gate's half. Only on an APPROVAL, only for a
                // non-irreversible command card.
                if (*answer && !loop::is_irreversible(pending_hint_) &&
                    surface::bool_field(msg, "allow_command_for_run") &&
                    !pending_command_.empty() &&
                    !command_allowed_for_run(pending_command_, pending_hint_)) {
                    const std::string opaque = loop::opaque_run_consent_key(
                        workspace_root_, pending_command_, pending_hint_);
                    if (!opaque.empty()) {
                        run_opaque_keys_.push_back(opaque);
                    } else {
                        run_allowed_commands_.push_back(pending_command_);
                    }
                }
                return true;
            }
            // An answer to a card this run has already moved past, or one nobody asked
            // for. Say so rather than letting it decide the CURRENT call -- an approval
            // is for one specific command, not for a position in a queue.
            reply_result(id, R"({"accepted":false})");
            return false;
        }
        if (method == "lmp/cancel") {
            // The reader thread set the token when it framed the message; this is only
            // the acknowledgement. Under a card, deny and let the loop notice the token.
            reply_result(id, R"({"accepted":true})");
            if (awaiting != nullptr) {
                *answer = false;
                return true;
            }
            return false;
        }
        if (method == "lmp/shutdown") {
            shutdown_ = true;
            reply_result(id, R"({"ok":true})");
            if (awaiting != nullptr) {
                *answer = false;
                return true;
            }
            return false;
        }
        reply_error(id, "a run is in flight; '" + method +
                            "' cannot be serviced until it ends. To talk to the run "
                            "while it works, use lmp/message.");
        return false;
    }

    void emit_edit_end(const std::string& request_id, bool applied, const std::string& error) {
        if (log_ == nullptr || clock_ == nullptr) {
            return;
        }
        platform::Event end;
        end.kind = "edit_end";
        end.fields = {{"run_id", run_id_},
                      {"request_id", request_id},
                      {"applied", applied ? "1" : "0"},
                      {"error", error}};
        log_->append(end, *clock_);
    }

    platform::SpscChannel<std::string>& inbox_;
    std::string run_id_;
    std::string workspace_root_;
    model::CancelToken& cancel_;
    platform::EventLogWriter* log_ = nullptr;
    const platform::Clock* clock_ = nullptr;
    std::vector<std::string> steering_;
    std::uint64_t seq_ = 0;
    tools::EditOutcome edit_answer_;
    tools::CodeIntelOutcome code_intel_answer_;
    bool shutdown_ = false;
    // Latched by one card, spent by the rest of the run, and gone when the run ends. A
    // member of the inbox rather than of the session, so it cannot outlive the mission
    // the operator was actually looking at when they granted it.
    bool allow_writes_for_run_ = false;
    // The command on the card currently in front of the operator, and the ones they have
    // said "always" to during this run. Run-scoped for the same reason the write flag is:
    // the persistent copy is the extension's `allowedCommands`, and consent given to one
    // mission is not consent to the next.
    std::string pending_command_;
    tools::RiskHint pending_hint_;
    std::vector<std::string> run_allowed_commands_;
    // Opaque-script consent keys (see loop::opaque_run_consent_key). Separate from the
    // verbatim list so a digest-bound approval cannot be smuggled in as a prefix match.
    std::vector<std::string> run_opaque_keys_;
};

// How much the operator wants to be asked, and what may run without asking.
//
// sandbox_tier and require_approval were on the wire, generated on both sides, and read
// by NOBODY: the tier came from the mode and the approval routing came from the risk
// thresholds, so both switches in the editor were decoration. The same failure as the
// sampling block before it -- a setting that is plumbed but not consumed looks exactly
// like one that works.
[[nodiscard]] bool apply_autonomy(const std::string& id, const std::string& message,
                                  loop::AgentConfig& config) {
    const double tier = surface::double_field(message, "sandbox_tier", -1.0);
    if (tier >= 0.0) {
        const int t = static_cast<int>(tier);
        if (t > 3) {
            reply_error(id, "sandbox_tier must be 0 (no execution), 1 (Seatbelt), "
                            "2 (container) or 3 (UNSANDBOXED on the host); got " +
                                std::to_string(t));
            return false;
        }
        config.sandbox_tier_override = t;
    }

    // Presence-checked, not just read: absent must keep the AgentConfig default rather
    // than collapsing to false, or every client that predates these fields would silently
    // have both switches flipped.
    if (surface::has_field(message, "auto_approve_exec")) {
        config.auto_approve_exec = surface::bool_field(message, "auto_approve_exec");
    }
    if (surface::has_field(message, "auto_approve_writes")) {
        config.auto_approve_writes = surface::bool_field(message, "auto_approve_writes");
    }
    // require_approval is the operator saying "ask me about everything", so it is a FLOOR
    // over the two specific switches rather than a third one competing with them. It can
    // only ever tighten: `require_approval: true` beats `auto_approve_exec: true`, and
    // never the other way round.
    if (surface::bool_field(message, "require_approval")) {
        config.auto_approve_exec = false;
        config.auto_approve_writes = false;
    }

    // Newline-separated, because the generated protocol has no array type and a newline
    // is the one character a shell command cannot carry unescaped.
    const std::string allowed = surface::string_field(message, "allowed_commands");
    for (std::size_t at = 0; at < allowed.size();) {
        const std::size_t nl = allowed.find('\n', at);
        const std::size_t end = nl == std::string::npos ? allowed.size() : nl;
        if (end > at) {
            config.allowed_commands.push_back(allowed.substr(at, end - at));
        }
        at = end + 1;
    }
    return true;
}

// Reads the run's settings off the start message into the config. Returns false (having
// answered with an error) if a setting is present but unusable.
//
// Before this existed the sidecar built a default AgentConfig and dropped `settings` on
// the floor, so every knob the extension contributes -- sampling, mode, the budget --
// was inert: changing lmPipe.sampling.temperature in the editor did nothing at all. The
// defaults happened to equal Qwen3's recommended operating point, so the effect was
// invisible rather than wrong, which is the worst way for it to have been broken.
//
// Each fallback is the value already in `config`, so an absent field keeps the pinned
// Qwen default rather than collapsing to zero (S5.9).
[[nodiscard]] bool apply_settings(const std::string& id, const std::string& message,
                                  loop::AgentConfig& config) {
    const std::string mode = surface::string_field(message, "mode");
    if (!mode.empty()) {
        if (mode == "plan") {
            config.mode = loop::Mode::Plan;
        } else if (mode == "debug") {
            config.mode = loop::Mode::Debug;
        } else if (mode == "agent") {
            config.mode = loop::Mode::Agent;
        } else {
            // No silent fall back to the most permissive mode (S13). An unrecognised mode
            // is a settings bug, and guessing Agent for it is how a plan-only run gets to
            // write.
            reply_error(id, "unrecognised mode '" + mode +
                                "'; expected plan, debug or agent");
            return false;
        }
    }
    // Absent mode keeps whatever the caller already had. lmp/start builds a fresh
    // AgentConfig (mode Agent); lmp/message must not smash a live Plan session back to
    // Agent just because the client omitted settings (drive.py). An explicit mode still
    // rebinds -- that is how switching the UI to Plan after a finished Agent run
    // actually withholds writes.

    auto& s = config.sampling;
    const auto real = [&message](std::string_view key, float fallback) {
        return static_cast<float>(
            surface::double_field(message, key, static_cast<double>(fallback)));
    };
    s.temperature = real("temperature", s.temperature);
    s.top_p = real("top_p", s.top_p);
    s.top_k = static_cast<std::int32_t>(surface::double_field(message, "top_k", s.top_k));
    s.min_p = real("min_p", s.min_p);
    s.repetition_penalty = real("repetition_penalty", s.repetition_penalty);
    config.seed = static_cast<std::uint64_t>(
        surface::double_field(message, "seed", static_cast<double>(config.seed)));

    // Positive, finite, and in int32 range. The wire carries JSON numbers as doubles, so
    // a negative, NaN, or 1e20 used to cast into a silent wrap / max(1, x) later and look
    // like a working setting. Refuse at the boundary instead.
    const auto positive_i32 = [&](const char* key, std::int32_t fallback,
                                  std::int32_t* out) -> bool {
        if (!surface::has_field(message, key)) {
            *out = fallback;
            return true;
        }
        const double v = surface::double_field(message, key, static_cast<double>(fallback));
        if (!(v > 0.0) || v > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
            reply_error(id, std::string(key) + " must be a positive integer fitting in "
                                              "int32; got " +
                                std::to_string(v));
            return false;
        }
        *out = static_cast<std::int32_t>(v);
        return true;
    };
    if (!positive_i32("context_budget_tokens", config.context_budget_tokens,
                      &config.context_budget_tokens) ||
        !positive_i32("max_new_tokens", config.max_new_tokens, &config.max_new_tokens)) {
        return false;
    }
    std::int32_t max_iters = config.budget.max_iterations;
    std::int32_t wall = config.budget.wall_clock_seconds;
    std::int32_t stall = config.budget.stall_seconds;
    if (!positive_i32("max_iterations", max_iters, &max_iters) ||
        !positive_i32("wall_clock_seconds", wall, &wall) ||
        !positive_i32("stall_seconds", stall, &stall)) {
        return false;
    }
    config.budget.max_iterations = static_cast<int>(max_iters);
    config.budget.wall_clock_seconds = static_cast<int>(wall);
    config.budget.stall_seconds = static_cast<int>(stall);

    // The operator's check -- the only verification the harness runs. Absent keeps the
    // config default (empty: no check), same rule as every field above.
    if (surface::has_field(message, "verify_contract")) {
        config.operator_verify_contract = surface::string_field(message, "verify_contract");
    }

    // Env 0|1 wins; else the start-message field if present; else AgentConfig default
    // (true). Unset env + omitted field keeps the default on. See overlay_lmp_env_bool.
    if (surface::has_field(message, "commit_think")) {
        config.commit_think = surface::bool_field(message, "commit_think");
    }
    if (surface::has_field(message, "shadow_compact")) {
        config.shadow_compact = surface::bool_field(message, "shadow_compact");
    }
    surface::overlay_lmp_env_bool("LMP_COMMIT_THINK", &config.commit_think);
    surface::overlay_lmp_env_bool("LMP_SHADOW_COMPACT", &config.shadow_compact);
    surface::overlay_lmp_env_bool("LMP_A1_NOOP_TOOLS_REFRESH",
                                  &config.noop_identical_tools_refresh);
    surface::overlay_lmp_env_bool("LMP_DEGENERATE_RECOVERY", &config.degenerate_recovery);
    if (const char* cap = std::getenv("LMP_DEGENERATE_NUDGE_CAP");
        cap != nullptr && cap[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(cap, &end, 10);
        if (end != cap && *end == '\0' && v > 0) {
            config.degenerate_nudge_cap = static_cast<std::size_t>(v);
        }
    }

    return apply_autonomy(id, message, config);
}

// Where the surface learns whether this process can answer a prompt at all.
//
// Sent on EVERY transition and once unsolicited after lmp/ready, so a client that
// attaches at any moment is told the truth rather than inferring it. Before this the
// only evidence a model was loaded was the absence of an error, and the absence of an
// error is exactly what a 19 GB load in progress looks like.
// One place that both turns a journal failure into an operator-visible notice and records
// the ignore rule when one was written.
//
// The failure was ALREADY logged before this existed, and being logged was not enough: a
// run that quietly loses its durable context behaves subtly worse for every turn that
// follows and never says so, and the only trace was a line in a file nobody opens unless
// they already suspect something. The event log is the record that outlives the run; the
// notice is what reaches the person while the run is still happening. Both, not either.
void report_journal(const surface::ContextJournal::Result& journal,
                    const std::string& run_id, const std::string& workspace,
                    platform::EventLogWriter& log, const platform::Clock& clock) {
    if (!journal.error.empty()) {
        platform::Event ev;
        ev.kind = "context_journal";
        ev.fields = {{"run_id", run_id}, {"opened", "0"}, {"error", journal.error}};
        log.append(ev, clock);

        protocol::NoticeNotification n;
        n.run_id = run_id;
        n.code = "context_journal_unavailable";
        n.severity = protocol::noticeseverity_values::kWarning;
        n.subject = workspace;
        // Verbatim SQLite, not a paraphrase: "unable to open database file" tells an
        // operator which of the two plausible causes they have.
        n.detail = journal.error;
        surface::wire::notify(n);
    }
    if (journal.git_exclude_written) {
        // A write this program made to the user's repository. Small, local and
        // reversible, but theirs -- so it is recorded rather than done invisibly.
        platform::Event ev;
        ev.kind = "git_exclude_written";
        ev.fields = {{"run_id", run_id}, {"workspace", workspace}};
        log.append(ev, clock);
    }
}

void notify_model(const char* state, const std::string& model_dir,
                  const std::string& detail = {}, double elapsed_ms = 0.0) {
    protocol::ModelStatusNotification n;
    n.state = state;
    n.model_dir = model_dir;
    n.detail = detail;
    n.elapsed_ms = elapsed_ms;
    // Answered from the checkpoint on disk, so it is right on `loading` too -- the
    // surface can settle the control before the weights are up, and an empty model_dir
    // (the `unloaded` status) answers false without touching the filesystem.
    n.supports_reasoning_effort =
        !model_dir.empty() && model::supports_reasoning_effort(model_dir);
    notify(n);
}

// Loads the weights, announcing the attempt before it blocks and the outcome after.
//
// The announcement is the whole point of the split. `loading` goes out first because the
// load owns this thread for tens of seconds; a status that could only be sent once the
// work was over would tell the operator nothing they had not already worked out.
[[nodiscard]] surface::ModelLoad ensure_model(surface::Session& session,
                                              const std::string& model_dir,
                                              const std::string& draft_model_dir,
                                              platform::EventLogWriter& log,
                                              const platform::Clock& clock) {
    if (session.holds(model_dir, draft_model_dir)) {
        return {true, {}, 0.0};
    }
    notify_model(protocol::modelstate_values::kLoading, model_dir);
    const surface::ModelLoad loaded =
        surface::load_model(session, model_dir, draft_model_dir, clock);
    // The memory the load left behind, and the cache ceiling that now bounds it. Logged
    // because the only reason we know the allocator cache reached 18 GB on top of a 20 GB
    // model -- and took the process down with it -- is that `unload_model` happened to
    // report both numbers at the END of a session. A run that dies mid-way never gets
    // there, so the same facts have to be on the record at the start.
    if (loaded.ok) {
        const model::MemoryReport m = model::mlx_memory_report();
        platform::Event ev;
        ev.kind = "model_memory";
        ev.fields = {{"active", std::to_string(m.active)},
                     {"cache", std::to_string(m.cache)},
                     {"cache_limit", std::to_string(model::mlx_cache_limit())}};
        log.append(ev, clock);
    }
    // `model_dir` names the checkpoint the status is ABOUT, on the failure too: "which
    // path did that come from" is the first question a load error raises, and a client
    // that had to remember what it asked for could only ever guess at an unsolicited one.
    notify_model(loaded.ok ? protocol::modelstate_values::kReady
                           : protocol::modelstate_values::kFailed,
                 model_dir, loaded.error, loaded.elapsed_ms);
    return loaded;
}

struct RunLoopHooks {
    std::function<void(const std::string& channel, const std::string& text)> on_token;
    std::function<void(const loop::TurnResult& t, double duration_ms)> on_turn;
    std::function<void(const loop::RunReport& report)> on_run_end;
    std::function<void(const std::string& plan)> on_plan_ready;
    loop::Approver approver;
};

// Turns the loop once over an EXISTING session. Returns true when the run should be the
// process's last. The caller has already replied to the request that triggered it, since
// this blocks for as long as the mission takes.
bool run_loop(const std::string& run_id, surface::Session& session,
              platform::SpscChannel<std::string>& inbox, model::CancelToken& cancel,
              platform::EventLogWriter& log, const platform::Clock& clock,
              const RunLoopHooks* hooks = nullptr) {
    loop::Agent agent(*session.tok, *session.backend, *session.registry, *session.ctx, log,
                      clock, session.config);
    loop::Observer obs = make_observer(run_id);
    if (hooks) {
        if (hooks->on_token) {
            auto base_tok = obs.on_token;
            obs.on_token = [base_tok, h_tok = hooks->on_token](const std::string& channel, const std::string& text) {
                if (base_tok) base_tok(channel, text);
                h_tok(channel, text);
            };
        }
        if (hooks->on_turn) {
            auto base_turn = obs.on_turn;
            obs.on_turn = [base_turn, h_turn = hooks->on_turn](const loop::TurnResult& t, double duration_ms) {
                if (base_turn) base_turn(t, duration_ms);
                h_turn(t, duration_ms);
            };
        }
        if (hooks->on_plan_ready) {
            auto base_plan = obs.on_plan_ready;
            obs.on_plan_ready = [base_plan, h_plan = hooks->on_plan_ready](const std::string& plan) {
                if (base_plan) base_plan(plan);
                h_plan(plan);
            };
        }
    }
    agent.set_observer(std::move(obs));

    RunInbox run_inbox(inbox, run_id, session.registry->workspace().root, cancel);
    run_inbox.set_event_log(&log, &clock);
    if (hooks && hooks->approver) {
        agent.set_approver(hooks->approver);
    } else {
        agent.set_approver([&run_inbox, &log, &clock](const std::string& tool,
                                                      const std::string& command,
                                                      const std::string& preview,
                                                      const tools::RiskHint& hint) {
        // An empty command is how gate_call spells "this is the write gate" -- the
        // command path always passes the command verbatim, because a truncated preview is
        // the wrong thing to build an allowlist rule from.
        const bool write_gate = command.empty();
        if (write_gate && run_inbox.writes_allowed_for_run()) {
            // Answered without a card, so it must still be answered in the LOG. An
            // auto-approval that leaves no trace is the blind spot the `approval` event
            // was just added to close, and re-opening it one layer up would be worse:
            // here the operator really did consent, and the record should say when.
            platform::Event ev;
            ev.kind = "approval";
            ev.fields.push_back({"gate", "write"});
            ev.fields.push_back({"tool", tool});
            // The ANSWER to the escalation the gate just recorded: no card was shown, and
            // the reason is consent the operator gave earlier in this same run.
            ev.fields.push_back({"card", "0"});
            ev.fields.push_back({"answer", "approved"});
            ev.fields.push_back({"why", "operator allowed writes for this run"});
            log.append(ev, clock);
            return true;
        }
        // The command gate's half. "Always allow" writes a persistent rule through the
        // extension, and that rule reaches the sidecar at the next `lmp/start` -- so
        // without this the operator clicks "always" and answers the identical card again
        // on the very next turn, which is the button not working.
        if (!write_gate && run_inbox.command_allowed_for_run(command, hint)) {
            platform::Event ev;
            ev.kind = "approval";
            ev.fields.push_back({"gate", "command"});
            ev.fields.push_back({"tool", tool});
            ev.fields.push_back({"command", command});
            ev.fields.push_back({"card", "0"});
            ev.fields.push_back({"answer", "approved"});
            ev.fields.push_back({"why", "operator allowed this command for this run"});
            log.append(ev, clock);
            return true;
        }
        return run_inbox.ask(tool, command, preview, hint);
    });
    }
    agent.set_steer_source([&run_inbox]() { return run_inbox.take_messages(); });

    // Workspace writes go through the EDITOR (S12.4), so undo, dirty buffers and diff
    // review work. Attached only when an editor is actually there to route through:
    // `lmp/edit_applied` is a capability the client advertises at lmp/start, and a client
    // that does not is left on the direct-write path.
    //
    // Deliberately the opposite polarity to the approver's deny-by-default. An absent
    // approver means "nobody is there to ask", so the safe answer is no. An absent edit
    // sink means "there is no editor to route through" -- an eval run, a script -- and
    // refusing there would break every unattended run for no safety gain at all.
    if (session.client_applies_edits) {
        session.registry->set_edit_sink(
            [&run_inbox](const tools::EditIntent& intent) {
                return run_inbox.apply_edit(intent);
            });
    } else {
        session.registry->set_edit_sink(nullptr);
    }
    if (session.client_provides_code_intel) {
        session.registry->set_code_intel_sink(
            [&run_inbox](const tools::CodeIntelQuery& query) {
                return run_inbox.apply_code_intel(query);
            });
    } else {
        session.registry->set_code_intel_sink(nullptr);
    }

    cancel.reset();
    const loop::RunReport report = agent.run(cancel);
    if (hooks && hooks->on_run_end) {
        hooks->on_run_end(report);
    }

    // Anything said in the last moments of the run, after the loop's final drain.
    //
    // The window is narrow -- a message popped while an approval card was up, on a run
    // that then ended before reaching another turn boundary -- but it was already
    // ACKNOWLEDGED with accepted:true when it was popped. Dropping it on the floor would
    // make the harness a liar about the one thing the user can see. It carries into the
    // session instead, so the next follow-up starts with it already said.
    for (const std::string& late : run_inbox.take_messages()) {
        session.ctx->add_user_message(late);
    }

    protocol::RunEndNotification end;
    end.run_id = run_id;
    end.termination_reason = report.termination_reason;
    end.iterations = report.iterations;
    end.completed = report.completed;
    end.unfinished_items = static_cast<std::int64_t>(report.unfinished_items);
    notify(end);
    return run_inbox.shutdown_requested();
}

// A fresh mission. Reuses the loaded weights when the model has not changed -- the
// tokenizer and the checkpoint are the expensive part and neither depends on the mission
// -- but the context store is rebuilt, because `lmp/start` MEANS start over. Continuing a
// conversation is what lmp/message is for.
bool start_mission(const std::string& id, const std::string& message,
                   surface::Session& session, platform::SpscChannel<std::string>& inbox,
                   model::CancelToken& cancel, platform::EventLogWriter& log,
                   const platform::Clock& clock,
                   const RunLoopHooks* hooks = nullptr) {
    const std::string mission = surface::string_field(message, "mission");
    const std::string model_dir = surface::string_field(message, "model_dir");
    // Optional. Empty means no draft head, which is the default and the reference path.
    const std::string draft_model_dir = surface::string_field(message, "draft_model_dir");
    const std::string workspace = surface::string_field(message, "workspace_root");
    if (mission.empty() || model_dir.empty() || workspace.empty()) {
        reply_error(id, "mission, model_dir and workspace_root are all required and "
                        "none may be empty (S7.5: no defaultable security input)");
        return false;
    }
    loop::AgentConfig config;
    if (!apply_settings(id, message, config)) {
        return false;
    }
    session.config = config;

    // MINTED HERE, and `id` is not it. `id` is the JSON-RPC correlation token for this one
    // request -- a counter that restarts with the extension host -- so everything below
    // takes `run_id` instead: the event log, the PCC session, and every notification the
    // surface correlates by. The only things that keep using `id` are reply_result and
    // reply_error, which are answering the request rather than naming the run.
    // See src/surface/run_id.hpp for what collided before this existed.
    const std::string run_id = surface::mint_run_id(clock);
    session.run_id = run_id;
    reply_result(id, R"({"run_id":")" + run_id + R"("})");

    // Still loads on demand, so lmp/load_model is a door into this and not a new
    // precondition -- a headless client that only knows lmp/start keeps working. The
    // difference is that the wait is now narrated: ensure_model says `loading` before it
    // blocks, and the run_end below carries the loader's own words when it cannot.
    const surface::ModelLoad loaded = ensure_model(session, model_dir, draft_model_dir, log, clock);
    if (!loaded.ok) {
        end_run(run_id, loaded.error);
        return false;
    }

    // Clamp/refuse against the checkpoint ceiling now that it is known. apply_settings
    // cannot do this: the model may not be loaded yet when the wire values arrive.
    session.config.model_max_sequence_tokens = session.model_max_sequence_tokens;
    if (session.model_max_sequence_tokens > 0) {
        if (session.config.context_budget_tokens > session.model_max_sequence_tokens) {
            session.config.context_budget_tokens = session.model_max_sequence_tokens;
        }
        if (session.config.max_new_tokens > session.model_max_sequence_tokens) {
            end_run(run_id, "max_new_tokens (" + std::to_string(session.config.max_new_tokens) +
                            ") exceeds model maximum sequence length (" +
                            std::to_string(session.model_max_sequence_tokens) + ")");
            return false;
        }
        const auto room =
            session.model_max_sequence_tokens - session.config.context_budget_tokens;
        if (room < 1) {
            end_run(run_id, "context_budget_tokens leaves no room for generation under the "
                        "model maximum sequence length (" +
                            std::to_string(session.model_max_sequence_tokens) + ")");
            return false;
        }
        if (session.config.max_new_tokens > room) {
            session.config.max_new_tokens = room;
        }
    }

    // CAN THE MACHINE HOLD THIS BUDGET? The clamp above asks only whether the MODEL can
    // address it, which is a different question with a much larger answer.
    //
    // Clamped, not refused, and for the same reason the ceiling above is: a budget that
    // does not fit is an operator mistake with an obvious correct value, not an ambiguity
    // worth ending a run over. Refusing would also make the failure LOUDER than the one it
    // replaces without making it clearer -- the old failure was the process disappearing.
    //
    // Emitted whatever it decides, including when it changes nothing. A silent clamp is
    // how `context_budget_tokens` came to differ from what the settings file said with
    // nothing anywhere recording it, and the arithmetic is the whole value here: the next
    // person to look at a memory death needs the numbers this used, not its conclusion.
    {
        const std::size_t kv_per_token =
            model::kv_bytes_per_token(model_dir) + model::kv_bytes_per_token(draft_model_dir);
        const model::MemoryReport mem = model::mlx_memory_report();
        const std::size_t working_set = model::mlx_cache_limit();
        const int affordable =
            model::max_affordable_context_tokens(kv_per_token, mem.active, working_set);
        const int requested = session.config.context_budget_tokens;
        const bool clamped = affordable > 0 && requested > affordable;
        if (clamped) {
            session.config.context_budget_tokens = affordable;
            // The generation reserve rides on the budget, so a clamp that left it alone
            // could put max_new_tokens above the whole context.
            if (session.config.max_new_tokens > affordable / 2) {
                session.config.max_new_tokens = std::max(1, affordable / 2);
            }
        }
        platform::Event ev;
        ev.kind = "context_budget";
        ev.fields = {
            {"requested", std::to_string(requested)},
            {"affordable", std::to_string(affordable)},
            {"applied", std::to_string(session.config.context_budget_tokens)},
            {"clamped", clamped ? "1" : "0"},
            {"kv_bytes_per_token", std::to_string(kv_per_token)},
            {"weights_bytes", std::to_string(mem.active)},
            {"device_working_set", std::to_string(working_set)},
            {"why", affordable == 0
                        ? "cannot size the KV cache (no MLX, or an unreadable config); the "
                          "operator's budget is left exactly as configured"
                    : clamped ? "the KV cache for the configured budget does not fit beside "
                                "the weights in the device working set"
                              : "the configured budget fits"}};
        log.append(ev, clock);
    }

    // HOW HARD TO THINK. Resolved here, ahead of any session state, because the invalid
    // case ends the run and every other refusal in this function does so before there is
    // a store or a registry to leave half-built.
    //
    // Two independent questions, and they get opposite answers on failure: is the word a
    // level at all, and does THIS checkpoint understand levels?
    //
    // The first is refused. `high` looks entirely reasonable, is what every summary of
    // this feature claims exists, and is exactly what the reference template raises on --
    // so an unknown word ends the run naming the three that work, rather than silently
    // instructing nothing.
    //
    // The second is dropped, silently and on purpose. One settings file is used against
    // both checkpoints on this machine and only Qwen3.8 has levels, so carrying the
    // setting to a checkpoint without them is the NORMAL case, not an operator error.
    // Logged either way, because "I set it to low and nothing changed" is otherwise an
    // unanswerable question.
    std::string reasoning_brief;
    {
        const std::string requested = surface::string_field(message, "reasoning_effort");
        const model::Family family =
            session.tok ? session.tok->family() : model::Family::Qwen3;
        const std::optional<model::ReasoningEffort> level =
            model::parse_reasoning_effort(requested, family);
        if (!level.has_value()) {
            if (family == model::Family::Qwen4) {
                end_run(run_id, "reasoning_effort must be one of off, low, high or xhigh (got \"" +
                                requested + "\")");
            } else {
                end_run(run_id, "reasoning_effort must be one of low, medium or xhigh (got \"" +
                                requested + "\"); note that this checkpoint family has no "
                                            "'high' -- xhigh is the top level");
            }
            return false;
        }
        const bool supported = model::supports_reasoning_effort(model_dir);
        if (supported) {
            reasoning_brief = std::string(model::reasoning_instructions_for(*level, family));
        }
        platform::Event ev;
        ev.kind = "reasoning_effort";
        ev.fields = {{"requested", requested.empty() ? "(checkpoint default)" : requested},
                     {"supported", supported ? "1" : "0"},
                     {"instructed", reasoning_brief.empty() ? "0" : "1"},
                     {"why", !supported ? "this checkpoint's chat template has no "
                                          "reasoning_effort; the prompt is unchanged"
                             : reasoning_brief.empty()
                                 ? "medium and the checkpoint default both instruct "
                                   "nothing; the prompt is unchanged"
                                 : "the checkpoint's own sentence for this level opens "
                                   "the system prompt"}};
        log.append(ev, clock);
    }

    surface::ensure_registry(session, workspace, message, log, clock);
    session.registry->set_write_scope(
        surface::parse_string_array(message, "allowed_write_paths"),
        surface::parse_string_array(message, "denied_write_paths"));
    const std::string& canonical_workspace = session.registry->workspace().root;

    session.ctx = std::make_unique<context::ContextStore>(mission);
    // Images attached to the OPENING mission. The store takes the mission through its
    // constructor (it is T0 and run-constant), so they cannot ride on it; they arrive as
    // the first human turn behind it instead, which is where the chronology puts them
    // anyway -- the picture was attached to that instruction, not to the session.
    {
        std::vector<std::string> attached =
            surface::parse_string_array(message, "image_paths");
        if (!attached.empty()) {
            session.ctx->add_user_message("(attached)", std::move(attached));
        }
    }
    // A little above the widest single result the tool layer can produce, so the door
    // catches a tool that forgot to bound itself without firing on a legitimate one.
    session.ctx->set_observation_budget(tools::kObservationBudgetBytes);
    // Loaded once into the STABLE part of the prompt: neither the repo's conventions nor
    // the agent's own notes change mid-run, so they cost one prefill for the whole run.
    std::string conventions = surface::load_project_instructions(session.registry->filesystem());
    if (session.mcp != nullptr) {
        const std::string mcp_brief = session.mcp->prompt_instructions();
        if (!mcp_brief.empty()) {
            platform::Event ev;
            ev.kind = "mcp_instructions";
            ev.fields = {{"chars", std::to_string(mcp_brief.size())}};
            log.append(ev, clock);
            conventions += mcp_brief;
        }
    }
    // A tool the conventions name and the registry does not have is unrepresentable at
    // decode time, so the model can neither call it nor report that it is missing -- see
    // unknown_tool_names. Checked here because this is the first point where both halves
    // exist: the conventions are loaded and the registry is fully populated, MCP servers
    // included. Appended to the conventions rather than kept in the log, because the run
    // that needed to know was the one that could not find out.
    {
        const std::vector<std::string> missing =
            surface::unknown_tool_names(conventions, *session.registry);
        if (!missing.empty()) {
            std::string joined;
            for (const std::string& n : missing) {
                joined += joined.empty() ? "" : ",";
                joined += n;
            }
            platform::Event ev;
            ev.kind = "conventions_name_absent_tools";
            ev.fields = {{"names", joined},
                         {"count", std::to_string(missing.size())},
                         {"registered", std::to_string(session.registry->guard_specs().size())}};
            log.append(ev, clock);
            conventions += surface::unknown_tools_note(missing);
        }
    }
    session.ctx->set_project_instructions(std::move(conventions));
    session.ctx->set_project_memory(
        surface::load_project_memory(session.registry->filesystem()));
    session.ctx->set_workspace_root(canonical_workspace);

    // Available skills catalog
    const auto available_skills = tools::discover_skills(canonical_workspace);
    if (!available_skills.empty()) {
        std::string catalog;
        for (const auto& s : available_skills) {
            catalog += "- " + s.id + " (" + s.name + ") [" + s.source_root + "]: " + s.description + "\n";
        }
        session.ctx->set_skills_catalog(std::move(catalog));
        platform::Event ev;
        ev.kind = "skills_catalog";
        ev.fields = {{"count", std::to_string(available_skills.size())}};
        log.append(ev, clock);
    }

    auto skill_mu = std::make_shared<std::mutex>();
    session.registry->set_skill_loaded_sink([&session, &log, &clock, skill_mu](const tools::SkillDetail& detail) {
        const std::lock_guard<std::mutex> guard(*skill_mu);
        session.ctx->add_loaded_skill({detail.summary.id, detail.summary.name, detail.body});
        platform::Event ev;
        ev.kind = "skill_loaded";
        ev.fields = {{"id", detail.summary.id},
                     {"name", detail.summary.name},
                     {"source_root", detail.summary.source_root}};
        log.append(ev, clock);
    });

    std::vector<std::string> preload_skills = surface::parse_string_array(message, "preload_skills");
    if (preload_skills.empty()) {
        preload_skills = surface::parse_string_array(message, "skills");
    }
    for (const std::string& skill_id : preload_skills) {
        std::string err;
        auto detail = tools::load_skill(canonical_workspace, skill_id, "", &err);
        if (detail) {
            session.ctx->add_loaded_skill({detail->summary.id, detail->summary.name, detail->body});
            platform::Event ev;
            ev.kind = "skill_loaded";
            ev.fields = {{"id", detail->summary.id},
                         {"name", detail->summary.name},
                         {"source_root", detail->summary.source_root},
                         {"preload", "1"}};
            log.append(ev, clock);
        } else {
            platform::Event ev;
            ev.kind = "skill_preload_failed";
            ev.fields = {{"id", skill_id}, {"error", err}};
            log.append(ev, clock);
        }
    }

    // Empty keeps the built-in persona; the editor sends the one it holds for this mode.
    session.ctx->set_persona(surface::string_field(message, "system_prompt"));

    // Resolved before any of this was built; empty whenever the level instructs nothing
    // or the checkpoint has no levels, and an empty brief leaves the prompt untouched.
    session.ctx->set_reasoning_brief(std::move(reasoning_brief));
    // Logged the way a failed MCP server is (see connect_mcp_servers): a degradation the
    // run survives, recorded where a postmortem will find it rather than announced. A
    // null journal means this run's compacted turns are gone for good once they are
    // trimmed, which is invisible at the time and matters later -- exactly the shape of
    // thing the event log exists for.
    surface::ContextJournal::Result journal =
        surface::ContextJournal::open(canonical_workspace, run_id, *session.ctx);
    report_journal(journal, run_id, canonical_workspace, log, clock);
    session.journal = std::move(journal.journal);

    // TELL THE PROMPT WHETHER RECALL IS WORTH REACHING FOR. Asked once, here, because the
    // answer is stable for the run and the system prompt is stable with it -- counting per
    // turn would rewrite the front of the prefix every time a row was written and re-
    // prefill the whole conversation to change one number.
    //
    // Read AFTER the journal opens, so the mission row this run just wrote is included and
    // the current session is one of the sessions counted. That is what makes `sessions > 1`
    // in render() mean "an EARLIER session left something", which is the condition worth
    // advertising: recall's measured value is cross-session, and this run's own turns are
    // still in the context window anyway.
    if (session.journal != nullptr) {
        const pcc::StoreStats stats = session.journal->store().stats();
        session.ctx->set_recall_scope(stats.items, stats.sessions);
        platform::Event ev;
        ev.kind = "recall_scope";
        ev.fields = {{"items", std::to_string(stats.items)},
                     {"sessions", std::to_string(stats.sessions)},
                     {"advertised", (stats.sessions > 1 && stats.items > 0) ? "1" : "0"}};
        log.append(ev, clock);
    }

    // The READ side of the store, which for a long time did not exist: src/pcc journalled
    // faithfully and no tool in this binary could get a byte back out. Declared only when
    // there is a journal to read -- a run whose database would not open keeps every other
    // tool and simply does not advertise these two.
    //
    // BOTH LAMBDAS RESOLVE THROUGH `session` AT CALL TIME, and neither may capture what
    // it resolves. ensure_registry() reuses a Registry across missions in the same
    // workspace, while the two things these tools need are replaced on every mission
    // (the journal, just above) and on every model load (the tokenizer). Capturing either
    // by reference would leave mission two reading mission one's freed memory.
    if (session.journal != nullptr) {
        (void)session.registry->declare_context_tools(
            [&session] {
                tools::Registry::ContextSource src;
                if (session.journal != nullptr) {
                    src.store = &session.journal->store();
                    src.session = session.journal->session_id();
                }
                return src;
            },
            [&session](std::string_view text) {
                // THE REAL TOKENIZER, which is the whole reason these tools are native
                // rather than the pcc_mcp_server's. pcc::recall packs to a TOKEN budget
                // and its default counter is bytes/4 -- an estimate src/pcc names as one
                // at every call site because it deliberately does not link src/model.
                // In-process there is no need to estimate.
                return session.tok != nullptr
                           ? session.tok->encode_content(text).size()
                           : pcc::estimate_tokens(text);
            });
    }
    session.client_applies_edits = surface::bool_field(message, "applies_edits");
    session.client_provides_code_intel =
        surface::bool_field(message, "provides_code_intel");

    // Resume binding (P2 §11). PCC stays cross-session recall; this event is the
    // turn-accurate checkpoint identity for crash-safe rebuild from the event log.
    {
        platform::Event begin;
        begin.kind = "run_begin";
        begin.fields = {
            {"run_id", run_id},
            {"mission", mission},
            {"workspace_root", canonical_workspace},
            {"model_identity", model_dir},
            {"protocol_version", protocol::kProtocolVersion},
            {"tool_schema_hash",
             platform::content_sha256_hex(session.registry->tools_json())},
        };
        log.append(begin, clock);
    }

    const bool res = run_loop(run_id, session, inbox, cancel, log, clock, hooks);
    session.registry->set_skill_loaded_sink(nullptr);
    return res;
}

// Load the weights, as its own act (S12.2). Answers when the load is over; the surface
// follows the attempt through the model_status notifications ensure_model emits.
//
// The reply carries the loader's verbatim error rather than a JSON-RPC error, because
// "this checkpoint has no safetensors" is an ordinary answer to a reasonable question --
// the request was well-formed and was serviced. A protocol error would say the opposite.
// The runs this workspace can return to.
//
// Derived from the event log, never from a side index. The log is what
// reconstruct_context replays, so anything listed here can actually be rebuilt -- an index
// maintained alongside it would eventually offer a session the log no longer holds, and
// the operator would learn that only after clicking it.
//
// TWO FILTERS, and both are load-bearing:
//
//   * WORKSPACE. Run history is per-repo. Offering another project's conversations would
//     be noise at best, and at worst shows one workspace's missions inside another.
//   * A MINTED id. Runs whose id is the old JSON-RPC counter are refused by inspection,
//     because those ids collided -- 97 runs over 6 values in the log this was written
//     against, `2` alone used 63 times. Resuming one would filter the log by "2" and
//     splice 63 unrelated conversations into one context. They are unlistable rather than
//     merely unresumable: an entry the operator cannot act on is worse than no entry.
void handle_sessions(const std::string& id, const std::string& message,
                     const std::string& log_path) {
    const std::string workspace = surface::string_field(message, "workspace_root");
    if (workspace.empty()) {
        reply_error(id, "lmp/sessions requires a non-empty 'workspace_root'; run history "
                        "is per-workspace and an unfiltered list would cross projects");
        return;
    }
    // double_field, because the transport has no integer reader and a limit is small
    // enough that a double represents it exactly. Anything non-positive or absent takes
    // the default rather than being refused: a listing is a UI affordance, and a surface
    // that forgot to send a cap should get a sane list, not an error.
    const double asked = surface::double_field(message, "limit", 0.0);
    const std::size_t limit =
        asked >= 1.0 ? static_cast<std::size_t>(asked) : std::size_t{50};

    std::vector<context::RunSummary> runs = context::list_runs_from_log(log_path);
    protocol::SessionsResult out;
    const std::string asked_canon = canonical_existing(workspace);
    std::size_t skipped_workspace = 0;
    std::size_t skipped_legacy = 0;
    // Newest first: the list is read top-down and the run you want back is nearly always
    // the one that just died.
    for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
        if (out.sessions.size() >= limit) {
            break;
        }
        if (!surface::is_minted_run_id(it->run_id)) {
            ++skipped_legacy;
            continue;
        }
        if (canonical_existing(it->workspace_root) != asked_canon) {
            ++skipped_workspace;
            continue;
        }
        protocol::SessionSummary sum;
        sum.run_id = it->run_id;
        sum.mission = it->mission;
        sum.workspace_root = it->workspace_root;
        sum.started_wall_ns = static_cast<std::int64_t>(it->started_wall_ns);
        sum.finished = it->finished;
        sum.termination_reason = it->termination_reason;
        sum.iterations = it->iterations;
        sum.completed = it->completed;
        sum.observations = it->observations;
        out.sessions.push_back(std::move(sum));
    }
    (void)skipped_workspace;
    (void)skipped_legacy;
    // Hand-built, like every other reply here: the generator emits append_value for
    // STRUCTS and for notifications, not for request RESULTS. The vector overload it does
    // emit handles the array, so the escaping stays in one place -- the platform layer,
    // where the event log's escaping also lives.
    std::string body = R"({"sessions":)";
    protocol::append_value(body, out.sessions);
    body += "}";
    reply_result(id, body);
}

// Reload a previous run's conversation into this session.
//
// WHAT THIS DELIBERATELY DOES NOT DO IS RESTART THE RUN. The context is rebuilt and the
// sidecar stops there; the operator reads the history and continues it with lmp/message.
// A resume that immediately started turning would take a run the operator recovered in
// order to LOOK at and set it working again from a state nobody had inspected -- and the
// runs worth resuming are exactly the ones that died in a way nobody understood yet.
//
// The model is loaded first, because a resumed session that cannot generate is not
// resumed, and because the identity gate below needs to compare against the model this
// session would actually run.
// Every exit from handle_resume answers the request, and they all answer with the same
// shape -- a refusal is a RESULT here, not an error, because "this run cannot be resumed
// and here is why" is information the surface renders rather than a protocol fault.
void reply_resume(const std::string& id, const protocol::ResumeResult& r) {
    std::string body = R"({"ok":)";
    body += r.ok ? "true" : "false";
    body += R"(,"why":)" + json_escape(r.why);
    body += R"(,"run_id":)" + json_escape(r.run_id);
    body += R"(,"mission":)" + json_escape(r.mission);
    body += R"(,"turns_restored":)" + std::to_string(r.turns_restored);
    body += R"(,"omitted_leading":)" + std::to_string(r.omitted_leading);
    body += R"(,"transcript":)";
    protocol::append_value(body, r.transcript);
    body += "}";
    reply_result(id, body);
}

void handle_resume(const std::string& id, const std::string& message,
                   surface::Session& session, const std::string& log_path,
                   platform::EventLogWriter& log, const platform::Clock& clock) {
    const std::string run_id = surface::string_field(message, "run_id");
    const std::string workspace = surface::string_field(message, "workspace_root");
    const std::string model_dir = surface::string_field(message, "model_dir");
    protocol::ResumeResult out;
    out.run_id = run_id;
    if (run_id.empty() || workspace.empty() || model_dir.empty()) {
        out.why = "lmp/resume requires run_id, workspace_root and model_dir";
        reply_resume(id, out);
        return;
    }
    if (!surface::is_minted_run_id(run_id)) {
        out.why = "'" + run_id +
                  "' is a legacy run id from before runs had identities. Those ids were "
                  "reused across runs, so replaying the log for one would mix unrelated "
                  "conversations together. It cannot be resumed.";
        reply_resume(id, out);
        return;
    }

    loop::AgentConfig config;
    if (!apply_settings(id, message, config)) {
        return; // apply_settings has already answered the request
    }
    const std::string draft_model_dir = surface::string_field(message, "draft_model_dir");
    const surface::ModelLoad loaded =
        ensure_model(session, model_dir, draft_model_dir, log, clock);
    if (!loaded.ok) {
        out.why = loaded.error;
        reply_resume(id, out);
        return;
    }

    context::ResumeRebuild rebuilt = context::reconstruct_context_from_log(log_path, run_id);
    if (!rebuilt.ok) {
        out.why = rebuilt.why.empty() ? "that run could not be rebuilt from the event log"
                                      : rebuilt.why;
        reply_resume(id, out);
        return;
    }

    // The gate compares what the run was BOUND to against what it would run under now.
    // Everything it checks can change between the crash and the recovery, and each one
    // silently invalidates the conversation: a different workspace makes every path in it
    // wrong, a different model makes the tokenized history a different prompt, and a
    // different tool schema means the transcript describes calls this build cannot make.
    // The session is brought up to the SAME shape lmp/start leaves it in, before the gate,
    // for two reasons that coincide: a resumed session needs all of it to continue, and
    // `tools_json` is what the gate's hash is taken over.
    //
    // Taking the hash from the rebuilt identity instead -- which is what this did first --
    // makes the comparison vacuous: it checks the recorded value against itself and passes
    // a build whose tools changed completely, which is the one thing the check is for.
    //
    // THE CONTEXT TOOLS ARE PART OF THE TOOL SET, and forgetting them is why the first real
    // resume was refused with "tool-schema hash mismatch" against a run started minutes
    // earlier by the same binary. `declare_context_tools` adds the PCC recall tools when a
    // journal opened, so a session without a journal has a strictly smaller schema and
    // hashes differently. The gate was right; the setup was short.
    //
    // BUILT AS CANDIDATES, committed only once the gate allows it. The journal installs a
    // sink into the store it is opened against, so it must be opened against the REBUILT
    // store rather than whatever the session was holding -- and if the gate then refuses,
    // both are dropped and the session keeps what it had.
    session.config = config;
    surface::ensure_registry(session, workspace, message, log, clock);

    auto candidate = std::make_unique<context::ContextStore>(std::move(rebuilt.store));
    surface::ContextJournal::Result journal =
        surface::ContextJournal::open(workspace, run_id, *candidate);
    report_journal(journal, run_id, workspace, log, clock);
    std::unique_ptr<surface::ContextJournal> candidate_journal = std::move(journal.journal);
    if (candidate_journal != nullptr && session.registry != nullptr) {
        // Resolve through `session` at call time rather than capturing `candidate_journal`,
        // because declare_context_tools may return early when tools already exist and
        // subsequent missions replace `session.journal`.
        (void)session.registry->declare_context_tools(
            [&session] {
                tools::Registry::ContextSource src;
                if (session.journal != nullptr) {
                    src.store = &session.journal->store();
                    src.session = session.journal->session_id();
                }
                return src;
            },
            [&session](std::string_view text) {
                return session.tok != nullptr ? session.tok->encode_content(text).size()
                                              : pcc::estimate_tokens(text);
            });
    }

    context::ResumeIdentity current;
    current.workspace_root = canonical_existing(workspace);
    current.run_id = run_id;
    current.model_identity = model_dir;
    current.protocol_version = protocol::kProtocolVersion;
    current.tool_schema_hash =
        session.registry == nullptr
            ? std::string{}
            : platform::content_sha256_hex(session.registry->tools_json());
    rebuilt.identity.workspace_root = canonical_existing(rebuilt.identity.workspace_root);
    const context::ResumeGate gate =
        context::can_auto_resume(rebuilt.identity, current, rebuilt.edit_in_flight);
    if (!gate.allowed) {
        out.why = gate.why;
        // The registry's context tools captured a pointer into `candidate_journal`, which
        // is about to be destroyed. Dropping the registry with it keeps that capture from
        // outliving what it points at; the next start or resume rebuilds one.
        session.registry.reset();
        reply_resume(id, out);
        return;
    }

    session.ctx = std::move(candidate);
    session.journal = std::move(candidate_journal);
    // The resumed session IS that run: a turn added after this must land in the same
    // history, or the next resume would find the conversation split across two ids.
    session.run_id = run_id;
    out.ok = true;
    out.mission = session.ctx->mission();
    out.turns_restored = static_cast<int>(session.ctx->recent().size());
    int omitted = 0;
    out.transcript = surface::transcript::build(*session.ctx, omitted);
    out.omitted_leading = omitted;

    platform::Event ev;
    ev.kind = "run_resumed";
    ev.fields = {{"run_id", run_id},
                 {"workspace_root", workspace},
                 {"turns_restored", std::to_string(out.turns_restored)}};
    log.append(ev, clock);

    reply_resume(id, out);
}

void handle_load_model(const std::string& id, const std::string& message,
                       surface::Session& session, platform::EventLogWriter& log,
                       const platform::Clock& clock) {
    const std::string model_dir = surface::string_field(message, "model_dir");
    if (model_dir.empty()) {
        reply_error(id, "lmp/load_model requires a non-empty 'model_dir'");
        return;
    }
    const std::string draft_model_dir = surface::string_field(message, "draft_model_dir");
    const surface::ModelLoad loaded = ensure_model(session, model_dir, draft_model_dir, log, clock);
    reply_result(id, R"({"loaded":)" + std::string(loaded.ok ? "true" : "false") +
                         R"(,"model_dir":)" + json_escape(loaded.ok ? model_dir : "") +
                         R"(,"error":)" + json_escape(loaded.error) + "}");
}

// Give the memory back. One checkpoint is ~19 GB on a 48 GB host, so this is a routine
// request and the only answer used to be closing the editor.
//
// Only reachable with no run in flight: while one is turning, the main loop is inside
// run_loop and RunInbox refuses every method it does not recognise. Freeing the weights
// out from under a generating model is therefore not a case that has to be defended
// against here -- the structure already excludes it.
// The before/after is logged because "unloaded" was a claim nobody could check from
// outside: the reply said true while ~19 GB stayed resident, and the only way to notice
// was Activity Monitor. Now the run that frees nothing says so in its own trace.
void handle_unload_model(const std::string& id, surface::Session& session,
                         platform::EventLogWriter& log, const platform::Clock& clock) {
    const model::MemoryReport before = model::mlx_memory_report();
    surface::unload_model(session);
    const model::MemoryReport after = model::mlx_memory_report();

    platform::Event ev;
    ev.kind = "unload_model";
    ev.fields = {{"active_before", std::to_string(before.active)},
                 {"cache_before", std::to_string(before.cache)},
                 {"active_after", std::to_string(after.active)},
                 {"cache_after", std::to_string(after.cache)}};
    log.append(ev, clock);

    notify_model(protocol::modelstate_values::kUnloaded, "");
    reply_result(id, R"({"unloaded":true})");
}

// A follow-up: the same context, one more user turn, another pass of the loop.
//
// This is the idle half of lmp/message. The in-flight half lives in RunInbox and never
// reaches here -- while a run is turning, the main loop is inside run_loop and is not
// reading the inbox at all, so a message that arrives HERE is by construction one that
// arrived with nothing running.
bool continue_session(const std::string& id, const std::string& message,
                      surface::Session& session,
                      platform::SpscChannel<std::string>& inbox, model::CancelToken& cancel,
                      platform::EventLogWriter& log, const platform::Clock& clock) {
    const std::string text = surface::string_field(message, "text");
    if (text.empty()) {
        reply_error(id, "lmp/message requires a non-empty 'text'");
        return false;
    }
    if (session.ctx == nullptr || !session.model_ready() || session.registry == nullptr) {
        reply_error(id, "there is no active loaded session to continue; send lmp/start first");
        return false;
    }
    // Rebind from the editor's current settings BEFORE the next Agent is built.
    // Switching the UI to Plan after a finished Agent run used to keep session.config
    // on Agent, so the follow-up still advertised write_file.
    if (!apply_settings(id, message, session.config)) {
        return false;
    }
    // The run this session IS, not the id of the request asking it to continue. A turn
    // added under a fresh per-request id would be invisible to any later resume of the run
    // it actually belongs to.
    reply_result(id, R"({"accepted":true,"run_id":)" + json_escape(session.run_id) +
                         R"(,"started_run":true})");
    session.ctx->add_user_message(text,
                                  surface::parse_string_array(message, "image_paths"));
    return run_loop(session.run_id, session, inbox, cancel, log, clock);
}

// Routes ONE framed message. Returns true when the process should not survive it.
//
// Split from main because main had grown two jobs -- bring the process up, then route
// forever -- and the second is the one that changes. The exit decision is returned rather
// than taken here so that "what ends this process" stays readable in one place: a
// shutdown with nothing running, and a shutdown that arrived mid-run and had to wait for
// the weights to be freed, are the same fact and now leave by the same door.
bool dispatch_one(const std::string& message, surface::Session& session,
                  platform::SpscChannel<std::string>& inbox, model::CancelToken& cancel,
                  platform::EventLogWriter& log, const platform::Clock& clock) {
    const std::string method = surface::method_of(message);
    const std::string id = surface::string_field(message, "id");

    if (method == "lmp/shutdown") {
        reply_result(id, R"({"ok":true})");
        return true;
    }
    if (method == "lmp/cancel") {
        // The reader thread already set the token the moment the message was framed --
        // this is only the acknowledgement (S4.3).
        reply_result(id, R"({"accepted":true})");
        return false;
    }
    if (method == "lmp/approve") {
        // An approval with no run waiting on it. Answering a card after the run that
        // raised it has ended must not silently look like it landed.
        reply_result(id, R"({"accepted":false})");
        return false;
    }
    if (method == "lmp/sessions") {
        handle_sessions(id, message, log.path());
        return false;
    }
    if (method == "lmp/resume") {
        handle_resume(id, message, session, log.path(), log, clock);
        return false;
    }
    if (method == "lmp/load_model") {
        handle_load_model(id, message, session, log, clock);
        return false;
    }
    if (method == "lmp/unload_model") {
        handle_unload_model(id, session, log, clock);
        return false;
    }

    // --- a run --------------------------------------------------------------
    //
    // Both of these BLOCK for the length of a mission. Anything the user says while one
    // is turning is read by the RunInbox inside it, not here.
    if (method == "lmp/start") {
        return start_mission(id, message, session, inbox, cancel, log, clock);
    }
    if (method == "lmp/message") {
        return continue_session(id, message, session, inbox, cancel, log, clock);
    }
    reply_error(id, "unknown method '" + method +
                        "'. This sidecar speaks the private lmp/* namespace; it is not "
                        "MCP and does not claim to be.");
    return false;
}

} // namespace

// THE ONE QUESTION A FATAL-SIGNAL HANDLER ANSWERS: fault or kill?
//
// The sidecar has died twice with the event log ending mid-turn, no crash report, and
// nothing in the unified log. Those three facts together are the signature of SIGKILL --
// which is what the kernel sends when memory runs out, and which by definition cannot be
// caught, reported, or traced. But they are ALSO what a fault would look like if crash
// reporting were simply not configured for this binary, and the two have opposite fixes.
//
// So: if the process dies of a fault, this fires and the log carries `fatal_signal` with
// a backtrace naming the frame. If the process dies and the log carries NOTHING, it was
// killed from outside and memory is the story. Either way the next crash says which,
// instead of leaving both possible.
//
// async-signal-safety: backtrace_symbols_fd and write are safe; the log's append is not,
// so this writes to the log's fd through the same write(2) the writer uses and does not
// touch its state. Then the default handler is restored and the signal re-raised, so the
// process still dies exactly as it would have -- this observes, it does not rescue.
volatile sig_atomic_t g_log_fd = -1;

extern "C" void fatal_signal_handler(int sig) {
    // Strictly async-signal-safe: no snprintf, no backtrace() (which may lock dyld/malloc).
    const int log_fd = g_log_fd;
    if (log_fd >= 0) {
        char buf[64];
        static constexpr char kPrefix[] = "{\"kind\":\"fatal_signal\",\"signal\":";
        std::size_t pos = 0;
        for (std::size_t i = 0; i < sizeof(kPrefix) - 1; ++i) {
            buf[pos++] = kPrefix[i];
        }
        int s = sig;
        if (s < 0) {
            buf[pos++] = '-';
            s = -s;
        }
        char digits[16];
        std::size_t d = 0;
        do {
            digits[d++] = static_cast<char>('0' + (s % 10));
            s /= 10;
        } while (s > 0 && d < sizeof(digits));
        while (d > 0) {
            buf[pos++] = digits[--d];
        }
        buf[pos++] = '}';
        buf[pos++] = '\n';
        const ssize_t w = ::write(log_fd, buf, pos);
        (void)w;
    }
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

namespace lmp::surface::worker {

// Append-only live.jsonl. events.jsonl has no per-token lines, and this process
// is the one `piper run` executes, so thinking and tool paths have to land here
// as the notifications arrive. on_token runs on the streamer thread.
class LiveJournal {
 public:
    explicit LiveJournal(const std::filesystem::path& path) {
        out_.open(path.string(), std::ios::out | std::ios::trunc);
    }

    LiveJournal(const LiveJournal&) = delete;
    LiveJournal& operator=(const LiveJournal&) = delete;

    ~LiveJournal() { close(); }

    void on_token(const std::string& channel, const std::string& text) {
        if (channel != "thinking" && channel != "answer") return;
        if (text.empty()) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (!out_.is_open()) return;
        if (channel != channel_) {
            flush_unlocked();
            channel_ = channel;
        }
        buffer_ += text;
        if (buffer_.size() >= 64) flush_unlocked();
    }

    void on_turn(const loop::TurnResult& t) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!out_.is_open()) return;
        flush_unlocked();
        const std::string path = first_arg(t.tool_params, {"path", "file", "filepath", "file_path", "target"});
        const std::string command = first_arg(t.tool_params, {"command", "cmd"});
        std::string summary = t.tool_result.summary;
        if (summary.size() > 240) summary.resize(240);
        const auto read_bytes = static_cast<std::uint64_t>(t.tool_result.bytes_read);
        const auto edit_bytes = static_cast<std::uint64_t>(t.tool_result.bytes_changed);
        write_unlocked({{"kind", "turn"},
                        {"tool", t.tool_name},
                        {"path", path},
                        {"command", command},
                        {"status", std::string(tools::to_string(t.tool_result.status))},
                        {"summary", summary},
                        {"read_bytes", read_bytes},
                        {"edit_bytes", edit_bytes},
                        {"think_tokens", static_cast<std::uint64_t>(t.think_tokens)},
                        {"text_tokens", static_cast<std::uint64_t>(t.text_tokens)},
                        {"tool_tokens", static_cast<std::uint64_t>(t.tool_tokens)}});
        if (edit_bytes > 0 || is_write_tool(t.tool_name)) {
            write_unlocked({{"kind", "write"},
                            {"tool", t.tool_name},
                            {"path", path},
                            {"edit_bytes", edit_bytes}});
        }
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!out_.is_open()) return;
        flush_unlocked();
        out_.close();
    }

 private:
    static bool is_write_tool(const std::string& name) {
        return name == "write_file" || name == "apply_patch" || name == "commit_think_block";
    }

    static std::string first_arg(const std::vector<tools::ToolParamValue>& params,
                                 std::initializer_list<const char*> keys) {
        for (const char* key : keys) {
            std::string value = loop::param_value(params, key);
            if (!value.empty()) return value;
        }
        return {};
    }

    void flush_unlocked() {
        if (buffer_.empty()) return;
        write_unlocked({{"kind", "delta"}, {"channel", channel_}, {"text", buffer_}});
        buffer_.clear();
    }

    void write_unlocked(nlohmann::json obj) {
        obj["seq"] = ++seq_;
        out_ << obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        out_.flush();
    }

    std::mutex mu_;
    std::ofstream out_;
    int seq_ = 0;
    std::string buffer_;
    std::string channel_;
};

void write_fd_all(int fd, std::string_view data) {
    const char* p = data.data();
    std::size_t rem = data.size();
    while (rem > 0) {
        const ssize_t w = ::write(fd, p, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        p += w;
        rem -= static_cast<std::size_t>(w);
    }
}

int execute_task_packet(const TaskPacket& packet, surface::Session& session,
                        platform::SystemClock& clock, bool jsonl, bool quiet,
                        int client_fd = -1) {
    struct SinkReset {
        ~SinkReset() {
            surface::wire::set_output_sink(nullptr);
        }
    } sink_reset;

    if (jsonl) {
        surface::wire::set_output_sink([client_fd](const std::string& line) {
            if (client_fd >= 0) {
                std::string nl = line + "\n";
                write_fd_all(client_fd, nl);
            } else {
                std::fwrite(line.data(), 1, line.size(), stdout);
                std::fputc('\n', stdout);
                std::fflush(stdout);
            }
        });
    } else {
        surface::wire::set_output_sink([](const std::string&) {});
    }

    std::error_code ec;
    std::filesystem::path result_dir = std::filesystem::path(packet.result_path).parent_path();
    std::filesystem::create_directories(result_dir, ec);
    archive_prior_events(result_dir.string());
    // Daemon and CLI runs alike: nothing the previous run left in the slice dir may
    // speak for this one (a stale ask outranked the result; a stale answer answered
    // the next run's first question).
    const bool discarded_stale_answer = clear_stale_run_files(packet.result_path);
    std::string durable_log = durable_events_path(result_dir.string());

    platform::EventLogWriter log;
    const platform::OpenResult opened = log.open({durable_log, 32U * 1024 * 1024, 4});
    if (!opened.ok) {
        std::fprintf(stderr, "piper: cannot open event log at %s: %s\n", durable_log.c_str(), opened.error.c_str());
        RunResult r;
        r.task_id = packet.id;
        r.cwd = packet.cwd;
        r.model_dir = packet.model_dir;
        r.status = "error";
        r.message = "cannot open event log: " + opened.error;
        r.error = r.message;
        write_result(packet.result_path, r);
        if (!packet.orch_webhook.empty()) {
            WebhookPayload hook_payload;
            hook_payload.kind = "stalled";
            hook_payload.task_id = packet.id;
            hook_payload.run_id = "";
            hook_payload.cwd = packet.cwd;
            hook_payload.result_path = packet.result_path;
            hook_payload.seq = 0;
            hook_payload.status = "error";
            hook_payload.question = "";
            post_orch_webhook(packet.orch_webhook, hook_payload);
        }
        if (client_fd >= 0) {
            nlohmann::json res_line = {{"status", r.status}, {"exit_code", kExitError}, {"error", r.error}};
            std::string s = res_line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
            write_fd_all(client_fd, s);
        }
        return kExitError;
    }

    if (discarded_stale_answer) {
        platform::Event ev;
        ev.kind = "answer_discarded";
        ev.fields = {{"why", "answer.json from a previous run at run start"}};
        log.append(ev, clock);
    }

    model::CancelToken cancel;
    platform::SpscChannel<std::string> inbox(256);

    std::string answer_accum;
    std::string finish_summary;
    int generated_tokens = 0;
    bool stopped_on_unanswered_ask = false;
    std::string denied_irreversible_detail;
    loop::RunReport final_report;

    const auto wall_start = std::chrono::steady_clock::now();
    const std::string awaiting_path = (result_dir / "awaiting_user.json").string();
    const std::string answer_path = (result_dir / "answer.json").string();
    std::unordered_set<std::string> denied_commands;
    bool timed_out_awaiting_user = false;
    // on_ask (resolved at launch): whether a question waits for answer.json, gets the
    // one unattended reply, or ends the run as needs_input.
    const std::string on_ask = packet.on_ask.empty() ? "wait" : packet.on_ask;
    std::vector<AskRecord> asks;
    bool needs_input = false;
    std::string pending_question;
    int unattended_replies = 0;

    std::string plan_accum;
    LiveJournal journal(result_dir / "live.jsonl");
    RunLoopHooks hooks;
    hooks.on_plan_ready = [&plan_accum](const std::string& plan) {
        plan_accum = plan;
    };
    hooks.on_token = [&answer_accum, &journal](const std::string& channel, const std::string& text) {
        if (channel == "answer") {
            answer_accum += text;
        }
        journal.on_token(channel, text);
    };
    hooks.on_turn = [&generated_tokens, &finish_summary, &journal](const loop::TurnResult& t, double /*duration_ms*/) {
        journal.on_turn(t);
        generated_tokens += static_cast<int>(t.think_tokens + t.text_tokens + t.tool_tokens);
        // The answer stream also carries interim narration. Prefer the explicit
        // completion handoff so its summary is not buried beyond the message cap.
        if (t.tool_name == "finish" && t.tool_result.ok()) {
            finish_summary = loop::param_value(t.tool_params, "summary");
        }
        for (const auto& call : t.extra_calls) {
            if (call.tool_name == "finish" && call.result.ok()) {
                finish_summary = loop::param_value(call.params, "summary");
            }
        }
    };
    int total_iterations = 0;
    hooks.on_run_end = [&final_report, &total_iterations, &timed_out_awaiting_user](const loop::RunReport& rep) {
        final_report = rep;
        total_iterations += rep.iterations;
        if (timed_out_awaiting_user) {
            final_report.termination_reason = "timeout_awaiting_user";
        }
    };
    hooks.approver = [&denied_commands, &timed_out_awaiting_user, &stopped_on_unanswered_ask,
                      &denied_irreversible_detail, &cancel, &log, &clock, &packet, &session,
                      &awaiting_path, &answer_path, wall_start, &on_ask, &asks, &needs_input,
                      &pending_question]
        (const std::string& tool, const std::string& command, const std::string& preview, const tools::RiskHint& hint) -> bool {
        const bool is_unparseable = hint.status == blast_radius::ParseStatus::Unparseable;
        const bool is_opaque_cmd = !command.empty() && loop::opaque_script_command(command);
        const bool requires_irreversible_gate =
            loop::is_irreversible(hint) || is_unparseable || is_opaque_cmd;
        if (requires_irreversible_gate) {
            const std::string cmd = command.empty() ? preview : command;
            const std::string gate_name =
                loop::is_irreversible(hint) ? "irreversible"
                : is_unparseable            ? "unparseable"
                                            : "opaque_script";
            if (packet.auto_approve_irreversible) {
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "approved"}, {"by", "task_policy"}};
                log.append(ev, clock);
                return true;
            }

            if (denied_commands.count(cmd) > 0) {
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "denied"}, {"why", "previously denied"}};
                log.append(ev, clock);
                return false;
            }

            if (on_ask != "wait") {
                // Nobody attached can approve it, and waiting would only run out the
                // clock. End now with the question on the result.
                needs_input = true;
                pending_question = format_irreversible_question(tool, cmd);
                asks.push_back({pending_question, "allow,deny", ""});
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd},
                             {"answer", "needs_input"}, {"on_ask", on_ask}};
                log.append(ev, clock);
                cancel.cancel();
                return false;
            }

            platform::Event ask_ev;
            ask_ev.kind = "approval";
            ask_ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "ask"}};
            log.append(ask_ev, clock);
            log.flush();

            IrreversibleAskParams ask_params;
            ask_params.tool = tool;
            ask_params.command_or_preview = cmd;
            ask_params.run_id = session.run_id;
            ask_params.task_id = packet.id;
            ask_params.cwd = packet.cwd;
            ask_params.result_path = packet.result_path;
            ask_params.orch_webhook = packet.orch_webhook;
            ask_params.awaiting_path = awaiting_path;
            ask_params.answer_path = answer_path;
            ask_params.seq = ask_ev.seq;
            ask_params.timeout_s = packet.timeout_s;
            ask_params.wall_start = wall_start;
            ask_params.is_cancelled = [&cancel]() { return cancel.cancelled(); };

            IrreversibleAskResult res = handle_irreversible_ask(ask_params);
            if (res == IrreversibleAskResult::Allowed) {
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "approved"}, {"by", "orchestrator"}};
                log.append(ev, clock);
                return true;
            } else if (res == IrreversibleAskResult::Denied) {
                denied_commands.insert(cmd);
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "denied"}, {"by", "orchestrator"}};
                log.append(ev, clock);
                return false;
            } else if (res == IrreversibleAskResult::Timeout) {
                timed_out_awaiting_user = true;
                denied_irreversible_detail = cmd;
                platform::Event ev;
                ev.kind = "approval";
                ev.fields = {{"gate", gate_name}, {"tool", tool}, {"command", cmd}, {"answer", "timeout"}};
                log.append(ev, clock);
                cancel.cancel();
                return false;
            } else { // Cancelled
                stopped_on_unanswered_ask = true;
                denied_irreversible_detail = cmd;
                cancel.cancel();
                return false;
            }
        }
        // Write-gate escalation (empty command): enforce auto_approve_writes explicitly.
        if (command.empty()) {
            if (!packet.auto_approve_writes) {
                denied_irreversible_detail = "auto_approve_writes is false and write required approval";
                return false;
            }
            return true;
        }
        if (!packet.auto_approve_exec) {
            denied_irreversible_detail = "auto_approve_exec is false and tool required approval";
            return false;
        }
        return true;
    };

    std::string start_msg = build_start_message(packet);

    bool mission_ran = start_mission("1", start_msg, session, inbox, cancel, log, clock, &hooks);
    if (timed_out_awaiting_user) {
        final_report.termination_reason = "timeout_awaiting_user";
    }

    std::unordered_map<std::string, std::string> previous_answers;

    while (final_report.termination_reason == "awaiting_user") {
        log.flush();
        std::optional<AwaitingUserInfo> ask_info = find_last_ask_user(durable_log, session.run_id);
        std::string question = ask_info ? ask_info->question : "";
        std::string options = ask_info ? ask_info->options : "";
        uint64_t seq = ask_info ? ask_info->seq : 0;

        std::string answer_text;
        auto it = previous_answers.find(question);
        if (it != previous_answers.end()) {
            // Requirement 6: A repeated identical question still gets the previous answer, not a second wake-up.
            answer_text = it->second;
        } else if (on_ask == "continue" && unattended_replies == 0) {
            // No operator is attached. The first question gets the eval harness's
            // unattended reply, and the card says it was answered that way, so an
            // assumption the model made does not pass silently.
            ++unattended_replies;
            answer_text = kUnattendedReply;
            asks.push_back({question, options, "unattended"});
            platform::Event ev;
            ev.kind = "ask_unattended";
            ev.fields = {{"seq", std::to_string(seq)}, {"on_ask", on_ask}};
            log.append(ev, clock);
            std::fprintf(stderr, "piper: no operator attached; answered unattended: %s\n",
                         question.c_str());
            std::fflush(stderr);
        } else if (on_ask != "wait") {
            // A second question, or any under on_ask=end: end now with it, instead of
            // waiting out timeout_s on an answer nobody attached can give.
            needs_input = true;
            pending_question = question;
            asks.push_back({question, options, ""});
            platform::Event ev;
            ev.kind = "needs_input";
            ev.fields = {{"seq", std::to_string(seq)}, {"on_ask", on_ask}};
            log.append(ev, clock);
            std::fprintf(stderr, "piper: needs input (on_ask=%s): %s\n", on_ask.c_str(),
                         question.c_str());
            std::fflush(stderr);
            break;
        } else {
            AwaitingUserInfo info;
            info.question = question;
            info.options = options;
            info.run_id = session.run_id;
            info.seq = seq;
            write_awaiting_user(awaiting_path, info);

            if (client_fd >= 0) {
                nlohmann::json ask_ev = {
                    {"kind", "ask"},
                    {"task_id", packet.id},
                    {"seq", info.seq},
                    {"question", info.question},
                    {"options", info.options},
                    {"awaiting_path", awaiting_path},
                    {"answer_path", answer_path}
                };
                std::string s = ask_ev.dump() + "\n";
                (void)::write(client_fd, s.data(), s.size());
            }

            if (jsonl) {
                nlohmann::json ask_ev = {
                    {"kind", "ask"},
                    {"task_id", packet.id},
                    {"seq", info.seq},
                    {"question", info.question},
                    {"options", info.options},
                    {"awaiting_path", awaiting_path},
                    {"answer_path", answer_path}
                };
                std::string s = ask_ev.dump() + "\n";
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fputc('\n', stdout);
                std::fflush(stdout);
            }

            std::fprintf(stderr,
                         "piper: awaiting_user.json written (seq %llu). Question: %s\n"
                         "Waiting for answer.json...\n",
                         static_cast<unsigned long long>(info.seq), info.question.c_str());
            std::fflush(stderr);

            if (!packet.orch_webhook.empty()) {
                WebhookPayload hook_payload;
                hook_payload.kind = "ask";
                hook_payload.task_id = packet.id;
                hook_payload.run_id = session.run_id;
                hook_payload.cwd = packet.cwd;
                hook_payload.result_path = packet.result_path;
                hook_payload.seq = info.seq;
                hook_payload.status = "";
                hook_payload.question = info.question;
                post_orch_webhook(packet.orch_webhook, hook_payload);
            }

            bool got_answer = false;
            auto last_heartbeat = std::chrono::steady_clock::now();
            while (!cancel.cancelled()) {
                auto now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(now - wall_start).count();
                if (elapsed >= packet.timeout_s) {
                    final_report.termination_reason = "timeout_awaiting_user";
                    break;
                }
                std::string rejected;
                auto ans = read_and_consume_answer(answer_path, awaiting_path,
                                                   session.run_id, info.seq, &rejected);
                if (!rejected.empty()) {
                    platform::Event ev;
                    ev.kind = "answer_discarded";
                    ev.fields = {{"why", rejected}};
                    log.append(ev, clock);
                    std::fprintf(stderr, "piper: %s\n", rejected.c_str());
                    std::fflush(stderr);
                }
                if (ans.has_value()) {
                    answer_text = std::move(*ans);
                    previous_answers[question] = answer_text;
                    asks.push_back({question, options, "operator"});
                    got_answer = true;
                    break;
                }
                if (std::chrono::duration_cast<std::chrono::seconds>(now - last_heartbeat).count() >= 5) {
                    last_heartbeat = now;
                    std::fprintf(stderr,
                                 "piper: awaiting_user.json written (seq %llu). Question: %s\n"
                                 "Waiting for answer.json...\n",
                                 static_cast<unsigned long long>(info.seq), info.question.c_str());
                    std::fflush(stderr);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }

            if (!got_answer) {
                std::error_code rm_ec;
                std::filesystem::remove(awaiting_path, rm_ec);
                if (final_report.termination_reason != "timeout_awaiting_user") {
                    final_report.termination_reason = cancel.cancelled() ? "cancelled" : "timeout_awaiting_user";
                }
                break;
            }
        }

        if (session.ctx != nullptr) {
            session.ctx->add_user_message(answer_text);
        }
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - wall_start).count();
        double rem = std::max(1.0, packet.timeout_s - elapsed);
        session.config.budget.wall_clock_seconds = static_cast<int>(rem);
        cancel.reset();
        run_loop(session.run_id, session, inbox, cancel, log, clock, &hooks);
    }

    const auto wall_end = std::chrono::steady_clock::now();
    double wall_seconds = std::chrono::duration<double>(wall_end - wall_start).count();

    RunResult result;
    result.task_id = packet.id;
    result.cwd = packet.cwd;
    result.model_dir = packet.model_dir;
    result.wall_seconds = wall_seconds;
    result.turns = total_iterations;
    result.generated_tokens = generated_tokens;
    result.log_path = durable_log;
    result.degenerate_text_count = final_report.degenerate_text_count;
    result.text_only_turns = final_report.text_only_turns;
    result.tool_error_count = final_report.tool_error_count;
    result.nudged_loop_cut = final_report.nudged_loop_cut;
    result.nudged_no_progress = final_report.nudged_no_progress;
    result.nudged_no_tool_recovery = final_report.nudged_no_tool_recovery;
    // Compatibility alias for older bakeoff paths that still look for events.ndjson.
    {
        std::error_code copy_ec;
        const auto ndjson = result_dir / "events.ndjson";
        if (std::filesystem::is_regular_file(durable_log)) {
            std::filesystem::copy_file(
                durable_log, ndjson,
                std::filesystem::copy_options::overwrite_existing, copy_ec);
        }
    }

    if (!plan_accum.empty()) {
        const platform::WorkspaceFs plan_fs(packet.cwd);
        if (plan_fs.write_file_atomic("PLAN.md", plan_accum + "\n", false).ok()) {
            std::fprintf(stderr, "piper: plan written to %s/PLAN.md (%zu chars)\n",
                         plan_fs.root().c_str(), plan_accum.size());
            std::fflush(stderr);
        }
    }

    result.files_touched = collect_files_touched(durable_log, packet.cwd);
    collect_git(packet.cwd, result_dir.string(), result);
    // MCP / Godoer writes skip the native write ledger (no path param), so
    // files_touched was [] while git.diff listed the real edits. Union git
    // paths when the operator trusted MCP servers, or when the log shows a
    // remote_tool freshness bump and the ledger stayed empty.
    if (!packet.trust_mcp.empty() ||
        (result.files_touched.empty() && log_has_remote_tool_write(durable_log))) {
        merge_files_touched(result.files_touched, collect_git_changed_paths(packet.cwd));
    }

    run_check(packet, result);

    RunFacts facts;
    facts.termination_reason = final_report.termination_reason;
    facts.completed = final_report.completed;
    facts.started = mission_ran || final_report.iterations > 0 ||
                    !final_report.termination_reason.empty();
    facts.irreversible_unanswered = stopped_on_unanswered_ask;
    facts.irreversible_detail = denied_irreversible_detail;
    facts.timeout_s = packet.timeout_s;
    facts.needs_input = needs_input;
    facts.pending_question = pending_question;
    const Finalized fin = finalize_run(facts, result.test);
    result.asks = asks;
    result.status = fin.status;
    result.error = fin.error;
    result.termination_reason = final_report.termination_reason;
    result.promoted_by_check = fin.promoted_by_check;
    const int exit_code = fin.exit_code;

    const bool completed_ok =
        (final_report.completed || final_report.termination_reason == "plan_ready") &&
        result.status == "ok";
    result.message = compose_result_message(
        finish_summary,
        answer_accum,
        completed_ok,
        final_report.termination_reason == "plan_ready",
        plan_accum,
        result.status,
        final_report.termination_reason,
        result.files_touched,
        result.error);

    {
        // No ask outlives its run, whichever way the run ended.
        std::error_code rm_ec;
        std::filesystem::remove(awaiting_path, rm_ec);
    }
    write_result(packet.result_path, result);
    log.close();

    if (!packet.orch_webhook.empty()) {
        WebhookPayload hook_payload;
        // finalize_run decided it: done exactly when status=ok (model completed,
        // or a green check promoted an incomplete loop stop).
        hook_payload.kind = fin.wake_kind;
        hook_payload.task_id = packet.id;
        hook_payload.run_id = session.run_id;
        hook_payload.cwd = packet.cwd;
        hook_payload.result_path = packet.result_path;
        hook_payload.seq = 0;
        hook_payload.status = (final_report.termination_reason == "timeout_awaiting_user") ? "timeout_awaiting_user" : result.status;
        hook_payload.question = needs_input ? pending_question : "";
        post_orch_webhook(packet.orch_webhook, hook_payload);
    }

    if (!quiet && !jsonl) {
        std::fprintf(stderr, "piper: task %s finished with status '%s' (exit %d, %.1fs, %d turns, %zu files touched)\n",
                     packet.id.c_str(), result.status.c_str(), exit_code, wall_seconds, result.turns, result.files_touched.size());
    }

    if (client_fd >= 0) {
        nlohmann::json res_line = {
            {"status", result.status},
            {"exit_code", exit_code},
            {"result_path", packet.result_path}
        };
        std::string s = res_line.dump() + "\n";
        (void)::write(client_fd, s.data(), s.size());
    }

    return exit_code;
}

namespace {
volatile std::sig_atomic_t g_daemon_stop_requested = 0;
void handle_daemon_sig(int) {
    g_daemon_stop_requested = 1;
}

static constexpr const char* kParentContractBanner =
    "piper: you are the parent. Stay attached and read the exit and result.json.\n"
    "Detach only with --detach plus a wake URL. No default URL. Events:\n"
    "ask (piper answer allow|deny|--text), done, stalled (not success),\n"
    "needs_input (answer it in the next brief), died (do not relaunch).\n"
    "See PIPER.md if present.\n";

static constexpr const char* kWorkerHelpText =
    "Usage: piper <command> [options]\n\n"
    "This binary is the worker. Parent commands exec scripts/piper_worker.py:\n"
    "  packet, dispatch, answer, progress, review, status, await,\n"
    "  mcp-list, wake-url, init\n\n"
    "Worker commands:\n"
    "  run --task <task.json> [flags]  Run one task packet (synonym for worker run)\n"
    "  serve [flags]                   Run keep-warm daemon\n"
    "  worker <subcommand>             Worker commands (run, serve)\n\n"
    "Flags for run:\n"
    "  --task <path>                   task.json path or directory containing task.json\n"
    "  --auto-approve-irreversible     Auto-approve irreversible tool calls (destroys data / overwrite)\n"
    "  --auto-approve-all              Auto-approve all tool calls (exec + writes + irreversible)\n"
    "  --orch-webhook <url>            Webhook URL to wake parent orchestrator (ask/done/stalled/needs_input/died)\n"
    "  --detach                        Detach from launch session (requires --orch-webhook)\n"
    "  --on-ask <wait|continue|end>    What a model question does (default: wait when detached or\n"
    "                                  --jsonl, else continue: answer the first one unattended and\n"
    "                                  end on the next with status needs_input, exit 4)\n"
    "  --jsonl                         Stream JSONL notifications on stdout\n"
    "  --quiet                         Suppress progress logs on stderr\n"
    "  --no-daemon                     Do not attempt connecting to daemon\n\n"
    "Flags for serve:\n"
    "  --socket <path>                 Unix domain socket path\n"
    "  --idle-timeout <seconds>        Idle timeout in seconds (default: 3600)\n\n"
    "Piper worker wake standard: parent owns the horizon; events ask/done/stalled/needs_input/died; pass --orch-webhook or stay attached. "
    "Two legal ways to own the horizon: stay attached (parent waits on files/exit, no webhook) or detach "
    "explicitly with --detach (or LMP_DAEMONIZE=1) plus a wake URL via --orch-webhook, task.json orch_webhook, LMP_ORCH_WEBHOOK, or .piper/orch_webhook. "
    "Piper never infers detach from stdio: nohup/screen/background launches must pass --detach. "
    "A run that writes result.json POSTs done if completed, stalled if stopped/failed. Process exit with no result.json POSTs died. "
    "Silent detached workers are refused.\n";
} // namespace

int worker_main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    if (std::optional<int> forwarded = forward_parent_harness(argc, argv)) {
        return *forwarded;
    }

    if (argc <= 1) {
        std::fprintf(stdout, "%s", kWorkerHelpText);
        return kExitInvalid;
    }

    std::string subcommand;
    std::string task_arg;
    std::string cli_orch_webhook;
    std::string cli_on_ask;
    std::string init_target_dir = ".";
    bool jsonl = false;
    bool quiet = false;
    bool serve = false;
    bool no_daemon = false;
    bool cli_detach = false;
    bool cli_auto_approve_irreversible = false;
    bool cli_auto_approve_all = false;
    double idle_timeout = 3600.0;
    std::string socket_path;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--worker" || arg == "worker") {
            continue;
        } else if (arg == "init") {
            subcommand = "init";
        } else if (arg == "run") {
            subcommand = "run";
        } else if (arg == "serve" || arg == "--serve") {
            subcommand = "serve";
            serve = true;
        } else if (arg == "--help" || arg == "-h") {
            std::fprintf(stdout, "%s", kWorkerHelpText);
            return kExitOk;
        } else if (arg == "--version" || arg == "-v") {
            std::fprintf(stdout, "piper 0.1.0 (LM_Pipe_2 native C++ worker)\n");
            return kExitOk;
        } else if (arg == "--task" && i + 1 < argc) {
            task_arg = argv[++i];
            if (subcommand.empty()) subcommand = "run";
        } else if (arg == "--dir" && i + 1 < argc) {
            init_target_dir = argv[++i];
            if (subcommand.empty()) subcommand = "init";
        } else if (arg == "--orch-webhook" && i + 1 < argc) {
            cli_orch_webhook = argv[++i];
        } else if (arg == "--on-ask" && i + 1 < argc) {
            cli_on_ask = argv[++i];
            if (!is_valid_on_ask(cli_on_ask)) {
                std::fprintf(stderr, "piper: --on-ask must be one of wait, continue, end\n");
                return kExitInvalid;
            }
        } else if (arg == "--auto-approve-irreversible") {
            cli_auto_approve_irreversible = true;
        } else if (arg == "--auto-approve-all") {
            cli_auto_approve_all = true;
        } else if (arg == "--jsonl") {
            jsonl = true;
        } else if (arg == "--quiet") {
            quiet = true;
        } else if (arg == "--no-daemon") {
            no_daemon = true;
        } else if (arg == "--detach" || arg == "--detached") {
            cli_detach = true;
        } else if (arg == "--idle-timeout" && i + 1 < argc) {
            idle_timeout = parse_idle_timeout_arg(argv[++i], idle_timeout);
        } else if (arg == "--socket" && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (!arg.empty() && arg[0] != '-') {
            if (subcommand == "init") {
                init_target_dir = std::string(arg);
            } else if (task_arg.empty()) {
                task_arg = std::string(arg);
                if (subcommand.empty()) subcommand = "run";
            }
        }
    }

    if (subcommand.empty()) {
        if (serve) {
            subcommand = "serve";
        } else if (!task_arg.empty()) {
            subcommand = "run";
        } else {
            std::fprintf(stdout, "%s", kWorkerHelpText);
            return kExitInvalid;
        }
    }

    if (subcommand == "init") {
        return init_project(init_target_dir);
    }

    if (subcommand == "serve") {
        DaemonConfig dcfg;
        dcfg.socket_path = socket_path.empty() ? default_socket_path() : socket_path;
        dcfg.pid_path = socket_path.empty() ? default_pid_path() : (socket_path + ".pid");
        dcfg.idle_timeout_s = idle_timeout;

        DaemonListener listener(dcfg);
        if (!listener.start()) {
            std::fprintf(stderr, "piper: failed to start keep-warm daemon on %s (is another daemon running?)\n",
                         dcfg.socket_path.c_str());
            return kExitError;
        }
        std::fprintf(stderr, "piper: keep-warm daemon listening on %s (PID %d, idle timeout %.0fs)\n",
                     dcfg.socket_path.c_str(), ::getpid(), dcfg.idle_timeout_s);

        g_daemon_stop_requested = 0;
        std::signal(SIGINT, handle_daemon_sig);
        std::signal(SIGTERM, handle_daemon_sig);

        surface::Session session;
        platform::SystemClock clock;

        auto write_all = [](int fd, const char* data, size_t len) {
            size_t sent = 0;
            while (sent < len) {
                const ssize_t n = ::write(fd, data + sent, len - sent);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                sent += static_cast<size_t>(n);
            }
        };

        while (g_daemon_stop_requested == 0) {
            int client_fd = listener.accept_client(&g_daemon_stop_requested);
            if (client_fd < 0) {
                std::fprintf(stderr, "piper: daemon idle timeout or shutdown\n");
                break;
            }

            // Cap initial request line read to 5s so a stalled peer cannot wedge the daemon.
            struct timeval rcv_tv{5, 0};
            (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

            std::string line;
            char ch = '\0';
            while (line.size() < 65536) {
                const ssize_t rn = ::read(client_fd, &ch, 1);
                if (rn < 0 && errno == EINTR) continue;
                if (rn <= 0 || ch == '\n') break;
                line.push_back(ch);
            }

            auto req = nlohmann::json::parse(line, nullptr, false);
            if (!req.is_discarded() && req.is_object()) {
                auto str_or = [&](const char* key, const std::string& def) -> std::string {
                    const auto it = req.find(key);
                    return (it != req.end() && it->is_string()) ? it->get<std::string>() : def;
                };
                auto bool_or = [&](const char* key, bool def) -> bool {
                    const auto it = req.find(key);
                    return (it != req.end() && it->is_boolean()) ? it->get<bool>() : def;
                };

                const std::string method = str_or("method", "run");
                if (method == "ping") {
                    const std::string resp = "{\"status\":\"ok\"}\n";
                    write_all(client_fd, resp.data(), resp.size());
                    ::shutdown(client_fd, SHUT_RDWR);
                    ::close(client_fd);
                    continue;
                }
                if (method == "stop") {
                    const std::string resp = "{\"status\":\"stopping\"}\n";
                    write_all(client_fd, resp.data(), resp.size());
                    ::shutdown(client_fd, SHUT_RDWR);
                    ::close(client_fd);
                    break;
                }
                if (method == "run") {
                    const std::string task_file = str_or("task", "");
                    const bool cli_jsonl = bool_or("jsonl", false);
                    std::string err;
                    auto pkt = load_packet(task_file, err);
                    if (!pkt) {
                        nlohmann::json err_res = {
                            {"status", "error"},
                            {"error", err},
                            {"exit_code", kExitInvalid}
                        };
                        const std::string s =
                            err_res.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                            "\n";
                        write_all(client_fd, s.data(), s.size());
                        ::shutdown(client_fd, SHUT_RDWR);
                        ::close(client_fd);
                        continue;
                    }
                    if (bool_or("auto_approve_all", false)) {
                        pkt->auto_approve_exec = true;
                        pkt->auto_approve_writes = true;
                        pkt->auto_approve_irreversible = true;
                    } else if (bool_or("auto_approve_irreversible", false)) {
                        pkt->auto_approve_irreversible = true;
                    }
                    {
                        const std::string req_hook = str_or("orch_webhook", "");
                        if (!req_hook.empty()) {
                            pkt->orch_webhook = req_hook;
                        }
                    }
                    {
                        // The client knows its own attachment; an older client that
                        // sends neither field keeps the old behaviour (wait).
                        std::string req_on_ask = str_or("on_ask", "");
                        if (!is_valid_on_ask(req_on_ask)) req_on_ask.clear();
                        const bool client_can_answer =
                            str_or("on_ask_default", "wait") != "continue";
                        pkt->on_ask = resolve_on_ask(req_on_ask, pkt->on_ask, client_can_answer);
                    }
                    execute_task_packet(*pkt, session, clock, cli_jsonl, quiet, client_fd);
                    ::shutdown(client_fd, SHUT_RDWR);
                    ::close(client_fd);
                    continue;
                }
            }
            ::shutdown(client_fd, SHUT_RDWR);
            ::close(client_fd);
        }

        std::signal(SIGINT, SIG_DFL);
        std::signal(SIGTERM, SIG_DFL);

        surface::unload_model(session);
        listener.stop();
        return kExitOk;
    }

    if (task_arg.empty()) {
        std::fprintf(stderr, "piper: missing --task argument\n");
        return kExitInvalid;
    }

    std::string resolved_sock = socket_path.empty() ? default_socket_path() : socket_path;
    if (!no_daemon && !cli_detach && is_daemon_alive(resolved_sock)) {
        std::error_code ec;
        std::string abs_task = std::filesystem::absolute(task_arg, ec).string();
        auto code = forward_to_daemon(resolved_sock, abs_task, jsonl, cli_auto_approve_irreversible,
                                      cli_auto_approve_all, cli_on_ask,
                                      jsonl ? "wait" : "continue", cli_orch_webhook);
        if (code.has_value()) {
            return *code;
        }
    }

    std::string error;
    auto packet_opt = load_packet(task_arg, error);
    if (!packet_opt) {
        std::fprintf(stderr, "piper: %s\n", error.c_str());
        try {
            std::filesystem::path tp(task_arg);
            if (std::filesystem::is_directory(tp)) tp = tp / "task.json";
            std::filesystem::path parent = tp.parent_path();
            if (!parent.empty() && std::filesystem::is_directory(parent)) {
                std::filesystem::path res = parent / "result.json";
                RunResult r;
                r.status = "error";
                r.message = error;
                r.error = error;
                write_result(res.string(), r);
            }
        } catch (...) {}
        return kExitInvalid;
    }

    if (cli_auto_approve_all) {
        packet_opt->auto_approve_exec = true;
        packet_opt->auto_approve_writes = true;
        packet_opt->auto_approve_irreversible = true;
    } else if (cli_auto_approve_irreversible) {
        packet_opt->auto_approve_irreversible = true;
    }

    if (!cli_orch_webhook.empty()) {
        packet_opt->orch_webhook = cli_orch_webhook;
    }
    // A detached run (answered over the wake URL) or a --jsonl reader can answer an
    // ask; a plain attached caller is blocked in the very call that would answer it.
    packet_opt->on_ask = resolve_on_ask(cli_on_ask, packet_opt->on_ask, cli_detach || jsonl);

    const bool is_detached = is_detached_launch(cli_detach);
    if (is_detached && packet_opt->orch_webhook.empty()) {
        std::fprintf(stderr,
                    "piper: detached launch needs a wake URL. "
                    "Start piper_ui (writes .piper/orch_webhook), "
                    "or pass --orch-webhook / task orch_webhook / LMP_ORCH_WEBHOOK. "
                    "Or stay attached.\n");
        return kExitInvalid;
    }

    if (!std::getenv("LMP_BANNER_PRINTED")) {
        std::fprintf(stderr, "%s", kParentContractBanner);
        std::fflush(stderr);
        ::setenv("LMP_BANNER_PRINTED", "1", 1);
    }

    std::error_code rm_ec;
    std::filesystem::remove(packet_opt->result_path, rm_ec);

    if (cli_detach && ::getppid() != 1) {
        pid_t f1 = ::fork();
        if (f1 < 0) {
            std::fprintf(stderr, "piper: fork() failed for detach: %s\n", std::strerror(errno));
            return kExitError;
        }
        if (f1 > 0) {
            ::_exit(0);
        }
        ::setsid();
        pid_t f2 = ::fork();
        if (f2 < 0) {
            std::fprintf(stderr, "piper: fork() failed for supervisor: %s\n", std::strerror(errno));
            return kExitError;
        }
        if (f2 > 0) {
            // Supervisor parent in background: waits for worker child, and if no result.json was written, POSTs died.
            int status = 0;
            ::waitpid(f2, &status, 0);
            std::error_code ec;
            if (!std::filesystem::exists(packet_opt->result_path, ec) && !packet_opt->orch_webhook.empty()) {
                WebhookPayload died_payload;
                died_payload.kind = "died";
                died_payload.task_id = packet_opt->id;
                died_payload.run_id = "";
                died_payload.cwd = packet_opt->cwd;
                died_payload.result_path = packet_opt->result_path;
                died_payload.seq = 0;
                died_payload.status = "";
                died_payload.question = "";
                post_orch_webhook(packet_opt->orch_webhook, died_payload);
            }
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1);
            ::_exit(code);
        }
        std::signal(SIGHUP, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
    } else if (!packet_opt->orch_webhook.empty()) {
        // Attached mode with webhook: fork supervisor parent before loading model so supervisor survives any OOM / crash
        pid_t child = ::fork();
        if (child < 0) {
            std::fprintf(stderr, "piper: fork() failed for supervisor: %s\n", std::strerror(errno));
            return kExitError;
        }
        if (child > 0) {
            int status = 0;
            ::waitpid(child, &status, 0);
            std::error_code ec;
            if (!std::filesystem::exists(packet_opt->result_path, ec) && !packet_opt->orch_webhook.empty()) {
                WebhookPayload died_payload;
                died_payload.kind = "died";
                died_payload.task_id = packet_opt->id;
                died_payload.run_id = "";
                died_payload.cwd = packet_opt->cwd;
                died_payload.result_path = packet_opt->result_path;
                died_payload.seq = 0;
                died_payload.status = "";
                died_payload.question = "";
                post_orch_webhook(packet_opt->orch_webhook, died_payload);
            }
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1);
            return code;
        }
    }

    surface::Session session;
    platform::SystemClock clock;
    return execute_task_packet(*packet_opt, session, clock, jsonl, quiet);
}

} // namespace lmp::surface::worker

int main(int argc, char** argv) {
    std::string_view prog = (argc > 0 && argv[0]) ? argv[0] : "";
    auto slash = prog.rfind('/');
    std::string_view prog_name = (slash != std::string_view::npos) ? prog.substr(slash + 1) : prog;

    bool is_piper = (prog_name == "piper");
    bool has_worker_cmd = false;
    if (argc >= 2) {
        std::string_view first_arg = argv[1];
        if (first_arg == "--worker" || first_arg == "worker" || first_arg == "run" ||
            first_arg == "serve" || first_arg == "init" || first_arg == "--task") {
            has_worker_cmd = true;
        } else if (is_piper && (first_arg == "--help" || first_arg == "-h" || first_arg == "--version" || first_arg == "-v")) {
            has_worker_cmd = true;
        }
    } else if (is_piper) {
        has_worker_cmd = true;
    }

    if (is_piper || has_worker_cmd) {
        return lmp::surface::worker::worker_main(argc, argv);
    }

    platform::SystemClock clock;
    platform::EventLogWriter log;
    // Chosen, not inherited from the launcher's CWD -- see default_event_log_path.
    const std::string log_path =
        platform::default_event_log_path(std::getenv("LMP_EVENT_LOG"), std::getenv("HOME"));

    // The directory is ours to create; the log rotates within it (4 files, 32 MiB each).
    // Errors are swallowed deliberately -- open() below is the real check, and it reports
    // the actual errno against the actual path rather than a guess made one call earlier.
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(log_path).parent_path(), ec);

    log.set_fd_observer([](int fd) { g_log_fd = static_cast<sig_atomic_t>(fd); });
    const platform::OpenResult opened = log.open({log_path, 32U * 1024 * 1024, 4});
    if (opened.ok) {
        // Armed as soon as there is somewhere to report to, and before a model is loaded
        // -- the deaths under investigation happen deep in a run, but a fault during load
        // would be just as silent.
        for (const int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE}) {
            std::signal(sig, fatal_signal_handler);
        }
    }
    if (!opened.ok) {
        // Refused loudly (S13). No silent fallback to "run without a trace".
        std::fprintf(stderr, "lmp: cannot open event log at %s: %s\n", log_path.c_str(),
                     opened.error.c_str());
        return 1;
    }

    model::CancelToken cancel;
    platform::SpscChannel<std::string> inbox(256);
    surface::StdinReader reader(inbox, cancel);
    reader.start(STDIN_FILENO);

    surface::wire::write_line(
        std::string(R"({"jsonrpc":"2.0","method":"lmp/ready","params":)") +
        R"({"protocol_version":")" + protocol::kProtocolVersion + R"("}})");

    // Outlives every run in this process: the conversation, and the weights it is having
    // that conversation with.
    surface::Session session;

    // The starting state, said out loud rather than left to be assumed. A fresh process
    // holds no weights, and a surface that had to infer that from silence would render
    // the same blank thing for "no model" as for "still loading" -- which is precisely
    // how a prompt came to sit on 'Thinking' with nothing behind it.
    notify_model(protocol::modelstate_values::kUnloaded, "");

    std::string message;
    while (!inbox.drained()) {
        if (!inbox.wait_pop(message, std::chrono::milliseconds(10))) {
            continue;
        }
        if (dispatch_one(message, session, inbox, cancel, log, clock)) {
            // A shutdown: either with nothing running, or one that arrived mid-run and
            // was acknowledged there. Acted on here, now that the run has unwound and
            // the model is freed.
            exit_now(log);
        }
    }

    reader.join();
    log.close();
    return 0;
}
