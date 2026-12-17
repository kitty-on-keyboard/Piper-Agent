#include "src/model/grammar.hpp"

#include <array>
#include <cstdlib>
#include <unordered_map>

namespace lmp::model {

// Everything the mask path needs to answer in constant time, built lazily.
struct TurnGrammar::MaskCache {
    // Key: phase (Think/Text/Done) plus whether a call has already been made, which is
    // the only other bit advance_text() branches on.
    std::unordered_map<std::uint32_t, TokenMask> structural;
    // Built only if a tool call actually starts.
    std::unique_ptr<parsephony::Vocab> vocab;
    std::unique_ptr<parsephony::TokenMaskT<parsephony::ToolCallGuard>> engine;
    TokenMask tool_call;
};

TurnGrammar::TurnGrammar(const QwenTokenizer& tok,
                         const std::vector<parsephony::ToolSpec>& tools)
    : tok_(tok), tools_(tools), cache_(std::make_unique<MaskCache>()) {
    reset();
}

TurnGrammar::~TurnGrammar() = default;

void TurnGrammar::reset() {
    phase_ = TurnPhase::Think;
    think_.clear();
    text_.clear();
    calls_.clear();
    tool_tokens_ = 0;
    mark_ = {};
    if (tools_.empty()) {
        guard_.reset();
        return;
    }
    parsephony::Options o;
    // Kill switch: LMP_ENUM_MASK=0 disables enum value masking if it ever
    // empty-masks a golden path. Default (unset or any other value) keeps
    // Options::enforce_enum_values = true.
    if (const char* s = std::getenv("LMP_ENUM_MASK"); s != nullptr && s[0] == '0' &&
                                                       s[1] == '\0') {
        o.enforce_enum_values = false;
    }
    guard_ = std::make_unique<parsephony::ToolCallGuard>(tools_, o);
}

void TurnGrammar::checkpoint() {
    // A copy of the automaton, and sizes for everything else. ToolCallGuard is 272 bytes
    // and its two accumulators are copy-on-write, so this is a handful of refcount bumps
    // -- the mask engine already makes the same copy once per candidate token.
    mark_.guard = guard_ ? std::make_unique<parsephony::ToolCallGuard>(*guard_) : nullptr;
    mark_.phase = phase_;
    mark_.think = think_.size();
    mark_.text = text_.size();
    mark_.calls = calls_.size();
    mark_.tool_tokens = tool_tokens_;
    mark_.held = true;
}

void TurnGrammar::rollback() {
    if (!mark_.held) {
        return;
    }
    guard_ = mark_.guard ? std::make_unique<parsephony::ToolCallGuard>(*mark_.guard) : nullptr;
    phase_ = mark_.phase;
    // Append-only within a turn, so truncation is the exact inverse of the probe's
    // advances. resize() never grows here: a probe only ever appends.
    think_.resize(mark_.think);
    text_.resize(mark_.text);
    calls_.resize(mark_.calls);
    tool_tokens_ = mark_.tool_tokens;
    mark_.held = false;
}

bool TurnGrammar::is_structural(TokenId id) const noexcept {
    const SpecialIds& s = tok_.specials();
    return id == s.im_start || id == s.im_end || id == s.tool_call_open ||
           id == s.tool_call_close || id == s.tool_response_open ||
           id == s.tool_response_close || id == s.think_open || id == s.think_close ||
           id == s.endoftext ||
           (s.vision_start != kInvalidToken && id == s.vision_start) ||
           (s.vision_end != kInvalidToken && id == s.vision_end) ||
           (s.image_pad != kInvalidToken && id == s.image_pad);
}

std::vector<TokenId> TurnGrammar::structural_ids() const {
    const SpecialIds& s = tok_.specials();
    std::vector<TokenId> out{
        s.im_start,          s.im_end,     s.tool_call_open,      s.tool_call_close,
        s.tool_response_open, s.think_open, s.tool_response_close, s.think_close,
        s.endoftext};
    if (s.vision_start != kInvalidToken) {
        out.push_back(s.vision_start);
    }
    if (s.vision_end != kInvalidToken) {
        out.push_back(s.vision_end);
    }
    if (s.image_pad != kInvalidToken) {
        out.push_back(s.image_pad);
    }
    return out;
}

Advance TurnGrammar::advance_think(TokenId id) {
    if (id == tok_.specials().think_close) {
        phase_ = TurnPhase::Text;
        return Advance::Ok;
    }
    if (is_structural(id)) {
        // No nested <think>, no <|im_end|> mid-thought, no tool call inside reasoning.
        return Advance::Rejected;
    }
    think_.push_back(id);
    return Advance::Ok;
}

Advance TurnGrammar::advance_text(TokenId id) {
    const SpecialIds& s = tok_.specials();
    if (id == s.im_end) {
        phase_ = TurnPhase::Done;
        return Advance::Accepted;
    }
    if (id == s.tool_call_open) {
        if (at_call_cap() || guard_ == nullptr) {
            // Bounded, not forbidden: a turn may batch up to kMaxCallsPerTurn calls, and
            // past that the open is rejected. With no registry a tool call has nowhere
            // to go: rejected, not silently narrated.
            return Advance::Rejected;
        }
        phase_ = TurnPhase::ToolCall;
        ++tool_tokens_;
        guard_->reset();
        // The guard's grammar includes the <tool_call>\n framing itself.
        if (guard_->feed("<tool_call>\n") != parsephony::Error::Ok) {
            phase_ = TurnPhase::Text;
            --tool_tokens_;
            return Advance::Rejected;
        }
        return Advance::Ok;
    }
    if (id == s.think_close) {
        // A NO-OP, NOT A REJECTION. Reasoning has already ended here, so a second closer
        // means nothing -- and rejecting it ends the turn on a token that carries no
        // content. Two paths reach it: ThinkCapMask forces a close, and a speculative
        // block drafted across that transition can carry another; and a model whose
        // thought was cut short sometimes spells a closer of its own once it is in Text.
        // Both used to be fatal.
        return Advance::Ok;
    }
    if (is_structural(id)) {
        return Advance::Rejected;
    }
    text_.push_back(id);
    return Advance::Ok;
}

Advance TurnGrammar::advance_tool_call(TokenId id) {
    // Everything inside the call is ordinary tokens fed as bytes.
    std::string_view bytes = tok_.token_bytes(id);
    if (id == tok_.specials().tool_call_close) {
        if (guard_->feed(bytes) != parsephony::Error::Ok || !guard_->complete()) {
            return Advance::Rejected;
        }
        ++tool_tokens_;
        close_call();
        return Advance::Ok;
    }
    if (is_structural(id)) {
        return Advance::Rejected;
    }
    if (guard_->feed(bytes) != parsephony::Error::Ok) {
        return Advance::Rejected;
    }
    ++tool_tokens_;
    // THE CLOSER IS NOT ALWAYS ONE TOKEN, and assuming it was is what ended runs.
    //
    // `</tool_call>` has a vocab id of its own and the model usually emits it. It does
    // not have to. The guard's own literal is `</function>\n</tool_call>`, so while the
    // model is part way through it every byte of the closer is a legal continuation and
    // the mask offers all of them -- so `<`, `/`, `tool`, `_call`, `>` as five ordinary
    // tokens is a legal spelling, and the model does produce it.
    //
    // Without this the guard completed and nothing noticed: `calls_` never received the
    // parsed call and the phase stayed ToolCall. The next mask() then ran the engine on
    // a COMPLETE guard, which allows nothing, and denied the special `</tool_call>` too
    // -- permitted() re-feeds its bytes to a copy, and those bytes were already consumed.
    // An empty mask is reported as "the grammar and the vocabulary disagree", and the run
    // ends. Observed on a real turn closing a read_file call on FRICTION.md.
    //
    // Completion is the event, not the token that usually carries it.
    if (guard_->complete()) {
        close_call();
    }
    return Advance::Ok;
}

void TurnGrammar::close_call() {
    // Copied out NOW: the guard is reset before the next call, and a reference into it
    // would dangle the moment the model opens another one.
    calls_.push_back({guard_->tool_name(), guard_->params()});
    // Back to Text rather than Done. The turn ends on <|im_end|>, which is what Qwen's
    // own template emits after a call -- so the common single-call turn pays one extra
    // token, and a batched turn pays nothing.
    phase_ = TurnPhase::Text;
}

Advance TurnGrammar::advance(TokenId id) {
    switch (phase_) {
        case TurnPhase::Think:
            return advance_think(id);
        case TurnPhase::Text:
            return advance_text(id);
        case TurnPhase::ToolCall:
            return advance_tool_call(id);
        case TurnPhase::Done:
            return Advance::Rejected;
    }
    return Advance::Rejected;
}

bool TurnGrammar::permitted(TokenId id) const {
    if (phase_ == TurnPhase::ToolCall) {
        // Probe through the guard without mutating it: copy, mute, feed. parsephony's
        // ToolCallGuard is copyable for exactly this purpose (its mask engine does the
        // same, cached by state signature).
        if (is_structural(id) && id != tok_.specials().tool_call_close) {
            return false;
        }
        parsephony::ToolCallGuard probe(*guard_);
        probe.mute();
        const std::string_view bytes = tok_.token_bytes(id);
        for (const char c : bytes) {
            if (probe.probe_byte(static_cast<unsigned char>(c)) !=
                parsephony::Error::Ok) {
                return false;
            }
        }
        if (id == tok_.specials().tool_call_close) {
            return probe.complete();
        }
        return true;
    }
    // Outside a call the state is a few ids; a copy-probe is cheap and cannot drift
    // from advance() because it IS advance().
    TurnGrammar probe(tok_, tools_);
    probe.phase_ = phase_;
    // The probe only needs the one bit advance() consults outside a call: whether
    // another <tool_call> may open here. Seeding the count to the cap reproduces it
    // without copying parsed calls the probe will never read.
    if (at_call_cap()) {
        probe.calls_.resize(kMaxCallsPerTurn);
    }
    return probe.advance(id) != Advance::Rejected;
}

// --- bulk mask --------------------------------------------------------------

namespace {

std::uint32_t state_key(TurnPhase phase, bool at_call_cap) {
    return (static_cast<std::uint32_t>(phase) << 1U) | (at_call_cap ? 1U : 0U);
}

} // namespace

void TurnGrammar::build_structural_mask() const {
    TokenMask m(tok_.vocab_size());
    // In Think and Text, advance() consumes ANY non-structural id and returns Ok --
    // there is no per-token work to do and no reason to walk 248k ids to discover
    // that. So: allow everything, then ask permitted() about the nine structural ids
    // one at a time. The answer for those comes from the real predicate, so the fast
    // path cannot drift from the slow one. Done accepts nothing.
    if (phase_ != TurnPhase::Done) {
        m.allow_all();
        for (TokenId id : structural_ids()) {
            if (!permitted(id)) {
                m.deny(id);
            }
        }
    }
    cache_->structural.insert_or_assign(state_key(phase_, at_call_cap()), std::move(m));
}

void TurnGrammar::build_tool_call_mask() const {
    if (!cache_->engine) {
        const std::size_t n = tok_.vocab_size();
        cache_->vocab = std::make_unique<parsephony::Vocab>();
        cache_->vocab->tokens.resize(n);
        cache_->vocab->special.assign(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const auto id = static_cast<TokenId>(i);
            cache_->vocab->tokens[i] = std::string(tok_.token_bytes(id));
            // ONLY the structural ids are withheld from the engine. Marking every
            // added token special instead would deny ids that permitted() allows --
            // the fast mask would be stricter than the grammar, and a mask that
            // disagrees with the walk is a mask that lies to the sampler.
            cache_->vocab->special[i] = is_structural(id) ? std::uint8_t{1} : std::uint8_t{0};
        }
        cache_->engine =
            std::make_unique<parsephony::TokenMaskT<parsephony::ToolCallGuard>>(*cache_->vocab);
    }
    cache_->tool_call.adopt(cache_->engine->compute(*guard_), tok_.vocab_size());
    // </tool_call> is structural, so the engine never offers it; whether it is legal
    // right here is the guard's own completion question, which permitted() asks.
    const TokenId close = tok_.specials().tool_call_close;
    if (permitted(close)) {
        cache_->tool_call.allow(close);
    } else {
        cache_->tool_call.deny(close);
    }
}

const TokenMask& TurnGrammar::mask() const {
    if (phase_ == TurnPhase::ToolCall) {
        build_tool_call_mask();
        return cache_->tool_call;
    }
    const std::uint32_t key = state_key(phase_, at_call_cap());
    auto it = cache_->structural.find(key);
    if (it == cache_->structural.end()) {
        build_structural_mask();
        it = cache_->structural.find(key);
    }
    return it->second;
}

// --- ThinkCapMask ------------------------------------------------------------

const TokenMask& ThinkCapMask::mask() const {
    if (!at_cap()) {
        return g_.mask();
    }
    const TokenId close = tok_.specials().think_close;
    // YIELD RATHER THAN HAND THE SAMPLER AN EMPTY MASK. If the grammar would not accept a
    // close right here, forcing one produces a mask with no legal token, which the decode
    // loop reports as "the grammar and the vocabulary disagree" and ends the run on. A
    // thought that runs past its budget is a far cheaper outcome than a dead run, and this
    // is unreachable today -- Think always accepts its own closer -- so it is a floor, not
    // a branch anyone is expected to take.
    if (!g_.permitted(close)) {
        return g_.mask();
    }
    if (!close_only_built_) {
        close_only_.reset(tok_.vocab_size());
        close_only_.allow(close);
        close_only_built_ = true;
    }
    return close_only_;
}

// --- ToolCapMask -------------------------------------------------------------

const TokenMask& ToolCapMask::mask() const {
    if (!at_cap()) {
        return inner_.mask();
    }
    // EMPTY on purpose. ThinkCapMask forces a real `</think>`; there is no analogous
    // single id that cleanly ends a mid-body tool call. The decode loop must treat this
    // empty mask as LengthCapped via budget_exhausted(), not as a build defect.
    if (!empty_built_) {
        empty_.reset(tok_.vocab_size());
        empty_built_ = true;
    }
    return empty_;
}

} // namespace lmp::model
