#include "src/model/speculative.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>

#include "src/model/draft_proposer/suffix_proposer.hpp"
#include "src/model/mtp_proposer.hpp"

namespace lmp::model {

TokenId SpecForward::mtp_step_greedy(TokenId tok, std::span<const float> hidden,
                                     std::vector<float>& out_hidden) {
    mtp_step(tok, hidden, out_hidden);
    if (out_hidden.empty()) {
        return 0;
    }
    std::vector<float> row;
    mtp_logits(out_hidden, row);
    if (row.empty()) {
        out_hidden.clear();
        return 0;
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}

TokenId SpecForward::mtp_argmax(std::span<const float> hidden) {
    std::vector<float> row;
    mtp_logits(hidden, row);
    if (row.empty()) {
        return 0;
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}

namespace {

// The drafter is deterministic -- it proposes a concrete continuation from matched
// history, it is not a sampling model -- so every drafted token carries q = 1.
//
// This is not a shortcut, it is the condition under which the acceptance rule is EXACT.
// The scalar residual reduction is not distribution-preserving for a soft drafter (worst
// total-variation 0.23 by exact enumeration); at q = 1 it is exact to machine precision
// (8.3e-17). Acceptance then reduces to `u < p(t)`: keep the drafted token with the
// target's own probability for it. See src/model/spec_verifier.hpp.
constexpr float kDeterministicDrafter = 1.0F;

// The repetition-penalty window MlxBackend::generate keeps. Speculative rows must be
// shaped against the same window or they are not the rows sequential decoding would use.
constexpr std::size_t kRecentWindow = 256;

// The most committed-but-unforwarded tokens a block may carry in (see `pending_`).
//
// A REAL TUNING KNOB, not the safety valve it was first written as, and the first value
// (16) shipped a regression at long context.
//
// A deferred token is re-forwarded once per block until a fully accepted block clears it:
// partial acceptance rolls the cache back past the prefix, so the prefix returns to
// `pending_` and rides in again next block. At high acceptance that costs nothing because
// blocks clear. At 55% acceptance roughly 70% of blocks are partial, the prefix grows,
// and every verification pass drags it -- 146.5 ms per pass at 28k against the 88.7 ms a
// 3-position pass costs there.
//
// So the cap trades two costs against each other: too low pays a forward per block, too
// high pays width on every pass. Swept on one binary, one session, `bench 2 28000 100`:
//
//   cap    1      2      4      6      8     16
//   tok/s  13.5   16.1   17.4   15.3   14.6  14.1     (plain decode is 14.8)
//
// 4 is the peak, and it costs nothing at short context -- 23.4 tok/s at 547 tokens
// against 16's 23.9, inside the spread of both. 16 was 0.95x of plain at 28k; 4 is 1.18x.
//
// Re-sweep with LMP_MAX_DEFERRED if the draft length or the acceptance rate moves; the
// optimum is a function of both, and of how much a pass widens with context.
constexpr std::size_t kMaxDeferredDefault = 4;

// Overridable so the cap can be swept on one binary in one session, which is how the
// number above was found to be wrong: a deferred token is re-forwarded once per block
// until a fully accepted block clears it, so at low acceptance the prefix grows and every
// verification pass drags it along. Measured at 28k context, 55% acceptance: the pass
// cost 146.5 ms against the 88.7 ms a 3-position pass costs there.
std::size_t max_deferred() {
    static const std::size_t v = [] {
        const char* s = std::getenv("LMP_MAX_DEFERRED");
        if (s == nullptr) {
            return kMaxDeferredDefault;
        }
        const int n = std::atoi(s);
        return n > 0 ? static_cast<std::size_t>(n) : kMaxDeferredDefault;
    }();
    return v;
}

bool agent_loop_trace_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("LMP_AGENT_LOOP_TRACE");
        return s != nullptr && s[0] == '1' && s[1] == '\0';
    }();
    return on;
}

void note_hist(std::array<std::uint64_t, SpecStats::kHistBins>& hist, std::size_t n) noexcept {
    const std::size_t i = n < SpecStats::kHistBins ? n : SpecStats::kHistBins - 1;
    ++hist[i];
}

void note_block(SpecStats& stats, std::size_t draft_len, std::size_t accepted, bool abandoned,
                bool has_mtp) {
    note_hist(stats.draft_len_hist, draft_len);
    note_hist(stats.accept_at_depth, accepted);
    if (accepted < draft_len) {
        note_hist(stats.reject_at_depth, accepted);
    }
    if (!agent_loop_trace_enabled()) {
        return;
    }
    std::string line;
    line.reserve(80);
    line += "draft_len=";
    line += std::to_string(draft_len);
    line += ",accepted=";
    line += std::to_string(accepted);
    line += ",bonus=";
    line += abandoned ? "0" : "1";
    line += ",abandoned=";
    line += abandoned ? "1" : "0";
    line += ",proposer=";
    line += has_mtp ? "mtp" : "suffix";
    stats.block_traces.push_back(std::move(line));
}

// The history-matching proposer, behind DraftProposer. It is stateless across a block --
// it matches a suffix and returns a continuation -- so settle() has nothing to undo.
class SuffixDraftProposer final : public DraftProposer {
  public:
    SuffixDraftProposer() : impl_(default_config()) {}

    void ingest(std::span<const TokenId> tokens) override {
        impl_.ingest(std::span<const draft::TokenId>(tokens.data(), tokens.size()));
    }

    [[nodiscard]] std::vector<TokenId> propose(std::span<const TokenId> context,
                                               std::size_t max_draft, SpecForward&) override {
        // The LENGTH is the proposer's decision, not the caller's. Its stop rule is
        // cumulative acceptance probability against draft_cost_ratio; max_draft is only a
        // ceiling. NOTE that ratio was fitted to the MoE's expert-bandwidth cost model
        // (docs/MOE_ROUTING_FINDINGS.md) and does not describe a dense target, where
        // verifying k positions costs about one weight read regardless of k.
        const draft::Proposal pr = impl_.propose(
            std::span<const draft::TokenId>(context.data(), context.size()), max_draft);
        std::vector<TokenId> out;
        out.reserve(pr.tokens.size());
        for (draft::TokenId t : pr.tokens) {
            out.push_back(static_cast<TokenId>(t));
        }
        return out;
    }

  private:
    static draft::Config default_config() noexcept {
        draft::Config cfg;
        // Cap suffix trie memory in long sessions (~131k tokens instead of 1M).
        cfg.max_indexed_tokens = 1u << 17U;
        return cfg;
    }
    draft::SuffixProposer impl_;
};

} // namespace

SpeculativeDecoder::SpeculativeDecoder(const SamplingParams& params, SpecConfig config)
    : params_(params), config_(config), sampler_(params),
      // A stream of its own, seeded off the sampling seed. The speculative path draws
      // from the verifier rather than the sampler, so the two must not be the same
      // stream -- and a fixed seed still makes a run reproducible.
      verifier_(params.seed ^ 0x5EC0DE5EC0DE5EC0ULL),
      proposer_(config.mtp_block_size >= 2
                    ? std::unique_ptr<DraftProposer>(
                          std::make_unique<MtpProposer>(config.mtp_block_size))
                    : std::unique_ptr<DraftProposer>(
                          std::make_unique<SuffixDraftProposer>())) {}

SpeculativeDecoder::~SpeculativeDecoder() = default;

void SpeculativeDecoder::observe(std::span<const TokenId> tokens) {
    if (!config_.enabled || tokens.empty()) {
        return;
    }
    proposer_->ingest(tokens);
}

std::vector<TokenId> SpeculativeDecoder::propose(
    std::span<const TokenId> context, const std::function<bool(TokenId)>& is_special,
    const TokenMask* mask, SpecForward& fwd, bool& produced_raw) {
    produced_raw = false;
    // A grafted drafter proposes from the target's hidden state, so an empty context is
    // not by itself a reason to skip -- only a history drafter needs one.
    if (context.empty() && !fwd.has_mtp()) {
        return {};
    }
    const std::vector<TokenId> raw = proposer_->propose(context, config_.max_draft, fwd);
    produced_raw = !raw.empty();

    std::vector<TokenId> out;
    out.reserve(raw.size());
    for (const TokenId id : raw) {
        // Truncate, never skip. A draft is a contiguous continuation; dropping a token
        // from the middle would propose a sequence the model was never going to produce.
        //
        // Special tokens are what move the grammar between phases, and the whole block
        // shares one mask on the assumption that the phase does not move (see header).
        if (is_special && is_special(id)) {
            break;
        }
        // A masked-out proposal has p = 0, is rejected with certainty, and would waste a
        // draft slot -- and every slot after it, since verification stops at the first
        // rejection.
        if (mask != nullptr && !mask->allows(id)) {
            break;
        }
        out.push_back(id);
    }
    return out;
}

void SpeculativeDecoder::seed(std::vector<float> row) {
    row_ = std::move(row);
    pending_.clear();
}

std::size_t SpeculativeDecoder::walk_masks(MaskSource& src, std::vector<TokenId>& drafted) {
    probe_n_ = 0;
    const auto capture = [this](const TokenMask& m) {
        if (probe_masks_.size() <= probe_n_) {
            probe_masks_.resize(probe_n_ + 1);
        }
        // Assignment, not push_back: vector::operator= reuses the destination's capacity,
        // so a steady state of blocks allocates nothing.
        probe_masks_[probe_n_] = m;
        ++probe_n_;
    };

    src.checkpoint();
    capture(src.mask());
    for (std::size_t i = 0; i < drafted.size(); ++i) {
        // Refused by the mask, or refused by the automaton -- either way the draft ends
        // here. Truncate rather than skip: a draft is a contiguous continuation, and the
        // verifier stops at the first rejection anyway.
        if (!probe_masks_[i].allows(drafted[i]) || !src.probe_advance(drafted[i])) {
            drafted.resize(i);
            break;
        }
        capture(src.mask());

        // A POSITION WITH NO LEGAL TOKEN CANNOT BE VERIFIED INTO, and this is the bug
        // that took tool-call speculation down.
        //
        // The mask is one token deep: it answers "is this id legal here", not "does this
        // id leave a continuation". Single-token decoding is protected by the model
        // sampling sensibly, but a DRAFTER guesses, and a wrong guess can walk the
        // automaton into a state no token in the vocabulary can leave -- a state the
        // model itself would never have reached, and which no scan of the well-formed
        // stream finds.
        //
        // The block then shapes a distribution there and it comes back empty. That empty
        // row is not caught as "nothing accepted", because SpecVerifier always pushes a
        // token (its documented floor, so a decode loop cannot hang); it surfaces one
        // line later as `tail_idx >= dists[m].ids.size()`, which is vacuously true when
        // ids is empty. The decoder reads that as "the grammar and the vocabulary
        // disagree", reports a build defect, and ends the run.
        //
        // Every position the block may land on -- including the bonus at index
        // drafted.size() -- has to have something legal in it. So stop the draft here and
        // drop the empty mask: shorter draft, same answer, no dead end to fall into.
        if (!probe_masks_[probe_n_ - 1].any()) {
            --probe_n_;
            drafted.resize(i);
            break;
        }
    }
    src.rollback();
    return probe_n_;
}

const TokenMask* SpeculativeDecoder::mask_at(std::size_t i, const TokenMask* fallback) const {
    return i < probe_n_ ? &probe_masks_[i] : fallback;
}

void SpeculativeDecoder::flush(SpecForward& fwd) {
    if (pending_.empty()) {
        return;
    }
    fwd.forward_last(std::span<const TokenId>(pending_), row_);
    pending_.clear();
}

SpecStep SpeculativeDecoder::decode_one(const TokenMask* mask,
                                        const std::vector<TokenId>& recent, SpecForward& fwd) {
    SpecStep out;
    // Draws from the verifier's stream too, so that turning speculation on or off does
    // not silently change which stream the plain steps consume -- the distribution is
    // identical either way, the sequence is not.
    const TokenDist dist0 = sampler_.distribution(row_, mask, recent);
    if (dist0.empty()) {
        // Genuinely nothing legal here. This IS the build defect the caller reports: the
        // ordinary path reached it with no speculation involved.
        out.no_legal_token = true;
        return out;
    }
    const std::span<const float> row(dist0.probs.data(), dist0.probs.size());
    const std::array<std::span<const float>, 1> rows{row};
    const SpecResult r =
        verifier_.verify({}, {}, std::span<const std::span<const float>>(rows));
    if (r.accepted.empty()) {
        out.no_legal_token = true;
        return out;
    }
    const auto idx = static_cast<std::size_t>(r.accepted.front());
    if (idx >= dist0.ids.size()) {
        out.no_legal_token = true;
        return out;
    }
    out.committed.push_back(dist0.ids[idx]);
    fwd.forward_last(std::span<const TokenId>(out.committed), row_);
    ++stats_.fallbacks;
    return out;
}

SpecStep SpeculativeDecoder::abandon_block(std::size_t prefix, const TokenMask* mask,
                                           const std::vector<TokenId>& recent, SpecForward& fwd,
                                           std::size_t draft_len) {
    // ABANDON THE BLOCK, do not fail the run. Speculation is an optimisation; it must
    // not be able to turn a decodable step into a dead one. Undo the verification
    // forward, tell the drafter nothing survived, pay for the deferred prefix, and
    // take one token the ordinary way -- which is the reference path and answers for
    // itself whether there is genuinely nothing legal here.
    fwd.restore();
    proposer_->settle(0, {}, prefix, fwd);
    ++stats_.abandoned;
    note_block(stats_, draft_len, /*accepted=*/0, /*abandoned=*/true, fwd.has_mtp());
    flush(fwd);
    return decode_one(mask_at(0, mask), recent, fwd);
}

std::vector<TokenDist> SpeculativeDecoder::prepare_block_distributions(
    std::size_t prefix, const TokenMask* mask, const std::vector<TokenId>& recent,
    const std::vector<TokenId>& drafted,
    std::vector<std::vector<float>>& rows) {
    std::vector<TokenDist> dists;
    dists.reserve(drafted.size() + 1);
    if (prefix == 0) {
        // Copy `row_` before passing to distribution(), which modifies logits in place:
        // if this block is later abandoned, abandon_block() falls back to decode_one()
        // on `row_` and must see the unmodified logits without double repetition penalty.
        std::vector<float> row0 = row_;
        dists.push_back(sampler_.distribution(row0, mask_at(0, mask), recent));
    } else if (prefix - 1 < rows.size()) {
        dists.push_back(sampler_.distribution(rows[prefix - 1], mask_at(0, mask), recent));
    }
    if (dists.empty() || dists.front().empty()) {
        return dists;
    }
    std::vector<TokenId> recent_i = recent;
    for (std::size_t i = 0; i < drafted.size() && prefix + i < rows.size(); ++i) {
        recent_i.push_back(drafted[i]);
        if (recent_i.size() > kRecentWindow) {
            recent_i.erase(recent_i.begin());
        }
        dists.push_back(sampler_.distribution(rows[prefix + i], mask_at(i + 1, mask), recent_i));
    }
    return dists;
}

std::vector<TokenId> SpeculativeDecoder::prepare_draft_indices(
    const std::vector<TokenId>& drafted, const std::vector<TokenDist>& dists) const {
    std::vector<TokenId> draft_idx;
    draft_idx.reserve(drafted.size());
    for (std::size_t i = 0; i < drafted.size() && i + 1 < dists.size(); ++i) {
        const std::vector<TokenId>& ids = dists[i].ids;
        const auto it = std::lower_bound(ids.begin(), ids.end(), drafted[i]);
        draft_idx.push_back((it != ids.end() && *it == drafted[i])
                                ? static_cast<TokenId>(it - ids.begin())
                                : static_cast<TokenId>(ids.size()));
    }
    return draft_idx;
}

void SpeculativeDecoder::update_cache_and_forward(std::size_t m, std::size_t draft_count,
                                                  const std::vector<TokenId>& committed,
                                                  SpecForward& fwd) {
    // Where the cache is left, and who pays for the next row.
    //
    // Full acceptance is the cheap case: the pass consumed the prefix and every draft, so
    // only the bonus token -- sampled, never forwarded -- is outstanding.
    //
    // Partial acceptance cannot simply drop the rejected tail. The full-attention layers
    // could (their rollback is an index), but the gated-delta layers hold a recurrence
    // with no per-token history, so the only reachable earlier state is the checkpoint --
    // which sits BEFORE the prefix as well. Everything that rode in comes back out.
    //
    // DEFERRING is the point of all this. The alternative, taken whenever the proposer
    // cannot draft without the target, is to forward the outstanding tokens now purely to
    // obtain a row -- and on a dense target that is a full read of the weights for one
    // row, as expensive as the verification pass it follows. So when the proposer carries
    // its own seed, nothing is forwarded here at all: the tokens go into `pending_` and
    // ride in front of the next block's verification, which was going to run regardless.
    const bool full = (m == draft_count);
    const bool defer = proposer_->can_draft_deferred() &&
                       (full || pending_.size() + committed.size() <= max_deferred());
    if (defer) {
        if (full) {
            pending_.assign(1, committed.back());
        } else {
            fwd.restore();
            pending_.insert(pending_.end(), committed.begin(), committed.end());
        }
        // No row until the next pass produces one; holding a stale one would let a caller
        // shape a distribution for a position the target has not reached.
        row_.clear();
    } else if (full) {
        const std::span<const TokenId> tail(&committed.back(), 1);
        fwd.forward_last(tail, row_);
        pending_.clear();
    } else {
        fwd.restore();
        // The prefix went back out with the rejected tail, so it is replayed too.
        std::vector<TokenId> replay = pending_;
        replay.insert(replay.end(), committed.begin(), committed.end());
        fwd.forward_last(std::span<const TokenId>(replay), row_);
        pending_.clear();
    }
}

SpecStep SpeculativeDecoder::step(MaskSource* src, const std::vector<TokenId>& recent,
                                  std::span<const TokenId> context, bool may_speculate,
                                  const std::function<bool(TokenId)>& is_special,
                                  SpecForward& fwd) {
    SpecStep out;
    probe_n_ = 0;
    const TokenMask* mask = src != nullptr ? &src->mask() : nullptr;
    // Where the mask moves with every token, the draft has to be checked position by
    // position rather than all against the current one -- a token legal two positions in
    // is generally not legal now, and vice versa.
    const bool walking = src != nullptr && !src->mask_is_block_stable() && src->can_checkpoint();

    // A prefix left from the previous block can only ride along under a proposer that
    // drafts from its own state; anything else needs the target caught up first.
    if (!proposer_->can_draft_deferred() || pending_.size() >= max_deferred()) {
        flush(fwd);
    }

    // Drafted BEFORE the row is shaped, which the deferred path requires: with a prefix
    // outstanding there is no row yet to shape. Safe to reorder because distribution() is
    // const and consumes no randomness, and a grafted proposer reads only hidden state.
    bool had_raw_draft = false;
    std::vector<TokenId> drafted =
        (config_.enabled && may_speculate)
            // propose() gets no mask when walking: its check is against ONE mask, which
            // is exactly the assumption that does not hold here. walk_masks() truncates.
            ? propose(context, is_special, walking ? nullptr : mask, fwd, had_raw_draft)
            : std::vector<TokenId>{};

    if (walking && !drafted.empty()) {
        walk_masks(*src, drafted);
        // Re-point at the CAPTURED copy of the current mask. `mask` was a reference into
        // the grammar's cache, and inside a tool call that cache holds exactly one mask
        // and rebuilds it on every mask() call -- so the walk just invalidated it. The
        // copy at position 0 is the same mask and outlives the block.
        mask = mask_at(0, mask);
    }

    // No block to fold the prefix into, so it has to be paid for on its own.
    // If propose() or walk_masks() produced speculative MTP appends that were filtered out,
    // trim them first; and if decode_one() is about to advance the target without settling
    // the MTP head (e.g. !may_speculate or empty filtered draft), clear the MTP head so it
    // cannot hold stale seed/KV positions relative to the target.
    if (drafted.empty()) {
        if (had_raw_draft) {
            proposer_->cancel_draft(fwd);
        }
        if (fwd.has_mtp() && (had_raw_draft || proposer_->can_draft_deferred())) {
            proposer_->reset();
            fwd.mtp_reset();
        }
        flush(fwd);
        return decode_one(mask, recent, fwd);
    }

    // --- the speculative block ---------------------------------------------------
    ++stats_.blocks;
    const std::size_t draft_count = drafted.size();
    stats_.drafted += draft_count;
    out.speculated = true;

    // The prefix rides in front of the drafts, in ONE pass. Position j-1 of that pass is
    // the row the first draft is verified against -- the row a trailing forward_last used
    // to be run to obtain, at the price of a whole extra read of the weights.
    const std::size_t prefix = pending_.size();
    std::vector<TokenId> input;
    input.reserve(prefix + drafted.size());
    input.insert(input.end(), pending_.begin(), pending_.end());
    input.insert(input.end(), drafted.begin(), drafted.end());

    fwd.checkpoint();
    std::vector<std::vector<float>> rows;
    fwd.forward_all(std::span<const TokenId>(input), rows);

    const std::vector<TokenDist> dists =
        prepare_block_distributions(prefix, mask, recent, drafted, rows);
    if (dists.empty() || dists.front().empty()) {
        return abandon_block(prefix, mask, recent, fwd, draft_count);
    }

    // Map into the verifier's index space: each row is dense over that position's
    // candidate list, and a drafted token that did not survive shaping is given an
    // out-of-range index, which the verifier reads as p = 0 and rejects with certainty.
    std::vector<std::span<const float>> row_spans;
    row_spans.reserve(dists.size());
    for (const TokenDist& d : dists) {
        row_spans.emplace_back(d.probs.data(), d.probs.size());
    }

    const std::vector<TokenId> draft_idx = prepare_draft_indices(drafted, dists);
    const std::vector<float> ones(draft_idx.size(), kDeterministicDrafter);

    const SpecResult r =
        verifier_.verify(std::span<const TokenId>(draft_idx), std::span<const float>(ones),
                         std::span<const std::span<const float>>(row_spans));
    if (r.accepted.empty()) {
        return abandon_block(prefix, mask, recent, fwd, draft_count);
    }

    const std::size_t m = std::min(r.accepted_drafts, draft_idx.size());
    for (std::size_t i = 0; i < m; ++i) {
        out.committed.push_back(drafted[i]);
    }
    // The final token is an index into the row at position m, not a token id.
    const auto tail_idx = static_cast<std::size_t>(r.accepted.back());
    if (m >= dists.size() || tail_idx >= dists[m].ids.size()) {
        return abandon_block(prefix, mask, recent, fwd, draft_count);
    }
    out.committed.push_back(dists[m].ids[tail_idx]);

    // Settle here, and not a line earlier: a grafted drafter seeds the next round by
    // forwarding the tokens it did not already hold, and the last of those is the bonus
    // token, which only exists now. It also reads the hidden rows from the verification
    // pass above, so this must precede the forward_last / restore below -- those replace
    // what fwd.last_hidden() reports.
    proposer_->settle(m, std::span<const TokenId>(out.committed), prefix, fwd);

    stats_.accepted_drafts += m;
    stats_.committed += out.committed.size();
    note_block(stats_, draft_count, m, /*abandoned=*/false, fwd.has_mtp());

    update_cache_and_forward(m, draft_count, out.committed, fwd);
    return out;
}

} // namespace lmp::model
