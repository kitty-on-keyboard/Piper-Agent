#include "src/model/mtp_proposer.hpp"

#include <algorithm>
#include <cstddef>

namespace lmp::model {

void MtpProposer::cancel_draft(SpecForward& fwd) {
    if (round_appended_ > 0 && fwd.has_mtp()) {
        fwd.mtp_trim(round_appended_);
    }
    round_appended_ = 0;
    seeded_this_round_ = false;
    has_seed_ = false;
    seed_hidden_.clear();
    drafted_.clear();
}

void MtpProposer::reset() {
    round_appended_ = 0;
    seeded_this_round_ = false;
    has_seed_ = false;
    seed_token_ = 0;
    seed_hidden_.clear();
    h_current_.clear();
    drafted_.clear();
}

std::vector<TokenId> MtpProposer::propose(std::span<const TokenId> context,
                                          std::size_t max_draft, SpecForward& fwd) {
    drafted_.clear();
    round_appended_ = 0;
    seeded_this_round_ = false;
    const std::size_t want = std::min(max_draft, draft_len());
    if (!fwd.has_mtp() || want == 0) {
        return {};
    }

    // The row the last committed token was sampled from. Held for settle(), which pairs
    // drafted token 0 against it (see the header's note on the pairing).
    std::vector<std::vector<float>> rows;
    fwd.last_hidden(rows);
    if (rows.empty() || rows.back().empty()) {
        return {};
    }
    h_current_ = rows.back();

    TokenId tok = 0;
    std::vector<float> h_prev;
    if (has_seed_) {
        // The previous round already forwarded through the accepted tokens and predicted
        // one more. That prediction is this round's first draft and costs nothing: the
        // head has already paid for it.
        tok = seed_token_;
        h_prev = seed_hidden_;
        drafted_.push_back(tok);
        has_seed_ = false;
        seeded_this_round_ = true;
    } else {
        if (context.empty()) {
            return {};
        }
        tok = context.back();
        h_prev = h_current_;
    }

    while (drafted_.size() < want) {
        std::vector<float> h_next;
        tok = fwd.mtp_step_greedy(tok, h_prev, h_next);
        if (h_next.empty()) {
            break;
        }
        ++round_appended_;
        h_prev = std::move(h_next);
        drafted_.push_back(tok);
    }
    return drafted_;
}

void MtpProposer::settle(std::size_t accepted, std::span<const TokenId> committed,
                         std::size_t prefix, SpecForward& fwd) {
    if (!fwd.has_mtp()) {
        return;
    }

    const bool was_seeded = seeded_this_round_;
    seeded_this_round_ = false;

    if (committed.empty()) {
        // Total rejection / abandoned block: trim every speculative append this round made
        // and drop the seed so the next round starts cold from the target's own hidden.
        if (round_appended_ > 0) {
            fwd.mtp_trim(round_appended_);
        }
        round_appended_ = 0;
        has_seed_ = false;
        seed_hidden_.clear();
        return;
    }

    // Only this round's appends are speculative.
    // - Seeded round: round_appended_ slots hold drafted_[0 .. round_appended_ - 1].
    // - Cold round:   slot 0 holds context.back() (already committed before this round),
    //                 and slots 1 .. round_appended_ - 1 hold drafted_[0 .. round_appended_ - 2].
    const std::size_t drafted_appended =
        was_seeded ? round_appended_ : (round_appended_ > 0 ? round_appended_ - 1 : 0);
    const std::size_t keep_drafts = std::min(accepted, drafted_appended);
    const std::size_t keep_entries =
        was_seeded ? keep_drafts : (round_appended_ > 0 ? 1 + keep_drafts : 0);
    const std::size_t trim = round_appended_ - keep_entries;
    if (trim > 0) {
        fwd.mtp_trim(trim);
    }
    round_appended_ = 0;

    // Verification hidden rows, indexed so that verify[i] is the target's hidden at the
    // position that PREDICTED drafted[i].
    //
    // Without a prefix the pass covered the drafts alone, so its row i is the hidden
    // AFTER drafted[i] -- one position too late to pair with drafted[i] itself -- and the
    // missing first row is h_current_, captured at propose() before this pass replaced it.
    //
    // With a prefix the pass began with `prefix` already-committed tokens, so the row that
    // predicted drafted[0] is inside this pass at rows[prefix - 1], and h_current_ belongs
    // to an older block. Both forms yield drafted.size() + 1 entries.
    std::vector<std::vector<float>> rows;
    fwd.last_hidden(rows);
    std::vector<const std::vector<float>*> verify;
    verify.reserve(rows.size() + 1);
    if (prefix == 0) {
        verify.push_back(&h_current_);
        for (const std::vector<float>& r : rows) {
            verify.push_back(&r);
        }
    } else {
        for (std::size_t i = prefix - 1; i < rows.size(); ++i) {
            verify.push_back(&rows[i]);
        }
    }

    // Catch the head up on everything the target committed that it has not already
    // forwarded: the accepted drafts past `keep_drafts`, then the bonus token. Each pairs
    // with the TARGET's hidden at that position, not with the head's own output -- these
    // are independent steps, not a chain.
    std::vector<float> h_last;
    for (std::size_t i = keep_drafts; i < accepted && i < drafted_.size() && i < verify.size();
         ++i) {
        std::vector<float> h_next;
        fwd.mtp_step(drafted_[i], *verify[i], h_next);
        if (h_next.empty()) {
            has_seed_ = false;
            return;
        }
        h_last = std::move(h_next);
    }

    const std::size_t bonus_idx = accepted;
    if (bonus_idx < verify.size()) {
        std::vector<float> h_next;
        fwd.mtp_step(committed.back(), *verify[bonus_idx], h_next);
        if (!h_next.empty()) {
            h_last = std::move(h_next);
        }
    }

    if (h_last.empty()) {
        has_seed_ = false;
        return;
    }

    // Seed the next round from the head's own last state, which is one prediction the
    // next propose() gets without paying for a forward.
    seed_token_ = fwd.mtp_argmax(h_last);
    seed_hidden_ = std::move(h_last);
    has_seed_ = true;
}

} // namespace lmp::model
