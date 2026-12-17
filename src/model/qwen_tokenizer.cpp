#include "src/model/qwen_tokenizer.hpp"

#include "mlx_qwen_tokenizer/streaming_decoder.h"
#include "mlx_qwen_tokenizer/tokenizer.h"

namespace lmp::model {
namespace ft = mlx_qwen_tokenizer;

bool SpecialIds::complete() const noexcept {
    return complete_for(Family::Qwen3);
}

bool SpecialIds::complete_for(Family family) const noexcept {
    const bool core = im_start != kInvalidToken && im_end != kInvalidToken &&
                      tool_call_open != kInvalidToken && tool_call_close != kInvalidToken &&
                      think_open != kInvalidToken && think_close != kInvalidToken;
    if (family == Family::Qwen4) {
        // Qwen4 uses `<|im_start|>tool\n...` rather than `<tool_response>` wrappers.
        return core;
    }
    return core && tool_response_open != kInvalidToken &&
           tool_response_close != kInvalidToken;
}

QwenTokenizer::QwenTokenizer() = default;
QwenTokenizer::~QwenTokenizer() = default;

LoadStatus QwenTokenizer::load(const std::string& path, Family declared) {
    // Clear prior loaded state first so a failed reload can never leave `loaded_ == true`
    // with a null `tok_` pointer.
    loaded_ = false;
    specials_ = SpecialIds{};
    tok_.reset();

    if (declared != Family::Qwen3 && declared != Family::Qwen4) {
        return {false, "unsupported family"};
    }
    tok_ = std::make_unique<ft::Tokenizer>();
    if (!tok_->load(path)) {
        tok_.reset();
        return {false, path + ": frankentok failed to load (missing file or malformed "
                       "tokenizer.json)"};
    }

    // Family verification (S5.2): size band plus structural literals. Qwen3 dense ships
    // ~151,936 entries, Qwen3.6 MoE ships 248,077 (measured from this machine's
    // checkpoint). Gemma-4 ships 262,168 and fails the band; its `<|tool_call>` is a
    // near-miss for `<tool_call>` and would fail the literals too. Both probes are
    // asserted in the gate against generated fixtures -- see tests/model/test_mini_vocab.
    const std::size_t n = tok_->get_vocab().size();
    if (n < 140000 || n > 260000) {
        tok_.reset();
        return {false, "vocab size " + std::to_string(n) +
                           " is outside the Qwen3 band [140000, 260000]. Refusing to "
                           "load: silent mis-tokenization looks like a stupid model, so "
                           "this is a refusal, not a warning."};
    }
    const auto lookup = [this](const char* lit) {
        return static_cast<TokenId>(tok_->get_vocab().token_to_id(lit));
    };
    specials_.im_start = lookup("<|im_start|>");
    specials_.im_end = lookup("<|im_end|>");
    specials_.endoftext = lookup("<|endoftext|>");
    specials_.tool_call_open = lookup("<tool_call>");
    specials_.tool_call_close = lookup("</tool_call>");
    specials_.tool_response_open = lookup("<tool_response>");
    specials_.tool_response_close = lookup("</tool_response>");
    specials_.think_open = lookup("<think>");
    specials_.think_close = lookup("</think>");
    // The vision specials. NOT in complete(): a text-only checkpoint has no reason to
    // carry them, and refusing to load one over a token it will never emit would be a
    // regression for every run that never shows the model a picture. Callers that need
    // them check `has_vision_tokens()` -- which is what makes "this checkpoint cannot
    // take an image" a clear answer rather than a kInvalidToken splicing itself into a
    // prompt.
    specials_.vision_start = lookup("<|vision_start|>");
    specials_.vision_end = lookup("<|vision_end|>");
    specials_.image_pad = lookup("<|image_pad|>");
    if (!specials_.complete_for(declared)) {
        tok_.reset();
        return {false, std::string("declared family ") +
                           (declared == Family::Qwen4 ? "Qwen4" : "Qwen3") +
                           " but the structural tokens are incomplete; refusing to load"};
    }
    family_ = declared;
    loaded_ = true;
    return {true, {}};
}

std::size_t QwenTokenizer::vocab_size() const {
    return loaded_ ? tok_->get_vocab().size() : 0;
}

std::vector<TokenId> QwenTokenizer::encode_template(std::string_view text) const {
    if (!loaded_) {
        return {};
    }
    return tok_->encode(text);
}

std::vector<TokenId> QwenTokenizer::encode_content(std::string_view text) const {
    if (!loaded_) {
        return {};
    }
    // The same NFC -> pretokenize -> BPE pipeline frankentok's own encode runs, minus
    // the special-token trie. Content cannot mint control ids: "<|im_end|>" in a user
    // message tokenizes as ordinary text (S5.4). This is the token layer's entire
    // prompt-injection defence, so it is structural, not a flag someone can forget.
    // Uses the Pretokenizer compiled at load rather than compiling it again per call.
    return tok_->encode_ordinary(text);
}

std::string QwenTokenizer::decode(const std::vector<TokenId>& ids) const {
    if (!loaded_) {
        return {};
    }
    return tok_->decode(ids);
}

std::string_view QwenTokenizer::token_bytes(TokenId id) const {
    if (!loaded_) {
        return {};
    }
    return tok_->get_vocab().id_to_bytes_view(id);
}

bool QwenTokenizer::is_special(TokenId id) const {
    return loaded_ && tok_->get_vocab().is_special_id(id);
}

TokenId QwenTokenizer::id_for(std::string_view literal) const {
    if (!loaded_) {
        return kInvalidToken;
    }
    return static_cast<TokenId>(tok_->get_vocab().token_to_id(literal));
}

void QwenTokenizer::export_mask_vocab(std::vector<std::string>& tokens,
                                      std::vector<std::uint8_t>& special) const {
    tokens.clear();
    special.clear();
    if (!loaded_) {
        return;
    }
    const std::size_t n = tok_->get_vocab().size();
    tokens.reserve(n);
    special.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto id = static_cast<TokenId>(i);
        tokens.emplace_back(token_bytes(id));
        special.push_back(is_special(id) ? 1U : 0U);
    }
}

QwenTokenizer::Stream::Stream(const QwenTokenizer& tok)
    : dec_(tok.loaded() && tok.tok_ ? std::make_unique<ft::StreamingDecoder>(tok.tok_->get_vocab())
                                    : nullptr) {}

QwenTokenizer::Stream::~Stream() = default;

std::string QwenTokenizer::Stream::push(TokenId id) {
    return dec_ ? dec_->decode(id) : std::string{};
}

std::string QwenTokenizer::Stream::flush() {
    return dec_ ? dec_->flush() : std::string{};
}

} // namespace lmp::model
