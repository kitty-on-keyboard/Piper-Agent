#pragma once
//
// Per-family chat / tool-format defaults (P2 §12).
//
// Qwen XML tool calls remain the default. The next Qwen checkpoint should be load +
// FamilyTraits (and SpecialIds from the vocab) rather than loop changes. Assumptions
// about chat-template framing and tool-call syntax live here, not scattered through
// the agent loop.
//
#include <cstdint>
#include <optional>
#include <string_view>

#include "src/model/qwen_tokenizer.hpp"

namespace lmp::model {

// How hard the model is asked to think.
// - Qwen3 (Qwen3.8): THREE levels ('low', 'medium', 'xhigh'); `high` and `off` are refused.
// - Qwen4 (Qwen4-35B-A3B): FOUR levels ('off', 'low', 'high', 'xhigh'); `medium` is refused.
enum class ReasoningEffort : std::uint8_t { Default, Off, Low, Medium, High, XHigh };

// Empty means "leave the checkpoint on its own default" and is the only non-level this
// accepts. Unknown spellings are refused where they arrive rather than silently rendering
// as no instruction.
[[nodiscard]] inline std::optional<ReasoningEffort> parse_reasoning_effort(
    std::string_view s, Family family = Family::Qwen3) noexcept {
    if (s.empty()) {
        return ReasoningEffort::Default;
    }
    if (s == "low") {
        return ReasoningEffort::Low;
    }
    if (s == "xhigh") {
        return ReasoningEffort::XHigh;
    }
    if (family == Family::Qwen4) {
        if (s == "off") {
            return ReasoningEffort::Off;
        }
        if (s == "high") {
            return ReasoningEffort::High;
        }
        return std::nullopt;
    }
    if (s == "medium") {
        return ReasoningEffort::Medium;
    }
    return std::nullopt;
}

// The sentences are each checkpoint family's OWN, copied verbatim from its template/encoder.
// - Qwen3: MEDIUM is deliberately empty; XHigh and Low carry Qwen3.8's tuned sentences.
// - Qwen4: `encoding_qwen4.py` / `chat_template.jinja` emit exact
//   "Reasoning effort is set to {xhigh|high|low|off}." (defaulting to high if unset).
[[nodiscard]] inline constexpr std::string_view reasoning_instructions_for(
    ReasoningEffort e, Family family = Family::Qwen3) noexcept {
    if (family == Family::Qwen4) {
        switch (e) {
        case ReasoningEffort::XHigh:
            return "Reasoning effort is set to xhigh.";
        case ReasoningEffort::High:
            return "Reasoning effort is set to high.";
        case ReasoningEffort::Low:
            return "Reasoning effort is set to low.";
        case ReasoningEffort::Off:
            return "Reasoning effort is set to off.";
        case ReasoningEffort::Medium:
        case ReasoningEffort::Default:
            break;
        }
        return {};
    }
    switch (e) {
    case ReasoningEffort::XHigh:
        return "Reasoning effort is set to xhigh. Please think carefully through the task, "
               "validate key assumptions, consider plausible alternatives, and prioritize "
               "correctness, consistency, and clarity in the final answer.";
    case ReasoningEffort::Low:
        return "Reasoning effort is set to low. Keep your thinking brief and focused, "
               "moving directly to the conclusion without unnecessary elaboration.";
    case ReasoningEffort::Off:
    case ReasoningEffort::High:
    case ReasoningEffort::Medium:
    case ReasoningEffort::Default:
        break;
    }
    return {};
}

enum class ToolCallSyntax : std::uint8_t {
    QwenXml, // <tool_call><function=...><parameter=...> — shared by Qwen3 and Qwen4
};

struct FamilyTraits {
    Family family = Family::Qwen3;
    ToolCallSyntax tool_syntax = ToolCallSyntax::QwenXml;
    std::string_view tools_preamble =
        "\n\n# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>";
    std::string_view tools_suffix_head = "</tools>\n\n";
    // Qwen3 wraps tool results in `<tool_response>` inside a `user` turn;
    // Qwen4 uses a dedicated `tool` role turn without `<tool_response>` tags.
    bool tool_response_as_tool_role = false;
    // Generation scaffold after `<|im_start|>assistant\n`.
    bool prime_think = true;
    // Qwen3 emits `<think>\n`; Qwen4 (`encoding_qwen4.py`) emits `<think>` with no newline.
    bool prime_think_newline = true;
};

[[nodiscard]] inline constexpr FamilyTraits traits_for(Family family) noexcept {
    FamilyTraits t;
    t.family = family;
    if (family == Family::Qwen3) {
        t.tool_syntax = ToolCallSyntax::QwenXml;
        t.tool_response_as_tool_role = false;
        t.prime_think = true;
        t.prime_think_newline = true;
    } else if (family == Family::Qwen4) {
        t.tool_syntax = ToolCallSyntax::QwenXml;
        t.tools_preamble =
            "\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n";
        t.tools_suffix_head = "</tools>\n\n";
        t.tool_response_as_tool_role = true;
        t.prime_think = true;
        t.prime_think_newline = false;
    }
    return t;
}

} // namespace lmp::model
