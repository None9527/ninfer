#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

struct VoiceDescriptor {
    std::string name;
    bool embedded               = false;
    std::uint32_t prompt_tokens = 0;
};

struct SpeechSynthesisRequest {
    std::span<const TokenId> text_tokens{};
    // Column-major BF16 [llm_hidden_size, text_tokens.size()] captured at each text token.
    std::span<const std::uint16_t> text_hidden_bf16{};
    std::string voice{};
    std::string format = "wav"; // "wav" | "pcm16"
    std::uint64_t seed = 0;
    float temperature        = 0.8F;
    float top_p              = 0.85F;
    float min_p              = 0.01F;
    std::int32_t top_k       = 25;
    float repetition_penalty = 1.05F;
    std::uint32_t max_speech_tokens = 1500;
};

struct SpeechSynthesisResult {
    std::vector<std::uint8_t> audio_bytes{};
    std::uint32_t sample_rate        = 24000;
    std::uint32_t speech_token_count = 0;
};

struct SpeechStreamOptions {
    std::string voice{};
    std::uint64_t seed              = 0;
    float temperature               = 0.8F;
    float top_p                     = 0.85F;
    float min_p                     = 0.01F;
    std::int32_t top_k              = 25;
    float repetition_penalty        = 1.05F;
    std::uint32_t max_speech_tokens = 1500;
    // Intermediate chunk speech code budget (~1.04s at 25 Hz, matching duplex unit cadence).
    std::uint32_t max_codes_per_chunk = 26;
    // Minimum speech codes before emitting the very first streaming PCM16 chunk (~0.48s).
    std::uint32_t first_flush_min_codes = 12;
};

struct SpeechChunkOutput {
    // Raw 24 kHz mono little-endian PCM16 bytes.
    std::vector<std::uint8_t> pcm16_bytes{};
    std::uint32_t sample_rate        = 24000;
    std::uint32_t speech_token_count = 0;
    bool is_final                    = false;
};

// Stateful incremental TTS + Flow + HiFT session retaining 20L TTS Llama KV cache across chunks
// within a turn, with raised-cosine overlap-add crossfading between emitted PCM16 chunks.
class SpeechSynthesisSession {
public:
    virtual ~SpeechSynthesisSession() = default;

    // Feed an incremental slice of (text_tokens, text_hidden_bf16) captured from LLM decode.
    // When end_of_turn == true, appends text_eos, decodes to audio EOS, flushes all remaining
    // speech codes to PCM16, and resets turn state automatically.
    [[nodiscard]] virtual SpeechChunkOutput
    push_text_chunk(std::span<const TokenId> text_tokens,
                    std::span<const std::uint16_t> text_hidden_bf16,
                    bool end_of_turn) = 0;

    // Resets turn KV & vocoder crossfade state immediately (e.g. on barge-in interruption).
    virtual void reset_turn() = 0;

    // Updates voice preset for subsequent turns.
    virtual void set_voice(std::string voice) = 0;
};

// Pure-L2 speech synthesis boundary (hides GPU TTS + Token2wav implementation from L4/L5/apps).
class AudioSynthesizer {
public:
    virtual ~AudioSynthesizer() = default;

    [[nodiscard]] virtual std::vector<std::string> available_voices() const = 0;
    [[nodiscard]] virtual std::vector<VoiceDescriptor> list_voices() const  = 0;
    [[nodiscard]] virtual std::string default_voice() const                 = 0;
    [[nodiscard]] virtual std::size_t device_weight_bytes() const noexcept  = 0;

    [[nodiscard]] virtual SpeechSynthesisResult
    synthesize(const SpeechSynthesisRequest& request) = 0;

    [[nodiscard]] virtual std::unique_ptr<SpeechSynthesisSession>
    create_stream(const SpeechStreamOptions& options) = 0;

    // Dynamically registers or replaces a custom voice preset on GPU (thread-safe).
    // prompt_mels_80_by_t: column-major FP32 [80, prompt_tokens.size() * 2].
    // spk_emb_192: FP32 [192].
    virtual void register_voice(std::string name, std::span<const std::int32_t> prompt_tokens,
                                std::span<const float> prompt_mels_80_by_t,
                                std::span<const float> spk_emb_192) = 0;

    // Removes a dynamically registered voice (embedded voices cannot be removed; returns false).
    virtual bool remove_voice(std::string_view name) = 0;
};

} // namespace ninfer::model
