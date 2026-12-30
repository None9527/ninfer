#pragma once

#include "ninfer/engine/config.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/net/http.h"
#include "ninfer/net/websocket.h"
#include "ninfer/protocol/types.h"
#include "ninfer/serve/server.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve::detail {

[[nodiscard]] std::string encode_base64(std::span<const std::uint8_t> data);
[[nodiscard]] std::vector<std::uint8_t> decode_base64(std::string_view text);
[[nodiscard]] std::vector<std::uint8_t> wrap_pcm16_as_wav(std::span<const std::uint8_t> pcm16,
                                                          std::uint32_t sample_rate);
[[nodiscard]] std::string resolve_audio_voice(const model::AudioSynthesizer& synth,
                                              std::string_view requested,
                                              std::string_view transcript);

// Narrow internal host interface implemented by ServingRuntime::Impl for WS realtime/duplex.
class RealtimeHost {
public:
    using DeltaCallback = std::function<void(const engine::RequestDeltaEvent&)>;
    using ErrorCallback = std::function<void(std::string)>;

    virtual ~RealtimeHost() = default;

    [[nodiscard]] virtual const ServingConfig& config() const noexcept          = 0;
    [[nodiscard]] virtual const frontend::TextFrontend& frontend() const noexcept = 0;

    // Submit a standard multi-turn chat request (used by OpenAI WS /v1/realtime).
    [[nodiscard]] virtual model::RequestId
    submit_realtime_turn(protocol::CanonicalRequest creq, DeltaCallback on_delta,
                         ErrorCallback on_error) = 0;

    // Submit a pre-assembled full-duplex unit prompt (used by native MiniCPM-o WS /v1/duplex).
    [[nodiscard]] virtual model::RequestId
    submit_duplex_unit(frontend::PreparedPrompt prepared, model::SamplingConfig sampling,
                       std::uint32_t max_output_tokens, bool capture_hidden,
                       DeltaCallback on_delta, ErrorCallback on_error) = 0;

    virtual void cancel_request_id(model::RequestId req_id) = 0;
    virtual bool enqueue_work(std::function<void()> fn)     = 0;

    // Resolves voice name, or clones and caches inline base64 reference_audio if provided.
    [[nodiscard]] virtual std::string
    resolve_or_clone_voice(std::string_view requested_voice, std::string_view ref_audio_b64,
                           std::string_view ref_audio_fmt, std::string_view transcript_hint) = 0;
};

// Launches an OpenAI-compatible Realtime API WebSocket session (WS /v1/realtime).
void attach_openai_realtime_session(RealtimeHost& host, net::HttpRequest req,
                                    std::shared_ptr<net::WebSocketSession> ws);

// Launches a native MiniCPM-o 5.5 Full-Duplex Omni WebSocket session (WS /v1/duplex).
void attach_minicpm_duplex_session(RealtimeHost& host, net::HttpRequest req,
                                   std::shared_ptr<net::WebSocketSession> ws);

} // namespace ninfer::serve::detail
