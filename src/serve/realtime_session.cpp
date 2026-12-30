#include "realtime_session.h"

#include "ninfer/core/log.h"
#include "ninfer/error.h"
#include "ninfer/json/json.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve::detail {

namespace {

using json::Doc;
using json::Val;
using json::Writer;

std::atomic<std::uint64_t> g_rt_id_counter{1};

std::string next_id(std::string_view prefix) {
    return std::string(prefix) + std::to_string(g_rt_id_counter.fetch_add(1U, std::memory_order_relaxed));
}

std::uint64_t steady_ms() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool has_non_ascii_utf8(std::string_view s) noexcept {
    for (const unsigned char ch : s) {
        if (ch >= 0x80U) { return true; }
    }
    return false;
}

bool ends_with_sentence_punct(std::string_view s) noexcept {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) { s.remove_suffix(1); }
    if (s.empty()) { return false; }
    const char c = s.back();
    if (c == '.' || c == '!' || c == '?' || c == '\n' || c == ';') { return true; }
    return s.ends_with("\xE3\x80\x82") || // 。
           s.ends_with("\xEF\xBC\x81") || // ！
           s.ends_with("\xEF\xBC\x9F") || // ？
           s.ends_with("\xEF\xBC\x8C");   // ，
}

float pcm16_rms(std::span<const std::uint8_t> pcm16) noexcept {
    const std::size_t n = pcm16.size() / 2U;
    if (n == 0U) { return 0.0F; }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto lo = static_cast<std::uint16_t>(pcm16[2U * i]);
        const auto hi = static_cast<std::uint16_t>(pcm16[2U * i + 1U]);
        const auto s  = static_cast<std::int16_t>(lo | (hi << 8U));
        const double v = static_cast<double>(s) / 32768.0;
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n)));
}

std::string make_error_event(std::string_view type, std::string_view code,
                             std::string_view message) {
    std::string out;
    Writer w(out);
    w.begin_obj();
    w.key("event_id");
    w.val_str(next_id("evt_"));
    w.key("type");
    w.val_str("error");
    w.key("error");
    w.begin_obj();
    w.key("type");
    w.val_str(type);
    w.key("code");
    w.val_str(code);
    w.key("message");
    w.val_str(message);
    w.end_obj();
    w.end_obj();
    return out;
}

std::vector<protocol::ToolDefinition> parse_realtime_tools(Val tools_v) {
    std::vector<protocol::ToolDefinition> out;
    if (!tools_v.is_array()) { return out; }
    for (const Val item : tools_v.array()) {
        if (!item.is_object()) continue;
        const Val fn = item.find("function").is_object() ? item.find("function") : item;
        const auto name = fn.find("name").try_string();
        if (!name || name->empty()) continue;
        protocol::ToolDefinition def{};
        def.name = std::string(*name);
        def.prompt_fields.push_back(protocol::ToolPromptField::Name);
        if (const auto d = fn.find("description").try_string()) {
            def.description     = std::string(*d);
            def.has_description = true;
            def.prompt_fields.push_back(protocol::ToolPromptField::Description);
        }
        if (const Val p = fn.find("parameters"); p.is_object()) {
            def.parameters_json = p.dump();
            def.has_parameters  = true;
            def.prompt_fields.push_back(protocol::ToolPromptField::Parameters);
        }
        out.push_back(std::move(def));
    }
    return out;
}

} // namespace

std::string encode_base64(std::span<const std::uint8_t> data) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= data.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1U]) << 8U) |
                                static_cast<std::uint32_t>(data[i + 2U]);
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back(kTable[(v >> 6U) & 0x3FU]);
        out.push_back(kTable[v & 0x3FU]);
        i += 3U;
    }
    const std::size_t rem = data.size() - i;
    if (rem == 1U) {
        const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16U;
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2U) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1U]) << 8U);
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back(kTable[(v >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    static constexpr auto kDec = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int i = 'A'; i <= 'Z'; ++i) t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i - 'A');
        for (int i = 'a'; i <= 'z'; ++i) t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(26 + (i - 'a'));
        for (int i = '0'; i <= '9'; ++i) t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(52 + (i - '0'));
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('-')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        t[static_cast<std::size_t>('_')] = 63;
        return t;
    }();
    // Strip optional data:...;base64, prefix
    if (text.starts_with("data:")) {
        if (const auto comma = text.find(','); comma != std::string_view::npos) {
            text.remove_prefix(comma + 1U);
        }
    }
    std::vector<std::uint8_t> out;
    out.reserve((text.size() / 4U) * 3U);
    std::uint32_t acc = 0;
    int bits          = 0;
    for (const unsigned char c : text) {
        if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
        if (c == '=') break;
        const std::int8_t v = kDec[c];
        if (v < 0) { throw std::invalid_argument("invalid base64 character"); }
        acc = (acc << 6U) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFU));
        }
    }
    return out;
}

std::vector<std::uint8_t> wrap_pcm16_as_wav(std::span<const std::uint8_t> pcm16,
                                            std::uint32_t sample_rate) {
    const std::uint32_t data_b = static_cast<std::uint32_t>(pcm16.size());
    const std::uint32_t riff_b = 36U + data_b;
    const std::uint32_t byte_r = sample_rate * 2U;

    std::vector<std::uint8_t> wav;
    wav.reserve(44U + pcm16.size());
    auto put_str = [&](const char* s) {
        for (int i = 0; i < 4; ++i) wav.push_back(static_cast<std::uint8_t>(s[i]));
    };
    auto put_u16 = [&](std::uint16_t v) {
        wav.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    };
    auto put_u32 = [&](std::uint32_t v) {
        wav.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
        wav.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
    };

    put_str("RIFF");
    put_u32(riff_b);
    put_str("WAVE");
    put_str("fmt ");
    put_u32(16U);
    put_u16(1U);
    put_u16(1U);
    put_u32(sample_rate);
    put_u32(byte_r);
    put_u16(2U);
    put_u16(16U);
    put_str("data");
    put_u32(data_b);
    wav.insert(wav.end(), pcm16.begin(), pcm16.end());
    return wav;
}

std::string resolve_audio_voice(const model::AudioSynthesizer& synth, std::string_view requested,
                                std::string_view transcript) {
    const auto voices = synth.available_voices();
    if (voices.empty()) { return synth.default_voice(); }
    if (!requested.empty() && requested != "auto") {
        if (std::ranges::find(voices, requested) != voices.end()) {
            return std::string(requested);
        }
        static constexpr std::array<std::string_view, 10> kOpenAiAliases{
            "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"};
        if (std::ranges::find(kOpenAiAliases, requested) == kOpenAiAliases.end()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "unknown audio.voice: " + std::string(requested), "/audio/voice");
        }
    }
    const std::string_view preferred = has_non_ascii_utf8(transcript) ? "zh" : "en";
    if (std::ranges::find(voices, preferred) != voices.end()) { return std::string(preferred); }
    return synth.default_voice();
}

// =================================================================================================
// Protocol A: OpenAI-Compatible Realtime API (WS /v1/realtime)
// =================================================================================================

namespace {

class OpenAiRealtimeSession final : public std::enable_shared_from_this<OpenAiRealtimeSession> {
public:
    OpenAiRealtimeSession(RealtimeHost& host, std::shared_ptr<net::WebSocketSession> ws)
        : host_(host), ws_(std::move(ws)), session_id_(next_id("sess_")) {
        if (host_.config().audio_synthesizer != nullptr) {
            voice_ = host_.config().audio_synthesizer->default_voice();
            audio_output_enabled_ = true;
        }
    }

    void start() {
        auto self = shared_from_this();
        ws_->set_callbacks(
            [self](net::WsMessage msg) { self->on_ws_message(std::move(msg)); },
            [self](std::string) { self->on_ws_close(); });
        ws_->start();
        send_session_event("session.created");
    }

private:
    struct ConversationEntry {
        std::string id;
        protocol::ChatMessage msg;
    };

    struct ActiveResponseState {
        std::uint64_t gen_id = 0;
        std::string response_id;
        std::string item_id;
        model::RequestId eng_req_id = 0;
        bool want_audio             = false;
        std::string voice_req;
        std::string ref_audio_b64;
        std::string ref_audio_fmt;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        bool in_tts_region          = false;
        bool tts_region_done        = false;
        TokenId pending_tts_token   = -1;
        std::vector<TokenId> tts_tokens;
        std::vector<std::uint16_t> tts_hidden_bf16;
        // Serialized chunked TTS pipeline
        std::mutex tts_mu;
        std::unique_ptr<model::SpeechSynthesisSession> tts_session;
        struct TtsJob {
            std::vector<TokenId> tokens;
            std::vector<std::uint16_t> hidden;
            std::string transcript_hint;
            bool is_final = false;
        };
        std::deque<TtsJob> tts_queue;
        bool tts_worker_running = false;
        bool llm_finished       = false;
        std::string finish_status = "completed";
        std::string final_transcript;
        std::vector<protocol::ToolCallRecord> final_tool_calls;
        std::atomic<bool> cancelled{false};
    };

    void send_json(std::string payload) {
        if (ws_ && ws_->alive()) { (void)ws_->send_text(std::move(payload)); }
    }

    void send_session_event(std::string_view event_type) {
        std::string out;
        {
            std::lock_guard lk(mu_);
            Writer w(out);
            w.begin_obj();
            w.key("event_id");
            w.val_str(next_id("evt_"));
            w.key("type");
            w.val_str(event_type);
            w.key("session");
            w.begin_obj();
            w.key("id");
            w.val_str(session_id_);
            w.key("object");
            w.val_str("realtime.session");
            w.key("model");
            w.val_str(host_.config().model_id);
            w.key("modalities");
            w.begin_arr();
            w.val_str("text");
            if (audio_output_enabled_) w.val_str("audio");
            w.end_arr();
            w.key("instructions");
            w.val_str(instructions_);
            w.key("voice");
            w.val_str(voice_);
            w.key("input_audio_format");
            w.val_str("pcm16");
            w.key("input_audio_sample_rate");
            w.val_u64(input_sample_rate_);
            w.key("output_audio_format");
            w.val_str("pcm16");
            w.key("output_audio_sample_rate");
            w.val_u64(24000U);
            w.key("turn_detection");
            if (vad_enabled_) {
                w.begin_obj();
                w.key("type");
                w.val_str("server_vad");
                w.key("threshold");
                w.val_f64(vad_threshold_);
                w.key("prefix_padding_ms");
                w.val_u64(vad_prefix_padding_ms_);
                w.key("silence_duration_ms");
                w.val_u64(vad_silence_duration_ms_);
                w.end_obj();
            } else {
                w.val_null();
            }
            w.key("temperature");
            w.val_f64(temperature_);
            w.end_obj();
            w.end_obj();
        }
        send_json(std::move(out));
    }

    void on_ws_close() {
        closed_.store(true, std::memory_order_release);
        cancel_active_response(/*emit_done=*/false);
    }

    void on_ws_message(net::WsMessage msg) {
        if (closed_.load(std::memory_order_acquire)) return;
        if (msg.opcode != net::WsOpcode::Text) return;
        try {
            const Doc doc = Doc::parse(msg.data);
            if (!doc.root().is_object()) {
                send_json(make_error_event("invalid_request_error", "invalid_json",
                                           "WebSocket message must be a JSON object"));
                return;
            }
            const Val root  = doc.root();
            const auto type = root.find("type").try_string();
            if (!type || type->empty()) {
                send_json(make_error_event("invalid_request_error", "missing_type",
                                           "event requires a string 'type' field"));
                return;
            }
            if (*type == "session.update") {
                handle_session_update(root.find("session"));
            } else if (*type == "input_audio_buffer.append") {
                handle_audio_append(root);
            } else if (*type == "input_audio_buffer.commit") {
                handle_audio_commit(/*auto_respond=*/false);
            } else if (*type == "input_audio_buffer.clear") {
                handle_audio_clear();
            } else if (*type == "input_video_frame.append") {
                handle_video_frame_append(root);
            } else if (*type == "conversation.item.create") {
                handle_item_create(root.find("item"));
            } else if (*type == "conversation.item.delete") {
                handle_item_delete(root.find("item_id").try_string().value_or(""));
            } else if (*type == "conversation.item.truncate") {
                handle_item_truncate(root);
            } else if (*type == "response.create") {
                handle_response_create(root.find("response"));
            } else if (*type == "response.cancel") {
                cancel_active_response(/*emit_done=*/true);
            } else {
                send_json(make_error_event("invalid_request_error", "unknown_event",
                                           "unsupported realtime event type: " + std::string(*type)));
            }
        } catch (const std::exception& ex) {
            send_json(make_error_event("invalid_request_error", "parse_error", ex.what()));
        }
    }

    void handle_session_update(Val s) {
        if (!s.is_object()) {
            send_json(make_error_event("invalid_request_error", "invalid_session",
                                       "session.update requires a 'session' object"));
            return;
        }
        {
            std::lock_guard lk(mu_);
            if (const auto inst = s.find("instructions").try_string()) {
                instructions_ = std::string(*inst);
            }
            if (const auto v = s.find("voice").try_string(); v && !v->empty()) {
                voice_ = std::string(*v);
            }
            if (const Val ref = s.find("reference_audio"); ref.valid() && !ref.is_null()) {
                if (ref.is_string()) {
                    ref_audio_b64_ = std::string(ref.as_string());
                } else if (ref.is_object()) {
                    ref_audio_b64_ = std::string(ref.find("data").try_string().value_or(""));
                    ref_audio_fmt_ = std::string(ref.find("format").try_string().value_or("wav"));
                }
            }
            if (const Val mods = s.find("modalities"); mods.is_array()) {
                bool want_aud = false;
                for (const Val m : mods.array()) {
                    if (m.try_string() == "audio") want_aud = true;
                }
                audio_output_enabled_ = want_aud && (host_.config().audio_synthesizer != nullptr);
            }
            if (const auto sr = s.find("input_audio_sample_rate").try_u64(); sr && *sr >= 8000U) {
                input_sample_rate_ = static_cast<std::uint32_t>(*sr);
            }
            if (const Val td = s.find("turn_detection"); td.valid()) {
                if (td.is_null()) {
                    vad_enabled_ = false;
                } else if (td.is_object()) {
                    vad_enabled_ = (td.find("type").try_string().value_or("server_vad") != "none");
                    if (const Val th = td.find("threshold"); th.is_number()) {
                        vad_threshold_ = static_cast<float>(th.as_f64());
                    }
                    if (const auto pp = td.find("prefix_padding_ms").try_u64()) {
                        vad_prefix_padding_ms_ = static_cast<std::uint32_t>(*pp);
                    }
                    if (const auto sd = td.find("silence_duration_ms").try_u64()) {
                        vad_silence_duration_ms_ = static_cast<std::uint32_t>(*sd);
                    }
                }
            }
            if (const Val t = s.find("temperature"); t.is_number()) {
                temperature_ = static_cast<float>(std::clamp(t.as_f64(), 0.0, 2.0));
            }
            if (const auto mt = s.find("max_response_output_tokens").try_u64(); mt && *mt > 0U) {
                max_output_tokens_ = static_cast<std::uint32_t>(*mt);
            }
            if (const Val tools = s.find("tools"); tools.is_array()) {
                tools_ = parse_realtime_tools(tools);
            }
        }
        send_session_event("session.updated");
    }

    void handle_audio_append(Val root) {
        const auto b64 = root.find("audio").try_string();
        if (!b64 || b64->empty()) return;
        auto pcm = decode_base64(*b64);
        if (pcm.empty()) return;

        bool speech_started_evt = false;
        bool speech_stopped_evt = false;
        bool barge_in           = false;
        std::uint64_t audio_ms  = 0;

        {
            std::lock_guard lk(mu_);
            const float rms = pcm16_rms(pcm);
            const std::uint32_t bytes_per_ms = std::max<std::uint32_t>(1U, (input_sample_rate_ * 2U) / 1000U);
            const std::uint32_t chunk_ms = static_cast<std::uint32_t>(pcm.size() / bytes_per_ms);

            if (!vad_enabled_) {
                audio_buf_.insert(audio_buf_.end(), pcm.begin(), pcm.end());
            } else {
                const bool voiced = (rms >= vad_threshold_);
                if (!vad_in_speech_) {
                    if (voiced) {
                        vad_in_speech_   = true;
                        vad_silence_ms_  = 0;
                        speech_started_evt = true;
                        if (active_resp_ != nullptr) { barge_in = true; }
                        // Prepend rolling prefix padding buffer for clean word onsets.
                        audio_buf_.clear();
                        audio_buf_.insert(audio_buf_.end(), vad_prefix_buf_.begin(), vad_prefix_buf_.end());
                        vad_prefix_buf_.clear();
                        audio_buf_.insert(audio_buf_.end(), pcm.begin(), pcm.end());
                    } else {
                        vad_prefix_buf_.insert(vad_prefix_buf_.end(), pcm.begin(), pcm.end());
                        const std::size_t max_pre =
                            static_cast<std::size_t>(vad_prefix_padding_ms_) * bytes_per_ms;
                        if (vad_prefix_buf_.size() > max_pre) {
                            vad_prefix_buf_.erase(
                                vad_prefix_buf_.begin(),
                                vad_prefix_buf_.begin() +
                                    static_cast<std::ptrdiff_t>(vad_prefix_buf_.size() - max_pre));
                        }
                    }
                } else {
                    audio_buf_.insert(audio_buf_.end(), pcm.begin(), pcm.end());
                    if (voiced) {
                        vad_silence_ms_ = 0;
                    } else {
                        vad_silence_ms_ += chunk_ms;
                        if (vad_silence_ms_ >= vad_silence_duration_ms_) {
                            vad_in_speech_     = false;
                            vad_silence_ms_    = 0;
                            speech_stopped_evt = true;
                            audio_ms           = audio_buf_.size() / bytes_per_ms;
                        }
                    }
                }
            }
        }

        if (barge_in) { cancel_active_response(/*emit_done=*/true); }
        if (speech_started_evt) {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("input_audio_buffer.speech_started");
            w.key("audio_start_ms"); w.val_u64(0);
            w.end_obj();
            send_json(std::move(ev));
        }
        if (speech_stopped_evt) {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("input_audio_buffer.speech_stopped");
            w.key("audio_end_ms"); w.val_u64(audio_ms);
            w.end_obj();
            send_json(std::move(ev));
            handle_audio_commit(/*auto_respond=*/true);
        }
    }

    void handle_video_frame_append(Val root) {
        const auto b64 = root.find("image").try_string();
        if (!b64 || b64->empty()) return;
        const auto mime = root.find("mime_type").try_string().value_or("image/jpeg");
        std::string uri = b64->starts_with("data:")
                              ? std::string(*b64)
                              : ("data:" + std::string(mime) + ";base64," + std::string(*b64));
        std::lock_guard lk(mu_);
        // Keep latest up to 4 live camera frames for the upcoming turn.
        if (pending_video_frames_.size() >= 4U) { pending_video_frames_.pop_front(); }
        pending_video_frames_.push_back(std::move(uri));
    }

    void handle_audio_clear() {
        {
            std::lock_guard lk(mu_);
            audio_buf_.clear();
            vad_prefix_buf_.clear();
            vad_in_speech_  = false;
            vad_silence_ms_ = 0;
        }
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("input_audio_buffer.cleared");
        w.end_obj();
        send_json(std::move(ev));
    }

    void handle_audio_commit(bool auto_respond) {
        std::string item_id = next_id("item_");
        std::vector<std::uint8_t> pcm;
        std::uint32_t sr = 16000U;
        std::vector<std::string> frames;
        {
            std::lock_guard lk(mu_);
            if (audio_buf_.empty()) {
                send_json(make_error_event("invalid_request_error", "input_audio_buffer_commit_empty",
                                           "cannot commit empty input audio buffer"));
                return;
            }
            pcm = std::move(audio_buf_);
            audio_buf_.clear();
            sr = input_sample_rate_;
            frames.assign(pending_video_frames_.begin(), pending_video_frames_.end());
            pending_video_frames_.clear();
        }

        const auto wav = wrap_pcm16_as_wav(pcm, sr);
        const std::string wav_uri = "data:audio/wav;base64," + encode_base64(wav);

        protocol::ChatMessage msg{};
        msg.role = "user";
        for (auto& f : frames) {
            const std::size_t idx = msg.media.size();
            msg.media.push_back(protocol::MediaRef{"image", std::move(f)});
            msg.parts.push_back(protocol::ContentPart{protocol::ContentPart::Kind::Media, {}, idx});
        }
        {
            const std::size_t idx = msg.media.size();
            msg.media.push_back(protocol::MediaRef{"audio", wav_uri});
            msg.parts.push_back(protocol::ContentPart{protocol::ContentPart::Kind::Media, {}, idx});
        }

        {
            std::lock_guard lk(mu_);
            history_.push_back(ConversationEntry{item_id, std::move(msg)});
        }

        {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("input_audio_buffer.committed");
            w.key("item_id"); w.val_str(item_id);
            w.end_obj();
            send_json(std::move(ev));
        }

        if (auto_respond) { handle_response_create(Val{}); }
    }

    void handle_item_create(Val item) {
        if (!item.is_object()) {
            send_json(make_error_event("invalid_request_error", "invalid_item",
                                       "conversation.item.create requires an 'item' object"));
            return;
        }
        std::string item_id =
            std::string(item.find("id").try_string().value_or(""));
        if (item_id.empty()) { item_id = next_id("item_"); }

        const auto itype = item.find("type").try_string().value_or("message");
        protocol::ChatMessage cm{};
        if (itype == "function_call_output") {
            cm.role         = "tool";
            cm.tool_call_id = std::string(item.find("call_id").try_string().value_or(""));
            const auto out_s = item.find("output").try_string().value_or("");
            cm.content       = std::string(out_s);
            cm.parts.push_back(
                protocol::ContentPart{protocol::ContentPart::Kind::Text, cm.content, 0});
        } else {
            cm.role = std::string(item.find("role").try_string().value_or("user"));
            const Val content = item.find("content");
            if (content.is_string()) {
                cm.content = std::string(content.as_string());
                cm.parts.push_back(
                    protocol::ContentPart{protocol::ContentPart::Kind::Text, cm.content, 0});
            } else if (content.is_array()) {
                for (const Val part : content.array()) {
                    if (!part.is_object()) continue;
                    const auto pt = part.find("type").try_string().value_or("");
                    if (pt == "input_text" || pt == "text") {
                        const auto t = part.find("text").try_string().value_or("");
                        cm.content.append(t);
                        cm.parts.push_back(protocol::ContentPart{
                            protocol::ContentPart::Kind::Text, std::string(t), 0});
                    } else if (pt == "input_audio") {
                        const auto a = part.find("audio").try_string().value_or("");
                        if (!a.empty()) {
                            std::string uri = a.starts_with("data:")
                                                  ? std::string(a)
                                                  : ("data:audio/wav;base64," + std::string(a));
                            const std::size_t idx = cm.media.size();
                            cm.media.push_back(protocol::MediaRef{"audio", std::move(uri)});
                            cm.parts.push_back(protocol::ContentPart{
                                protocol::ContentPart::Kind::Media, {}, idx});
                        }
                    } else if (pt == "input_image") {
                        const auto u = part.find("image_url").try_string().value_or("");
                        if (!u.empty()) {
                            const std::size_t idx = cm.media.size();
                            cm.media.push_back(protocol::MediaRef{"image", std::string(u)});
                            cm.parts.push_back(protocol::ContentPart{
                                protocol::ContentPart::Kind::Media, {}, idx});
                        }
                    }
                }
            }
            // Attach any pending live camera frames to user turns
            if (cm.role == "user") {
                std::lock_guard lk(mu_);
                for (auto& f : pending_video_frames_) {
                    const std::size_t idx = cm.media.size();
                    cm.media.push_back(protocol::MediaRef{"image", std::move(f)});
                    cm.parts.push_back(
                        protocol::ContentPart{protocol::ContentPart::Kind::Media, {}, idx});
                }
                pending_video_frames_.clear();
            }
        }

        {
            std::lock_guard lk(mu_);
            history_.push_back(ConversationEntry{item_id, std::move(cm)});
        }

        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("conversation.item.created");
        w.key("item");
        w.begin_obj();
        w.key("id"); w.val_str(item_id);
        w.key("type"); w.val_str(itype);
        w.end_obj();
        w.end_obj();
        send_json(std::move(ev));
    }

    void handle_item_delete(std::string_view id) {
        if (id.empty()) return;
        {
            std::lock_guard lk(mu_);
            std::erase_if(history_, [&](const auto& e) { return e.id == id; });
        }
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("conversation.item.deleted");
        w.key("item_id"); w.val_str(id);
        w.end_obj();
        send_json(std::move(ev));
    }

    void handle_item_truncate(Val root) {
        const auto id = root.find("item_id").try_string().value_or("");
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("conversation.item.truncated");
        w.key("item_id"); w.val_str(id);
        w.end_obj();
        send_json(std::move(ev));
    }

    void cancel_active_response(bool emit_done) {
        std::shared_ptr<ActiveResponseState> resp;
        {
            std::lock_guard lk(mu_);
            resp = std::move(active_resp_);
            active_gen_id_.fetch_add(1U, std::memory_order_acq_rel);
        }
        if (!resp) return;
        resp->cancelled.store(true, std::memory_order_release);
        if (resp->eng_req_id != 0U) { host_.cancel_request_id(resp->eng_req_id); }
        {
            std::lock_guard lk(resp->tts_mu);
            resp->tts_queue.clear();
            if (resp->tts_session) { resp->tts_session->reset_turn(); }
        }
        if (emit_done) { emit_response_done(*resp, "cancelled"); }
    }

    void emit_response_done(const ActiveResponseState& st, std::string_view status) {
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("response.done");
        w.key("response");
        w.begin_obj();
        w.key("id"); w.val_str(st.response_id);
        w.key("object"); w.val_str("realtime.response");
        w.key("status"); w.val_str(status);
        w.key("output");
        w.begin_arr();
        if (!st.final_transcript.empty() || st.final_tool_calls.empty()) {
            w.begin_obj();
            w.key("id"); w.val_str(st.item_id);
            w.key("type"); w.val_str("message");
            w.key("role"); w.val_str("assistant");
            w.key("status"); w.val_str(status);
            w.key("content");
            w.begin_arr();
            w.begin_obj();
            w.key("type"); w.val_str(st.want_audio ? "audio" : "text");
            w.key(st.want_audio ? "transcript" : "text");
            w.val_str(st.final_transcript);
            w.end_obj();
            w.end_arr();
            w.end_obj();
        }
        for (const auto& tc : st.final_tool_calls) {
            w.begin_obj();
            w.key("id"); w.val_str(next_id("item_"));
            w.key("type"); w.val_str("function_call");
            w.key("status"); w.val_str("completed");
            w.key("call_id"); w.val_str(tc.id);
            w.key("name"); w.val_str(tc.name);
            w.key("arguments"); w.val_str(tc.arguments_json);
            w.end_obj();
        }
        w.end_arr();
        w.end_obj();
        w.end_obj();
        send_json(std::move(ev));
    }

    void handle_response_create(Val overrides) {
        // Cancel any previously active response cleanly before starting the new one.
        cancel_active_response(/*emit_done=*/true);

        protocol::CanonicalRequest creq{};
        creq.api    = protocol::ApiFormat::OpenAiChat;
        creq.model  = host_.config().model_id;
        creq.stream = true;

        std::string resp_id = next_id("resp_");
        std::string item_id = next_id("item_");
        auto st             = std::make_shared<ActiveResponseState>();
        st->response_id     = resp_id;
        st->item_id         = item_id;

        {
            std::lock_guard lk(mu_);
            if (!instructions_.empty()) {
                protocol::ChatMessage sys{};
                sys.role    = "system";
                sys.content = instructions_;
                sys.parts.push_back(
                    protocol::ContentPart{protocol::ContentPart::Kind::Text, instructions_, 0});
                creq.messages.push_back(std::move(sys));
            }
            for (const auto& entry : history_) { creq.messages.push_back(entry.msg); }
            if (creq.messages.empty()) {
                send_json(make_error_event("invalid_request_error", "empty_conversation",
                                           "no conversation items to generate a response from"));
                return;
            }
            creq.tools                 = tools_;
            creq.sampling.temperature  = temperature_;
            creq.sampling.max_tokens   = max_output_tokens_;
            creq.enable_thinking       = false;
            creq.audio_output.enabled  = audio_output_enabled_;
            creq.audio_output.voice    = voice_;
            creq.audio_output.format   = "pcm16";
            creq.audio_output.reference_audio_base64 = ref_audio_b64_;
            creq.audio_output.reference_audio_format = ref_audio_fmt_;

            if (overrides.is_object()) {
                if (const Val mods = overrides.find("modalities"); mods.is_array()) {
                    bool wa = false;
                    for (const Val m : mods.array()) {
                        if (m.try_string() == "audio") wa = true;
                    }
                    creq.audio_output.enabled = wa && (host_.config().audio_synthesizer != nullptr);
                }
                if (const auto v = overrides.find("voice").try_string(); v && !v->empty()) {
                    creq.audio_output.voice = std::string(*v);
                }
                if (const auto mt = overrides.find("max_output_tokens").try_u64(); mt && *mt > 0U) {
                    creq.sampling.max_tokens = static_cast<std::uint32_t>(*mt);
                }
                if (const Val t = overrides.find("temperature"); t.is_number()) {
                    creq.sampling.temperature = static_cast<float>(std::clamp(t.as_f64(), 0.0, 2.0));
                }
            }

            st->want_audio    = creq.audio_output.enabled;
            st->voice_req     = creq.audio_output.voice;
            st->ref_audio_b64 = creq.audio_output.reference_audio_base64;
            st->ref_audio_fmt = creq.audio_output.reference_audio_format;
            st->gen_id        = active_gen_id_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
            active_resp_      = st;
        }

        // Emit response.created + output_item.added + content_part.added
        {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("response.created");
            w.key("response");
            w.begin_obj();
            w.key("id"); w.val_str(st->response_id);
            w.key("object"); w.val_str("realtime.response");
            w.key("status"); w.val_str("in_progress");
            w.end_obj();
            w.end_obj();
            send_json(std::move(ev));
        }
        {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("response.output_item.added");
            w.key("response_id"); w.val_str(st->response_id);
            w.key("output_index"); w.val_u64(0);
            w.key("item");
            w.begin_obj();
            w.key("id"); w.val_str(st->item_id);
            w.key("type"); w.val_str("message");
            w.key("role"); w.val_str("assistant");
            w.key("status"); w.val_str("in_progress");
            w.end_obj();
            w.end_obj();
            send_json(std::move(ev));
        }

        // Build output decoder matching creq
        st->decoder = host_.frontend().create_output_decoder(creq, nullptr);
        st->in_tts_region = st->want_audio;

        auto self = shared_from_this();
        const model::RequestId rid = host_.submit_realtime_turn(
            std::move(creq),
            [self, st](const engine::RequestDeltaEvent& ev) {
                self->on_turn_delta(st, ev);
            },
            [self, st](std::string err) {
                if (st->cancelled.load(std::memory_order_acquire)) return;
                self->send_json(make_error_event("server_error", "generation_failed", err));
                self->finish_turn_state(st, "failed");
            });
        st->eng_req_id = rid;
        if (st->cancelled.load(std::memory_order_acquire) && rid != 0U) {
            host_.cancel_request_id(rid);
        }
    }

    void enqueue_tts_job(const std::shared_ptr<ActiveResponseState>& st, bool is_final) {
        if (!st->want_audio || host_.config().audio_synthesizer == nullptr) {
            if (is_final) { finish_turn_state(st, st->finish_status); }
            return;
        }
        ActiveResponseState::TtsJob job{};
        job.tokens          = std::move(st->tts_tokens);
        job.hidden          = std::move(st->tts_hidden_bf16);
        job.transcript_hint = st->decoder->accumulated_content();
        job.is_final        = is_final;
        st->tts_tokens.clear();
        st->tts_hidden_bf16.clear();

        bool launch = false;
        {
            std::lock_guard lk(st->tts_mu);
            st->tts_queue.push_back(std::move(job));
            if (!st->tts_worker_running) {
                st->tts_worker_running = true;
                launch                 = true;
            }
        }
        if (!launch) return;

        auto self = shared_from_this();
        (void)host_.enqueue_work([self, st]() {
            for (;;) {
                ActiveResponseState::TtsJob cur{};
                {
                    std::lock_guard lk(st->tts_mu);
                    if (st->tts_queue.empty() || st->cancelled.load(std::memory_order_acquire) ||
                        self->closed_.load(std::memory_order_acquire)) {
                        st->tts_worker_running = false;
                        return;
                    }
                    cur = std::move(st->tts_queue.front());
                    st->tts_queue.pop_front();
                }

                try {
                    if (!st->tts_session) {
                        model::SpeechStreamOptions sopts{};
                        sopts.voice = self->host_.resolve_or_clone_voice(
                            st->voice_req, st->ref_audio_b64, st->ref_audio_fmt,
                            cur.transcript_hint);
                        st->tts_session =
                            self->host_.config().audio_synthesizer->create_stream(sopts);
                    }
                    auto chunk =
                        st->tts_session->push_text_chunk(cur.tokens, cur.hidden, cur.is_final);
                    if (!chunk.pcm16_bytes.empty() &&
                        !st->cancelled.load(std::memory_order_acquire)) {
                        std::string ev;
                        Writer w(ev);
                        w.begin_obj();
                        w.key("event_id"); w.val_str(next_id("evt_"));
                        w.key("type"); w.val_str("response.audio.delta");
                        w.key("response_id"); w.val_str(st->response_id);
                        w.key("item_id"); w.val_str(st->item_id);
                        w.key("output_index"); w.val_u64(0);
                        w.key("content_index"); w.val_u64(0);
                        w.key("delta"); w.val_str(encode_base64(chunk.pcm16_bytes));
                        w.end_obj();
                        self->send_json(std::move(ev));
                    }
                    if (cur.is_final) {
                        {
                            std::lock_guard lk(st->tts_mu);
                            st->tts_worker_running = false;
                        }
                        if (!st->cancelled.load(std::memory_order_acquire)) {
                            std::string done_ev;
                            Writer w(done_ev);
                            w.begin_obj();
                            w.key("event_id"); w.val_str(next_id("evt_"));
                            w.key("type"); w.val_str("response.audio.done");
                            w.key("response_id"); w.val_str(st->response_id);
                            w.key("item_id"); w.val_str(st->item_id);
                            w.key("output_index"); w.val_u64(0);
                            w.key("content_index"); w.val_u64(0);
                            w.end_obj();
                            self->send_json(std::move(done_ev));
                            self->finish_turn_state(st, st->finish_status);
                        }
                        return;
                    }
                } catch (const std::exception& ex) {
                    {
                        std::lock_guard lk(st->tts_mu);
                        st->tts_queue.clear();
                        st->tts_worker_running = false;
                    }
                    self->send_json(make_error_event("server_error", "tts_error", ex.what()));
                    self->finish_turn_state(st, "failed");
                    return;
                }
            }
        });
    }

    void on_turn_delta(const std::shared_ptr<ActiveResponseState>& st,
                       const engine::RequestDeltaEvent& ev) {
        if (st->cancelled.load(std::memory_order_acquire) ||
            closed_.load(std::memory_order_acquire)) {
            return;
        }
        const auto& cfg = host_.config();

        if (st->want_audio && !ev.input_hidden_bf16.empty()) {
            if (st->in_tts_region && !st->tts_region_done && st->pending_tts_token >= 0 &&
                st->pending_tts_token != cfg.tts_bos_token_id &&
                st->pending_tts_token != cfg.tts_eos_token_id) {
                st->tts_tokens.push_back(st->pending_tts_token);
                st->tts_hidden_bf16.insert(st->tts_hidden_bf16.end(),
                                           ev.input_hidden_bf16.begin(),
                                           ev.input_hidden_bf16.end());
            }
            st->pending_tts_token = -1;
        }

        if (!ev.new_tokens.empty()) {
            auto deltas = st->decoder->feed_tokens(ev.new_tokens);
            if (st->want_audio && !st->tts_region_done) {
                const TokenId tok = ev.new_tokens.back();
                if (cfg.tts_eos_token_id >= 0 && tok == cfg.tts_eos_token_id) {
                    st->tts_region_done   = true;
                    st->in_tts_region     = false;
                    st->pending_tts_token = -1;
                } else if (cfg.tts_bos_token_id >= 0 && tok == cfg.tts_bos_token_id) {
                    st->in_tts_region     = true;
                    st->pending_tts_token = -1;
                } else if (st->in_tts_region) {
                    st->pending_tts_token = tok;
                }
            }
            for (const auto& d : deltas) {
                if (!d.content_delta.empty()) {
                    std::string jev;
                    Writer w(jev);
                    w.begin_obj();
                    w.key("event_id"); w.val_str(next_id("evt_"));
                    w.key("type");
                    w.val_str(st->want_audio ? "response.audio_transcript.delta"
                                             : "response.text.delta");
                    w.key("response_id"); w.val_str(st->response_id);
                    w.key("item_id"); w.val_str(st->item_id);
                    w.key("output_index"); w.val_u64(0);
                    w.key("content_index"); w.val_u64(0);
                    w.key("delta"); w.val_str(d.content_delta);
                    w.end_obj();
                    send_json(std::move(jev));
                }
                if (d.tool_delta.has_value()) {
                    const auto& td = *d.tool_delta;
                    if (!td.arguments_delta.empty()) {
                        std::string jev;
                        Writer w(jev);
                        w.begin_obj();
                        w.key("event_id"); w.val_str(next_id("evt_"));
                        w.key("type"); w.val_str("response.function_call_arguments.delta");
                        w.key("response_id"); w.val_str(st->response_id);
                        w.key("call_id"); w.val_str(td.id);
                        w.key("name"); w.val_str(td.name);
                        w.key("delta"); w.val_str(td.arguments_delta);
                        w.end_obj();
                        send_json(std::move(jev));
                    }
                }
            }
            if (st->want_audio && !ev.finished &&
                (st->tts_tokens.size() >= 8U ||
                 (st->tts_tokens.size() >= 4U &&
                  ends_with_sentence_punct(st->decoder->accumulated_content())))) {
                enqueue_tts_job(st, /*is_final=*/false);
            }
        }

        if (!ev.finished) return;
        st->llm_finished = true;
        (void)st->decoder->finish_for_response(
            ev.finish_reason == engine::FinishReason::Length ||
            ev.finish_reason == engine::FinishReason::Cancelled);
        st->final_transcript = st->decoder->accumulated_content();
        st->final_tool_calls = st->decoder->completed_tool_calls();
        st->finish_status =
            (ev.finish_reason == engine::FinishReason::Error)       ? "failed"
            : (ev.finish_reason == engine::FinishReason::Cancelled) ? "cancelled"
            : (ev.finish_reason == engine::FinishReason::Length)    ? "incomplete"
                                                                    : "completed";

        // Emit transcript done event immediately
        {
            std::string jev;
            Writer w(jev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type");
            w.val_str(st->want_audio ? "response.audio_transcript.done" : "response.text.done");
            w.key("response_id"); w.val_str(st->response_id);
            w.key("item_id"); w.val_str(st->item_id);
            w.key("output_index"); w.val_u64(0);
            w.key("content_index"); w.val_u64(0);
            w.key(st->want_audio ? "transcript" : "text");
            w.val_str(st->final_transcript);
            w.end_obj();
            send_json(std::move(jev));
        }
        for (const auto& tc : st->final_tool_calls) {
            std::string jev;
            Writer w(jev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("response.function_call_arguments.done");
            w.key("response_id"); w.val_str(st->response_id);
            w.key("call_id"); w.val_str(tc.id);
            w.key("name"); w.val_str(tc.name);
            w.key("arguments"); w.val_str(tc.arguments_json);
            w.end_obj();
            send_json(std::move(jev));
        }

        // Persist assistant turn to multi-turn history
        {
            protocol::ChatMessage am{};
            am.role       = "assistant";
            am.content    = st->final_transcript;
            am.tool_calls = st->final_tool_calls;
            if (!am.content.empty()) {
                am.parts.push_back(
                    protocol::ContentPart{protocol::ContentPart::Kind::Text, am.content, 0});
            }
            std::lock_guard lk(mu_);
            history_.push_back(ConversationEntry{st->item_id, std::move(am)});
        }

        if (st->want_audio && host_.config().audio_synthesizer != nullptr &&
            st->finish_status != "failed" && st->finish_status != "cancelled") {
            bool has_tts = !st->tts_tokens.empty();
            {
                std::lock_guard lk(st->tts_mu);
                has_tts = has_tts || (st->tts_session != nullptr) || !st->tts_queue.empty();
            }
            if (has_tts) {
                enqueue_tts_job(st, /*is_final=*/true);
                return;
            }
        }
        finish_turn_state(st, st->finish_status);
    }

    void finish_turn_state(const std::shared_ptr<ActiveResponseState>& st,
                           std::string_view status) {
        {
            std::lock_guard lk(mu_);
            if (active_resp_.get() == st.get()) { active_resp_.reset(); }
        }
        if (st->cancelled.load(std::memory_order_acquire) ||
            closed_.load(std::memory_order_acquire)) {
            return;
        }
        emit_response_done(*st, status);
    }

    RealtimeHost& host_;
    std::shared_ptr<net::WebSocketSession> ws_;
    std::string session_id_;
    std::atomic<bool> closed_{false};
    std::atomic<std::uint64_t> active_gen_id_{0};

    std::mutex mu_;
    std::string instructions_;
    std::string voice_ = "auto";
    std::string ref_audio_b64_;
    std::string ref_audio_fmt_ = "wav";
    bool audio_output_enabled_ = false;
    std::uint32_t input_sample_rate_ = 16000U;
    float temperature_               = 0.7F;
    std::uint32_t max_output_tokens_ = 512U;
    std::vector<protocol::ToolDefinition> tools_;

    // Server VAD state
    bool vad_enabled_                    = true;
    float vad_threshold_                 = 0.015F;
    std::uint32_t vad_prefix_padding_ms_ = 300U;
    std::uint32_t vad_silence_duration_ms_ = 600U;
    bool vad_in_speech_                  = false;
    std::uint32_t vad_silence_ms_        = 0;
    std::vector<std::uint8_t> vad_prefix_buf_;
    std::vector<std::uint8_t> audio_buf_;
    std::deque<std::string> pending_video_frames_;

    std::vector<ConversationEntry> history_;
    std::shared_ptr<ActiveResponseState> active_resp_;
};

// =================================================================================================
// Protocol B: Native MiniCPM-o 5.5 Full-Duplex Omni-Agent (WS /v1/duplex)
// =================================================================================================

class MiniCpmDuplexSession final : public std::enable_shared_from_this<MiniCpmDuplexSession> {
public:
    MiniCpmDuplexSession(RealtimeHost& host, std::shared_ptr<net::WebSocketSession> ws)
        : host_(host), ws_(std::move(ws)), session_id_(next_id("dup_")) {
        if (host_.config().audio_synthesizer != nullptr) {
            voice_ = host_.config().audio_synthesizer->default_voice();
        }
        reset_timeline_locked({}, {});
    }

    void start() {
        auto self = shared_from_this();
        ws_->set_callbacks(
            [self](net::WsMessage msg) { self->on_ws_message(std::move(msg)); },
            [self](std::string) { self->on_ws_close(); });
        ws_->start();
        send_ready("duplex.connected");
    }

private:
    struct ActiveUnit {
        std::uint64_t unit_index = 0;
        std::uint64_t started_ms = 0;
        model::RequestId eng_req_id = 0;
        bool force_listen       = false;
        bool step0_seen         = false;
        bool is_listen          = false;
        bool end_of_turn        = false;
        float p_speak           = -1.0F;
        TokenId pending_tts_tok = -1;
        std::vector<TokenId> raw_emitted_tokens;
        std::vector<TokenId> spoken_tokens;
        std::vector<std::uint16_t> spoken_hidden_bf16;
        std::atomic<bool> cancelled{false};
    };

    void send_json(std::string payload) {
        if (ws_ && ws_->alive()) { (void)ws_->send_text(std::move(payload)); }
    }

    void send_ready(std::string_view type) {
        const auto& dt = host_.config().duplex_tokens;
        std::string out;
        {
            std::lock_guard lk(mu_);
            Writer w(out);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str(type);
            w.key("session_id"); w.val_str(session_id_);
            w.key("model"); w.val_str(host_.config().model_id);
            w.key("duplex_native_tokens"); w.val_bool(dt.available());
            w.key("slot_protocol"); w.val_bool(dt.ai_spoken_slot_start >= 0);
            w.key("generate_audio"); w.val_bool(generate_audio_ && host_.config().audio_synthesizer != nullptr);
            w.key("voice"); w.val_str(voice_);
            w.key("speak_threshold"); w.val_f64(speak_threshold_);
            w.key("unit_count"); w.val_u64(unit_counter_);
            w.end_obj();
        }
        send_json(std::move(out));
    }

    void reset_timeline_locked(std::string system_prompt,
                               std::vector<protocol::ToolDefinition> tools) {
        static constexpr std::string_view kDefaultDuplexSystem =
            "You are operating in duplex Agent mode. The timeline is organized into units of "
            "approximately one second. In the user_video_slot, you receive one frame of the "
            "user's video for the current unit. In the user_audio_slot, you receive the user's "
            "speech for the current unit. When you need to speak, make a speak decision in the "
            "ai_spoken_slot and generate the text to be spoken during the current unit; "
            "otherwise, make a listen decision. In the input_event_slot, you receive tool results "
            "or other independent event information.";
        system_prompt_ =
            system_prompt.empty() ? std::string(kDefaultDuplexSystem) : std::move(system_prompt);
        tools_         = std::move(tools);

        prompt_text_.clear();
        media_refs_.clear();
        placeholders_.clear();
        semantic_byte_boundaries_.clear();
        unit_counter_       = 0;
        current_turn_ended_ = true;
        turn_interrupted_   = false;
        if (tts_session_) { tts_session_->reset_turn(); }

        prompt_text_.append("<|im_start|>system\n");
        if (!tools_.empty()) {
            prompt_text_.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for (const auto& t : tools_) {
                prompt_text_.append("\n{\"type\":\"function\",\"function\":{\"name\":\"");
                prompt_text_.append(t.name);
                prompt_text_.append("\"");
                if (!t.description.empty()) {
                    prompt_text_.append(",\"description\":");
                    std::string q;
                    Writer w(q);
                    w.val_str(t.description);
                    prompt_text_.append(q);
                }
                if (!t.parameters_json.empty()) {
                    prompt_text_.append(",\"parameters\":");
                    prompt_text_.append(t.parameters_json);
                }
                prompt_text_.append("}}");
            }
            prompt_text_.append("\n</tools>\n\nIf you call a function, reply with <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>\n\n");
        }
        prompt_text_.append(system_prompt_);
        prompt_text_.append("<|im_end|>");
        semantic_byte_boundaries_.push_back(prompt_text_.size());
    }

    void on_ws_close() {
        closed_.store(true, std::memory_order_release);
        cancel_active_unit(/*emit_event=*/false);
    }

    void cancel_active_unit(bool emit_event) {
        std::shared_ptr<ActiveUnit> u;
        {
            std::lock_guard lk(mu_);
            u = std::move(active_unit_);
            turn_interrupted_   = true;
            current_turn_ended_ = true;
            if (tts_session_) { tts_session_->reset_turn(); }
        }
        if (u) {
            u->cancelled.store(true, std::memory_order_release);
            if (u->eng_req_id != 0U) { host_.cancel_request_id(u->eng_req_id); }
        }
        if (emit_event) {
            std::string ev;
            Writer w(ev);
            w.begin_obj();
            w.key("event_id"); w.val_str(next_id("evt_"));
            w.key("type"); w.val_str("duplex.interrupted");
            w.key("session_id"); w.val_str(session_id_);
            w.end_obj();
            send_json(std::move(ev));
        }
    }

    void on_ws_message(net::WsMessage msg) {
        if (closed_.load(std::memory_order_acquire)) return;
        if (msg.opcode != net::WsOpcode::Text) return;
        try {
            const Doc doc = Doc::parse(msg.data);
            if (!doc.root().is_object()) {
                send_json(make_error_event("invalid_request_error", "invalid_json",
                                           "duplex message must be a JSON object"));
                return;
            }
            const Val root  = doc.root();
            const auto type = root.find("type").try_string();
            if (!type || type->empty()) {
                send_json(make_error_event("invalid_request_error", "missing_type",
                                           "duplex message requires 'type'"));
                return;
            }
            if (*type == "duplex.prepare" || *type == "duplex.reset") {
                handle_prepare(root);
            } else if (*type == "duplex.unit") {
                handle_unit(root);
            } else if (*type == "duplex.tool_result") {
                handle_tool_result(root);
            } else if (*type == "duplex.interrupt") {
                cancel_active_unit(/*emit_event=*/true);
            } else {
                send_json(make_error_event("invalid_request_error", "unknown_event",
                                           "unsupported duplex event: " + std::string(*type)));
            }
        } catch (const std::exception& ex) {
            send_json(make_error_event("invalid_request_error", "parse_error", ex.what()));
        }
    }

    void handle_prepare(Val root) {
        cancel_active_unit(/*emit_event=*/false);
        {
            std::lock_guard lk(mu_);
            if (const auto v = root.find("voice").try_string(); v && !v->empty()) {
                voice_ = std::string(*v);
            }
            if (const Val ref = root.find("reference_audio"); ref.valid() && !ref.is_null()) {
                if (ref.is_string()) {
                    ref_audio_b64_ = std::string(ref.as_string());
                } else if (ref.is_object()) {
                    ref_audio_b64_ = std::string(ref.find("data").try_string().value_or(""));
                    ref_audio_fmt_ = std::string(ref.find("format").try_string().value_or("wav"));
                }
            }
            if (const auto ga = root.find("generate_audio").try_bool()) {
                generate_audio_ = *ga;
            }
            if (const auto fl = root.find("force_listen_count").try_u64()) {
                force_listen_count_ = static_cast<std::uint32_t>(*fl);
            }
            if (const auto mnt = root.find("max_new_speak_tokens_per_chunk").try_u64();
                mnt && *mnt > 0U) {
                max_speak_tokens_per_unit_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(*mnt, 128U));
            }
            if (const Val st = root.find("speak_threshold"); st.is_number()) {
                speak_threshold_ = static_cast<float>(std::clamp(st.as_f64(), 0.0, 1.0));
            }
            if (const Val lm = root.find("ls_decision_mode"); lm.is_string()) {
                binary_ls_mode_ = (lm.as_string() == "binary");
            }
            if (const Val t = root.find("temperature"); t.is_number()) {
                temperature_ = static_cast<float>(std::clamp(t.as_f64(), 0.0, 2.0));
            }
            if (const auto sr = root.find("sample_rate").try_u64(); sr && *sr >= 8000U) {
                input_sample_rate_ = static_cast<std::uint32_t>(*sr);
            }
            const auto sys = std::string(root.find("system_prompt").try_string().value_or(system_prompt_));
            auto tools     = root.find("tools").is_array() ? parse_realtime_tools(root.find("tools")) : tools_;
            tts_session_.reset();
            reset_timeline_locked(sys, std::move(tools));
        }
        send_ready("duplex.ready");
    }

    void handle_tool_result(Val root) {
        const auto call_id = root.find("call_id").try_string().value_or("");
        const auto output  = root.find("output").try_string().value_or("");
        {
            std::lock_guard lk(mu_);
            prompt_text_.append("<input_event_slot><tool_response>\n");
            if (!call_id.empty()) {
                prompt_text_.append("call_id=");
                prompt_text_.append(call_id);
                prompt_text_.append("\n");
            }
            prompt_text_.append(output);
            prompt_text_.append("\n</tool_response></input_event_slot>");
            semantic_byte_boundaries_.push_back(prompt_text_.size());
        }
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("duplex.tool_result_ack");
        w.key("call_id"); w.val_str(call_id);
        w.end_obj();
        send_json(std::move(ev));
    }

    void handle_unit(Val root) {
        const auto& dt = host_.config().duplex_tokens;
        if (!dt.available()) {
            send_json(make_error_event("invalid_request_error", "duplex_unsupported",
                                       "loaded model tokenizer does not expose MiniCPM-o duplex tokens"));
            return;
        }
        const bool slot_proto = (dt.ai_spoken_slot_start >= 0 && dt.user_audio_slot_start >= 0);

        frontend::PreparedPrompt prepared{};
        auto unit        = std::make_shared<ActiveUnit>();
        unit->started_ms = steady_ms();
        model::SamplingConfig samp{};
        std::uint32_t max_out = 20U;
        bool cap_hidden       = false;

        {
            std::lock_guard lk(mu_);
            if (active_unit_ != nullptr) {
                send_json(make_error_event("invalid_request_error", "unit_in_flight",
                                           "previous duplex.unit is still running; await result or send duplex.interrupt"));
                return;
            }
            unit->unit_index = unit_counter_++;
            unit->force_listen =
                root.find("force_listen").try_bool().value_or(false) ||
                (unit->unit_index < force_listen_count_);

            // Append new 1-second unit prefix to session timeline
            prompt_text_.append("<unit>");

            if (const auto img_b64 = root.find("image_b64").try_string(); img_b64 && !img_b64->empty()) {
                const auto mime = root.find("image_mime").try_string().value_or("image/jpeg");
                std::string uri = img_b64->starts_with("data:")
                                      ? std::string(*img_b64)
                                      : ("data:" + std::string(mime) + ";base64," + std::string(*img_b64));
                if (slot_proto) prompt_text_.append("<user_video_slot>");
                const std::size_t mb = prompt_text_.size();
                prompt_text_.append("(<image>./</image>)");
                const std::size_t me = prompt_text_.size();
                const std::size_t midx = media_refs_.size();
                media_refs_.push_back(protocol::MediaRef{"image", std::move(uri)});
                placeholders_.push_back(MediaPlaceholder{mb, me, midx, false, false});
                if (slot_proto) prompt_text_.append("</user_video_slot>");
            }

            std::string audio_uri;
            if (const auto wav_b64 = root.find("audio_wav_b64").try_string(); wav_b64 && !wav_b64->empty()) {
                audio_uri = wav_b64->starts_with("data:")
                                ? std::string(*wav_b64)
                                : ("data:audio/wav;base64," + std::string(*wav_b64));
            } else if (const auto pcm_b64 = root.find("audio_pcm16_b64").try_string();
                       pcm_b64 && !pcm_b64->empty()) {
                const auto pcm = decode_base64(*pcm_b64);
                if (!pcm.empty()) {
                    const auto wav = wrap_pcm16_as_wav(pcm, input_sample_rate_);
                    audio_uri      = "data:audio/wav;base64," + encode_base64(wav);
                }
            }
            if (!audio_uri.empty()) {
                if (slot_proto) prompt_text_.append("<user_audio_slot>");
                const std::size_t mb = prompt_text_.size();
                prompt_text_.append("(<audio>./</audio>)");
                const std::size_t me = prompt_text_.size();
                const std::size_t midx = media_refs_.size();
                media_refs_.push_back(protocol::MediaRef{"audio", std::move(audio_uri)});
                placeholders_.push_back(MediaPlaceholder{mb, me, midx, false, true});
                if (slot_proto) prompt_text_.append("</user_audio_slot>");
            }

            if (const auto txt = root.find("text").try_string(); txt && !txt->empty()) {
                prompt_text_.append(*txt);
            }
            if (slot_proto) prompt_text_.append("<ai_spoken_slot>");

            prepared.rendered_prompt          = prompt_text_;
            prepared.media_refs               = media_refs_;
            prepared.media_placeholders       = placeholders_;
            prepared.semantic_byte_boundaries = semantic_byte_boundaries_;
            // Anchor every completed unit boundary as SharedAnchor so Radix Prefix Cache + GDN
            // checkpoints persist across the entire real-time duplex timeline!
            prepared.semantic_boundary_roles.assign(semantic_byte_boundaries_.size(), "system");
            prepared.tokenized = false;

            samp.temperature        = temperature_;
            samp.top_p              = 0.8F;
            samp.top_k              = 100;
            samp.repetition_penalty = 1.05F;
            samp.return_logprobs    = true;
            samp.top_logprobs       = 20U;
            max_out                 = unit->force_listen ? 1U : max_speak_tokens_per_unit_;
            cap_hidden              = generate_audio_ && (host_.config().audio_synthesizer != nullptr);
            active_unit_            = unit;
        }

        auto self = shared_from_this();
        const model::RequestId rid = host_.submit_duplex_unit(
            std::move(prepared), samp, max_out, cap_hidden,
            [self, unit](const engine::RequestDeltaEvent& ev) { self->on_unit_delta(unit, ev); },
            [self, unit](std::string err) {
                {
                    std::lock_guard lk(self->mu_);
                    if (self->active_unit_.get() == unit.get()) { self->active_unit_.reset(); }
                }
                if (!unit->cancelled.load(std::memory_order_acquire)) {
                    self->send_json(make_error_event("server_error", "duplex_unit_error", err));
                }
            });
        unit->eng_req_id = rid;
        if (unit->cancelled.load(std::memory_order_acquire) && rid != 0U) {
            host_.cancel_request_id(rid);
        }
    }

    void on_unit_delta(const std::shared_ptr<ActiveUnit>& unit,
                       const engine::RequestDeltaEvent& ev) {
        if (unit->cancelled.load(std::memory_order_acquire) ||
            closed_.load(std::memory_order_acquire)) {
            return;
        }
        const auto& dt = host_.config().duplex_tokens;

        // 1. Capture hidden state of previous spoken token BEFORE processing ev.new_tokens.
        if (!ev.input_hidden_bf16.empty() && unit->pending_tts_tok >= 0 && !unit->is_listen) {
            unit->spoken_tokens.push_back(unit->pending_tts_tok);
            unit->spoken_hidden_bf16.insert(unit->spoken_hidden_bf16.end(),
                                            ev.input_hidden_bf16.begin(),
                                            ev.input_hidden_bf16.end());
            unit->pending_tts_tok = -1;
        }

        if (!ev.new_tokens.empty()) {
            const TokenId tok = ev.new_tokens.back();
            if (!unit->step0_seen) {
                unit->step0_seen = true;
                // Extract exact P(speak) vs P(listen) from top_logprobs at step 0 if available.
                float lp_listen = -std::numeric_limits<float>::infinity();
                float lp_speak  = -std::numeric_limits<float>::infinity();
                if (!ev.token_logprobs.empty()) {
                    const auto& tlp = ev.token_logprobs.front();
                    if (tlp.token_id == dt.listen_token_id) lp_listen = tlp.logprob;
                    if (tlp.token_id == dt.speak_token_id) lp_speak = tlp.logprob;
                    for (const auto& [tid, lp] : tlp.top_logprobs) {
                        if (tid == dt.listen_token_id) lp_listen = lp;
                        if (tid == dt.speak_token_id) lp_speak = lp;
                    }
                }
                if (std::isfinite(lp_listen) && std::isfinite(lp_speak)) {
                    const float m = std::max(lp_listen, lp_speak);
                    const double ps = std::exp(static_cast<double>(lp_speak - m));
                    const double pl = std::exp(static_cast<double>(lp_listen - m));
                    unit->p_speak   = static_cast<float>(ps / (ps + pl));
                }

                bool can_listen = false;
                bool bin_mode   = false;
                float thresh    = 0.5F;
                {
                    std::lock_guard lk(mu_);
                    can_listen = current_turn_ended_ || turn_interrupted_;
                    bin_mode   = binary_ls_mode_;
                    thresh     = speak_threshold_;
                }

                bool decide_listen = false;
                if (unit->force_listen) {
                    decide_listen = true;
                } else if (bin_mode && unit->p_speak >= 0.0F && can_listen) {
                    decide_listen = (unit->p_speak <= thresh);
                } else if (tok == dt.listen_token_id && can_listen) {
                    decide_listen = true;
                }

                if (decide_listen) {
                    unit->is_listen = true;
                    unit->raw_emitted_tokens.push_back(dt.listen_token_id);
                    if (!ev.finished && unit->eng_req_id != 0U) {
                        host_.cancel_request_id(unit->eng_req_id);
                    }
                } else {
                    unit->is_listen = false;
                    unit->raw_emitted_tokens.push_back(tok);
                    if (tok != dt.speak_token_id && tok != dt.listen_token_id &&
                        tok != host_.config().tts_bos_token_id &&
                        tok != dt.chunk_eos_token_id && tok != dt.chunk_tts_eos_token_id &&
                        tok != dt.turn_eos_token_id) {
                        unit->pending_tts_tok = tok;
                    }
                    if (tok == dt.chunk_eos_token_id || tok == dt.chunk_tts_eos_token_id ||
                        tok == dt.turn_eos_token_id) {
                        if (tok == dt.turn_eos_token_id) { unit->end_of_turn = true; }
                        if (!ev.finished && unit->eng_req_id != 0U) {
                            host_.cancel_request_id(unit->eng_req_id);
                        }
                    }
                }
            } else if (!unit->is_listen) {
                if (tok == dt.ai_spoken_slot_end || tok == dt.unit_end) {
                    if (!ev.finished && unit->eng_req_id != 0U) {
                        host_.cancel_request_id(unit->eng_req_id);
                    }
                } else if (tok == dt.listen_token_id || tok == dt.chunk_eos_token_id ||
                           tok == dt.chunk_tts_eos_token_id) {
                    unit->raw_emitted_tokens.push_back(tok);
                    if (!ev.finished && unit->eng_req_id != 0U) {
                        host_.cancel_request_id(unit->eng_req_id);
                    }
                } else if (tok == dt.turn_eos_token_id) {
                    unit->raw_emitted_tokens.push_back(tok);
                    unit->end_of_turn = true;
                    if (!ev.finished && unit->eng_req_id != 0U) {
                        host_.cancel_request_id(unit->eng_req_id);
                    }
                } else {
                    unit->raw_emitted_tokens.push_back(tok);
                    if (tok != dt.speak_token_id && tok != host_.config().tts_bos_token_id &&
                        tok != host_.config().tts_eos_token_id) {
                        unit->pending_tts_tok = tok;
                    }
                }
            }
        }

        if (!ev.finished) return;

        // Decode visible text & close unit cleanly in timeline
        std::string unit_text;
        std::string raw_unit_str;
        const bool slot_proto = (dt.ai_spoken_slot_end >= 0);
        for (const TokenId tid : unit->raw_emitted_tokens) {
            const std::string bytes = host_.frontend().decode_token_bytes(tid);
            raw_unit_str.append(bytes);
            if (tid != dt.listen_token_id && tid != dt.speak_token_id &&
                tid != dt.chunk_eos_token_id && tid != dt.chunk_tts_eos_token_id &&
                tid != dt.turn_eos_token_id && tid != host_.config().tts_bos_token_id &&
                tid != host_.config().tts_eos_token_id) {
                unit_text.append(bytes);
            }
        }

        bool want_tts = false;
        std::string voice_req, ref_b64, ref_fmt;
        {
            std::lock_guard lk(mu_);
            if (!unit->is_listen) {
                current_turn_ended_ = unit->end_of_turn;
                turn_interrupted_   = false;
            }
            prompt_text_.append(raw_unit_str);
            if (slot_proto) prompt_text_.append("</ai_spoken_slot>");
            prompt_text_.append("</unit>");
            semantic_byte_boundaries_.push_back(prompt_text_.size());
            want_tts  = !unit->is_listen && generate_audio_ &&
                        (host_.config().audio_synthesizer != nullptr) &&
                        (!unit->spoken_tokens.empty() || unit->end_of_turn);
            voice_req = voice_;
            ref_b64   = ref_audio_b64_;
            ref_fmt   = ref_audio_fmt_;
        }

        if (!want_tts) {
            {
                std::lock_guard lk(mu_);
                if (active_unit_.get() == unit.get()) { active_unit_.reset(); }
            }
            emit_unit_result(*unit, unit_text, {});
            return;
        }

        auto self = shared_from_this();
        (void)host_.enqueue_work([self, unit, unit_text = std::move(unit_text),
                                  voice_req = std::move(voice_req), ref_b64 = std::move(ref_b64),
                                  ref_fmt = std::move(ref_fmt)]() mutable {
            std::vector<std::uint8_t> pcm16;
            try {
                std::unique_ptr<model::SpeechSynthesisSession> local_sess;
                {
                    std::lock_guard lk(self->mu_);
                    local_sess = std::move(self->tts_session_);
                }
                if (!local_sess) {
                    model::SpeechStreamOptions sopts{};
                    sopts.voice =
                        self->host_.resolve_or_clone_voice(voice_req, ref_b64, ref_fmt, unit_text);
                    sopts.max_codes_per_chunk   = 26U;
                    sopts.first_flush_min_codes = 10U;
                    local_sess = self->host_.config().audio_synthesizer->create_stream(sopts);
                }
                if (!unit->cancelled.load(std::memory_order_acquire)) {
                    auto out = local_sess->push_text_chunk(
                        unit->spoken_tokens, unit->spoken_hidden_bf16, unit->end_of_turn);
                    pcm16 = std::move(out.pcm16_bytes);
                }
                {
                    std::lock_guard lk(self->mu_);
                    if (!self->turn_interrupted_) { self->tts_session_ = std::move(local_sess); }
                    if (self->active_unit_.get() == unit.get()) { self->active_unit_.reset(); }
                }
                if (!unit->cancelled.load(std::memory_order_acquire)) {
                    self->emit_unit_result(*unit, unit_text, pcm16);
                }
            } catch (const std::exception& ex) {
                {
                    std::lock_guard lk(self->mu_);
                    if (self->active_unit_.get() == unit.get()) { self->active_unit_.reset(); }
                }
                self->send_json(make_error_event("server_error", "duplex_tts_error", ex.what()));
            }
        });
    }

    void emit_unit_result(const ActiveUnit& unit, std::string_view text,
                          std::span<const std::uint8_t> pcm16) {
        const std::uint64_t elapsed_ms = steady_ms() >= unit.started_ms
                                             ? (steady_ms() - unit.started_ms)
                                             : 0ULL;
        std::string ev;
        Writer w(ev);
        w.begin_obj();
        w.key("event_id"); w.val_str(next_id("evt_"));
        w.key("type"); w.val_str("duplex.unit_result");
        w.key("session_id"); w.val_str(session_id_);
        w.key("unit_index"); w.val_u64(unit.unit_index);
        w.key("action"); w.val_str(unit.is_listen ? "listen" : "speak");
        w.key("text"); w.val_str(text);
        w.key("end_of_turn"); w.val_bool(unit.end_of_turn);
        if (unit.p_speak >= 0.0F) {
            w.key("p_speak");
            w.val_f64(unit.p_speak);
        }
        w.key("sample_rate"); w.val_u64(24000U);
        w.key("audio_pcm16_b64");
        w.val_str(pcm16.empty() ? std::string{} : encode_base64(pcm16));
        w.key("latency_ms"); w.val_u64(elapsed_ms);
        w.end_obj();
        send_json(std::move(ev));
    }

    RealtimeHost& host_;
    std::shared_ptr<net::WebSocketSession> ws_;
    std::string session_id_;
    std::atomic<bool> closed_{false};

    std::mutex mu_;
    std::string system_prompt_;
    std::vector<protocol::ToolDefinition> tools_;
    std::string voice_ = "auto";
    std::string ref_audio_b64_;
    std::string ref_audio_fmt_             = "wav";
    bool generate_audio_                   = true;
    std::uint32_t input_sample_rate_       = 16000U;
    std::uint32_t force_listen_count_      = 0U;
    std::uint32_t max_speak_tokens_per_unit_ = 20U;
    float speak_threshold_                 = 0.5F;
    bool binary_ls_mode_                   = true;
    float temperature_                     = 0.7F;

    std::string prompt_text_;
    std::vector<protocol::MediaRef> media_refs_;
    std::vector<MediaPlaceholder> placeholders_;
    std::vector<std::size_t> semantic_byte_boundaries_;
    std::uint64_t unit_counter_ = 0;
    bool current_turn_ended_    = true;
    bool turn_interrupted_      = false;

    std::shared_ptr<ActiveUnit> active_unit_;
    std::unique_ptr<model::SpeechSynthesisSession> tts_session_;
};

} // namespace

void attach_openai_realtime_session(RealtimeHost& host, net::HttpRequest,
                                    std::shared_ptr<net::WebSocketSession> ws) {
    auto sess = std::make_shared<OpenAiRealtimeSession>(host, std::move(ws));
    sess->start();
}

void attach_minicpm_duplex_session(RealtimeHost& host, net::HttpRequest,
                                   std::shared_ptr<net::WebSocketSession> ws) {
    auto sess = std::make_shared<MiniCpmDuplexSession>(host, std::move(ws));
    sess->start();
}

} // namespace ninfer::serve::detail
