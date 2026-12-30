#pragma once

#include "ninfer/serve/server.h"

#include <filesystem>
#include <functional>
#include <span>
#include <string_view>

namespace ninfer::runtime {

// Attempts to locate token2wav_causal_vocoder ONNX assets (speech_tokenizer_v2_25hz.onnx +
// campplus.onnx) and dynamically load libonnxruntime.so at runtime (zero compile/link dependency).
// Returns an empty hook if assets or libonnxruntime are unavailable (server still boots normally;
// pre-extracted voice features via POST /v1/audio/voices remain supported).
[[nodiscard]] std::function<serve::VoiceCloneFeatures(std::span<const std::uint8_t>,
                                                      std::string_view)>
build_voice_extract_hook(const std::filesystem::path& assets_dir);

// Auto-discovers a voice assets directory containing speech_tokenizer_v2_25hz.onnx and
// campplus.onnx near explicit_dir or the artifact path.
[[nodiscard]] std::filesystem::path
resolve_voice_assets_dir(const std::filesystem::path& explicit_dir,
                         const std::filesystem::path& artifact_path);

} // namespace ninfer::runtime
