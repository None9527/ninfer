#include "common/voice_cloner.h"

#include "ninfer/core/log.h"
#include "ninfer/hash.h"
#include "ninfer/media/audio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime {

namespace {

constexpr double kPi = 3.14159265358979323846;

// =================================================================================================
// Pure C++20 Mixed-Radix FFT (supports any N = 2^a * 3^b * 5^c: 400, 512, 1920)
// =================================================================================================

void fft_recursive(std::complex<double>* data, std::complex<double>* scratch, std::size_t n,
                   std::size_t stride) {
    if (n <= 1U) return;
    std::size_t radix = 0U;
    if ((n & 1U) == 0U) {
        radix = 2U;
    } else if (n % 3U == 0U) {
        radix = 3U;
    } else if (n % 5U == 0U) {
        radix = 5U;
    } else {
        // Fallback O(N^2) DFT for any non-{2,3,5} factor (unused for 400/512/1920).
        for (std::size_t k = 0; k < n; ++k) {
            std::complex<double> acc{0.0, 0.0};
            for (std::size_t j = 0; j < n; ++j) {
                const double ang = -2.0 * kPi * static_cast<double>(k * j) / static_cast<double>(n);
                acc += data[j * stride] * std::complex<double>(std::cos(ang), std::sin(ang));
            }
            scratch[k] = acc;
        }
        for (std::size_t k = 0; k < n; ++k) data[k * stride] = scratch[k];
        return;
    }

    const std::size_t m = n / radix;
    for (std::size_t r = 0; r < radix; ++r) {
        fft_recursive(data + r * stride, scratch, m, stride * radix);
    }

    const double base_ang = -2.0 * kPi / static_cast<double>(n);
    if (radix == 2U) {
        for (std::size_t k = 0; k < m; ++k) {
            const auto e = data[(2U * k) * stride];
            const double ang = base_ang * static_cast<double>(k);
            const auto w = std::complex<double>(std::cos(ang), std::sin(ang));
            const auto o = w * data[(2U * k + 1U) * stride];
            scratch[k]     = e + o;
            scratch[k + m] = e - o;
        }
    } else if (radix == 3U) {
        const std::complex<double> w3_1(std::cos(-2.0 * kPi / 3.0), std::sin(-2.0 * kPi / 3.0));
        const std::complex<double> w3_2(std::cos(-4.0 * kPi / 3.0), std::sin(-4.0 * kPi / 3.0));
        for (std::size_t k = 0; k < m; ++k) {
            const double a1 = base_ang * static_cast<double>(k);
            const double a2 = 2.0 * a1;
            const auto x0   = data[(3U * k) * stride];
            const auto x1   = std::complex<double>(std::cos(a1), std::sin(a1)) * data[(3U * k + 1U) * stride];
            const auto x2   = std::complex<double>(std::cos(a2), std::sin(a2)) * data[(3U * k + 2U) * stride];
            scratch[k]          = x0 + x1 + x2;
            scratch[k + m]      = x0 + w3_1 * x1 + w3_2 * x2;
            scratch[k + 2U * m] = x0 + w3_2 * x1 + w3_1 * x2;
        }
    } else {
        // radix == 5
        std::complex<double> w5[5];
        for (int i = 0; i < 5; ++i) {
            const double a = -2.0 * kPi * static_cast<double>(i) / 5.0;
            w5[i]          = std::complex<double>(std::cos(a), std::sin(a));
        }
        for (std::size_t k = 0; k < m; ++k) {
            std::complex<double> x[5];
            x[0] = data[(5U * k) * stride];
            for (std::size_t r = 1; r < 5; ++r) {
                const double a = base_ang * static_cast<double>(r * k);
                x[r] = std::complex<double>(std::cos(a), std::sin(a)) * data[(5U * k + r) * stride];
            }
            for (std::size_t j = 0; j < 5; ++j) {
                std::complex<double> sum = x[0];
                for (std::size_t r = 1; r < 5; ++r) { sum += w5[(j * r) % 5U] * x[r]; }
                scratch[k + j * m] = sum;
            }
        }
    }
    for (std::size_t k = 0; k < n; ++k) data[k * stride] = scratch[k];
}

// =================================================================================================
// Acoustic Feature Extractors (matching tools/convert/minicpm_tts.py)
// =================================================================================================

std::vector<double> reflect_pad_1d(std::span<const float> x, std::size_t pad) {
    const std::size_t n = x.size();
    std::vector<double> out(n + 2U * pad, 0.0);
    if (n == 0U) return out;
    auto reflect_idx = [n](std::int64_t idx) -> std::size_t {
        if (n == 1U) return 0U;
        const std::int64_t period = 2 * static_cast<std::int64_t>(n - 1U);
        idx = idx % period;
        if (idx < 0) idx += period;
        if (idx >= static_cast<std::int64_t>(n)) idx = period - idx;
        return static_cast<std::size_t>(idx);
    };
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::int64_t src = static_cast<std::int64_t>(i) - static_cast<std::int64_t>(pad);
        out[i] = static_cast<double>(x[reflect_idx(src)]);
    }
    return out;
}

std::vector<double> build_slaney_mel_fb(int sr, int n_fft, int n_mels, double fmin, double fmax) {
    constexpr double kFMin      = 0.0;
    constexpr double kFSp       = 200.0 / 3.0;
    constexpr double kMinLogHz  = 1000.0;
    constexpr double kMinLogMel = (kMinLogHz - kFMin) / kFSp;
    const double logstep        = std::log(6.4) / 27.0;

    auto hz_to_mel = [&](double hz) {
        if (hz >= kMinLogHz) { return kMinLogMel + std::log(std::max(hz, 1e-12) / kMinLogHz) / logstep; }
        return (hz - kFMin) / kFSp;
    };
    auto mel_to_hz = [&](double mel) {
        if (mel >= kMinLogMel) { return kMinLogHz * std::exp(logstep * (mel - kMinLogMel)); }
        return kFMin + kFSp * mel;
    };

    const int n_bins = n_fft / 2 + 1;
    std::vector<double> fftfreqs(static_cast<std::size_t>(n_bins));
    for (int k = 0; k < n_bins; ++k) {
        fftfreqs[static_cast<std::size_t>(k)] =
            (static_cast<double>(sr) * 0.5) * static_cast<double>(k) / static_cast<double>(n_bins - 1);
    }

    const double mel_lo = hz_to_mel(fmin);
    const double mel_hi = hz_to_mel(fmax);
    std::vector<double> mel_f(static_cast<std::size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double m = mel_lo + (mel_hi - mel_lo) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        mel_f[static_cast<std::size_t>(i)] = mel_to_hz(m);
    }

    std::vector<double> fb(static_cast<std::size_t>(n_mels * n_bins), 0.0);
    for (int m = 0; m < n_mels; ++m) {
        const double f0    = mel_f[static_cast<std::size_t>(m)];
        const double f1    = mel_f[static_cast<std::size_t>(m + 1)];
        const double f2    = mel_f[static_cast<std::size_t>(m + 2)];
        const double d0    = f1 - f0;
        const double d1    = f2 - f1;
        const double enorm = 2.0 / (f2 - f0);
        for (int k = 0; k < n_bins; ++k) {
            const double f     = fftfreqs[static_cast<std::size_t>(k)];
            const double lower = (f - f0) / d0;
            const double upper = (f2 - f) / d1;
            fb[static_cast<std::size_t>(m * n_bins + k)] = std::max(0.0, std::min(lower, upper)) * enorm;
        }
    }
    return fb;
}

// 1. Whisper 128-bin log-mel [128, T] row-major FP32 for speech_tokenizer_v2_25hz.onnx
std::vector<float> compute_whisper_128_log_mel(std::span<const float> wav_16k, std::size_t& out_t) {
    constexpr int kNfft = 400;
    constexpr int kHop  = 160;
    constexpr int kMels = 128;
    constexpr int kBins = kNfft / 2 + 1;

    if (wav_16k.size() < static_cast<std::size_t>(kHop)) {
        throw std::invalid_argument("reference audio is too short (< 10ms at 16 kHz)");
    }
    const auto padded = reflect_pad_1d(wav_16k, kNfft / 2);
    const std::size_t raw_frames = 1U + (padded.size() - kNfft) / kHop;
    out_t = (raw_frames > 1U) ? (raw_frames - 1U) : 1U;

    std::vector<double> win(kNfft);
    for (int n = 0; n < kNfft; ++n) {
        win[static_cast<std::size_t>(n)] =
            0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kNfft));
    }
    const auto fb = build_slaney_mel_fb(16000, kNfft, kMels, 0.0, 8000.0);

    std::vector<float> mel(static_cast<std::size_t>(kMels) * out_t, 0.0F);
    std::vector<std::complex<double>> buf(kNfft);
    std::vector<std::complex<double>> scratch(kNfft);
    std::vector<double> power(kBins);

    float global_max = -std::numeric_limits<float>::infinity();
    for (std::size_t t = 0; t < out_t; ++t) {
        const std::size_t off = t * kHop;
        for (int n = 0; n < kNfft; ++n) {
            buf[static_cast<std::size_t>(n)] =
                std::complex<double>(padded[off + static_cast<std::size_t>(n)] *
                                         win[static_cast<std::size_t>(n)],
                                     0.0);
        }
        fft_recursive(buf.data(), scratch.data(), kNfft, 1U);
        for (int k = 0; k < kBins; ++k) {
            const auto& c = buf[static_cast<std::size_t>(k)];
            power[static_cast<std::size_t>(k)] = c.real() * c.real() + c.imag() * c.imag();
        }
        for (int m = 0; m < kMels; ++m) {
            const double* row = fb.data() + static_cast<std::size_t>(m * kBins);
            double acc        = 0.0;
            for (int k = 0; k < kBins; ++k) { acc += row[k] * power[static_cast<std::size_t>(k)]; }
            const float lv = static_cast<float>(std::log10(std::max(acc, 1e-10)));
            mel[static_cast<std::size_t>(m) * out_t + t] = lv;
            if (lv > global_max) { global_max = lv; }
        }
    }
    const float floor_v = global_max - 8.0F;
    for (float& v : mel) { v = (std::max(v, floor_v) + 4.0F) / 4.0F; }
    return mel;
}

// 2. Kaldi 80-bin mean-subtracted fbank [T_fbank, 80] row-major FP32 for campplus.onnx
std::vector<float> compute_kaldi_fbank_80(std::span<const float> wav_16k, std::size_t& out_t) {
    constexpr int kFrameLen = 400;
    constexpr int kHop      = 160;
    constexpr int kNfft     = 512;
    constexpr int kMels     = 80;
    constexpr int kBins     = kNfft / 2 + 1;
    constexpr double kSr    = 16000.0;

    if (wav_16k.size() < static_cast<std::size_t>(kFrameLen)) {
        throw std::invalid_argument("reference voice audio must be at least 25ms at 16 kHz");
    }
    out_t = 1U + (wav_16k.size() - kFrameLen) / kHop;

    std::vector<double> win(kFrameLen);
    for (int n = 0; n < kFrameLen; ++n) {
        const double h =
            0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kFrameLen - 1));
        win[static_cast<std::size_t>(n)] = std::pow(h, 0.85);
    }

    const double mel_low   = 1127.0 * std::log(1.0 + 20.0 / 700.0);
    const double mel_high  = 1127.0 * std::log(1.0 + (kSr * 0.5) / 700.0);
    const double mel_delta = (mel_high - mel_low) / static_cast<double>(kMels + 1);
    const double bin_w     = kSr / static_cast<double>(kNfft);
    std::vector<double> fb(static_cast<std::size_t>(kMels * kBins), 0.0);
    for (int m = 0; m < kMels; ++m) {
        const double left   = mel_low + static_cast<double>(m) * mel_delta;
        const double center = mel_low + static_cast<double>(m + 1) * mel_delta;
        const double right  = mel_low + static_cast<double>(m + 2) * mel_delta;
        for (int k = 0; k < kNfft / 2; ++k) {
            const double bm = 1127.0 * std::log(1.0 + (static_cast<double>(k) * bin_w) / 700.0);
            const double up = (bm - left) / (center - left);
            const double dn = (right - bm) / (right - center);
            fb[static_cast<std::size_t>(m * kBins + k)] = std::max(0.0, std::min(up, dn));
        }
    }

    std::vector<float> out(out_t * static_cast<std::size_t>(kMels), 0.0F);
    std::vector<double> mean(kMels, 0.0);
    std::vector<double> frame(kFrameLen);
    std::vector<std::complex<double>> buf(kNfft);
    std::vector<std::complex<double>> scratch(kNfft);
    std::vector<double> power(kBins);
    const double eps = static_cast<double>(std::numeric_limits<float>::epsilon());

    for (std::size_t t = 0; t < out_t; ++t) {
        const std::size_t off = t * kHop;
        double fmean          = 0.0;
        for (int n = 0; n < kFrameLen; ++n) {
            frame[static_cast<std::size_t>(n)] =
                static_cast<double>(wav_16k[off + static_cast<std::size_t>(n)]);
            fmean += frame[static_cast<std::size_t>(n)];
        }
        fmean /= static_cast<double>(kFrameLen);
        for (int n = 0; n < kFrameLen; ++n) { frame[static_cast<std::size_t>(n)] -= fmean; }
        for (int n = kFrameLen - 1; n >= 1; --n) {
            frame[static_cast<std::size_t>(n)] -= 0.97 * frame[static_cast<std::size_t>(n - 1)];
        }
        frame[0] -= 0.97 * frame[0];
        for (int n = 0; n < kFrameLen; ++n) {
            buf[static_cast<std::size_t>(n)] =
                std::complex<double>(frame[static_cast<std::size_t>(n)] *
                                         win[static_cast<std::size_t>(n)],
                                     0.0);
        }
        for (int n = kFrameLen; n < kNfft; ++n) {
            buf[static_cast<std::size_t>(n)] = std::complex<double>(0.0, 0.0);
        }
        fft_recursive(buf.data(), scratch.data(), kNfft, 1U);
        for (int k = 0; k < kBins; ++k) {
            const auto& c = buf[static_cast<std::size_t>(k)];
            power[static_cast<std::size_t>(k)] = c.real() * c.real() + c.imag() * c.imag();
        }
        for (int m = 0; m < kMels; ++m) {
            const double* row = fb.data() + static_cast<std::size_t>(m * kBins);
            double acc        = 0.0;
            for (int k = 0; k < kBins; ++k) { acc += row[k] * power[static_cast<std::size_t>(k)]; }
            const float lv = static_cast<float>(std::log(std::max(acc, eps)));
            out[t * static_cast<std::size_t>(kMels) + static_cast<std::size_t>(m)] = lv;
            mean[static_cast<std::size_t>(m)] += static_cast<double>(lv);
        }
    }
    for (int m = 0; m < kMels; ++m) { mean[static_cast<std::size_t>(m)] /= static_cast<double>(out_t); }
    for (std::size_t t = 0; t < out_t; ++t) {
        for (int m = 0; m < kMels; ++m) {
            out[t * static_cast<std::size_t>(kMels) + static_cast<std::size_t>(m)] -=
                static_cast<float>(mean[static_cast<std::size_t>(m)]);
        }
    }
    return out;
}

// 3. CosyVoice 24 kHz 80-bin Slaney log-mel column-major [80, target_len] (== row-major [target_len, 80])
std::vector<float> compute_cosyvoice_24k_mel(std::span<const float> wav_24k,
                                             std::size_t target_len) {
    constexpr int kNfft = 1920;
    constexpr int kHop  = 480;
    constexpr int kPad  = 720;
    constexpr int kMels = 80;
    constexpr int kBins = kNfft / 2 + 1;

    const auto y24 = reflect_pad_1d(wav_24k, kPad);
    if (y24.size() < static_cast<std::size_t>(kNfft)) {
        throw std::invalid_argument("24 kHz reference audio too short for vocoder mel");
    }
    const std::size_t n_frames = 1U + (y24.size() - kNfft) / kHop;

    std::vector<double> win(kNfft);
    for (int n = 0; n < kNfft; ++n) {
        win[static_cast<std::size_t>(n)] =
            0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kNfft));
    }
    const auto fb = build_slaney_mel_fb(24000, kNfft, kMels, 0.0, 8000.0);

    const std::size_t compute_frames = std::min(n_frames, target_len);
    std::vector<float> out(target_len * static_cast<std::size_t>(kMels), 0.0F);
    std::vector<std::complex<double>> buf(kNfft);
    std::vector<std::complex<double>> scratch(kNfft);
    std::vector<double> mag(kBins);

    for (std::size_t t = 0; t < compute_frames; ++t) {
        const std::size_t off = t * kHop;
        for (int n = 0; n < kNfft; ++n) {
            buf[static_cast<std::size_t>(n)] =
                std::complex<double>(y24[off + static_cast<std::size_t>(n)] *
                                         win[static_cast<std::size_t>(n)],
                                     0.0);
        }
        fft_recursive(buf.data(), scratch.data(), kNfft, 1U);
        for (int k = 0; k < kBins; ++k) {
            const auto& c = buf[static_cast<std::size_t>(k)];
            mag[static_cast<std::size_t>(k)] = std::sqrt(c.real() * c.real() + c.imag() * c.imag() + 1e-9);
        }
        float* dst = out.data() + t * static_cast<std::size_t>(kMels);
        for (int m = 0; m < kMels; ++m) {
            const double* row = fb.data() + static_cast<std::size_t>(m * kBins);
            double acc        = 0.0;
            for (int k = 0; k < kBins; ++k) { acc += row[k] * mag[static_cast<std::size_t>(k)]; }
            dst[m] = static_cast<float>(std::log(std::max(acc, 1e-5)));
        }
    }
    // Replicate-pad right if target_len > compute_frames
    if (compute_frames > 0U && target_len > compute_frames) {
        const float* last_col = out.data() + (compute_frames - 1U) * static_cast<std::size_t>(kMels);
        for (std::size_t t = compute_frames; t < target_len; ++t) {
            std::memcpy(out.data() + t * static_cast<std::size_t>(kMels), last_col,
                        static_cast<std::size_t>(kMels) * sizeof(float));
        }
    }
    return out;
}

std::vector<std::uint8_t> wrap_raw_pcm16_as_wav(std::span<const std::uint8_t> pcm16,
                                                std::uint32_t sr) {
    const std::uint32_t data_b = static_cast<std::uint32_t>(pcm16.size());
    const std::uint32_t riff_b = 36U + data_b;
    const std::uint32_t byte_r = sr * 2U;
    std::vector<std::uint8_t> w;
    w.reserve(44U + pcm16.size());
    auto put4 = [&](const char* s) {
        for (int i = 0; i < 4; ++i) w.push_back(static_cast<std::uint8_t>(s[i]));
    };
    auto put16 = [&](std::uint16_t v) {
        w.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        w.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    };
    auto put32 = [&](std::uint32_t v) {
        w.push_back(static_cast<std::uint8_t>(v & 0xFFU));
        w.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
        w.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
        w.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
    };
    put4("RIFF");
    put32(riff_b);
    put4("WAVE");
    put4("fmt ");
    put32(16U);
    put16(1U);
    put16(1U);
    put32(sr);
    put32(byte_r);
    put16(2U);
    put16(16U);
    put4("data");
    put32(data_b);
    w.insert(w.end(), pcm16.begin(), pcm16.end());
    return w;
}

// =================================================================================================
// Minimal Zero-Header Dynamic ONNXRuntime C API v1 Loader (ABI-frozen since ORT 1.0)
// =================================================================================================

struct OrtStatus;
struct OrtEnv;
struct OrtSession;
struct OrtSessionOptions;
struct OrtRunOptions;
struct OrtValue;
struct OrtMemoryInfo;
struct OrtAllocator;
struct OrtTensorTypeAndShapeInfo;

struct OrtApiBase {
    const void* (*GetApi)(std::uint32_t version);
    const char* (*GetVersionString)();
};

using FnGetErrorMessage           = const char* (*)(const OrtStatus*);
using FnCreateEnv                 = OrtStatus* (*)(int, const char*, OrtEnv**);
using FnCreateSession             = OrtStatus* (*)(const OrtEnv*, const char*,
                                       const OrtSessionOptions*, OrtSession**);
using FnRun                       = OrtStatus* (*)(OrtSession*, const OrtRunOptions*,
                                                   const char* const*, const OrtValue* const*,
                                                   std::size_t, const char* const*, std::size_t,
                                                   OrtValue**);
using FnCreateSessionOptions      = OrtStatus* (*)(OrtSessionOptions**);
using FnSetIntraOpNumThreads      = OrtStatus* (*)(OrtSessionOptions*, int);
using FnSessionGetOutputName      = OrtStatus* (*)(const OrtSession*, std::size_t, OrtAllocator*,
                                                   char**);
using FnCreateTensorWithData      = OrtStatus* (*)(const OrtMemoryInfo*, void*, std::size_t,
                                                   const std::int64_t*, std::size_t, int,
                                                   OrtValue**);
using FnGetTensorMutableData      = OrtStatus* (*)(OrtValue*, void**);
using FnGetTensorElementType      = OrtStatus* (*)(const OrtTensorTypeAndShapeInfo*, int*);
using FnGetTensorShapeElemCount   = OrtStatus* (*)(const OrtTensorTypeAndShapeInfo*, std::size_t*);
using FnGetTensorTypeAndShape     = OrtStatus* (*)(const OrtValue*, OrtTensorTypeAndShapeInfo**);
using FnCreateCpuMemoryInfo       = OrtStatus* (*)(int, int, OrtMemoryInfo**);
using FnAllocatorFree             = OrtStatus* (*)(OrtAllocator*, void*);
using FnGetAllocatorDefault       = OrtStatus* (*)(OrtAllocator**);
using FnReleaseEnv                = void (*)(OrtEnv*);
using FnReleaseStatus             = void (*)(OrtStatus*);
using FnReleaseMemoryInfo         = void (*)(OrtMemoryInfo*);
using FnReleaseSession            = void (*)(OrtSession*);
using FnReleaseValue              = void (*)(OrtValue*);
using FnReleaseTensorTypeShape    = void (*)(OrtTensorTypeAndShapeInfo*);
using FnReleaseSessionOptions     = void (*)(OrtSessionOptions*);

struct OrtV1 {
    void* const* tbl = nullptr;

    template <typename Fn>
    Fn slot(std::size_t idx) const noexcept {
        return reinterpret_cast<Fn>(tbl[idx]);
    }

    void check(OrtStatus* st, const char* ctx) const {
        if (!st) return;
        const char* msg = slot<FnGetErrorMessage>(2U)(st);
        std::string err = std::string(ctx) + ": " + (msg ? msg : "unknown ORT error");
        slot<FnReleaseStatus>(93U)(st);
        throw std::runtime_error(err);
    }
};

constexpr int kOrtTensorFloat = 1;
constexpr int kOrtTensorInt32 = 6;
constexpr int kOrtTensorInt64 = 7;

class DynamicVoiceCloner {
public:
    DynamicVoiceCloner(void* dl_handle, OrtV1 api, const std::filesystem::path& assets_dir)
        : dl_handle_(dl_handle), api_(api) {
        try {
            api_.check(api_.slot<FnCreateEnv>(3U)(3 /*WARNING*/, "ninfer_voice_cloner", &env_),
                       "OrtCreateEnv");
            api_.check(api_.slot<FnCreateSessionOptions>(10U)(&opts_), "OrtCreateSessionOptions");
            api_.check(api_.slot<FnSetIntraOpNumThreads>(24U)(opts_, 4), "OrtSetIntraOpNumThreads");
            api_.check(api_.slot<FnGetAllocatorDefault>(78U)(&alloc_),
                       "OrtGetAllocatorWithDefaultOptions");
            api_.check(api_.slot<FnCreateCpuMemoryInfo>(69U)(1 /*Arena*/, 0 /*Default*/, &mem_info_),
                       "OrtCreateCpuMemoryInfo");

            const std::string s3_path = (assets_dir / "speech_tokenizer_v2_25hz.onnx").string();
            const std::string cp_path = (assets_dir / "campplus.onnx").string();
            api_.check(api_.slot<FnCreateSession>(7U)(env_, s3_path.c_str(), opts_, &s3_sess_),
                       "OrtCreateSession(speech_tokenizer)");
            api_.check(api_.slot<FnCreateSession>(7U)(env_, cp_path.c_str(), opts_, &cp_sess_),
                       "OrtCreateSession(campplus)");

            s3_out_name_ = query_output_name(s3_sess_);
            cp_out_name_ = query_output_name(cp_sess_);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~DynamicVoiceCloner() { cleanup(); }

    serve::VoiceCloneFeatures extract(std::span<const std::uint8_t> audio_bytes,
                                      std::string_view format) {
        const Hash128 key = hash128(std::as_bytes(audio_bytes));
        {
            std::lock_guard lk(cache_mu_);
            if (auto it = cache_.find(key); it != cache_.end()) { return it->second; }
        }

        std::vector<std::uint8_t> wrapped;
        std::span<const std::uint8_t> src = audio_bytes;
        const bool has_riff = audio_bytes.size() >= 4U && audio_bytes[0] == 'R' &&
                              audio_bytes[1] == 'I' && audio_bytes[2] == 'F' && audio_bytes[3] == 'F';
        if (!has_riff && (format == "pcm16" || format == "pcm16_16k" || format == "pcm16_24k")) {
            const std::uint32_t sr = (format == "pcm16_24k") ? 24000U : 16000U;
            wrapped                = wrap_raw_pcm16_as_wav(audio_bytes, sr);
            src                    = wrapped;
        }

        const auto dec16 = media::audio::decode_audio_pcm(src, {}, 16000U);
        const auto dec24 = media::audio::decode_audio_pcm(src, {}, 24000U);

        // Trim reference audio to <= 30s (matches Whisper / speech_tokenizer window).
        constexpr std::size_t kMax16k = 30U * 16000U;
        constexpr std::size_t kMax24k = 30U * 24000U;
        std::span<const float> wav16(dec16.samples.data(), std::min(dec16.samples.size(), kMax16k));
        std::span<const float> wav24(dec24.samples.data(), std::min(dec24.samples.size(), kMax24k));

        std::size_t mel128_t = 0;
        auto mel128          = compute_whisper_128_log_mel(wav16, mel128_t);

        std::size_t fbank_t = 0;
        auto fbank          = compute_kaldi_fbank_80(wav16, fbank_t);

        serve::VoiceCloneFeatures feats{};
        {
            std::lock_guard lk(ort_mu_);
            feats.prompt_tokens = run_speech_tokenizer(mel128, mel128_t);
            feats.spk_emb_192   = run_campplus(fbank, fbank_t);
        }
        if (feats.prompt_tokens.empty()) {
            throw std::runtime_error("speech_tokenizer produced zero tokens for reference audio");
        }
        if (feats.spk_emb_192.size() != 192U) {
            throw std::runtime_error("campplus produced unexpected embedding dimension");
        }
        feats.prompt_mels_80_by_t = compute_cosyvoice_24k_mel(wav24, feats.prompt_tokens.size() * 2U);

        {
            std::lock_guard lk(cache_mu_);
            constexpr std::size_t kMaxCache = 64U;
            if (cache_.size() >= kMaxCache && !cache_order_.empty()) {
                cache_.erase(cache_order_.front());
                cache_order_.pop_front();
            }
            if (!cache_.contains(key)) { cache_order_.push_back(key); }
            cache_[key] = feats;
        }
        return feats;
    }

private:
    struct Hash128Hasher {
        std::size_t operator()(const Hash128& h) const noexcept {
            return static_cast<std::size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL));
        }
    };

    std::string query_output_name(OrtSession* sess) const {
        char* raw = nullptr;
        api_.check(api_.slot<FnSessionGetOutputName>(37U)(sess, 0U, alloc_, &raw),
                   "OrtSessionGetOutputName");
        std::string name(raw ? raw : "");
        if (raw) { api_.check(api_.slot<FnAllocatorFree>(76U)(alloc_, raw), "OrtAllocatorFree"); }
        return name;
    }

    std::vector<std::int32_t> run_speech_tokenizer(std::vector<float>& mel128,
                                                   std::size_t mel128_t) {
        const std::int64_t feats_shape[3] = {1, 128, static_cast<std::int64_t>(mel128_t)};
        const std::int64_t len_shape[1]   = {1};
        std::int32_t len_val              = static_cast<std::int32_t>(mel128_t);

        OrtValue* v_feats = nullptr;
        OrtValue* v_len   = nullptr;
        OrtValue* v_out   = nullptr;
        OrtTensorTypeAndShapeInfo* tinfo = nullptr;
        auto rel = [&]() {
            if (tinfo) api_.slot<FnReleaseTensorTypeShape>(99U)(tinfo);
            if (v_out) api_.slot<FnReleaseValue>(96U)(v_out);
            if (v_len) api_.slot<FnReleaseValue>(96U)(v_len);
            if (v_feats) api_.slot<FnReleaseValue>(96U)(v_feats);
        };
        try {
            api_.check(api_.slot<FnCreateTensorWithData>(49U)(
                           mem_info_, mel128.data(), mel128.size() * sizeof(float), feats_shape,
                           3U, kOrtTensorFloat, &v_feats),
                       "CreateTensor(feats)");
            api_.check(api_.slot<FnCreateTensorWithData>(49U)(
                           mem_info_, &len_val, sizeof(len_val), len_shape, 1U, kOrtTensorInt32,
                           &v_len),
                       "CreateTensor(feats_length)");
            const char* in_names[2]     = {"feats", "feats_length"};
            const OrtValue* in_vals[2]  = {v_feats, v_len};
            const char* out_names[1]    = {s3_out_name_.c_str()};
            api_.check(api_.slot<FnRun>(9U)(s3_sess_, nullptr, in_names, in_vals, 2U, out_names,
                                            1U, &v_out),
                       "OrtRun(speech_tokenizer)");
            api_.check(api_.slot<FnGetTensorTypeAndShape>(65U)(v_out, &tinfo),
                       "GetTensorTypeAndShape(s3)");
            std::size_t elem_cnt = 0;
            api_.check(api_.slot<FnGetTensorShapeElemCount>(64U)(tinfo, &elem_cnt),
                       "GetTensorShapeElemCount(s3)");
            int elem_type = kOrtTensorInt32;
            api_.check(api_.slot<FnGetTensorElementType>(60U)(tinfo, &elem_type),
                       "GetTensorElementType(s3)");
            void* data_ptr = nullptr;
            api_.check(api_.slot<FnGetTensorMutableData>(51U)(v_out, &data_ptr),
                       "GetTensorMutableData(s3)");
            std::vector<std::int32_t> tokens(elem_cnt);
            if (elem_type == kOrtTensorInt64) {
                const auto* src = static_cast<const std::int64_t*>(data_ptr);
                for (std::size_t i = 0; i < elem_cnt; ++i) {
                    tokens[i] = static_cast<std::int32_t>(src[i]);
                }
            } else {
                std::memcpy(tokens.data(), data_ptr, elem_cnt * sizeof(std::int32_t));
            }
            rel();
            return tokens;
        } catch (...) {
            rel();
            throw;
        }
    }

    std::vector<float> run_campplus(std::vector<float>& fbank, std::size_t fbank_t) {
        const std::int64_t shape[3] = {1, static_cast<std::int64_t>(fbank_t), 80};
        OrtValue* v_in  = nullptr;
        OrtValue* v_out = nullptr;
        OrtTensorTypeAndShapeInfo* tinfo = nullptr;
        auto rel = [&]() {
            if (tinfo) api_.slot<FnReleaseTensorTypeShape>(99U)(tinfo);
            if (v_out) api_.slot<FnReleaseValue>(96U)(v_out);
            if (v_in) api_.slot<FnReleaseValue>(96U)(v_in);
        };
        try {
            api_.check(api_.slot<FnCreateTensorWithData>(49U)(
                           mem_info_, fbank.data(), fbank.size() * sizeof(float), shape, 3U,
                           kOrtTensorFloat, &v_in),
                       "CreateTensor(campplus)");
            const char* in_names[1]    = {"input"};
            const OrtValue* in_vals[1] = {v_in};
            const char* out_names[1]   = {cp_out_name_.c_str()};
            api_.check(api_.slot<FnRun>(9U)(cp_sess_, nullptr, in_names, in_vals, 1U, out_names,
                                            1U, &v_out),
                       "OrtRun(campplus)");
            api_.check(api_.slot<FnGetTensorTypeAndShape>(65U)(v_out, &tinfo),
                       "GetTensorTypeAndShape(campplus)");
            std::size_t elem_cnt = 0;
            api_.check(api_.slot<FnGetTensorShapeElemCount>(64U)(tinfo, &elem_cnt),
                       "GetTensorShapeElemCount(campplus)");
            void* data_ptr = nullptr;
            api_.check(api_.slot<FnGetTensorMutableData>(51U)(v_out, &data_ptr),
                       "GetTensorMutableData(campplus)");
            std::vector<float> emb(elem_cnt);
            std::memcpy(emb.data(), data_ptr, elem_cnt * sizeof(float));
            rel();
            return emb;
        } catch (...) {
            rel();
            throw;
        }
    }

    void cleanup() noexcept {
        if (api_.tbl) {
            if (cp_sess_) api_.slot<FnReleaseSession>(95U)(cp_sess_);
            if (s3_sess_) api_.slot<FnReleaseSession>(95U)(s3_sess_);
            if (mem_info_) api_.slot<FnReleaseMemoryInfo>(94U)(mem_info_);
            if (opts_) api_.slot<FnReleaseSessionOptions>(100U)(opts_);
            if (env_) api_.slot<FnReleaseEnv>(92U)(env_);
        }
        cp_sess_  = nullptr;
        s3_sess_  = nullptr;
        mem_info_ = nullptr;
        opts_     = nullptr;
        env_      = nullptr;
        if (dl_handle_) {
            ::dlclose(dl_handle_);
            dl_handle_ = nullptr;
        }
    }

    void* dl_handle_           = nullptr;
    OrtV1 api_{};
    OrtEnv* env_               = nullptr;
    OrtSessionOptions* opts_   = nullptr;
    OrtAllocator* alloc_       = nullptr;
    OrtMemoryInfo* mem_info_   = nullptr;
    OrtSession* s3_sess_       = nullptr;
    OrtSession* cp_sess_       = nullptr;
    std::string s3_out_name_;
    std::string cp_out_name_;

    std::mutex ort_mu_;
    std::mutex cache_mu_;
    std::unordered_map<Hash128, serve::VoiceCloneFeatures, Hash128Hasher> cache_;
    std::deque<Hash128> cache_order_;
};

void* try_open_onnxruntime(std::string& loaded_name) {
    std::vector<std::string> candidates;
    if (const char* env_lib = std::getenv("NINFER_ONNXRUNTIME_LIB"); env_lib && *env_lib) {
        candidates.emplace_back(env_lib);
    }
    candidates.emplace_back("libonnxruntime.so");
    candidates.emplace_back("libonnxruntime.so.1");
    candidates.emplace_back("libonnxruntime.so.1.32.0");
    candidates.emplace_back("libonnxruntime.so.1.21.0");
    candidates.emplace_back("libonnxruntime.so.1.20.1");
    candidates.emplace_back("libonnxruntime.so.1.19.2");
    for (const auto& cand : candidates) {
        if (void* h = ::dlopen(cand.c_str(), RTLD_LAZY | RTLD_LOCAL)) {
            loaded_name = cand;
            return h;
        }
    }
    return nullptr;
}

bool has_voice_onnx_assets(const std::filesystem::path& dir) {
    return !dir.empty() && std::filesystem::is_regular_file(dir / "speech_tokenizer_v2_25hz.onnx") &&
           std::filesystem::is_regular_file(dir / "campplus.onnx");
}

} // namespace

std::filesystem::path resolve_voice_assets_dir(const std::filesystem::path& explicit_dir,
                                               const std::filesystem::path& artifact_path) {
    if (!explicit_dir.empty()) {
        if (has_voice_onnx_assets(explicit_dir)) { return explicit_dir; }
        if (has_voice_onnx_assets(explicit_dir / "token2wav_causal_vocoder")) {
            return explicit_dir / "token2wav_causal_vocoder";
        }
        if (has_voice_onnx_assets(explicit_dir / "assets" / "token2wav_causal_vocoder")) {
            return explicit_dir / "assets" / "token2wav_causal_vocoder";
        }
        return explicit_dir;
    }
    if (!artifact_path.empty()) {
        const auto parent = artifact_path.parent_path();
        for (const auto& cand : {parent / "token2wav_causal_vocoder",
                                 parent / "assets" / "token2wav_causal_vocoder"}) {
            if (has_voice_onnx_assets(cand)) { return cand; }
        }
    }
    return {};
}

std::function<serve::VoiceCloneFeatures(std::span<const std::uint8_t>, std::string_view)>
build_voice_extract_hook(const std::filesystem::path& assets_dir) {
    if (!has_voice_onnx_assets(assets_dir)) {
        if (!assets_dir.empty()) {
            log::warn("voice", "Voice cloning ONNX assets not found in " + assets_dir.string() +
                                   " (need speech_tokenizer_v2_25hz.onnx and campplus.onnx)");
        }
        return {};
    }

    std::string loaded_lib;
    void* handle = try_open_onnxruntime(loaded_lib);
    if (!handle) {
        log::warn("voice",
                  "libonnxruntime.so not found via dlopen (set LD_LIBRARY_PATH or "
                  "NINFER_ONNXRUNTIME_LIB to enable runtime zero-shot voice cloning)");
        return {};
    }

    using FnGetApiBase = const OrtApiBase* (*)();
    auto* get_base     = reinterpret_cast<FnGetApiBase>(::dlsym(handle, "OrtGetApiBase"));
    if (!get_base) {
        ::dlclose(handle);
        log::warn("voice", "loaded " + loaded_lib + " missing OrtGetApiBase symbol");
        return {};
    }
    const OrtApiBase* base = get_base();
    const void* raw_api    = base ? base->GetApi(1U) : nullptr;
    if (!raw_api) {
        ::dlclose(handle);
        log::warn("voice", "OrtGetApiBase()->GetApi(1) returned null");
        return {};
    }

    try {
        OrtV1 api{reinterpret_cast<void* const*>(raw_api)};
        auto cloner = std::make_shared<DynamicVoiceCloner>(handle, api, assets_dir);
        log::info("voice", "Runtime zero-shot voice cloning enabled via " + loaded_lib +
                               " (ORT " + std::string(base->GetVersionString()) +
                               ", assets=" + assets_dir.string() + ")");
        return [cloner = std::move(cloner)](std::span<const std::uint8_t> bytes,
                                            std::string_view format) {
            return cloner->extract(bytes, format);
        };
    } catch (const std::exception& ex) {
        log::warn("voice", std::string("Failed to initialize runtime voice cloner: ") + ex.what());
        return {};
    }
}

} // namespace ninfer::runtime
