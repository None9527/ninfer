#include "websocket_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace ninfer::net {
namespace {

std::uint32_t rol32(std::uint32_t v, unsigned bits) noexcept {
    return (v << bits) | (v >> (32U - bits));
}

// Self-contained RFC 3174 SHA-1 for RFC 6455 Sec-WebSocket-Accept handshake (zero external crypto dep).
std::array<std::uint8_t, 20> sha1_digest(std::string_view msg) {
    std::uint32_t h0 = 0x67452301U;
    std::uint32_t h1 = 0xEFCDAB89U;
    std::uint32_t h2 = 0x98BADCFEU;
    std::uint32_t h3 = 0x10325476U;
    std::uint32_t h4 = 0xC3D2E1F0U;

    const std::uint64_t bit_len = static_cast<std::uint64_t>(msg.size()) * 8ULL;
    std::vector<std::uint8_t> buf(msg.begin(), msg.end());
    buf.push_back(0x80U);
    while ((buf.size() % 64U) != 56U) { buf.push_back(0x00U); }
    for (int i = 7; i >= 0; --i) {
        buf.push_back(static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xFFU));
    }

    for (std::size_t off = 0; off < buf.size(); off += 64U) {
        std::uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            const std::size_t j = off + static_cast<std::size_t>(i * 4);
            w[i] = (static_cast<std::uint32_t>(buf[j]) << 24U) |
                   (static_cast<std::uint32_t>(buf[j + 1]) << 16U) |
                   (static_cast<std::uint32_t>(buf[j + 2]) << 8U) |
                   static_cast<std::uint32_t>(buf[j + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1U);
        }

        std::uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            std::uint32_t f = 0, k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999U;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1U;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCU;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6U;
            }
            const std::uint32_t tmp = rol32(a, 5U) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol32(b, 30U);
            b = a;
            a = tmp;
        }
        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::array<std::uint8_t, 20> out{};
    const std::uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[static_cast<std::size_t>(i * 4)]     = static_cast<std::uint8_t>((hs[i] >> 24U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 1)] = static_cast<std::uint8_t>((hs[i] >> 16U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 2)] = static_cast<std::uint8_t>((hs[i] >> 8U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 3)] = static_cast<std::uint8_t>(hs[i] & 0xFFU);
    }
    return out;
}

std::string base64_encode_bytes(const std::uint8_t* data, std::size_t len) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= len) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1]) << 8U) |
                                static_cast<std::uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18U) & 0x3FU]);
        out.push_back(kTbl[(v >> 12U) & 0x3FU]);
        out.push_back(kTbl[(v >> 6U) & 0x3FU]);
        out.push_back(kTbl[v & 0x3FU]);
        i += 3U;
    }
    const std::size_t rem = len - i;
    if (rem == 1U) {
        const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16U;
        out.push_back(kTbl[(v >> 18U) & 0x3FU]);
        out.push_back(kTbl[(v >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2U) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1]) << 8U);
        out.push_back(kTbl[(v >> 18U) & 0x3FU]);
        out.push_back(kTbl[(v >> 12U) & 0x3FU]);
        out.push_back(kTbl[(v >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

std::string encode_server_frame(WsOpcode opcode, std::string_view payload) {
    std::string frame;
    const std::size_t len = payload.size();
    frame.reserve(len + 10U);
    frame.push_back(static_cast<char>(0x80U | static_cast<std::uint8_t>(opcode)));
    if (len < 126U) {
        frame.push_back(static_cast<char>(len));
    } else if (len <= 0xFFFFU) {
        frame.push_back(static_cast<char>(126U));
        frame.push_back(static_cast<char>((len >> 8U) & 0xFFU));
        frame.push_back(static_cast<char>(len & 0xFFU));
    } else {
        frame.push_back(static_cast<char>(127U));
        const std::uint64_t u = static_cast<std::uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<char>((u >> (i * 8)) & 0xFFU));
        }
    }
    frame.append(payload);
    return frame;
}

std::atomic<std::uint64_t> g_next_ws_session_id{1};

class AsioWebSocketSession final : public WebSocketSession,
                                   public std::enable_shared_from_this<AsioWebSocketSession> {
public:
    AsioWebSocketSession(std::shared_ptr<void> io_owner, asio::ip::tcp::socket socket,
                         WebSocketConfig cfg, std::vector<std::byte> initial_bytes)
        : id_(g_next_ws_session_id.fetch_add(1U, std::memory_order_relaxed)),
          io_owner_(std::move(io_owner)), strand_(asio::make_strand(socket.get_executor())),
          socket_(std::move(socket)), cfg_(cfg) {
        asio::error_code ec;
        socket_.set_option(asio::ip::tcp::no_delay(true), ec);
        if (!initial_bytes.empty()) {
            rx_buf_.resize(initial_bytes.size());
            std::memcpy(rx_buf_.data(), initial_bytes.data(), initial_bytes.size());
        }
    }

    ~AsioWebSocketSession() override { close_socket_only(); }

    std::uint64_t session_id() const noexcept override { return id_; }
    bool alive() const noexcept override { return alive_.load(std::memory_order_acquire); }

    void set_callbacks(MessageCallback on_message, CloseCallback on_close) override {
        std::lock_guard lk(cb_mu_);
        on_message_ = std::move(on_message);
        on_close_   = std::move(on_close);
    }

    void start() override {
        if (started_.exchange(true, std::memory_order_acq_rel)) return;
        auto self = shared_from_this();
        asio::post(strand_, [self]() {
            if (!self->alive()) return;
            if (!self->rx_buf_.empty()) { self->parse_frames(); }
            if (self->alive()) { self->arm_read(); }
        });
    }

    bool send_text(std::string text) override {
        return enqueue_frame(encode_server_frame(WsOpcode::Text, text), false);
    }

    bool send_binary(std::string bytes) override {
        return enqueue_frame(encode_server_frame(WsOpcode::Binary, bytes), false);
    }

    bool send_ping(std::string payload) override {
        if (payload.size() > 125U) payload.resize(125U);
        return enqueue_frame(encode_server_frame(WsOpcode::Ping, payload), false);
    }

    void close(std::uint16_t code, std::string_view reason) override {
        std::string payload;
        payload.push_back(static_cast<char>((code >> 8U) & 0xFFU));
        payload.push_back(static_cast<char>(code & 0xFFU));
        if (!reason.empty()) {
            payload.append(reason.substr(0, std::min<std::size_t>(reason.size(), 123U)));
        }
        auto frame = encode_server_frame(WsOpcode::Close, payload);
        auto self  = shared_from_this();
        asio::post(strand_, [self, f = std::move(frame)]() mutable {
            if (!self->alive()) return;
            self->close_after_write_ = true;
            if (self->queued_write_bytes_ + f.size() <= self->cfg_.max_write_queue_bytes) {
                self->queued_write_bytes_ += f.size();
                self->write_queue_.push_back(std::move(f));
                if (!self->writing_) {
                    self->do_write();
                    return;
                }
            }
            if (!self->writing_) { self->terminate("closed by server"); }
        });
    }

private:
    bool enqueue_frame(std::string frame, bool close_after) {
        if (!alive()) return false;
        const std::size_t sz = frame.size();
        const std::size_t prev =
            pending_bytes_atomic_.fetch_add(sz, std::memory_order_acq_rel);
        if (prev + sz > cfg_.max_write_queue_bytes) {
            pending_bytes_atomic_.fetch_sub(sz, std::memory_order_acq_rel);
            return false;
        }
        auto self = shared_from_this();
        asio::post(strand_, [self, f = std::move(frame), sz, close_after]() mutable {
            if (!self->alive()) {
                self->pending_bytes_atomic_.fetch_sub(sz, std::memory_order_acq_rel);
                return;
            }
            if (close_after) { self->close_after_write_ = true; }
            self->queued_write_bytes_ += sz;
            self->write_queue_.push_back(std::move(f));
            if (!self->writing_) { self->do_write(); }
        });
        return true;
    }

    void do_write() {
        if (!alive() || write_queue_.empty()) {
            writing_ = false;
            if (close_after_write_) { terminate("close frame sent"); }
            return;
        }
        writing_ = true;
        auto batch = std::make_shared<std::vector<std::string>>();
        std::vector<asio::const_buffer> bufs;
        const std::size_t n = std::min<std::size_t>(write_queue_.size(), 32U);
        batch->reserve(n);
        bufs.reserve(n);
        std::size_t batch_bytes = 0;
        for (std::size_t i = 0; i < n; ++i) {
            batch_bytes += write_queue_.front().size();
            batch->push_back(std::move(write_queue_.front()));
            write_queue_.pop_front();
            bufs.push_back(asio::buffer(batch->back()));
        }
        auto self = shared_from_this();
        asio::async_write(
            socket_, bufs,
            asio::bind_executor(strand_, [self, batch = std::move(batch), batch_bytes](
                                             const asio::error_code& ec, std::size_t) {
                self->queued_write_bytes_ =
                    self->queued_write_bytes_ >= batch_bytes
                        ? (self->queued_write_bytes_ - batch_bytes)
                        : 0U;
                const std::size_t prev =
                    self->pending_bytes_atomic_.fetch_sub(batch_bytes, std::memory_order_acq_rel);
                if (prev < batch_bytes) {
                    self->pending_bytes_atomic_.store(0U, std::memory_order_release);
                }
                if (ec) {
                    self->writing_ = false;
                    self->terminate("write error: " + ec.message());
                    return;
                }
                self->do_write();
            }));
    }

    void arm_read() {
        if (!alive() || reading_) return;
        reading_  = true;
        auto self = shared_from_this();
        socket_.async_read_some(
            asio::buffer(read_chunk_),
            asio::bind_executor(strand_, [self](const asio::error_code& ec, std::size_t n) {
                self->reading_ = false;
                if (!self->alive()) return;
                if (ec) {
                    self->terminate(ec == asio::error::eof ? "peer closed" : ec.message());
                    return;
                }
                const std::size_t old_sz = self->rx_buf_.size();
                self->rx_buf_.resize(old_sz + n);
                std::memcpy(self->rx_buf_.data() + old_sz, self->read_chunk_.data(), n);
                self->parse_frames();
                if (self->alive()) { self->arm_read(); }
            }));
    }

    void parse_frames() {
        std::size_t pos = 0;
        while (alive()) {
            const std::size_t avail = rx_buf_.size() - pos;
            if (avail < 2U) break;

            const std::uint8_t b0     = rx_buf_[pos];
            const std::uint8_t b1     = rx_buf_[pos + 1U];
            const bool fin            = (b0 & 0x80U) != 0U;
            const std::uint8_t rsv    = b0 & 0x70U;
            const auto opcode         = static_cast<WsOpcode>(b0 & 0x0FU);
            const bool masked         = (b1 & 0x80U) != 0U;
            std::uint64_t payload_len = b1 & 0x7FU;

            if (rsv != 0U) {
                terminate("non-zero RSV bits");
                return;
            }
            std::size_t hdr_len = 2U;
            if (payload_len == 126U) {
                if (avail < 4U) break;
                payload_len = (static_cast<std::uint64_t>(rx_buf_[pos + 2U]) << 8U) |
                              static_cast<std::uint64_t>(rx_buf_[pos + 3U]);
                hdr_len = 4U;
            } else if (payload_len == 127U) {
                if (avail < 10U) break;
                payload_len = 0U;
                for (int i = 0; i < 8; ++i) {
                    payload_len = (payload_len << 8U) |
                                  static_cast<std::uint64_t>(rx_buf_[pos + 2U + i]);
                }
                if ((payload_len & (1ULL << 63U)) != 0ULL) {
                    terminate("invalid 64-bit payload length");
                    return;
                }
                hdr_len = 10U;
            }
            if (payload_len > cfg_.max_message_bytes) {
                close(1009, "message too large");
                return;
            }
            const std::size_t mask_bytes = masked ? 4U : 0U;
            if (avail < hdr_len + mask_bytes + static_cast<std::size_t>(payload_len)) break;

            std::array<std::uint8_t, 4> mask_key{};
            if (masked) {
                std::memcpy(mask_key.data(), rx_buf_.data() + pos + hdr_len, 4U);
            }
            const std::size_t p_off = pos + hdr_len + mask_bytes;
            std::string payload(static_cast<std::size_t>(payload_len), '\0');
            if (payload_len > 0U) {
                if (masked) {
                    for (std::size_t i = 0; i < payload_len; ++i) {
                        payload[i] = static_cast<char>(rx_buf_[p_off + i] ^ mask_key[i & 3U]);
                    }
                } else {
                    std::memcpy(payload.data(), rx_buf_.data() + p_off,
                                static_cast<std::size_t>(payload_len));
                }
            }
            pos = p_off + static_cast<std::size_t>(payload_len);

            // Control frames (opcode >= 0x8)
            if (static_cast<std::uint8_t>(opcode) >= 0x8U) {
                if (!fin || payload.size() > 125U) {
                    terminate("invalid control frame");
                    return;
                }
                if (opcode == WsOpcode::Ping) {
                    (void)enqueue_frame(encode_server_frame(WsOpcode::Pong, payload), false);
                } else if (opcode == WsOpcode::Close) {
                    std::uint16_t code = 1000U;
                    if (payload.size() >= 2U) {
                        code = static_cast<std::uint16_t>(
                            (static_cast<std::uint8_t>(payload[0]) << 8U) |
                            static_cast<std::uint8_t>(payload[1]));
                    }
                    close(code, {});
                    return;
                }
                continue;
            }

            // Data frames (Text, Binary, Continuation)
            if (opcode == WsOpcode::Text || opcode == WsOpcode::Binary) {
                if (in_fragment_) {
                    terminate("unexpected new data frame during fragmented message");
                    return;
                }
                if (fin) {
                    dispatch_message(WsMessage{opcode, std::move(payload)});
                } else {
                    in_fragment_      = true;
                    frag_opcode_      = opcode;
                    frag_buf_         = std::move(payload);
                }
            } else if (opcode == WsOpcode::Continuation) {
                if (!in_fragment_) {
                    terminate("unexpected continuation frame");
                    return;
                }
                if (frag_buf_.size() + payload.size() > cfg_.max_message_bytes) {
                    close(1009, "fragmented message too large");
                    return;
                }
                frag_buf_.append(payload);
                if (fin) {
                    in_fragment_ = false;
                    WsMessage msg{frag_opcode_, std::move(frag_buf_)};
                    frag_buf_.clear();
                    dispatch_message(std::move(msg));
                }
            } else {
                terminate("unsupported opcode");
                return;
            }
        }
        if (pos > 0U) {
            rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<std::ptrdiff_t>(pos));
        }
    }

    void dispatch_message(WsMessage msg) {
        MessageCallback cb;
        {
            std::lock_guard lk(cb_mu_);
            cb = on_message_;
        }
        if (cb) { cb(std::move(msg)); }
    }

    void close_socket_only() noexcept {
        asio::error_code ec;
        socket_.shutdown(asio::ip::tcp::socket::shutdown_both, ec);
        socket_.close(ec);
    }

    void terminate(std::string reason) {
        if (!alive_.exchange(false, std::memory_order_acq_rel)) return;
        close_socket_only();
        write_queue_.clear();
        queued_write_bytes_ = 0;
        pending_bytes_atomic_.store(0U, std::memory_order_release);
        CloseCallback cb;
        {
            std::lock_guard lk(cb_mu_);
            cb = std::move(on_close_);
            on_message_ = nullptr;
        }
        if (cb) { cb(std::move(reason)); }
    }

    std::uint64_t id_;
    std::shared_ptr<void> io_owner_;
    asio::strand<asio::any_io_executor> strand_;
    asio::ip::tcp::socket socket_;
    WebSocketConfig cfg_;

    std::atomic<bool> started_{false};
    std::atomic<bool> alive_{true};
    std::atomic<std::size_t> pending_bytes_atomic_{0};

    std::mutex cb_mu_;
    MessageCallback on_message_;
    CloseCallback on_close_;

    bool reading_                   = false;
    bool writing_                   = false;
    bool close_after_write_         = false;
    bool in_fragment_               = false;
    WsOpcode frag_opcode_           = WsOpcode::Text;
    std::string frag_buf_;
    std::size_t queued_write_bytes_ = 0;
    std::deque<std::string> write_queue_;
    std::array<std::uint8_t, 16384> read_chunk_{};
    std::vector<std::uint8_t> rx_buf_;
};

} // namespace

std::string compute_websocket_accept(std::string_view client_key) {
    static constexpr std::string_view kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::string combined;
    combined.reserve(client_key.size() + kGuid.size());
    combined.append(client_key);
    combined.append(kGuid);
    const auto hash = sha1_digest(combined);
    return base64_encode_bytes(hash.data(), hash.size());
}

namespace detail {

std::shared_ptr<WebSocketSession>
make_websocket_session_from_socket(std::shared_ptr<void> io_owner, asio::ip::tcp::socket socket,
                                   WebSocketConfig cfg, std::vector<std::byte> initial_bytes) {
    return std::make_shared<AsioWebSocketSession>(std::move(io_owner), std::move(socket), cfg,
                                                  std::move(initial_bytes));
}

} // namespace detail
} // namespace ninfer::net
