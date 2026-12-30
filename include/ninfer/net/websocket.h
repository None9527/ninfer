#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace ninfer::net {

enum class WsOpcode : std::uint8_t {
    Continuation = 0x0,
    Text         = 0x1,
    Binary       = 0x2,
    Close        = 0x8,
    Ping         = 0x9,
    Pong         = 0xA,
};

struct WsMessage {
    WsOpcode opcode = WsOpcode::Text;
    std::string data;
};

struct WebSocketConfig {
    std::size_t max_message_bytes     = std::size_t{32} << 20;
    std::size_t max_write_queue_bytes = std::size_t{32} << 20;
};

// RFC 6455 Section 1.3 handshake key derivation: Base64(SHA1(key + GUID)).
[[nodiscard]] std::string compute_websocket_accept(std::string_view client_key);

// Full-duplex RFC 6455 WebSocket session running on an Asio strand.
class WebSocketSession {
public:
    using MessageCallback = std::function<void(WsMessage)>;
    using CloseCallback   = std::function<void(std::string)>;

    virtual ~WebSocketSession() = default;

    [[nodiscard]] virtual std::uint64_t session_id() const noexcept = 0;
    [[nodiscard]] virtual bool alive() const noexcept               = 0;

    virtual void set_callbacks(MessageCallback on_message, CloseCallback on_close) = 0;
    virtual void start()                                                           = 0;

    virtual bool send_text(std::string text)          = 0;
    virtual bool send_binary(std::string bytes)       = 0;
    virtual bool send_ping(std::string payload = {})  = 0;
    virtual void close(std::uint16_t code = 1000, std::string_view reason = {}) = 0;
};

} // namespace ninfer::net
