#pragma once

#include "ninfer/net/websocket.h"

#include <asio.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace ninfer::net::detail {

[[nodiscard]] std::shared_ptr<WebSocketSession>
make_websocket_session_from_socket(std::shared_ptr<void> io_owner, asio::ip::tcp::socket socket,
                                   WebSocketConfig cfg,
                                   std::vector<std::byte> initial_bytes = {});

} // namespace ninfer::net::detail
