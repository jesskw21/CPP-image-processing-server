#pragma once
#include "FrameProcessor.hpp"
#include <boost/asio.hpp>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>

namespace asio = boost::asio;
using tcp      = asio::ip::tcp;

// Async TCP session — one per connected client.
class Session : public std::enable_shared_from_this<Session> {
public:
    explicit Session(tcp::socket socket);
    void start();
    void deliver(const std::string& msg);

private:
    void doWrite(std::string msg);

    tcp::socket socket_;
    std::mutex  writeMu_;
};

// Boost.Asio async TCP server.
// Accepts client connections and broadcasts detection results as newline-
// delimited JSON so clients can stream-parse without framing.
class TcpServer {
public:
    TcpServer(asio::io_context& ioc, uint16_t port);

    // Broadcast a detection result to all connected clients.
    void broadcast(const DetectionResult& result);

    // Start accepting connections (non-blocking; call ioc.run() separately).
    void startAccept();

private:
    void doAccept();
    void removeSession(std::shared_ptr<Session> s);

    asio::io_context& ioc_;
    tcp::acceptor     acceptor_;
    std::set<std::shared_ptr<Session>> sessions_;
    std::mutex                         sessionsMu_;
};
