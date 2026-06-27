#include "TcpServer.hpp"
#include <iostream>
#include <sstream>

// ── Session ──────────────────────────────────────────────────────────────────

Session::Session(tcp::socket socket) : socket_(std::move(socket)) {}

void Session::start() {
    std::cout << "[TcpServer] Client connected: "
              << socket_.remote_endpoint() << "\n";
}

void Session::deliver(const std::string& msg) {
    // Post the write to the socket's executor so it's always on the io_context
    // strand — safe to call from any thread.
    auto self = shared_from_this();
    asio::post(socket_.get_executor(), [self, msg]() mutable {
        self->doWrite(std::move(msg));
    });
}

void Session::doWrite(std::string msg) {
    std::lock_guard<std::mutex> lk(writeMu_);
    auto self = shared_from_this();
    asio::async_write(socket_,
        asio::buffer(msg),
        [self](boost::system::error_code ec, std::size_t /*bytes*/) {
            if (ec)
                std::cerr << "[Session] Write error: " << ec.message() << "\n";
        });
}

// ── TcpServer ─────────────────────────────────────────────────────────────────

TcpServer::TcpServer(asio::io_context& ioc, uint16_t port)
    : ioc_(ioc)
    , acceptor_(ioc, tcp::endpoint(tcp::v4(), port))
{
    acceptor_.set_option(asio::socket_base::reuse_address(true));
    std::cout << "[TcpServer] Listening on port " << port << "\n";
}

void TcpServer::startAccept() { doAccept(); }

void TcpServer::doAccept() {
    acceptor_.async_accept(
        [this](boost::system::error_code ec, tcp::socket socket) {
            if (!ec) {
                auto session = std::make_shared<Session>(std::move(socket));
                session->start();
                {
                    std::lock_guard<std::mutex> lk(sessionsMu_);
                    sessions_.insert(session);
                }
            } else {
                std::cerr << "[TcpServer] Accept error: " << ec.message() << "\n";
            }
            doAccept();
        });
}

void TcpServer::broadcast(const DetectionResult& result) {
    // Serialize to newline-delimited JSON.
    std::ostringstream oss;
    oss << "{\"timestamp\":" << result.timestampMs
        << ",\"fps\":" << static_cast<int>(result.fps)
        << ",\"face_count\":" << result.faces.size()
        << ",\"faces\":[";
    for (std::size_t i = 0; i < result.faces.size(); ++i) {
        const auto& r = result.faces[i];
        if (i) oss << ",";
        oss << "{\"x\":" << r.x << ",\"y\":" << r.y
            << ",\"w\":" << r.width << ",\"h\":" << r.height << "}";
    }
    oss << "]}\n";
    std::string msg = oss.str();

    std::lock_guard<std::mutex> lk(sessionsMu_);
    for (auto& s : sessions_)
        s->deliver(msg);
}
