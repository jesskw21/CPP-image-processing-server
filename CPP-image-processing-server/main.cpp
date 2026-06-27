#include "MemoryPool.hpp"
#include "FrameQueue.hpp"
#include "RtspCapture.hpp"
#include "FrameProcessor.hpp"
#include "TcpServer.hpp"

#include <boost/asio.hpp>
#include <iostream>
#include <csignal>
#include <atomic>
#include <thread>

// ── Configuration ─────────────────────────────────────────────────────────────
// Override via argv: ./face_server [stream] [cascade] [port]
constexpr const char* DEFAULT_STREAM  = "0";   // webcam index 0
constexpr const char* DEFAULT_CASCADE = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml";
constexpr uint16_t    DEFAULT_PORT    = 9000;

// Pool: 16 buffers of 1080p BGR (1920×1080×3 = ~6 MB each)
constexpr std::size_t POOL_BUF_SIZE  = 1920 * 1080 * 3;
constexpr std::size_t POOL_CAPACITY  = 16;
constexpr std::size_t QUEUE_CAPACITY = 8;

// ── Graceful shutdown ─────────────────────────────────────────────────────────
static std::atomic<bool> g_running{true};

static void handleSignal(int) {
    std::cout << "\n[main] Shutting down...\n";
    g_running = false;
}

// ── Entry point ───────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    const std::string streamUrl   = argc > 1 ? argv[1] : DEFAULT_STREAM;
    const std::string cascadePath = argc > 2 ? argv[2] : DEFAULT_CASCADE;
    const uint16_t    port        = argc > 3 ? static_cast<uint16_t>(std::stoi(argv[3])) : DEFAULT_PORT;

    std::signal(SIGINT,  handleSignal);
    std::signal(SIGTERM, handleSignal);

    // ── Shared infrastructure ─────────────────────────────────────────────────
    MemoryPool pool(POOL_BUF_SIZE, POOL_CAPACITY);
    FrameQueue queue(QUEUE_CAPACITY);

    // ── TCP server (Boost.Asio) ───────────────────────────────────────────────
    boost::asio::io_context ioc;
    TcpServer server(ioc, port);
    server.startAccept();

    // Run io_context on a dedicated thread so it never blocks capture/detection.
    std::thread ioThread([&ioc]{ ioc.run(); });

    // ── Detection callback ────────────────────────────────────────────────────
    // Called from the processor thread; broadcasts results to all TCP clients.
    auto onDetection = [&server](DetectionResult result) {
        server.broadcast(result);
    };

    // ── Pipeline ─────────────────────────────────────────────────────────────
    FrameProcessor processor(queue, cascadePath, std::move(onDetection));
    RtspCapture    capture(streamUrl, pool, queue);

    processor.start();
    capture.start();

    std::cout << "[main] Pipeline running. Connect to port " << port
              << " to receive detection JSON. Press Ctrl+C to quit." << std::endl;

    while (g_running)
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // ── Teardown (reverse start order) ───────────────────────────────────────
    capture.stop();
    queue.shutdown();
    processor.stop();

    ioc.stop();
    if (ioThread.joinable()) ioThread.join();

    std::cout << "[main] Clean exit.\n";
    return 0;
}
