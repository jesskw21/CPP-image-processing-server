#include "MemoryPool.hpp"
#include "FrameQueue.hpp"
#include "RtspCapture.hpp"
#include "FrameProcessor.hpp"
#include "TcpServer.hpp"

#include <opencv2/highgui.hpp>
#include <boost/asio.hpp>
#include <iostream>
#include <csignal>
#include <atomic>
#include <mutex>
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

    // ── Shared display frame (written by processor thread, read by main) ─────
    cv::Mat  displayFrame;
    std::mutex displayMu;
    bool hasFrame = false;

    // ── Detection callback ────────────────────────────────────────────────────
    auto onDetection = [&server](DetectionResult result) {
        server.broadcast(result);
    };

    // ── Display callback — just stash the annotated frame for the main thread ─
    auto onDisplay = [&](cv::Mat frame) {
        std::lock_guard<std::mutex> lk(displayMu);
        displayFrame = std::move(frame);
        hasFrame = true;
    };

    // ── Pipeline ─────────────────────────────────────────────────────────────
    FrameProcessor processor(queue, cascadePath,
                             std::move(onDetection), std::move(onDisplay));
    RtspCapture    capture(streamUrl, pool, queue);

    processor.start();
    capture.start();

    std::cout << "[main] Pipeline running. Preview window open. Press Q or Ctrl+C to quit." << std::endl;

    cv::namedWindow("Face Detection", cv::WINDOW_AUTOSIZE);

    // Main thread owns the imshow/waitKey calls (macOS UI requirement).
    while (g_running) {
        {
            std::lock_guard<std::mutex> lk(displayMu);
            if (hasFrame) {
                cv::imshow("Face Detection", displayFrame);
                hasFrame = false;
            }
        }
        // waitKey pumps the GUI event loop; 'q' or 'Q' quits.
        int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') g_running = false;
    }

    cv::destroyAllWindows();

    // ── Teardown (reverse start order) ───────────────────────────────────────
    capture.stop();
    queue.shutdown();
    processor.stop();

    ioc.stop();
    if (ioThread.joinable()) ioThread.join();

    std::cout << "[main] Clean exit.\n";
    return 0;
}
