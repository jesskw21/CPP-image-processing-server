// Integration test: verifies cascade detection, MemoryPool/PooledBuffer,
// FrameQueue, and the TCP broadcast pipeline using a static image.
//
// Usage:  ./build/test_integration <image_path> <cascade_path>
// Exit 0 = all tests passed.

#include "MemoryPool.hpp"
#include "PooledBuffer.hpp"
#include "FrameQueue.hpp"
#include "FrameProcessor.hpp"
#include "TcpServer.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <boost/asio.hpp>

#include <cassert>
#include <iostream>
#include <thread>
#include <chrono>
#include <atomic>
#include <sstream>

namespace asio = boost::asio;
using tcp      = asio::ip::tcp;

static int passed = 0;
static int failed = 0;

#define CHECK(cond, msg) \
    do { \
        if (cond) { std::cout << "  PASS  " << msg << "\n"; ++passed; } \
        else      { std::cout << "  FAIL  " << msg << "\n"; ++failed; } \
    } while(0)

// ── 1. MemoryPool ──────────────────────────────────────────────────────────
void testMemoryPool() {
    std::cout << "\n[MemoryPool]\n";
    MemoryPool pool(1024, 4);

    auto* a = pool.acquire();
    auto* b = pool.acquire();
    auto* c = pool.acquire();
    auto* d = pool.acquire();
    auto* e = pool.acquire();   // pool exhausted

    CHECK(a != nullptr, "acquire block 1");
    CHECK(b != nullptr, "acquire block 2");
    CHECK(c != nullptr, "acquire block 3");
    CHECK(d != nullptr, "acquire block 4");
    CHECK(e == nullptr, "acquire on exhausted pool returns nullptr");

    pool.release(a);
    auto* f = pool.acquire();
    CHECK(f == a, "released block is reused");

    pool.release(b); pool.release(c); pool.release(d); pool.release(f);
}

// ── 2. PooledBuffer RAII ──────────────────────────────────────────────────
void testPooledBuffer() {
    std::cout << "\n[PooledBuffer]\n";
    MemoryPool pool(640 * 480 * 3, 2);

    {
        auto* blk = pool.acquire();
        CHECK(blk != nullptr, "acquired block for PooledBuffer");
        PooledBuffer buf(pool, blk, 480, 640, CV_8UC3);
        CHECK(buf.valid(), "buffer is valid after construction");
        CHECK(buf.mat().rows == 480 && buf.mat().cols == 640,
              "mat dimensions match (480x640)");
        // buf goes out of scope here — destructor must return block
    }
    // After destruction, pool should have both blocks back
    auto* x = pool.acquire();
    auto* y = pool.acquire();
    auto* z = pool.acquire();  // should be nullptr (only 2 blocks)
    CHECK(x != nullptr, "block returned to pool after PooledBuffer destroyed (slot 1)");
    CHECK(y != nullptr, "block returned to pool after PooledBuffer destroyed (slot 2)");
    CHECK(z == nullptr, "pool correctly exhausted after reclaiming both blocks");
    pool.release(x); pool.release(y);
}

// ── 3. PooledBuffer move semantics ────────────────────────────────────────
void testPooledBufferMove() {
    std::cout << "\n[PooledBuffer move]\n";
    MemoryPool pool(1024, 1);
    auto* blk = pool.acquire();
    PooledBuffer a(pool, blk, 10, 10, CV_8UC1);
    PooledBuffer b(std::move(a));

    CHECK(!a.valid(), "moved-from buffer is invalid (no double-release)");
    CHECK(b.valid(),  "move target is valid");

    // Ensure pool is exhausted (block still owned by b)
    auto* extra = pool.acquire();
    CHECK(extra == nullptr, "pool exhausted — move didn't release block prematurely");
    // b destructor returns block
}

// ── 4. FrameQueue ──────────────────────────────────────────────────────────
void testFrameQueue() {
    std::cout << "\n[FrameQueue]\n";
    MemoryPool pool(64, 10);
    FrameQueue q(3);

    // Fill beyond capacity; oldest should be dropped
    for (int i = 0; i < 5; ++i) {
        auto* blk = pool.acquire();
        if (!blk) { std::cout << "  SKIP  pool exhausted at i=" << i << "\n"; break; }
        q.push(PooledBuffer(pool, blk, 1, 1, CV_8UC1));
    }
    CHECK(q.size() <= 3, "queue respects capacity bound");

    auto frame = q.pop(std::chrono::milliseconds(50));
    CHECK(frame.has_value(), "pop returns a frame");

    q.shutdown();
    auto none = q.pop(std::chrono::milliseconds(50));
    CHECK(!none.has_value(), "pop after shutdown returns nullopt");
}

// ── 5. Face detection on a static image ───────────────────────────────────
bool testFaceDetection(const std::string& imgPath, const std::string& cascadePath) {
    std::cout << "\n[Face detection on " << imgPath << "]\n";

    cv::Mat img = cv::imread(imgPath);
    if (img.empty()) {
        std::cout << "  SKIP  could not load image: " << imgPath << "\n";
        return false;
    }
    CHECK(true, "image loaded (" + std::to_string(img.cols) + "x"
                + std::to_string(img.rows) + ")");

    cv::CascadeClassifier cascade;
    bool loaded = cascade.load(cascadePath);
    CHECK(loaded, "cascade XML loaded");
    if (!loaded) return false;

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);

    std::vector<cv::Rect> faces;
    cascade.detectMultiScale(gray, faces, 1.1, 4, 0, cv::Size(30, 30));

    std::cout << "  INFO  detected " << faces.size() << " face(s)\n";
    CHECK(!faces.empty(), "at least one face detected");
    for (auto& r : faces)
        std::cout << "        face at (" << r.x << "," << r.y
                  << ") size " << r.width << "x" << r.height << "\n";
    return !faces.empty();
}

// ── 6. TCP broadcast end-to-end ────────────────────────────────────────────
void testTcpBroadcast() {
    std::cout << "\n[TCP broadcast]\n";

    asio::io_context ioc;
    TcpServer server(ioc, 19876);
    server.startAccept();
    std::thread ioThread([&ioc]{ ioc.run(); });

    // Connect a client
    tcp::socket client(ioc);
    tcp::resolver resolver(ioc);
    auto eps = resolver.resolve("127.0.0.1", "19876");
    asio::connect(client, eps);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // Broadcast a fake result
    DetectionResult dr;
    dr.timestampMs = 123456789;
    dr.fps = 30.0;
    dr.faces = { {10, 20, 64, 64}, {200, 50, 80, 80} };
    server.broadcast(dr);

    // Read response
    std::string line;
    asio::streambuf buf;
    asio::read_until(client, buf, '\n');
    std::istream is(&buf);
    std::getline(is, line);

    CHECK(line.find("\"face_count\":2") != std::string::npos,
          "JSON contains correct face_count");
    CHECK(line.find("\"fps\":30")       != std::string::npos,
          "JSON contains fps");
    CHECK(line.find("\"timestamp\":123456789") != std::string::npos,
          "JSON contains timestamp");

    std::cout << "  JSON  " << line << "\n";

    client.close();
    ioc.stop();
    if (ioThread.joinable()) ioThread.join();
}

// ── main ───────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    const std::string imgPath     = argc > 1 ? argv[1] : "/tmp/lena.jpg";
    const std::string cascadePath = argc > 2 ? argv[2]
        : "/opt/homebrew/Cellar/opencv/4.13.0_10/share/opencv4/haarcascades/haarcascade_frontalface_default.xml";

    std::cout << "=== face_server integration tests ===\n";

    testMemoryPool();
    testPooledBuffer();
    testPooledBufferMove();
    testFrameQueue();
    testFaceDetection(imgPath, cascadePath);
    testTcpBroadcast();

    std::cout << "\n=== Results: " << passed << " passed, " << failed << " failed ===\n";
    return failed > 0 ? 1 : 0;
}
