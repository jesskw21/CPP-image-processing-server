#include "RtspCapture.hpp"
#include <opencv2/videoio.hpp>
#include <iostream>
#include <chrono>
#include <thread>

RtspCapture::RtspCapture(std::string url, MemoryPool& pool, FrameQueue& queue)
    : url_(std::move(url)), pool_(pool), queue_(queue) {}

RtspCapture::~RtspCapture() { stop(); }

void RtspCapture::start() {
    running_ = true;
    thread_ = std::thread(&RtspCapture::captureLoop, this);
}

void RtspCapture::stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
}

void RtspCapture::captureLoop() {
    cv::VideoCapture cap;

    // Accept either a numeric webcam index or an RTSP URL string.
    bool isNumeric = !url_.empty() && std::all_of(url_.begin(), url_.end(), ::isdigit);
    if (isNumeric)
        cap.open(std::stoi(url_));
    else
        cap.open(url_, cv::CAP_FFMPEG);

    if (!cap.isOpened()) {
        std::cerr << "[RtspCapture] Failed to open: " << url_ << "\n";
        running_ = false;
        return;
    }

    width_  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    height_ = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "[RtspCapture] Stream opened " << width_ << "x" << height_ << "\n";

    const std::size_t needed = static_cast<std::size_t>(width_ * height_ * 3);
    if (needed > pool_.bufferSize()) {
        std::cerr << "[RtspCapture] Pool buffer too small (" << pool_.bufferSize()
                  << " < " << needed << "). Stopping.\n";
        running_ = false;
        return;
    }

    while (running_) {
        uint8_t* block = pool_.acquire();
        if (!block) {
            // Pool exhausted — processor is lagging; skip frame to avoid stall.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        PooledBuffer buf(pool_, block, height_, width_, CV_8UC3);
        if (!cap.read(buf.mat())) {
            // Stream ended or dropped frame — brief back-off then retry.
            pool_.release(block);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            continue;
        }

        queue_.push(std::move(buf));
    }

    cap.release();
    std::cout << "[RtspCapture] Capture stopped.\n";
}
