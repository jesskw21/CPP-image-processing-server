#pragma once
#include "MemoryPool.hpp"
#include "FrameQueue.hpp"
#include <string>
#include <thread>
#include <atomic>

class RtspCapture {
public:
    // url: RTSP URL or integer webcam index as string ("0", "1", …)
    RtspCapture(std::string url, MemoryPool& pool, FrameQueue& queue);
    ~RtspCapture();

    void start();
    void stop();

    int  frameWidth()  const { return width_; }
    int  frameHeight() const { return height_; }

private:
    void captureLoop();

    std::string  url_;
    MemoryPool&  pool_;
    FrameQueue&  queue_;
    std::thread  thread_;
    std::atomic<bool> running_{false};
    int width_  = 0;
    int height_ = 0;
};
