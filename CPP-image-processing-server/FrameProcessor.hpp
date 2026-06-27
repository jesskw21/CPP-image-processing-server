#pragma once
#include "FrameQueue.hpp"
#include <opencv2/objdetect.hpp>
#include <functional>
#include <thread>
#include <atomic>
#include <vector>
#include <string>

struct DetectionResult {
    int64_t                timestampMs;  // milliseconds since epoch
    std::vector<cv::Rect>  faces;
    double                 fps;
};

// Callback invoked from the processor thread each time a frame is processed.
using DetectionCallback = std::function<void(DetectionResult)>;

class FrameProcessor {
public:
    // cascadePath: path to haarcascade_frontalface_default.xml
    FrameProcessor(FrameQueue& queue,
                   const std::string& cascadePath,
                   DetectionCallback  cb);
    ~FrameProcessor();

    void start();
    void stop();

private:
    void processLoop();

    FrameQueue&       queue_;
    cv::CascadeClassifier cascade_;
    DetectionCallback cb_;
    std::thread       thread_;
    std::atomic<bool> running_{false};
};
