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

// Callback fired with an annotated BGR frame (boxes drawn) for display.
// Must only call cv::imshow from the main thread on macOS — store the
// frame here and let the main thread call imshow.
using DisplayCallback = std::function<void(cv::Mat)>;

class FrameProcessor {
public:
    // cascadePath: path to haarcascade_frontalface_default.xml
    FrameProcessor(FrameQueue& queue,
                   const std::string& cascadePath,
                   DetectionCallback  cb,
                   DisplayCallback    displayCb = nullptr);
    ~FrameProcessor();

    void start();
    void stop();

private:
    void processLoop();

    FrameQueue&           queue_;
    cv::CascadeClassifier cascade_;
    DetectionCallback     cb_;
    DisplayCallback       displayCb_;
    std::thread           thread_;
    std::atomic<bool>     running_{false};
};
