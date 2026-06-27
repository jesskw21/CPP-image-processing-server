#include "FrameProcessor.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <chrono>

FrameProcessor::FrameProcessor(FrameQueue& queue,
                                const std::string& cascadePath,
                                DetectionCallback  cb,
                                DisplayCallback    displayCb)
    : queue_(queue), cb_(std::move(cb)), displayCb_(std::move(displayCb))
{
    if (!cascade_.load(cascadePath))
        throw std::runtime_error("Failed to load cascade: " + cascadePath);
    std::cout << "[FrameProcessor] Loaded cascade from " << cascadePath << "\n" << std::flush;
}

FrameProcessor::~FrameProcessor() { stop(); }

void FrameProcessor::start() {
    running_ = true;
    thread_ = std::thread(&FrameProcessor::processLoop, this);
}

void FrameProcessor::stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
}

void FrameProcessor::processLoop() {
    cv::Mat gray;
    auto lastTime = std::chrono::steady_clock::now();
    int  frameCount = 0;
    double fps = 0.0;

    while (running_) {
        auto frame = queue_.pop(std::chrono::milliseconds(100));
        if (!frame) continue;

        // Convert to grayscale and equalise for better cascade performance.
        cv::cvtColor(frame->mat(), gray, cv::COLOR_BGR2GRAY);
        cv::equalizeHist(gray, gray);

        std::vector<cv::Rect> faces;
        cascade_.detectMultiScale(
            gray, faces,
            1.1,   // scaleFactor
            4,     // minNeighbors — higher reduces false positives
            0,
            cv::Size(30, 30)
        );

        ++frameCount;
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - lastTime).count();
        if (elapsed >= 1.0) {
            fps = frameCount / elapsed;
            frameCount = 0;
            lastTime = now;
        }

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        // Draw bounding boxes and FPS on a copy for the preview window.
        if (displayCb_) {
            cv::Mat annotated = frame->mat().clone();
            for (const auto& r : faces)
                cv::rectangle(annotated, r, cv::Scalar(0, 255, 0), 2);
            std::string label = "Faces: " + std::to_string(faces.size())
                              + "  FPS: " + std::to_string(static_cast<int>(fps));
            cv::putText(annotated, label, {8, 28},
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 0}, 2);
            displayCb_(std::move(annotated));
        }

        if (cb_) cb_({ static_cast<int64_t>(ms), std::move(faces), fps });
    }

    std::cout << "[FrameProcessor] Processing stopped.\n";
}
