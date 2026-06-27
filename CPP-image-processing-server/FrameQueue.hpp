#pragma once
#include "PooledBuffer.hpp"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <chrono>

// Bounded, thread-safe queue of PooledBuffers.
// Capacity-bound prevents unbounded memory use if the processor lags
// behind the capture thread; oldest frames are dropped when full.
class FrameQueue {
public:
    explicit FrameQueue(std::size_t capacity = 8) : capacity_(capacity) {}

    // Push a frame. If full, drops the oldest frame to make room.
    // Returns false if a drop occurred.
    bool push(PooledBuffer buf) {
        std::lock_guard<std::mutex> lk(mu_);
        bool dropped = false;
        if (q_.size() >= capacity_) {
            q_.pop();   // drop oldest
            dropped = true;
        }
        q_.push(std::move(buf));
        cv_.notify_one();
        return !dropped;
    }

    // Blocking pop with timeout. Returns nullopt on timeout or shutdown.
    std::optional<PooledBuffer> pop(std::chrono::milliseconds timeout = std::chrono::milliseconds(100)) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, timeout, [this]{ return !q_.empty() || shutdown_; }))
            return std::nullopt;
        if (shutdown_ && q_.empty()) return std::nullopt;
        std::optional<PooledBuffer> result{ std::move(q_.front()) };
        q_.pop();
        return result;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_ = true;
        cv_.notify_all();
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

private:
    std::size_t              capacity_;
    std::queue<PooledBuffer> q_;
    mutable std::mutex       mu_;
    std::condition_variable  cv_;
    bool                     shutdown_ = false;
};
