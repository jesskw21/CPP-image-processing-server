#pragma once
#include "MemoryPool.hpp"
#include <opencv2/core.hpp>
#include <memory>
#include <functional>

// RAII handle for a block owned by a MemoryPool.
// Wraps the raw pointer in a cv::Mat (no copy) so callers can use it
// directly with OpenCV. The block returns to the pool when this object
// is destroyed or reset.
class PooledBuffer {
public:
    PooledBuffer() = default;

    // Wraps ptr (acquired from pool) and creates a Mat header over it.
    PooledBuffer(MemoryPool& pool, uint8_t* ptr, int rows, int cols, int type)
        : pool_(&pool), ptr_(ptr)
        , mat_(rows, cols, type, ptr)   // zero-copy header
    {}

    PooledBuffer(const PooledBuffer&)            = delete;
    PooledBuffer& operator=(const PooledBuffer&) = delete;

    PooledBuffer(PooledBuffer&& o) noexcept
        : pool_(o.pool_), ptr_(o.ptr_), mat_(std::move(o.mat_))
    { o.pool_ = nullptr; o.ptr_ = nullptr; }

    PooledBuffer& operator=(PooledBuffer&& o) noexcept {
        reset();
        pool_ = o.pool_; ptr_ = o.ptr_; mat_ = std::move(o.mat_);
        o.pool_ = nullptr; o.ptr_ = nullptr;
        return *this;
    }

    ~PooledBuffer() { reset(); }

    cv::Mat&       mat()       { return mat_; }
    const cv::Mat& mat() const { return mat_; }
    bool           valid()  const { return ptr_ != nullptr; }

private:
    void reset() {
        if (pool_ && ptr_) { pool_->release(ptr_); pool_ = nullptr; ptr_ = nullptr; }
        mat_.release();
    }

    MemoryPool* pool_ = nullptr;
    uint8_t*    ptr_  = nullptr;
    cv::Mat     mat_;
};
