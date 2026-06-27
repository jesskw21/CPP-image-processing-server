#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <stack>
#include <mutex>
#include <stdexcept>

// Fixed-size memory pool for image buffers.
// All blocks are the same size (bufferSize bytes); the pool is pre-allocated
// once at construction time so face-detection hot path never calls malloc.
class MemoryPool {
public:
    MemoryPool(std::size_t bufferSize, std::size_t poolCapacity)
        : bufferSize_(bufferSize)
    {
        storage_.resize(bufferSize * poolCapacity);
        for (std::size_t i = 0; i < poolCapacity; ++i)
            free_.push(storage_.data() + i * bufferSize);
    }

    // Returns a pointer to a free block, or nullptr if the pool is exhausted.
    uint8_t* acquire() {
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.empty()) return nullptr;
        uint8_t* ptr = free_.top();
        free_.pop();
        return ptr;
    }

    void release(uint8_t* ptr) {
        std::lock_guard<std::mutex> lk(mu_);
        free_.push(ptr);
    }

    std::size_t bufferSize() const { return bufferSize_; }

private:
    std::size_t              bufferSize_;
    std::vector<uint8_t>     storage_;
    std::stack<uint8_t*>     free_;
    std::mutex               mu_;
};
