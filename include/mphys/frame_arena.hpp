#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace mphys {

// ============================================================================
// FrameArena: linear bump allocator for per-step scratch memory.
// reset() rewinds every block in O(number of blocks); with a pre-sized primary
// block that is O(1). Overflow blocks are retained, so after warm-up a steady
// workload performs no heap allocations.
// ============================================================================
class FrameArena {
public:
    FrameArena() = default;
    explicit FrameArena(size_t bytes) { reserve(bytes); }
    ~FrameArena() { release(); }

    FrameArena(const FrameArena& o) { reserve(o.capacity()); }
    FrameArena& operator=(const FrameArena& o) {
        if (this != &o) { release(); reserve(o.capacity()); }
        return *this;
    }
    FrameArena(FrameArena&& o) noexcept { swapWith(o); }
    FrameArena& operator=(FrameArena&& o) noexcept {
        if (this != &o) { release(); swapWith(o); }
        return *this;
    }

    // Ensures the primary block holds at least `bytes`. Invalidates live allocations.
    void reserve(size_t bytes) {
        if (bytes == 0) return;
        if (!blocks_.empty() && blocks_.front().size >= bytes) { reset(); return; }
        release();
        blocks_.push_back(makeBlock(bytes));
    }

    void* allocate(size_t bytes, size_t align = 16) {
        if (bytes == 0) bytes = 1;
        for (; current_ < blocks_.size(); ++current_) {
            Block& b = blocks_[current_];
            const size_t off = (b.used + align - 1) & ~(align - 1);
            if (off + bytes <= b.size) {
                used_ += off + bytes - b.used;
                b.used = off + bytes;
                if (used_ > highWater_) highWater_ = used_;
                return b.data + off;
            }
        }
        size_t grow = blocks_.empty() ? size_t(4096) : blocks_.back().size * 2;
        if (grow < bytes + align) grow = bytes + align;
        blocks_.push_back(makeBlock(grow));
        current_ = blocks_.size() - 1;
        return allocate(bytes, align);
    }

    // Uninitialized storage for trivially copyable scratch arrays.
    template <class T>
    T* allocArray(size_t n) {
        static_assert(std::is_trivially_copyable<T>::value, "FrameArena arrays must be trivially copyable");
        constexpr size_t al = alignof(T) > 16 ? alignof(T) : 16;
        return static_cast<T*>(allocate(sizeof(T) * (n ? n : 1), al));
    }

    template <class T>
    T* allocFilled(size_t n, const T& v) {
        T* p = allocArray<T>(n);
        for (size_t i = 0; i < n; ++i) p[i] = v;
        return p;
    }

    void reset() {
        for (size_t i = 0; i <= current_ && i < blocks_.size(); ++i) blocks_[i].used = 0;
        current_ = 0;
        used_ = 0;
    }

    size_t used() const { return used_; }
    size_t highWater() const { return highWater_; }
    size_t capacity() const {
        size_t c = 0;
        for (const auto& b : blocks_) c += b.size;
        return c;
    }
    size_t blockCount() const { return blocks_.size(); }

private:
    struct Block { unsigned char* data = nullptr; size_t size = 0; size_t used = 0; };

    static Block makeBlock(size_t n) {
        Block b;
        b.data = static_cast<unsigned char*>(::operator new(n, std::align_val_t(64)));
        b.size = n;
        return b;
    }
    void release() {
        for (auto& b : blocks_) ::operator delete(b.data, std::align_val_t(64));
        blocks_.clear();
        current_ = 0;
        used_ = 0;
        highWater_ = 0;
    }
    void swapWith(FrameArena& o) {
        blocks_.swap(o.blocks_);
        std::swap(current_, o.current_);
        std::swap(used_, o.used_);
        std::swap(highWater_, o.highWater_);
    }

    std::vector<Block> blocks_;
    size_t current_ = 0;
    size_t used_ = 0;
    size_t highWater_ = 0;
};

// ============================================================================
// FixedPool: pre-allocated object pool with O(1) acquire/release.
// ============================================================================
template <class T>
class FixedPool {
public:
    FixedPool() = default;
    explicit FixedPool(size_t capacity) { reserve(capacity); }

    void reserve(size_t capacity) {
        items_.assign(capacity, T{});
        free_.clear();
        free_.reserve(capacity);
        for (size_t i = capacity; i-- > 0;) free_.push_back(static_cast<int>(i));
    }
    // Returns -1 when exhausted.
    int acquire() {
        if (free_.empty()) return -1;
        const int i = free_.back();
        free_.pop_back();
        items_[static_cast<size_t>(i)] = T{};
        return i;
    }
    void release(int i) {
        if (i < 0 || static_cast<size_t>(i) >= items_.size() || free_.size() >= items_.size()) return;
        free_.push_back(i);
    }
    void clear() {
        free_.clear();
        for (size_t i = items_.size(); i-- > 0;) free_.push_back(static_cast<int>(i));
    }
    T& operator[](int i) { return items_[static_cast<size_t>(i)]; }
    const T& operator[](int i) const { return items_[static_cast<size_t>(i)]; }
    size_t capacity() const { return items_.size(); }
    size_t inUse() const { return items_.size() - free_.size(); }

private:
    std::vector<T> items_;
    std::vector<int> free_;
};

// ============================================================================
// ScratchList: fixed-capacity append list backed by arena (or caller) memory.
// ============================================================================
template <class T>
struct ScratchList {
    T* data = nullptr;
    int size = 0;
    int cap = 0;

    void bind(T* storage, int capacity) { data = storage; cap = capacity; size = 0; }
    bool push(const T& v) {
        if (size >= cap) return false;
        data[size++] = v;
        return true;
    }
    T& operator[](int i) { return data[i]; }
    const T& operator[](int i) const { return data[i]; }
};

} // namespace mphys
