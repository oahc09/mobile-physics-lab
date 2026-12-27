#pragma once
// Opt-in counting global allocator. Include from exactly one translation unit of an
// executable; libmphys.a never includes this header.
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace mphys_alloc {
inline std::atomic<bool> enabled{false};
inline std::atomic<long long> count{0};
inline std::atomic<long long> bytes{0};
inline void note(std::size_t n) {
    if (enabled.load(std::memory_order_relaxed)) {
        count.fetch_add(1, std::memory_order_relaxed);
        bytes.fetch_add(static_cast<long long>(n), std::memory_order_relaxed);
    }
}
inline void* (*volatile mallocFn)(std::size_t) = &std::malloc;
inline void (*volatile freeFn)(void*) = &std::free;
inline void* alloc(std::size_t n) { note(n); return mallocFn(n ? n : 1); }
inline void* allocAligned(std::size_t n, std::size_t a) {
    note(n);
    void* p = nullptr;
    if (a < sizeof(void*)) a = sizeof(void*);
    if (posix_memalign(&p, a, n ? n : 1) != 0) return nullptr;
    return p;
}
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAvailable = false;
#else
constexpr bool kAvailable = true;
#endif
inline void begin() { count.store(0); bytes.store(0); enabled.store(true); }
inline void end() { enabled.store(false); }
} // namespace mphys_alloc

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t n) { void* p = mphys_alloc::alloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return mphys_alloc::alloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return mphys_alloc::alloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    void* p = mphys_alloc::allocAligned(n, static_cast<std::size_t>(a));
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return mphys_alloc::allocAligned(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return mphys_alloc::allocAligned(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p) noexcept { mphys_alloc::freeFn(p); }
void operator delete(void* p, std::size_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p, std::size_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { mphys_alloc::freeFn(p); }
void operator delete(void* p, std::align_val_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p, std::align_val_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { mphys_alloc::freeFn(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { mphys_alloc::freeFn(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { mphys_alloc::freeFn(p); }
#endif
