// Bit-exact snapshot container and validation helpers (see include/mphys/snapshot.hpp).
// Snapshot design follows symplect3d PR #52 (src/leaf.rs, src/film.rs, src/shishi_odoshi.rs).
// MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/snapshot.hpp"

#include <cmath>
#include <cstring>

namespace mphys {

namespace {
constexpr std::uint8_t kMagic[8] = {'M', 'P', 'H', 'Y', 'S', 'N', 'P', '1'};

void storeU32(std::uint8_t* p, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}
void storeU64(std::uint8_t* p, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}
std::uint32_t loadU32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(p[i]) << (8 * i);
    return v;
}
std::uint64_t loadU64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return v;
}
} // namespace

const char* snapshotErrorName(SnapshotError e) {
    switch (e) {
        case SnapshotError::Ok: return "ok";
        case SnapshotError::NullBuffer: return "null buffer";
        case SnapshotError::Truncated: return "truncated snapshot";
        case SnapshotError::BadMagic: return "bad magic";
        case SnapshotError::UnsupportedVersion: return "unsupported version";
        case SnapshotError::SchemaMismatch: return "schema mismatch";
        case SnapshotError::ChecksumMismatch: return "checksum mismatch";
        case SnapshotError::TrailingBytes: return "trailing bytes";
        case SnapshotError::DimensionMismatch: return "dimension mismatch";
        case SnapshotError::NonFinite: return "non-finite value";
        case SnapshotError::OutOfRange: return "value out of range";
        case SnapshotError::InvalidQuaternion: return "quaternion length outside [0.9999, 1.0001]";
        case SnapshotError::NegativeMass: return "negative inverse mass";
        case SnapshotError::InvalidBoundary: return "invalid boundary state";
        case SnapshotError::MalformedPayload: return "malformed payload";
    }
    return "unknown";
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size, std::uint64_t seed) {
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

void hashBytes(std::uint64_t& h, const void* data, std::size_t size) {
    h = fnv1a64(static_cast<const std::uint8_t*>(data), size, h);
}

void hashU32(std::uint64_t& h, std::uint32_t v) {
    std::uint8_t b[4];
    storeU32(b, v);
    hashBytes(h, b, 4);
}

void hashU64(std::uint64_t& h, std::uint64_t v) {
    std::uint8_t b[8];
    storeU64(b, v);
    hashBytes(h, b, 8);
}

void hashF32(std::uint64_t& h, float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    hashU32(h, bits);
}

void hashF64(std::uint64_t& h, double v) {
    std::uint64_t bits;
    std::memcpy(&bits, &v, 8);
    hashU64(h, bits);
}

bool quaternionBitsValid(float x, float y, float z, float w) {
    const float len = std::sqrt(x * x + y * y + z * z + w * w);
    // False for NaN and infinity.
    return len >= 0.9999f && len <= 1.0001f;
}

bool quaternionBitsValid(double x, double y, double z, double w) {
    const double len = std::sqrt(x * x + y * y + z * z + w * w);
    return len >= 0.9999 && len <= 1.0001;
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------
void SnapshotWriter::begin(SnapshotSchema schema, std::size_t payloadBytes) {
    schema_ = schema;
    const std::size_t total = kSnapshotHeaderBytes + payloadBytes;
    if (out_.capacity() < total) out_.reserve(total);
    out_.resize(total);
    pos_ = kSnapshotHeaderBytes;
}

void SnapshotWriter::put(const std::uint8_t* p, std::size_t n) {
    if (pos_ + n > out_.size()) out_.resize(pos_ + n); // only if the size estimate was short
    std::memcpy(out_.data() + pos_, p, n);
    pos_ += n;
}

void SnapshotWriter::u8(std::uint8_t v) { put(&v, 1); }

void SnapshotWriter::u32(std::uint32_t v) {
    std::uint8_t b[4];
    storeU32(b, v);
    put(b, 4);
}

void SnapshotWriter::u64(std::uint64_t v) {
    std::uint8_t b[8];
    storeU64(b, v);
    put(b, 8);
}

void SnapshotWriter::f32(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    u32(bits);
}

void SnapshotWriter::f64(double v) {
    std::uint64_t bits;
    std::memcpy(&bits, &v, 8);
    u64(bits);
}

void SnapshotWriter::finish() {
    out_.resize(pos_);
    std::uint8_t* h = out_.data();
    std::memcpy(h, kMagic, 8);
    storeU32(h + 8, kSnapshotVersion);
    storeU32(h + 12, static_cast<std::uint32_t>(schema_));
    const std::uint64_t payload = static_cast<std::uint64_t>(pos_ - kSnapshotHeaderBytes);
    storeU64(h + 16, payload);
    storeU64(h + 24, fnv1a64(h + kSnapshotHeaderBytes, static_cast<std::size_t>(payload)));
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------
bool SnapshotReader::take(std::uint8_t* p, std::size_t n) {
    if (failed_ || n > size_ - pos_) {
        failed_ = true;
        return false;
    }
    std::memcpy(p, data_ + pos_, n);
    pos_ += n;
    return true;
}

bool SnapshotReader::u8(std::uint8_t& v) { return take(&v, 1); }

bool SnapshotReader::u32(std::uint32_t& v) {
    std::uint8_t b[4];
    if (!take(b, 4)) return false;
    v = loadU32(b);
    return true;
}

bool SnapshotReader::u64(std::uint64_t& v) {
    std::uint8_t b[8];
    if (!take(b, 8)) return false;
    v = loadU64(b);
    return true;
}

bool SnapshotReader::i32(std::int32_t& v) {
    std::uint32_t u;
    if (!u32(u)) return false;
    v = static_cast<std::int32_t>(u);
    return true;
}

bool SnapshotReader::f32(float& v) {
    std::uint32_t bits;
    if (!u32(bits)) return false;
    std::memcpy(&v, &bits, 4);
    return true;
}

bool SnapshotReader::f64(double& v) {
    std::uint64_t bits;
    if (!u64(bits)) return false;
    std::memcpy(&v, &bits, 8);
    return true;
}

SnapshotError openSnapshot(const std::uint8_t* data, std::size_t size, SnapshotSchema expected, SnapshotReader& payload) {
    payload = SnapshotReader(nullptr, 0);
    if (!data) return size == 0 ? SnapshotError::Truncated : SnapshotError::NullBuffer;
    if (size < kSnapshotHeaderBytes) {
        // Too short to hold a header: still report a foreign magic when the prefix differs.
        if (size >= 8 && std::memcmp(data, kMagic, 8) != 0) return SnapshotError::BadMagic;
        return SnapshotError::Truncated;
    }
    if (std::memcmp(data, kMagic, 8) != 0) return SnapshotError::BadMagic;
    if (loadU32(data + 8) != kSnapshotVersion) return SnapshotError::UnsupportedVersion;
    if (loadU32(data + 12) != static_cast<std::uint32_t>(expected)) return SnapshotError::SchemaMismatch;
    const std::uint64_t payloadBytes = loadU64(data + 16);
    const std::uint64_t available = static_cast<std::uint64_t>(size - kSnapshotHeaderBytes);
    if (payloadBytes > available) return SnapshotError::Truncated;
    if (payloadBytes < available) return SnapshotError::TrailingBytes;
    const std::uint64_t sum = loadU64(data + 24);
    if (fnv1a64(data + kSnapshotHeaderBytes, static_cast<std::size_t>(payloadBytes)) != sum) {
        return SnapshotError::ChecksumMismatch;
    }
    payload = SnapshotReader(data + kSnapshotHeaderBytes, static_cast<std::size_t>(payloadBytes));
    return SnapshotError::Ok;
}

bool resealSnapshot(std::vector<std::uint8_t>& container) {
    if (container.size() < kSnapshotHeaderBytes) return false;
    std::uint8_t* h = container.data();
    const std::uint64_t payload = static_cast<std::uint64_t>(container.size() - kSnapshotHeaderBytes);
    storeU64(h + 16, payload);
    storeU64(h + 24, fnv1a64(h + kSnapshotHeaderBytes, static_cast<std::size_t>(payload)));
    return true;
}

} // namespace mphys
