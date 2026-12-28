#pragma once

// Bit-exact solver snapshots: little-endian IEEE-754 serialization, integrity checks,
// validation helpers and atomic restore support.
//
// The snapshot / validation / atomic-restore / state-hash design follows symplect3d
// (https://github.com/tuzuminami/symplect3d), PR #52: src/leaf.rs (Leaves::set_orientation keeps
// every bit of a quaternion whose length is within 0.0001 of 1, Leaves::state_hash),
// src/film.rs (Film::set_state validates lengths, finiteness, nonnegative thickness and the
// padded wall / edge cells before copying) and src/shishi_odoshi.rs (accumulated time, poured
// water, outflow and the blow history are part of the state and its hash).
//
// MIT License
//
// Copyright (c) 2026 tuzumi minami
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Container layout (all integers little-endian):
//   offset  0  8 bytes  magic "MPHYSNP1"
//   offset  8  u32      container version (1)
//   offset 12  u32      schema tag (which solver wrote the payload)
//   offset 16  u64      payload size in bytes
//   offset 24  u64      FNV-1a 64 of the payload bytes
//   offset 32  ...      payload
// Floats and doubles are stored as their exact IEEE-754 bit patterns, so -0.0, and any
// quaternion that is only unit length up to rounding, come back with identical bits.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

enum class SnapshotError : std::uint32_t {
    Ok = 0,
    NullBuffer,          // null data pointer with nonzero size
    Truncated,           // fewer bytes than the header or the declared payload
    BadMagic,            // not a snapshot container
    UnsupportedVersion,  // container version this build does not read
    SchemaMismatch,      // snapshot of a different solver
    ChecksumMismatch,    // payload bytes were corrupted
    TrailingBytes,       // bytes after the declared payload
    DimensionMismatch,   // grid / particle / leaf counts differ from the target solver
    NonFinite,           // NaN or infinity
    OutOfRange,          // value outside the range the solver can hold
    InvalidQuaternion,   // orientation length outside [0.9999, 1.0001]
    NegativeMass,        // inverse mass < 0
    InvalidBoundary,     // boundary / accumulated / bookkeeping state inconsistent
    MalformedPayload,    // payload structure does not decode
};

const char* snapshotErrorName(SnapshotError e);

enum class SnapshotSchema : std::uint32_t {
    FallingLeaves = 0x4C454146u,  // 'LEAF'
    BandedCloth = 0x434C5448u,    // 'CLTH'
    BandedStrand = 0x53545244u,   // 'STRD'
    ShallowWater = 0x53574832u,   // 'SWH2'
};

constexpr std::uint32_t kSnapshotVersion = 1;
constexpr std::size_t kSnapshotHeaderBytes = 32;

// FNV-1a 64-bit.
constexpr std::uint64_t kFnv1a64Offset = 0xcbf29ce484222325ull;
std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size, std::uint64_t seed = kFnv1a64Offset);

// Exact-bit hash helpers for stateHash(): the raw IEEE-754 bits, little-endian byte order,
// -0.0 kept distinct from +0.0 exactly as stored (as in symplect3d state_hash).
void hashBytes(std::uint64_t& h, const void* data, std::size_t size);
void hashU32(std::uint64_t& h, std::uint32_t v);
void hashU64(std::uint64_t& h, std::uint64_t v);
void hashF32(std::uint64_t& h, float v);
void hashF64(std::uint64_t& h, double v);

// Quaternion length check of symplect3d Leaves::set_orientation: finite components and
// |q| within [0.9999, 1.0001]. Never normalizes, so the stored bits are kept.
bool quaternionBitsValid(float x, float y, float z, float w);
bool quaternionBitsValid(double x, double y, double z, double w);

// Appends little-endian values to a caller-owned buffer. begin() sizes the buffer once
// (one allocation only when the capacity is too small) and writes a placeholder header;
// finish() fills magic, version, schema, payload size and checksum.
class SnapshotWriter {
public:
    explicit SnapshotWriter(std::vector<std::uint8_t>& out) : out_(out) {}

    void begin(SnapshotSchema schema, std::size_t payloadBytes);
    void u8(std::uint8_t v);
    void u32(std::uint32_t v);
    void u64(std::uint64_t v);
    void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
    void f32(float v);
    void f64(double v);
    void finish();

    std::size_t bytesWritten() const { return pos_; }

private:
    void put(const std::uint8_t* p, std::size_t n);
    std::vector<std::uint8_t>& out_;
    std::size_t pos_ = 0;
    SnapshotSchema schema_ = SnapshotSchema::FallingLeaves;
};

// Sequential little-endian reader over a payload. Any read past the end sets the error.
class SnapshotReader {
public:
    SnapshotReader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    bool u8(std::uint8_t& v);
    bool u32(std::uint32_t& v);
    bool u64(std::uint64_t& v);
    bool i32(std::int32_t& v);
    bool f32(float& v);
    bool f64(double& v);

    std::size_t remaining() const { return size_ - pos_; }
    bool atEnd() const { return pos_ == size_; }
    bool failed() const { return failed_; }

private:
    bool take(std::uint8_t* p, std::size_t n);
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    bool failed_ = false;
};

// Checks the container and returns a reader over its payload. On failure the reader is empty.
SnapshotError openSnapshot(const std::uint8_t* data, std::size_t size, SnapshotSchema expected, SnapshotReader& payload);

// Rewrites the checksum of a container in place (used by tests that edit payload bytes).
bool resealSnapshot(std::vector<std::uint8_t>& container);

} // namespace mphys
