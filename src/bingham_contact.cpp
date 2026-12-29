// S11: Bingham stick-slip analytic solver, terrain-bent SDF and thin-film deposition.
// Ported from symplect3d src/slug.rs (PR #105). MIT License, Copyright (c) 2026 tuzumi minami.
// See include/mphys/bingham_contact.hpp for the full notice.

#include "mphys/bingham_contact.hpp"

#include "mphys/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {
namespace {

constexpr double kPathNodes = 64.0;
constexpr double kPulseMean = 8.0 / 15.0;

bool finite(double v) { return std::isfinite(v); }

double smoothstep(double e0, double e1, double x) {
    double t = (x - e0) / (e1 - e0);
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    return t * t * (3.0 - 2.0 * t);
}

}  // namespace

// ---------------------------------------------------------------------------------------
// balance
// ---------------------------------------------------------------------------------------

void BinghamBalanceSolver::reserve(std::size_t maxNodes) {
    if (maxNodes > scratch_.capacity()) scratch_.reserve(maxNodes);
}

BinghamBalanceResult BinghamBalanceSolver::balance(const BinghamNode* nodes, std::size_t count,
                                                  double yieldStress, double drag, double force,
                                                  BinghamState* states) {
    BinghamBalanceResult out;
    if (count == 0 || nodes == nullptr) return out;
    if (!(finite(yieldStress) && yieldStress >= 0.0 && finite(drag) && drag > 0.0 && finite(force))) return out;
    if (scratch_.capacity() < count) return out;  // would allocate; caller must reserve
    scratch_.clear();
    double total = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double u = nodes[i].relativeSpeed;
        const double a = nodes[i].area;
        if (!(finite(u) && finite(a) && a >= 0.0)) return out;
        // Body speed at which this node is at rest over the ground.
        scratch_.push_back(BinghamNode{-u, a});
        total += a;
    }
    if (!(total > 0.0)) return out;
    std::sort(scratch_.begin(), scratch_.end(), [](const BinghamNode& a, const BinghamNode& b) {
        if (a.relativeSpeed != b.relativeSpeed) return a.relativeSpeed < b.relativeSpeed;
        return a.area < b.area;
    });
    double moment = 0.0;
    for (const BinghamNode& s : scratch_) moment -= s.relativeSpeed * s.area;
    const BinghamNode* seg = scratch_.data();
    const std::size_t n = scratch_.size();
    auto linear = [&](double forward) {
        return (force - yieldStress * (2.0 * forward - total) - drag * moment) / (drag * total);
    };
    double forward = 0.0;
    std::size_t start = 0;
    double speed = 0.0;
    bool found = false;
    while (start < n) {
        const double rest = seg[start].relativeSpeed;
        const double below = yieldStress * (2.0 * forward - total) + drag * (total * rest + moment);
        if (force < below) {
            speed = linear(forward);
            found = true;
            break;
        }
        double here = 0.0;
        while (start < n && seg[start].relativeSpeed == rest) {
            here += seg[start].area;
            ++start;
        }
        if (force <= below + 2.0 * yieldStress * here) {
            speed = rest;
            found = true;
            break;
        }
        forward += here;
    }
    if (!found) speed = linear(forward);
    if (!finite(speed)) return out;
    out.speed = speed;
    out.ok = true;
    for (std::size_t i = 0; i < count; ++i) {
        // Ground speed of node i is speed + relativeSpeed.
        const double v = speed + nodes[i].relativeSpeed;
        BinghamState st = BinghamState::Stick;
        if (v > 0.0) st = BinghamState::SlipForward;
        else if (v < 0.0) st = BinghamState::SlipBackward;
        if (st == BinghamState::Stick) ++out.stuck;
        else if (st == BinghamState::SlipForward) ++out.forward;
        else ++out.backward;
        if (states) states[i] = st;
    }
    return out;
}

double BinghamBalanceSolver::residual(const BinghamNode* nodes, std::size_t count, double yieldStress,
                                      double drag, double force, double speed) {
    double slipping = 0.0, stuckArea = 0.0, scale = std::fabs(force);
    for (std::size_t i = 0; i < count; ++i) {
        const double a = nodes[i].area;
        const double v = speed + nodes[i].relativeSpeed;
        scale += a * (yieldStress + drag * std::fabs(v));
        if (v > 0.0) slipping += a * (yieldStress + drag * v);
        else if (v < 0.0) slipping += a * (-yieldStress + drag * v);
        else stuckArea += a;
    }
    const double need = force - slipping;
    const double cap = yieldStress * stuckArea;
    double miss = 0.0;
    if (need > cap) miss = need - cap;
    else if (need < -cap) miss = -cap - need;
    return scale > 0.0 ? miss / scale : miss;
}

// ---------------------------------------------------------------------------------------
// Terrain-bent SDF
// ---------------------------------------------------------------------------------------

double terrainLipschitzScale(double maxSlope) {
    const double s = maxSlope > 0.0 ? maxSlope : 0.0;
    return 2.0 / (s + std::sqrt(s * s + 4.0));
}

float terrainBentSdf(float liftedDistance, float heightAboveGround, float maxSlope, bool clipBelowGround) {
    const float d = clipBelowGround ? std::max(liftedDistance, -heightAboveGround) : liftedDistance;
    return static_cast<float>(static_cast<double>(d) * terrainLipschitzScale(maxSlope));
}

// ---------------------------------------------------------------------------------------
// Thin film
// ---------------------------------------------------------------------------------------

bool ThinFilmGrid::initialize(double originX, double originZ, std::size_t columns, std::size_t rows,
                              double cell) {
    if (!(finite(originX) && finite(originZ) && finite(cell))) return false;
    if (columns < 1 || rows < 1 || columns > 8192 || rows > 8192) return false;
    if (!(cell >= 1e-6 && cell <= 1.0)) return false;
    originX_ = originX;
    originZ_ = originZ;
    cell_ = cell;
    columns_ = columns;
    rows_ = rows;
    lastAccepted_ = 0.0;
    thickness_.assign(columns * rows, 0.0);
    return true;
}

bool ThinFilmGrid::depositToThinFilm(const ThinFilmDeposit& d) {
    if (thickness_.empty()) return false;
    if (!(finite(d.fromX) && finite(d.fromZ) && finite(d.toX) && finite(d.toZ))) return false;
    if (!(d.width > 0.0 && finite(d.width))) return false;
    if (!(d.volume >= 0.0 && finite(d.volume))) return false;
    if (d.volume == 0.0) {
        lastAccepted_ = 0.0;
        return true;
    }
    const double radius = 0.5 * d.width;
    const double cell = cell_;
    const double lowX = (std::min(d.fromX, d.toX) - originX_ - radius) / cell;
    const double lowZ = (std::min(d.fromZ, d.toZ) - originZ_ - radius) / cell;
    const double highX = (std::max(d.fromX, d.toX) - originX_ + radius) / cell;
    const double highZ = (std::max(d.fromZ, d.toZ) - originZ_ + radius) / cell;
    if (!(finite(lowX) && finite(lowZ) && finite(highX) && finite(highZ))) return false;
    if (!(std::max(highX - lowX, highZ - lowZ) <= 4096.0)) return false;
    if (!(std::max(std::fabs(lowX), std::fabs(lowZ)) < 1e6)) return false;
    const long long x0 = static_cast<long long>(std::floor(lowX));
    const long long z0 = static_cast<long long>(std::floor(lowZ));
    const long long x1 = static_cast<long long>(std::floor(highX));
    const long long z1 = static_cast<long long>(std::floor(highZ));
    const double ax = d.toX - d.fromX, az = d.toZ - d.fromZ;
    const double len2 = std::max(ax * ax + az * az, static_cast<double>(std::numeric_limits<float>::min()));
    const double r2 = radius * radius;
    auto weight = [&](long long x, long long z) {
        const double cx = originX_ + (static_cast<double>(x) + 0.5) * cell;
        const double cz = originZ_ + (static_cast<double>(z) + 0.5) * cell;
        double t = ((cx - d.fromX) * ax + (cz - d.fromZ) * az) / len2;
        t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
        const double dx = cx - (d.fromX + ax * t);
        const double dz = cz - (d.fromZ + az * t);
        const double share = 1.0 - (dx * dx + dz * dz) / r2;
        return share > 0.0 ? share : 0.0;
    };
    auto inside = [&](long long x, long long z) {
        return x >= 0 && z >= 0 && x < static_cast<long long>(columns_) && z < static_cast<long long>(rows_);
    };
    double total = 0.0;
    for (long long z = z0; z <= z1; ++z)
        for (long long x = x0; x <= x1; ++x) total += weight(x, z);
    const double depth = d.volume / (cell * cell);
    double accepted = 0.0;
    if (total > 0.0) {
        for (long long z = z0; z <= z1; ++z) {
            for (long long x = x0; x <= x1; ++x) {
                if (!inside(x, z)) continue;
                const double w = weight(x, z);
                if (w <= 0.0) continue;
                const double add = depth * w / total;
                thickness_[static_cast<std::size_t>(z) * columns_ + static_cast<std::size_t>(x)] += add;
                accepted += add * cell * cell;
            }
        }
    } else {
        // A strip narrower than a cell can miss every centre.
        const double mx = ((d.fromX + d.toX) * 0.5 - originX_) / cell;
        const double mz = ((d.fromZ + d.toZ) * 0.5 - originZ_) / cell;
        const long long x = static_cast<long long>(std::floor(mx));
        const long long z = static_cast<long long>(std::floor(mz));
        if (inside(x, z)) {
            thickness_[static_cast<std::size_t>(z) * columns_ + static_cast<std::size_t>(x)] += depth;
            accepted = d.volume;
        }
    }
    lastAccepted_ = accepted;
    return true;
}

double ThinFilmGrid::thickness(std::size_t x, std::size_t y) const {
    if (x >= columns_ || y >= rows_) return 0.0;
    return thickness_[y * columns_ + x];
}

double ThinFilmGrid::sample(double x, double z) const {
    const double ax = (x - originX_) / cell_, az = (z - originZ_) / cell_;
    if (!(ax >= 0.0 && az >= 0.0 && ax < static_cast<double>(columns_) && az < static_cast<double>(rows_)))
        return 0.0;
    return thickness_[static_cast<std::size_t>(az) * columns_ + static_cast<std::size_t>(ax)];
}

double ThinFilmGrid::volume() const {
    double s = 0.0;
    for (double t : thickness_) s += t;
    return s * cell_ * cell_;
}

bool ThinFilmGrid::allNonNegative() const {
    for (double t : thickness_)
        if (!(t >= 0.0)) return false;
    return true;
}

void ThinFilmGrid::clear() {
    std::fill(thickness_.begin(), thickness_.end(), 0.0);
    lastAccepted_ = 0.0;
}

std::uint64_t ThinFilmGrid::stateHash() const {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    hashU64(h, columns_);
    hashU64(h, rows_);
    hashF64(h, cell_);
    hashF64(h, originX_);
    hashF64(h, originZ_);
    hashF64(h, lastAccepted_);
    for (double t : thickness_) hashF64(h, t);
    return h;
}

// ---------------------------------------------------------------------------------------
// Crawler
// ---------------------------------------------------------------------------------------

bool BinghamCrawlerParams::valid() const {
    const float positive[] = {length, width, mass, viscosity, mucusThickness, wavelength};
    for (float v : positive)
        if (!(std::isfinite(v) && v > 0.0f)) return false;
    const float nonnegative[] = {yieldStress, waveSpeed, gravity};
    for (float v : nonnegative)
        if (!(std::isfinite(v) && v >= 0.0f)) return false;
    if (segments < 8 || segments > 100000) return false;
    if (!(contraction >= 0.0f && contraction < 0.9f && duty > 0.0f && duty < 0.5f)) return false;
    if (!(length >= 1e-4f && length <= 10.0f) || width > length) return false;
    return true;
}

namespace {
double halfWidth(const BinghamCrawlerParams& p, float x) {
    const double tail = 0.12 + 0.88 * smoothstep(0.0, 0.55, x);
    const double head = 1.0 - 0.3 * smoothstep(0.82, 1.0, x);
    return 0.5 * static_cast<double>(p.width) * tail * head;
}

double segmentArea(const BinghamCrawlerParams& p, std::size_t i) {
    const float x = (static_cast<float>(i) + 0.5f) / static_cast<float>(p.segments);
    const double segment = static_cast<double>(p.length) / static_cast<double>(p.segments);
    return 2.0 * halfWidth(p, x) * segment;
}

// Strain and displacement at material position s and time t.
void wave(const BinghamCrawlerParams& p, double s, double t, double& strain, double& shift) {
    const double wavelength = p.wavelength;
    const double duty = p.duty;
    const double rest = p.stretch();
    const double depth = static_cast<double>(p.contraction) + rest;
    const double cycle = (s - static_cast<double>(p.waveSpeed) * t) / wavelength;
    const double phase = cycle - std::floor(cycle);
    double strainV, inside;
    if (phase < duty) {
        const double x = phase / duty;
        const double y = x * (1.0 - x);
        strainV = rest - depth * 16.0 * y * y;
        inside = 16.0 * x * x * x * (1.0 / 3.0 - x / 2.0 + x * x / 5.0);
    } else {
        strainV = rest;
        inside = kPulseMean;
    }
    const double insideMean = duty * (4.0 / 15.0) + (1.0 - duty) * kPulseMean;
    const double sh = rest * (phase - 0.5) - depth * duty * (inside - insideMean);
    strain = strainV;
    shift = sh * wavelength;
}
}  // namespace

double BinghamCrawlerParams::footArea() const {
    double a = 0.0;
    for (std::size_t i = 0; i < segments; ++i) a += segmentArea(*this, i);
    return a;
}

float BinghamCrawlerParams::stretch() const {
    const double pulse = kPulseMean * static_cast<double>(duty);
    return static_cast<float>(static_cast<double>(contraction) * pulse / (1.0 - pulse));
}

namespace {
bool groundHeight(GroundFn g, void* user, double x, double z, double& h) {
    const float v = g(x, z, user);
    if (!std::isfinite(v)) return false;
    h = v;
    return true;
}
}  // namespace

bool BinghamCrawler::initialize(const BinghamCrawlerParams& p, double headX, double headZ, GroundFn ground,
                                void* groundUser, HeadingFn heading, void* headingUser) {
    ready_ = false;
    if (!p.valid() || ground == nullptr || heading == nullptr) return false;
    if (!(finite(headX) && finite(headZ))) return false;
    const float az = heading(0.0f, headingUser);
    if (!std::isfinite(az)) return false;
    params_ = p;
    const double length = p.length;
    const double step = length / kPathNodes;
    double h0;
    if (!groundHeight(ground, groundUser, headX, headZ, h0)) return false;
    // Upper bound on nodes kept: span of about 2.75 lengths at L/64, plus growth per step.
    const std::size_t cap = 1024;
    path_.clear();
    path_.reserve(cap);
    ahead_.clear();
    ahead_.reserve(cap);
    back_.clear();
    back_.reserve(cap);
    savedPath_.reserve(cap);
    segments_.assign(p.segments, BinghamNode{});
    solver_.reserve(p.segments);
    behindX_ = -std::cos(static_cast<double>(az));
    behindZ_ = -std::sin(static_cast<double>(az));
    path_.push_back(PathNode{0.0, headX, h0, headZ});
    while (path_.front().distance > -1.25 * length) {
        const PathNode from = path_.front();
        // advance backwards
        const double sx = from.x, sz = from.z;
        double hs;
        if (!groundHeight(ground, groundUser, sx, sz, hs)) return false;
        double he;
        if (!groundHeight(ground, groundUser, sx + behindX_ * step, sz + behindZ_ * step, he)) return false;
        const double rise = he - from.y;
        const double flat = step * step / std::sqrt(step * step + rise * rise);
        const double ex = sx + behindX_ * flat, ez = sz + behindZ_ * flat;
        double hey;
        if (!groundHeight(ground, groundUser, ex, ez, hey)) return false;
        const double dx = ex - from.x, dy = hey - from.y, dz = ez - from.z;
        const double chord = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(chord > 0.0 && finite(chord))) return false;
        PathNode node{2.0 * from.distance - (from.distance + chord), ex, hey, ez};
        if (path_.size() >= cap) return false;
        path_.insert(path_.begin(), node);
    }
    time_ = head_ = speed_ = secreted_ = 0.0;
    ready_ = true;
    return true;
}

void BinghamCrawler::along(double distance, double& x, double& y, double& z, double& tx, double& ty,
                           double& tz) const {
    std::size_t after = 0;
    while (after < path_.size() && path_[after].distance < distance) ++after;
    std::size_t i = after;
    if (i < 1) i = 1;
    if (i > path_.size() - 1) i = path_.size() - 1;
    const PathNode& a = path_[i - 1];
    const PathNode& b = path_[i];
    const float t = static_cast<float>((distance - a.distance) / (b.distance - a.distance));
    const double cx = b.x - a.x, cy = b.y - a.y, cz = b.z - a.z;
    x = a.x + cx * t;
    y = a.y + cy * t;
    z = a.z + cz * t;
    const double len = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (len > 0.0) {
        tx = cx / len;
        ty = cy / len;
        tz = cz / len;
    } else {
        tx = 1.0;
        ty = 0.0;
        tz = 0.0;
    }
}

namespace {
// Next node `step` away from `from` toward unit horizontal direction.
bool advanceNode(double fx, double fy, double fz, double fdist, double dirX, double dirZ, double step,
                 GroundFn ground, void* user, double& odist, double& ox, double& oy, double& oz) {
    if (!(finite(dirX) && finite(dirZ))) return false;
    double he;
    if (!groundHeight(ground, user, fx + dirX * step, fz + dirZ * step, he)) return false;
    const double rise = he - fy;
    const double flat = step * step / std::sqrt(step * step + rise * rise);
    const double ex = fx + dirX * flat, ez = fz + dirZ * flat;
    double ey;
    if (!groundHeight(ground, user, ex, ez, ey)) return false;
    const double dx = ex - fx, dy = ey - fy, dz = ez - fz;
    const double chord = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!(chord > 0.0 && finite(chord))) return false;
    odist = fdist + chord;
    ox = ex;
    oy = ey;
    oz = ez;
    return true;
}
}  // namespace

bool BinghamCrawler::extend(double head, GroundFn ground, void* user, HeadingFn heading, void* headingUser) {
    const double length = params_.length;
    const double step = length / kPathNodes;
    ahead_.clear();
    PathNode last = path_.back();
    while (last.distance < head + 0.25 * length) {
        const float az = heading(static_cast<float>(last.distance), headingUser);
        if (!std::isfinite(az)) return false;
        PathNode next;
        if (!advanceNode(last.x, last.y, last.z, last.distance, std::cos(static_cast<double>(az)),
                                   std::sin(static_cast<double>(az)), step, ground, user, next.distance, next.x,
                                   next.y, next.z))
            return false;
        if (ahead_.size() >= ahead_.capacity()) return false;
        ahead_.push_back(next);
        last = next;
    }
    back_.clear();
    PathNode first = path_.front();
    while (first.distance > head - 1.25 * length) {
        PathNode next;
        double od;
        if (!advanceNode(first.x, first.y, first.z, first.distance, behindX_, behindZ_, step, ground,
                                   user, od, next.x, next.y, next.z))
            return false;
        next.distance = 2.0 * first.distance - od;
        if (back_.size() >= back_.capacity()) return false;
        back_.push_back(next);
        first = next;
    }
    if (path_.size() + ahead_.size() + back_.size() > path_.capacity()) return false;
    path_.insert(path_.end(), ahead_.begin(), ahead_.end());
    for (const PathNode& nnode : back_) path_.insert(path_.begin(), nnode);
    while (path_.size() > 2 && path_[1].distance < head - 2.5 * length) {
        path_.erase(path_.begin());
        const double cx = path_[0].x - path_[1].x, cz = path_[0].z - path_[1].z;
        const double len = std::sqrt(cx * cx + cz * cz);
        if (len > 0.0) {
            behindX_ = cx / len;
            behindZ_ = cz / len;
        }
    }
    return true;
}

bool BinghamCrawler::step(float dt, GroundFn ground, void* groundUser, HeadingFn heading, void* headingUser,
                          ThinFilmDeposit* deposit) {
    if (!ready_ || ground == nullptr || heading == nullptr) return false;
    const BinghamCrawlerParams& p = params_;
    if (!(std::isfinite(dt) && dt >= 0.0f && dt * p.waveSpeed <= 0.25f * p.wavelength)) return false;
    double tx0, ty0, tz0, dummy1, dummy2, dummy3;
    along(head_ - static_cast<double>(p.length), tx0, ty0, tz0, dummy1, dummy2, dummy3);
    if (dt == 0.0f) {
        if (deposit) *deposit = ThinFilmDeposit{tx0, tz0, tx0, tz0, p.width, 0.0};
        return true;
    }
    const double dtd = dt;
    const double segLen = static_cast<double>(p.length) / static_cast<double>(p.segments);
    const double start = head_ - static_cast<double>(p.length);
    const double mass = static_cast<double>(p.mass) * static_cast<double>(p.gravity);
    double pull = 0.0, area = 0.0;
    for (std::size_t i = 0; i < p.segments; ++i) {
        const double s = (static_cast<double>(i) + 0.5) * segLen;
        double st, before, after;
        wave(p, s, time_, st, before);
        wave(p, s, time_ + dtd, st, after);
        const double a = segmentArea(p, i);
        double px, py, pz, gx, gy, gz;
        along(start + s + before, px, py, pz, gx, gy, gz);
        pull += a * gy;
        area += a;
        segments_[i] = BinghamNode{(after - before) / dtd, a};
    }
    const double force = -mass * pull / area;
    const double drag = static_cast<double>(p.viscosity) / static_cast<double>(p.mucusThickness);
    const BinghamBalanceResult r = solver_.balance(segments_.data(), segments_.size(), p.yieldStress, drag, force);
    if (!r.ok) return false;
    const double moved = r.speed * dtd;
    if (!(finite(moved) && std::fabs(moved) <= static_cast<double>(p.length))) return false;
    const double head = head_ + moved;
    // extend mutates the path; snapshot it so a failure leaves the state unchanged.
    // Copying into preallocated storage keeps this allocation-free.
    if (savedPath_.capacity() < path_.capacity()) return false;
    savedPath_.assign(path_.begin(), path_.end());
    const double savedBx = behindX_, savedBz = behindZ_;
    if (!extend(head, ground, groundUser, heading, headingUser)) {
        path_.assign(savedPath_.begin(), savedPath_.end());
        behindX_ = savedBx;
        behindZ_ = savedBz;
        return false;
    }
    head_ = head;
    time_ += dtd;
    speed_ = r.speed;
    const double volume = static_cast<double>(p.mucusThickness) * static_cast<double>(p.width) * std::max(moved, 0.0);
    secreted_ += volume;
    double tx1, ty1, tz1;
    along(head_ - static_cast<double>(p.length), tx1, ty1, tz1, dummy1, dummy2, dummy3);
    if (deposit) *deposit = ThinFilmDeposit{tx0, tz0, tx1, tz1, p.width, volume};
    return true;
}

void BinghamCrawler::headPosition(double& x, double& y, double& z) const {
    double tx, ty, tz;
    along(head_, x, y, z, tx, ty, tz);
}

std::uint64_t BinghamCrawler::stateHash() const {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    hashF32(h, params_.length);
    hashF32(h, params_.yieldStress);
    hashU64(h, params_.segments);
    hashF64(h, time_);
    hashF64(h, head_);
    hashF64(h, speed_);
    hashF64(h, secreted_);
    hashF64(h, behindX_);
    hashF64(h, behindZ_);
    hashU64(h, path_.size());
    for (const PathNode& n : path_) {
        hashF64(h, n.distance);
        hashF64(h, n.x);
        hashF64(h, n.y);
        hashF64(h, n.z);
    }
    return h;
}

}  // namespace mphys
