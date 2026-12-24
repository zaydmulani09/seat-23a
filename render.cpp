#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "timeline.h"

struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float len(V a) { return std::sqrt(dot(a, a)); }
static inline V norm(V a) { return a * (1.f / std::max(len(a), 1e-12f)); }
static inline float clampf(float x, float a, float b) { return std::min(std::max(x, a), b); }
static inline float smooth(float a, float b, float x) { float t = clampf((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
static inline float mix(float a, float b, float t) { return a + (b - a) * t; }
static const float PI = 3.14159265f;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) { u(); u(); }
  uint32_t u() {
    uint64_t o = s;
    s = o * 6364136223846793005ull + 1442695040888963407ull;
    uint32_t x = (uint32_t)(((o >> 18u) ^ o) >> 27u), r = (uint32_t)(o >> 59u);
    return (x >> r) | (x << ((32 - r) & 31));
  }
  float f() { return (u() >> 8) * (1.f / 16777216.f); }
  float g() { return std::sqrt(-2.f * std::log(1.f - f())) * std::cos(2 * PI * f()); }
  V ball() {
    float z = 2 * f() - 1, a = 2 * PI * f(), r = std::sqrt(std::max(0.f, 1 - z * z));
    return {r * std::cos(a), r * std::sin(a), z};
  }
};

static const int NT = 128;
static std::vector<float> worley, value;

static inline float tableAt(const std::vector<float>& t, V p) {
  float x = p.x * NT, y = p.y * NT, z = p.z * NT;
  float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
  int i = (int)fx & 127, j = (int)fy & 127, k = (int)fz & 127;
  int i1 = (i + 1) & 127, j1 = (j + 1) & 127, k1 = (k + 1) & 127;
  x -= fx; y -= fy; z -= fz;
  auto at = [&](int a, int b, int c) { return t[(c * NT + b) * NT + a]; };
  float a = mix(mix(at(i, j, k), at(i1, j, k), x), mix(at(i, j1, k), at(i1, j1, k), x), y);
  float b = mix(mix(at(i, j, k1), at(i1, j, k1), x), mix(at(i, j1, k1), at(i1, j1, k1), x), y);
  return mix(a, b, z);
}

static void buildNoise() {
  worley.resize(NT * NT * NT);
  value.resize(NT * NT * NT);
  const int C = 8, G = 16;
  std::vector<V> pts(C * C * C);
  std::vector<float> lat(G * G * G);
  Rng r(77);
  for (auto& p : pts) p = {r.f(), r.f(), r.f()};
  for (auto& v : lat) v = r.f();
#pragma omp parallel for
  for (int k = 0; k < NT; k++)
    for (int j = 0; j < NT; j++)
      for (int i = 0; i < NT; i++) {
        float x = i * C / (float)NT, y = j * C / (float)NT, z = k * C / (float)NT;
        int cx = (int)x, cy = (int)y, cz = (int)z;
        float best = 9;
        for (int c = -1; c <= 1; c++)
          for (int b = -1; b <= 1; b++)
            for (int a = -1; a <= 1; a++) {
              V q = pts[(((cz + c) & 7) * C + ((cy + b) & 7)) * C + ((cx + a) & 7)];
              float dx = cx + a + q.x - x, dy = cy + b + q.y - y, dz = cz + c + q.z - z;
              best = std::min(best, dx * dx + dy * dy + dz * dz);
            }
        worley[(k * NT + j) * NT + i] = 1.f - std::sqrt(best);
        float u = i * G / (float)NT, v = j * G / (float)NT, w = k * G / (float)NT;
        int a = (int)u, b = (int)v, c = (int)w;
        u -= a; v -= b; w -= c;
        u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w);
        auto L = [&](int l, int m, int n) { return lat[((n & 15) * G + (m & 15)) * G + (l & 15)]; };
        float s = mix(mix(mix(L(a, b, c), L(a + 1, b, c), u), mix(L(a, b + 1, c), L(a + 1, b + 1, c), u), v),
                      mix(mix(L(a, b, c + 1), L(a + 1, b, c + 1), u), mix(L(a, b + 1, c + 1), L(a + 1, b + 1, c + 1), u), v), w);
        value[(k * NT + j) * NT + i] = s;
      }
}

static const V B0 = {-9, -7, 2.5f}, B1 = {15, 5, 20.5f};
static const int GX = 240, GY = 120, GZ = 180;
static std::vector<float> sdf;

template <class T>
static inline T grid(const std::vector<T>& g, int nx, int ny, int nz, V p) {
  float x = clampf((p.x - B0.x) / (B1.x - B0.x) * nx - 0.5f, 0, nx - 1.001f);
  float y = clampf((p.y - B0.y) / (B1.y - B0.y) * ny - 0.5f, 0, ny - 1.001f);
  float z = clampf((p.z - B0.z) / (B1.z - B0.z) * nz - 0.5f, 0, nz - 1.001f);
  int i = (int)x, j = (int)y, k = (int)z;
  x -= i; y -= j; z -= k;
  size_t o = ((size_t)k * ny + j) * nx + i, sy = nx, sz = (size_t)nx * ny;
  auto l = [](const T& a, const T& b, float t) { return a * (1 - t) + b * t; };
  T a = l(l(g[o], g[o + 1], x), l(g[o + sy], g[o + sy + 1], x), y);
  T b = l(l(g[o + sz], g[o + sz + 1], x), l(g[o + sz + sy], g[o + sz + sy + 1], x), y);
  return l(a, b, z);
}

struct Ball { V c; float r; };

static void buildCloud() {
  sdf.assign((size_t)GX * GY * GZ, 50.f);
  std::vector<Ball> all, core;
  Rng r(4242);
  auto column = [&](float x, float z, float y0, float y1, float r0, float r1, int n, float wob) {
    for (int i = 0; i < n; i++) {
      float t = i / (float)(n - 1);
      core.push_back({{x + wob * r.g(), mix(y0, y1, t), z + wob * r.g()}, mix(r0, r1, t) * (0.88f + 0.24f * r.f())});
    }
  };
  column(1.0f, 10.2f, -6.0f, 1.7f, 2.5f, 1.45f, 9, 0.3f);
  column(-0.5f, 9.4f, -5.0f, 0.3f, 1.5f, 0.85f, 6, 0.2f);
  column(2.4f, 9.6f, -5.0f, 1.0f, 1.5f, 0.8f, 6, 0.2f);
  column(6.6f, 11.6f, -6.0f, 0.4f, 2.4f, 1.15f, 7, 0.35f);
  column(-4.6f, 13.2f, -6.0f, -0.9f, 2.3f, 1.2f, 6, 0.35f);
  column(10.8f, 13.6f, -6.0f, -0.6f, 2.6f, 1.4f, 5, 0.4f);
  column(4.2f, 14.8f, -5.0f, 2.2f, 2.4f, 1.9f, 6, 0.3f);
  for (int i = 0; i < 46; i++) core.push_back({{mix(-9, 15, r.f()), -5.6f + 0.7f * r.g() * 0.6f, mix(5, 20, r.f())}, 0.8f + 0.9f * r.f()});
  for (auto& c : core) {
    all.push_back(c);
    for (int i = 0; i < 20; i++) {
      V d = r.ball();
      d.y = d.y * 0.8f + 0.25f;
      d = norm(d);
      float cr = c.r * (0.26f + 0.24f * r.f());
      Ball b{c.c + d * (c.r * 0.93f), cr};
      all.push_back(b);
      for (int j = 0; j < 7; j++) {
        V e = norm(r.ball() + d * 0.9f);
        all.push_back({b.c + e * (cr * 0.95f), cr * (0.3f + 0.22f * r.f())});
      }
    }
  }
  V cs = {(B1.x - B0.x) / GX, (B1.y - B0.y) / GY, (B1.z - B0.z) / GZ};
#pragma omp parallel for schedule(dynamic, 4)
  for (int k = 0; k < GZ; k++) {
    float z = B0.z + (k + 0.5f) * cs.z;
    for (auto& b : all) {
      float m = b.r + (b.r > 0.75f ? 3.f : 0.9f);
      if (std::fabs(z - b.c.z) > m) continue;
      int j0 = std::max(0, (int)((b.c.y - m - B0.y) / cs.y)), j1 = std::min(GY - 1, (int)((b.c.y + m - B0.y) / cs.y));
      int i0 = std::max(0, (int)((b.c.x - m - B0.x) / cs.x)), i1 = std::min(GX - 1, (int)((b.c.x + m - B0.x) / cs.x));
      for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
          V p = {B0.x + (i + 0.5f) * cs.x, B0.y + (j + 0.5f) * cs.y, z};
          float d = len(p - b.c) - b.r;
          float& s = sdf[((size_t)k * GY + j) * GX + i];
          float kk = 0.07f, h = std::max(kk - std::fabs(s - d), 0.f) / kk;
          s = std::min(s, d) - h * h * kk * 0.25f;
        }
    }
    for (int j = 0; j < GY; j++)
      for (int i = 0; i < GX; i++) {
        V p = {B0.x + (i + 0.5f) * cs.x, B0.y + (j + 0.5f) * cs.y, z};
        V q = {(p.x - 4.5f) / 8.0f, (p.y - 3.25f) / 0.62f, (p.z - 12.4f) / 6.2f};
        float a = (len(q) - 1) * 0.62f;
        float& s = sdf[((size_t)k * GY + j) * GX + i];
        s = std::min(s, std::max(a, 0.35f * a));
        s = std::min(s, p.y + 5.9f);
        s = std::min(s, 3.f);
      }
  }
}

static const float SIG = 34.f;
static const V MOON = norm({-0.60f, 0.60f, -0.32f});

static inline float softness(V p) {
  float n = tableAt(value, p * (1.f / 14.f));
  return mix(0.022f + 0.10f * n * n, 0.42f, smooth(2.5f, 3.1f, p.y));
}

static float cloudDist(V p, bool fine) {
  float d = grid(sdf, GX, GY, GZ, p);
  if (d > 0.42f) return d;
  float hi = smooth(2.5f, 3.1f, p.y);
  V w = {tableAt(value, p * 0.11f) - 0.5f, tableAt(value, p * 0.11f + V{.37f, .11f, .71f}) - 0.5f, tableAt(value, p * 0.11f + V{.73f, .53f, .19f}) - 0.5f};
  V q = p + w * 0.35f;
  float am = 1 - 0.75f * hi;
  d -= am * 0.36f * (tableAt(worley, q * (1 / 6.1f)) - 0.42f);
  if (d > 0.2f) return d;
  d -= am * 0.15f * (tableAt(worley, V{q.z, q.x, q.y} * (1 / 2.3f) + V{.2f, .6f, .1f}) - 0.42f);
  if (d > 0.09f) return d;
  d -= am * 0.062f * (tableAt(worley, V{q.y, q.z, q.x} * (1 / 0.86f)) - 0.42f);
  if (hi > 0) d += hi * 0.34f * (tableAt(value, V{p.x * 0.05f, p.y * 0.5f, p.z * 0.16f}) - 0.42f) * 1.6f;
  if (!fine || d > 0.04f) return d;
  d -= am * 0.026f * (tableAt(worley, V{q.x, q.z, q.y} * (1 / 0.31f)) - 0.42f);
  d -= am * 0.011f * (tableAt(worley, V{q.z, q.y, q.x} * (1 / 0.12f)) - 0.42f);
  return d;
}

static inline float density(V p, bool fine) {
  float d = cloudDist(p, fine);
  return d >= 0 ? 0.f : clampf(-d / softness(p), 0, 1);
}

static const int NS = 5;
struct F4 {
  float v[NS];
  F4 operator*(float s) const { F4 r; for (int i = 0; i < NS; i++) r.v[i] = v[i] * s; return r; }
  F4 operator+(const F4& o) const { F4 r; for (int i = 0; i < NS; i++) r.v[i] = v[i] + o.v[i]; return r; }
};

struct Source { std::vector<V> path; float outside; V tint; };
static std::array<Source, NS> sources;
static thread_local std::array<float, NS> power;
static thread_local float strobeNow = 0;
static thread_local float blurNow = 0;
static float unit = 1;
static const int DX = 120, DY = 60, DZ = 90;
static std::vector<F4> phi;

static void buildSources() {
  Rng r(9001);
  auto chan = [&](int id, V a, V b, float jag, float outside, V tint) {
    Source s;
    s.outside = outside;
    s.tint = tint;
    V p = a;
    int n = 26;
    for (int i = 0; i <= n; i++) {
      V base = a + (b - a) * (i / (float)n);
      p = base * 0.35f + (p + (b - a) * (1.f / n)) * 0.65f + V{r.g(), r.g(), r.g()} * jag;
      s.path.push_back(p);
    }
    sources[id] = s;
  };
  chan(0, {0.2f, -0.6f, 10.4f}, {1.7f, 1.5f, 10.5f}, 0.09f, 0, {0.52f, 0.63f, 1.0f});
  chan(1, {4.3f, -2.0f, 8.9f}, {4.5f, 0.5f, 9.9f}, 0.10f, 1, {0.62f, 0.70f, 1.0f});
  chan(2, {-3.2f, -3.2f, 11.4f}, {-1.7f, -1.7f, 10.6f}, 0.10f, 0, {0.60f, 0.58f, 1.0f});
  chan(3, {2.0f, 2.7f, 12.0f}, {8.0f, 2.9f, 13.2f}, 0.10f, 0, {0.66f, 0.66f, 1.0f});
  chan(4, {-2.6f, 0.6f, 8.2f}, {-3.4f, -1.8f, 9.4f}, 0.10f, 1, {0.64f, 0.70f, 1.0f});
}

static void solveLight() {
  size_t n = (size_t)DX * DY * DZ;
  phi.assign(n, F4{});
  std::vector<float> D(n), A(n);
  std::vector<F4> q(n, F4{});
  float h = (B1.x - B0.x) / DX;
  auto id = [](int i, int j, int k) { return ((size_t)k * DY + j) * DX + i; };
#pragma omp parallel for
  for (int k = 0; k < DZ; k++)
    for (int j = 0; j < DY; j++)
      for (int i = 0; i < DX; i++) {
        float s = 0;
        for (int m = 0; m < 4; m++) {
          V p = {B0.x + (i + 0.25f + 0.5f * (m & 1)) * h, B0.y + (j + 0.25f + 0.5f * (m >> 1)) * h, B0.z + (k + 0.25f + 0.5f * ((m ^ (m >> 1)) & 1)) * h};
          s += density(p, false) * 0.25f;
        }
        float sr = 0.32f + s * SIG * 0.15f;
        D[id(i, j, k)] = 1 / (3 * sr);
        A[id(i, j, k)] = 0.05f * (1 - s) + 0.035f * s;
      }
  for (int s = 0; s < NS; s++)
    for (auto& p : sources[s].path) {
      int i = (int)((p.x - B0.x) / h), j = (int)((p.y - B0.y) / h), k = (int)((p.z - B0.z) / h);
      q[id(i, j, k)].v[s] += 1.f / sources[s].path.size() / (h * h * h);
    }
  for (int it = 0; it < 260; it++)
    for (int c = 0; c < 2; c++)
#pragma omp parallel for
      for (int k = 1; k < DZ - 1; k++)
        for (int j = 1; j < DY - 1; j++)
          for (int i = 1 + ((k + j + c) & 1); i < DX - 1; i += 2) {
            size_t o = id(i, j, k);
            size_t nb[6] = {o - 1, o + 1, o - DX, o + DX, o - (size_t)DX * DY, o + (size_t)DX * DY};
            float sum = A[o] * h * h, w[6];
            for (int m = 0; m < 6; m++) { w[m] = 2 * D[o] * D[nb[m]] / (D[o] + D[nb[m]]); sum += w[m]; }
            for (int s = 0; s < NS; s++) {
              float v = q[o].v[s] * h * h;
              for (int m = 0; m < 6; m++) v += w[m] * phi[nb[m]].v[s];
              phi[o].v[s] += 1.88f * (v / sum - phi[o].v[s]);
            }
          }
  for (auto& f : phi) for (float& v : f.v) v = std::max(v, 0.f);
}

static inline float phiSum(V p) {
  F4 f = grid(phi, DX, DY, DZ, p);
  float s = 0;
  for (int i = 0; i < NS; i++) s += f.v[i] * power[i];
  return s;
}

static V phiColor(V p) {
  F4 f = grid(phi, DX, DY, DZ, p);
  V c = {0, 0, 0};
  for (int i = 0; i < NS; i++) c = c + sources[i].tint * (f.v[i] * power[i] * (1 - 0.45f * sources[i].outside));
  return c;
}

static float lum(V c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

struct Sky { V c; float T; };

static Sky marchSky(V ro, V rd, Rng& r, bool fine) {
  Sky out{{0, 0, 0}, 1};
  float t0 = 0, t1 = 1e9f;
  const float o[3] = {ro.x, ro.y, ro.z}, d[3] = {rd.x, rd.y, rd.z}, a[3] = {B0.x, B0.y, B0.z}, b[3] = {B1.x, B1.y, B1.z};
  for (int i = 0; i < 3; i++) {
    float inv = 1 / (std::fabs(d[i]) < 1e-7f ? 1e-7f : d[i]);
    float p = (a[i] - o[i]) * inv, q = (b[i] - o[i]) * inv;
    t0 = std::max(t0, std::min(p, q));
    t1 = std::min(t1, std::max(p, q));
  }
  if (t0 >= t1) return out;
  float t = t0 + r.f() * 0.1f;
  int inside = 0;
  for (int n = 0; n < 400 && t < t1; n++) {
    V p = ro + rd * t;
    float dd = cloudDist(p, fine);
    float step;
    if (dd > 0.42f) step = std::max(0.12f, (dd - 0.3f) * 0.8f);
    else if (dd > 0) step = std::max(fine ? 0.014f : 0.05f, dd * 0.65f);
    else step = (fine ? 0.016f : 0.05f) * (1 + 0.16f * inside) * (0.7f + 0.6f * r.f());
    step = std::min(step, 0.8f);
    float hz = 0.0045f + 0.03f * smooth(-2.5f, -5.5f, p.y);
    float s = dd < 0 ? clampf(-dd / softness(p), 0, 1) * SIG : 0;
    if (s <= 0) {
      out.c = out.c + phiColor(p) * (hz * step / (4 * PI) * out.T);
      out.T *= std::exp(-hz * step);
    } else {
      inside++;
      V src = phiColor(p);
      float mt = (density(p + MOON * 0.05f, fine) * 0.05f + density(p + MOON * 0.16f, false) * 0.13f + density(p + MOON * 0.45f, false) * 0.32f) * SIG;
      float c0 = cloudDist(p, false), ge = 0.07f;
      V nn = norm({cloudDist(p + V{ge, 0, 0}, false) - c0, cloudDist(p + V{0, ge, 0}, false) - c0, cloudDist(p + V{0, 0, ge}, false) - c0});
      float wrap = clampf((dot(nn, MOON) + 0.35f) / 1.35f, 0, 1), skyward = 0.5f + 0.5f * nn.y;
      float moonIn = 0.0135f * (0.10f + 0.90f * wrap) * (0.50f * std::exp(-0.30f * mt) + 0.34f * std::exp(-0.07f * mt) + 0.16f * std::exp(-0.012f * mt));
      V amb = (V{0.62f, 0.77f, 1.0f} * moonIn + V{0.50f, 0.68f, 1.0f} * (0.0006f + 0.0024f * skyward)) * (unit * smooth(-9.0f, 0.5f, p.y));
      bool lit = lum(src) > unit * 0.0015f;
      float e = 0.12f;
      V g = {0, 0, 0};
      if (lit) g = {phiSum(p + V{e, 0, 0}) - phiSum(p - V{e, 0, 0}), phiSum(p + V{0, e, 0}) - phiSum(p - V{0, e, 0}), phiSum(p + V{0, 0, e}) - phiSum(p - V{0, 0, e})};
      if (lit && len(g) > 1e-9f) {
        g = norm(g);
        float tau = 0, prev = 0;
        static const float ks[5] = {0.03f, 0.08f, 0.17f, 0.32f, 0.55f};
        for (float k : ks) {
          tau += density(p + g * (k * (0.8f + 0.4f * r.f())), k < 0.1f) * (k - prev);
          prev = k;
        }
        src = src * (2.1f / (1 + 2.1f * tau * SIG * 0.15f));
      }
      src = src * (1 / (4 * PI));
      for (int i = 0; i < NS; i++) {
        if (sources[i].outside == 0 || power[i] <= 1e-5f) continue;
        V l = sources[i].path[r.u() % sources[i].path.size()];
        V dl = l - p;
        float R = len(dl);
        dl = dl * (1 / R);
        float tau = 0, prev = 0;
        for (int k = 1; k <= 7; k++) {
          float x = std::min(R, 1.7f) * (k * k / 49.f);
          tau += density(p + dl * (mix(prev, x, r.f())), k < 4) * (x - prev);
          prev = x;
        }
        tau *= SIG;
        float ms = 0.55f * std::exp(-tau * 0.5f) + 0.45f * std::exp(-tau * 0.13f) + 0.12f * std::exp(-tau * 0.03f);
        src = src + sources[i].tint * (power[i] * ms / (4 * PI * (R * R + 0.05f)) * (1 / (4 * PI)) * 3.2f);
      }
      src = src + amb;
      float a1 = 1 - std::exp(-s * step);
      out.c = out.c + src * (a1 * out.T);
      out.T *= 1 - a1;
      if (out.T < 0.012f) { out.T = 0; break; }
    }
    t += step;
  }
  return out;
}

static const int PN = 128;
static std::vector<V> basis[NS];
static V basisMean[NS], basisDir[NS];
static thread_local std::vector<V> probe;
static thread_local V probeMean, probeDir;

static V probeAt(V d) {
  if (d.z < 0) return probeAt(norm({d.x, d.y, -d.z + 0.02f})) * 0.20f;
  float x = clampf((d.x / (1 + d.z) * 0.5f + 0.5f) * PN - 0.5f, 0, PN - 1.001f), y = clampf((d.y / (1 + d.z) * 0.5f + 0.5f) * PN - 0.5f, 0, PN - 1.001f);
  int i = (int)x, j = (int)y;
  x -= i; y -= j;
  return (probe[j * PN + i] * (1 - x) + probe[j * PN + i + 1] * x) * (1 - y) + (probe[(j + 1) * PN + i] * (1 - x) + probe[(j + 1) * PN + i + 1] * x) * y;
}


static void buildBasis(V plane) {
  float keep = unit;
  unit = 0;
  for (int b = 0; b < NS; b++) {
    basis[b].assign(PN * PN, V{0, 0, 0});
#pragma omp parallel for schedule(dynamic, 2)
    for (int j = 0; j < PN; j++) {
      power = {};
      power[b] = 1;
      for (int i = 0; i < PN; i++) {
        Rng r(j * PN + i + 5);
        float x = (i + 0.5f) / PN * 2 - 1, y = (j + 0.5f) / PN * 2 - 1, q = x * x + y * y;
        if (q > 1.1f) continue;
        V d = {2 * x / (1 + q), 2 * y / (1 + q), (1 - q) / (1 + q)};
        V c = {0, 0, 0};
        for (int s = 0; s < 2; s++) c = c + marchSky(plane, norm(d + r.ball() * 0.012f), r, false).c;
        basis[b][j * PN + i] = c * 0.5f;
      }
    }
    probe = basis[b];
    basisMean[b] = basisDir[b] = {0, 0, 0};
    Rng r(3);
    for (int i = 0; i < 8000; i++) {
      V d = r.ball();
      d.z = std::fabs(d.z);
      V c = probeAt(d);
      basisMean[b] = basisMean[b] + c * (1 / 8000.f);
      basisDir[b] = basisDir[b] + d * (lum(c) / 8000.f);
    }
  }
  unit = keep;
}

static void setLight(float t0, float dt) {
  power = {};
  strobeNow = 0;
  for (int k = 0; k < 8; k++) {
    float t = t0 + dt * (k + 0.5f) / 8;
    for (int i = 0; i < NS; i++) power[i] += strokePower(t, i) / 8;
    strobeNow += strobe(t) / 8;
  }
  probe.assign(PN * PN, V{0.62f, 0.76f, 1.0f} * (unit * 0.0034f));
  probeMean = V{0.62f, 0.76f, 1.0f} * (unit * 0.0034f);
  probeDir = V{0.1f, 0, 1} * (unit * 1e-5f);
  for (int b = 0; b < NS; b++) {
    if (power[b] < 1e-6f) continue;
    for (int i = 0; i < PN * PN; i++) probe[i] = probe[i] + basis[b][i] * power[b];
    probeMean = probeMean + basisMean[b] * power[b];
    probeDir = probeDir + basisDir[b] * power[b];
  }
  probeDir = norm(probeDir);
}

static float meter(const std::array<float, NS>& p) {
  std::vector<float> v;
  for (int j = 0; j < PN; j += 2)
    for (int i = 0; i < PN; i += 2) {
      float x = (i + 0.5f) / PN * 2 - 1, y = (j + 0.5f) / PN * 2 - 1;
      if (std::fabs(x - 0.07f) > 0.24f || std::fabs(y) > 0.30f) continue;
      V c = {0, 0, 0};
      for (int b = 0; b < NS; b++) c = c + basis[b][j * PN + i] * p[b];
      v.push_back(lum(c));
    }
  size_t k = v.size() * 88 / 100;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

static std::vector<float> gain;

static void buildGain() {
  gain.resize(FRAMES);
  float g = 8.0f, seen[5] = {0, 0, 0, 0, 0};
  for (int f = 0; f < FRAMES; f++) {
    std::array<float, NS> p{};
    for (int k = 0; k < 6; k++) for (int i = 0; i < NS; i++) p[i] += strokePower((f + k / 6.f) / FPS, i) / 6;
    gain[f] = g;
    float m = meter(p) / unit;
    float want = std::min(8.0f, 0.95f / (seen[2] + 0.02f));
    g *= std::pow(want / g, want < g ? 0.34f : 0.026f);
    for (int k = 4; k > 0; k--) seen[k] = seen[k - 1];
    seen[0] = m;
  }
}

static const float ZW = 15.8f, YA = 0.07f, Y0 = -1.95f, RA = 0.9f, TH1 = 1.36f, WL = 1.75f;

static float YB = 0.0022f;

struct WingP { float d, s, u, n; int part; };

static inline float leAt(float s) { return s < ZW ? 9.2f - 7.3f * s / ZW : 1.9f - 1.55f * std::pow((s - ZW) / 2.8f, 1.25f); }
static inline float teAt(float s) { return s < ZW ? 3.2f - 2.8f * s / ZW : 0.4f - 0.62f * std::pow((s - ZW) / 2.8f, 1.5f); }

static WingP wing(V p) {
  const float th0 = std::atan(YA + 2 * YB * ZW), yw = Y0 + YA * ZW + YB * ZW * ZW;
  const float cz = ZW - RA * std::sin(th0), cy = yw + RA * std::cos(th0);
  const float ez = cz + RA * std::sin(TH1), ey = cy - RA * std::cos(TH1), arc = RA * (TH1 - th0);
  float s, n;
  if (p.z < ZW) {
    float m = YA + 2 * YB * p.z;
    n = (p.y - (Y0 + YA * p.z + YB * p.z * p.z)) / std::sqrt(1 + m * m);
    s = p.z;
  } else { n = 9; s = ZW; }
  if (p.z > ZW - 3.4f) {
    float a = std::atan2(p.z - cz, cy - p.y);
    if (a > th0 && a < TH1) {
      float m = RA - std::hypot(p.z - cz, p.y - cy);
      if (std::fabs(m) < std::fabs(n)) { n = m; s = ZW + RA * (a - th0); }
    }
    float qz = p.z - ez, qy = p.y - ey, al = qz * std::cos(TH1) + qy * std::sin(TH1);
    float c = clampf(al, 0, WL), dz = qz - c * std::cos(TH1), dy = qy - c * std::sin(TH1), dist = std::hypot(dz, dy);
    if (dist < std::fabs(n)) { n = (dy * std::cos(TH1) - dz * std::sin(TH1)) >= 0 ? dist : -dist; s = ZW + arc + c; }
  }
  float le = leAt(s), te = teAt(s), ch = le - te, u = (le - p.x) / ch;
  float uc = clampf(u, 0.0005f, 1);
  float h = ch * 0.054f * 2.6f * std::sqrt(uc) * (1 - uc) + 0.005f;
  float dx = std::max(p.x - le, te - p.x), dn = std::fabs(n) - h, d;
  if (dx > 0) d = std::sqrt(dx * dx + std::max(dn, 0.f) * std::max(dn, 0.f));
  else d = dn * 0.82f;
  WingP w{d, s, u, n, 0};
  static const float fs[3] = {4.1f, 7.7f, 11.4f};
  for (float f : fs) {
    float sc = 1 - (f - 4) * 0.045f;
    V c = {teAt(f) + 0.52f * sc, Y0 + YA * f + YB * f * f - 0.15f * sc, f};
    V q = {(p.x - c.x) / (1.08f * sc), (p.y - c.y) / (0.135f * sc), (p.z - c.z) / (0.12f * sc)};
    float e = (len(q) - 1) * 0.12f * sc * 0.9f;
    if (e < w.d) w = {e, f, 0.5f, 0, 1};
  }
  return w;
}

struct Film { int w, h, spp; };
static const float lensR = 0.0020f;
static V planePos = {0, 0, 0};

static const int SW = 1500, SH = 2100;
static std::vector<std::array<float, 4>> pane, paneSoft;

static void buildPane() {
  pane.assign((size_t)SW * SH, {0, 0, 0, 0});
  Rng r(1234);
  auto put = [&](float x, float y, float v, float c, float s) {
    int i = (int)x, j = (int)y;
    float fx = x - i, fy = y - j;
    for (int b = 0; b < 2; b++)
      for (int a = 0; a < 2; a++) {
        int m = i + a, n = j + b;
        if (m < 0 || n < 0 || m >= SW || n >= SH) continue;
        float w = (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * v;
        auto& q = pane[(size_t)n * SW + m];
        q[0] += w; q[1] += w * c; q[2] += w * s;
      }
  };
  for (int i = 0; i < 1500; i++) {
    float x = r.f() * SW, y = r.f() * SH, a = r.f() * 2 * PI, k = r.g() * 0.0016f;
    if (i % 3 == 0) a = 0.5f * PI + 0.35f * r.g();
    float L = 25 + 420 * std::pow(r.f(), 3.f), v = 0.12f + 1.3f * std::pow(r.f(), 6.f);
    for (float t = 0; t < L; t += 0.8f) {
      float e = std::sin(PI * t / L);
      put(x, y, v * e * (0.6f + 0.4f * r.f()), std::cos(2 * a), std::sin(2 * a));
      x += 0.8f * std::cos(a);
      y += 0.8f * std::sin(a);
      a += k;
    }
  }
  for (int i = 0; i < 900; i++) {
    float x = r.f() * SW, y = r.f() * SH, s = 0.7f + 2.6f * std::pow(r.f(), 4.f), v = 0.4f + r.f();
    for (int b = -8; b <= 8; b++)
      for (int a = -8; a <= 8; a++) {
        int m = (int)x + a, n = (int)y + b;
        if (m < 0 || n < 0 || m >= SW || n >= SH) continue;
        pane[(size_t)n * SW + m][3] += v * std::exp(-(a * a + b * b) / (2 * s * s));
      }
  }
#pragma omp parallel for
  for (int j = 0; j < SH; j++)
    for (int i = 0; i < SW; i++) {
      float x = (i / (float)SW - 0.5f) * 0.25f, y = (j / (float)SH - 0.5f) * 0.35f;
      float n1 = tableAt(value, {x * 1.3f, y * 1.3f, 0.3f}), n2 = tableAt(value, {x * 6, y * 3.5f, 0.7f});
      float sm = 0.06f * smooth(0.45f, 0.85f, n1) * (0.4f + n2);
      float dx = (x + 0.028f) * 0.9f + (y - 0.03f) * 0.42f, dy = (y - 0.03f) * 0.9f - (x + 0.028f) * 0.42f;
      float f = std::exp(-(dx * dx / (0.0085f * 0.0085f) + dy * dy / (0.0125f * 0.0125f)));
      float ridge = 0.5f + 0.5f * std::sin(std::hypot(dx * 1.3f, dy + 0.006f) * 12500 + 6 * n2);
      sm += 0.16f * smooth(0.1f, 0.6f, f) * (0.3f + 0.7f * ridge * ridge);
      float hx = x, hy = y + 0.128f, hr = std::hypot(hx, hy);
      float fr = tableAt(worley, {x * 14, y * 14, 0.1f}) * 0.6f + tableAt(worley, {x * 45, y * 45, 0.4f}) * 0.4f;
      sm += 0.75f * smooth(0.034f, 0.004f, hr + 0.022f * (0.6f - fr)) * smooth(0.25f, 0.8f, fr);
      pane[(size_t)j * SW + i][3] += sm;
    }
}

static void softenPane() {
  const int R = 9;
  float k[R + 1], sum = 0;
  for (int i = 0; i <= R; i++) { k[i] = std::exp(-i * i / 32.f); sum += i ? 2 * k[i] : k[i]; }
  std::vector<std::array<float, 4>> t(pane.size());
  paneSoft.resize(pane.size());
  for (int pass = 0; pass < 2; pass++) {
    auto& in = pass ? t : pane;
    auto& out = pass ? paneSoft : t;
#pragma omp parallel for
    for (int y = 0; y < SH; y++)
      for (int x = 0; x < SW; x++) {
        std::array<float, 4> c = {0, 0, 0, 0};
        for (int i = -R; i <= R; i++) {
          int u = pass ? x : std::clamp(x + i, 0, SW - 1), v = pass ? std::clamp(y + i, 0, SH - 1) : y;
          auto& q = in[(size_t)v * SW + u];
          for (int m = 0; m < 4; m++) c[m] += q[m] * k[std::abs(i)] / sum;
        }
        out[(size_t)y * SW + x] = c;
      }
  }
}

static float openingSd(float x, float y) {
  const float hx = 0.116f, hy = 0.168f, r = 0.088f;
  float qx = std::fabs(x) - hx + r, qy = std::fabs(y) - hy + r;
  return std::min(std::max(qx, qy), 0.f) + std::hypot(std::max(qx, 0.f), std::max(qy, 0.f)) - r;
}

static float wallZ(float x, float y) {
  float s = openingSd(x, y);
  if (s < 0) return 1;
  float a = -0.010f - 0.040f * smooth(0.0f, 0.036f, s) - 0.006f * smooth(0.040f, 0.052f, s);
  return a + 0.00012f * tableAt(worley, {x * 9, y * 9, 0});
}

static V cosDir(V n, Rng& r) { return norm(n + r.ball() * 0.999f); }

static V shadeWall(V p, Rng& r) {
  float e = 0.0009f, z = wallZ(p.x, p.y);
  float zx = wallZ(p.x + e, p.y), zy = wallZ(p.x, p.y + e);
  V n = {0, 0, -1};
  if (zx < 0.5f && zy < 0.5f && z < 0.5f) n = norm({(zx - z) / e, (zy - z) / e, -1});
  else { float s0 = openingSd(p.x, p.y); n = norm({-(openingSd(p.x + e, p.y) - s0), -(openingSd(p.x, p.y + e) - s0), -0.2f * e}); }
  V c = {0, 0, 0};
  for (int i = 0; i < 4; i++) {
    V d = cosDir(n, r);
    if (d.z > 0.01f) {
      float t = -p.z / d.z;
      if (openingSd(p.x + d.x * t, p.y + d.y * t) < 0) c = c + probeAt(d) * 0.25f;
    }
  }
  float dirt = 0.80f + 0.28f * tableAt(value, {p.x * 3, p.y * 3, 0.2f}) + 0.12f * tableAt(value, {p.x * 17, p.y * 17, 0.6f});
  float grain = 0.90f + 0.22f * tableAt(worley, {p.x * 46, p.y * 46, 0.3f});
  float sd = openingSd(p.x, p.y);
  float groove = 1 - 0.65f * smooth(0.0016f, 0.0004f, std::fabs(sd - 0.0405f));
  V lamp = norm({0.45f, 0.55f, -0.70f});
  float key = std::max(0.f, dot(n, lamp)), rim = std::pow(std::max(0.f, dot(n, norm({-0.50f, -0.60f, -0.62f}))), 2.f);
  float fall = 0.45f + 0.75f * clampf(0.5f + p.x * 2.2f + p.y * 1.6f, 0, 1);
  c = c + probeMean * (0.095f + 0.040f * clampf(p.y * 3 + 0.5f, 0, 1)) * (0.35f + 0.65f * std::max(0.f, -n.z));
  c = c + V{1.0f, 0.70f, 0.45f} * (unit * fall * (0.0024f + 0.0125f * key)) + V{0.55f, 0.72f, 1.0f} * (unit * 0.0040f * rim);
  dirt *= grain * groove;
  return c * V{0.60f, 0.585f, 0.55f} * dirt;
}

static V shadeWing(V p, V rd, WingP w, Rng& r) {
  float e = 0.004f;
  V n = norm({wing(p + V{e, 0, 0}).d - wing(p - V{e, 0, 0}).d, wing(p + V{0, e, 0}).d - wing(p - V{0, e, 0}).d, wing(p + V{0, 0, e}).d - wing(p - V{0, 0, e}).d});
  float a1 = tableAt(value, {p.x * 0.06f, p.z * 0.06f, 0.2f}), a2 = tableAt(value, {p.x * 0.05f, p.z * 0.9f, 0.6f}), a3 = tableAt(value, {p.x * 0.7f, p.z * 0.7f, 0.9f});
  float alb = 0.27f + 0.08f * a1 - 0.17f * smooth(0.50f, 0.85f, a2) + 0.03f * a3, rough = 0.15f + 0.17f * a2 + 0.05f * a3, gap = 0, rivet = 0;
  if (w.part == 0) {
    float ch = leAt(w.s) - teAt(w.s), x = w.u * ch;
    auto line = [&](float d, float wd) { return smooth(wd * 1.9f, wd * 0.6f, std::fabs(d)); };
    float cell = std::floor(w.s / 0.93f), f = w.s - (cell + 0.5f) * 0.93f;
    if (w.s < ZW) {
      gap = std::max(gap, 0.55f * line(f, 0.005f) * (w.u < 0.66f));
      gap = std::max(gap, 0.5f * line(x - 0.16f * ch, 0.005f));
      gap = std::max(gap, 0.45f * line(x - 0.42f * ch, 0.004f));
      if (w.s < 12.1f) gap = std::max(gap, 0.95f * line(x - 0.70f * ch, 0.016f));
      else gap = std::max(gap, 0.9f * line(x - 0.75f * ch, 0.011f));
      if (w.s < 11.0f) gap = std::max(gap, 0.7f * line(x - 0.565f * ch, 0.008f));
      float sp = std::fmod(w.s, 1.86f) - 0.93f;
      if (w.u > 0.565f && w.u < 0.70f && w.s < 11) gap = std::max(gap, 0.8f * line(sp, 0.009f));
      if (w.u > 0.70f) for (float q : {5.9f, 12.1f, 14.9f}) gap = std::max(gap, 0.95f * line(w.s - q, 0.014f));
      alb *= 0.80f + 0.36f * std::fmod(std::fabs(std::sin(cell * 91.7f + std::floor(w.u * 4.2f) * 37.1f)) * 43.7f, 1.f);
      if (w.u < 0.10f) { alb = 0.62f; rough = 0.12f; }
      float px = std::fmod(x, 0.034f) - 0.017f, ps = std::fmod(w.s, 0.034f) - 0.017f;
      auto dots = [&](float across, float along) { return smooth(0.0052f, 0.0022f, std::hypot(across, along)); };
      if (w.s < 13) {
        for (float q : {0.014f, -0.014f}) {
          if (w.u < 0.66f) rivet = std::max(rivet, dots(f - q, px));
          for (float g : {0.16f, 0.42f, 0.565f}) rivet = std::max(rivet, dots(x - g * ch - q, ps));
        }
        if (w.u > 0.17f && w.u < 0.41f) rivet = std::max(rivet, 0.7f * dots(f - 0.31f, px) + 0.7f * dots(f + 0.31f, px));
      }
      alb *= 1 - 0.70f * rivet;
      float run = tableAt(value, {0.13f, w.s * 1.35f, 0.41f}) * 0.6f + tableAt(value, {0.77f, w.s * 4.1f, 0.13f}) * 0.4f;
      float behind = std::max(std::exp(-std::max(w.u - 0.16f, 0.f) * 9) * (w.u > 0.16f), std::max(std::exp(-std::max(w.u - 0.565f, 0.f) * 11) * (w.u > 0.565f), std::exp(-std::max(w.u - 0.70f, 0.f) * 6) * (w.u > 0.70f)));
      float grime = smooth(0.50f, 0.78f, run) * behind;
      alb *= 1 - 0.66f * grime;
      rough += 0.16f * grime;
      float scuff = smooth(0.66f, 0.80f, tableAt(value, {p.x * 0.31f, p.z * 0.31f, 0.27f}));
      alb *= 1 + 0.22f * scuff;
      float stain = smooth(0.62f, 0.9f, tableAt(value, {p.x * 0.02f, p.z * 0.55f, 0.35f})) * smooth(0.68f, 0.85f, w.u);
      alb *= 1 - 0.62f * stain;
    } else alb = 0.55f + 0.05f * a1;
    n = norm(n + V{tableAt(value, {p.x * 0.22f, p.z * 0.22f, 0.5f}) - 0.5f, 0, tableAt(value, {p.x * 0.22f + .3f, p.z * 0.22f, 0.8f}) - 0.5f} * 0.06f);
  }
  alb *= 1 - gap;
  V c = {0, 0, 0};
  for (int i = 0; i < 4; i++) c = c + probeAt(cosDir(n, r)) * (0.25f * alb);
  c = c + V{0.60f, 0.76f, 1.0f} * (unit * 0.0115f * alb * std::max(0.f, dot(n, MOON)));
  float cs = clampf(-dot(rd, n), 0, 1), F = 0.055f + 0.945f * std::pow(1 - cs, 5.f);
  for (int i = 0; i < 3; i++) {
    V h = norm(n + V{r.g(), r.g(), r.g()} * (rough * rough * 0.75f));
    V q = rd - h * (2 * dot(rd, h));
    c = c + probeAt(norm(q)) * (F * (1 - gap) / 3.f);
  }
  V nav = {leAt(ZW + 0.2f) + 0.03f, Y0 + YA * ZW + YB * ZW * ZW + 0.05f, ZW + 0.1f};
  V l = nav - p;
  float R2 = dot(l, l);
  float nl = std::max(0.f, dot(n, norm(l))) + 0.05f;
  c = c + V{1.0f, 0.045f, 0.02f} * (unit * 0.022f * alb * nl / (R2 + 0.02f));
  if (strobeNow > 0) c = c + V{0.95f, 0.97f, 1.0f} * (unit * 2.2f * strobeNow * alb * nl / (R2 + 0.05f));
  return c;
}

static V trace(V ro, V rd, Rng& r) {
  float t = (-0.062f - ro.z) / rd.z;
  float dt = (0.062f / rd.z) / 26;
  for (int i = 0; i < 26; i++) {
    V p = ro + rd * (t + dt);
    if (p.z >= wallZ(p.x, p.y)) {
      float a = t, b = t + dt;
      for (int k = 0; k < 7; k++) {
        float m = 0.5f * (a + b);
        V q = ro + rd * m;
        (q.z >= wallZ(q.x, q.y) ? b : a) = m;
      }
      return shadeWall(ro + rd * a, r);
    }
    t += dt;
  }
  V g = ro + rd * (-ro.z / rd.z);
  if (openingSd(g.x, g.y) > 0) return probeMean * 0.012f;
  float shadeY = 0.139f + 0.0015f * std::sin(g.x * 20);
  if (g.y > shadeY) {
    float lip = smooth(0.010f, 0.0f, g.y - shadeY);
    return probeMean * (0.018f + 0.05f * lip) * V{0.6f, 0.58f, 0.54f};
  }
  V add = {0, 0, 0};
  float mul = 0.94f;
  {
    int i = clampf((g.x / 0.25f + 0.5f) * SW, 0, SW - 1), j = clampf((g.y / 0.35f + 0.5f) * SH, 0, SH - 1);
    auto& q = (blurNow < lensR * 1.6f ? paneSoft : pane)[(size_t)j * SW + i];
    V lp = ro + probeDir * (-ro.z / std::max(probeDir.z, 0.2f));
    float vx = g.x - lp.x, vy = g.y - lp.y, vl = std::max(vx * vx + vy * vy, 1e-9f);
    float c2 = (vx * vx - vy * vy) / vl, s2 = 2 * vx * vy / vl;
    float al = q[0] > 1e-5f ? (q[1] * c2 + q[2] * s2) / q[0] : 0;
    float an = std::pow(clampf(0.5f - 0.5f * al, 0, 1), 9.f) + 0.03f;
    add = probeMean * (q[0] * an * 6.0f + q[3] * 0.85f + 0.018f);
    mul *= clampf(1 - 0.35f * q[3], 0.3f, 1);
    float hr = std::hypot(g.x, g.y + 0.128f);
    if (hr < 0.0016f) return probeMean * 0.02f;
  }
  float w = 1.5f;
  bool hit = false;
  float skyT = 0;
  WingP wp{};
  V p = ro;
  for (int i = 0; i < 90 && w < 42; i++) {
    p = ro + rd * w;
    wp = wing(p);
    if (wp.d < 0.0008f + 0.00018f * w) { hit = true; break; }
    w += wp.d;
  }
  V c;
  if (hit) c = shadeWing(p, rd, wp, r);
  else { Sky k = marchSky(planePos, rd, r, true); c = k.c; skyT = k.T; }
  V nav = {leAt(ZW + 0.2f) + 0.03f, Y0 + YA * ZW + YB * ZW * ZW + 0.05f, ZW + 0.1f};
  V to = nav - ro;
  float nd = len(to), ca = dot(to * (1 / nd), rd);
  float ang = std::sqrt(std::max(0.f, 2 * (1 - ca)));
  float nb = 4.84e-6f + 0.5f * blurNow * blurNow, sb = 9e-6f + 0.5f * blurNow * blurNow;
  if (!hit || w > nd - 0.4f) c = c + V{1.0f, 0.10f, 0.05f} * (unit * (1.6f * 4.84e-6f / nb * std::exp(-ang * ang / nb) + 0.006f * std::exp(-ang / 0.012f)));
  if (strobeNow > 0 && (!hit || w > nd - 0.6f)) c = c + V{0.93f, 0.96f, 1.0f} * (unit * strobeNow * (14.f * 9e-6f / sb * std::exp(-ang * ang / sb) + 0.09f * std::exp(-ang / 0.02f) + 0.011f * std::exp(-ang / 0.12f)));
  if (!hit) {
    float cu = rd.x / rd.z * 260, cv = rd.y / rd.z * 260;
    int iu = (int)std::floor(cu), iv = (int)std::floor(cv);
    float hs = hash1(iu * 7919 + iv, 21);
    if (hs > 0.86f && skyT > 0.02f) {
      float du = cu - iu - 0.5f - 0.3f * hash1(iu * 7919 + iv, 22), dv = cv - iv - 0.5f - 0.3f * hash1(iu * 7919 + iv, 23);
      c = c + V{0.9f, 0.95f, 1} * (unit * skyT * 0.10f * std::pow((hs - 0.86f) / 0.14f, 5.f) * std::exp(-(du * du + dv * dv) / 0.03f));
    }
    c = c + V{0.55f, 0.70f, 1.0f} * (unit * skyT * 0.0016f);
  }
  float bx = (g.x - 0.03f) / 0.075f, by = (g.y + 0.075f) / 0.10f, jump = std::exp(-(bx * bx + by * by));
  float knit = 0.75f + 0.25f * std::sin(g.x * 900 + 3 * std::sin(g.y * 420));
  add = add + V{1.0f, 0.66f, 0.44f} * (unit * (0.0007f + 0.0019f * jump * knit * smooth(-0.205f, -0.275f, ro.z)));
  return c * mul + add;
}

static void writePng(const std::string& name, const std::vector<uint8_t>& rgb, int w, int h) {
  static uint32_t table[256];
  for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; table[i] = c; }
  FILE* f = fopen(name.c_str(), "wb");
  auto be = [](std::vector<uint8_t>& o, uint32_t v) { for (int s = 24; s >= 0; s -= 8) o.push_back(v >> s); };
  auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> o;
    be(o, data.size());
    o.insert(o.end(), type, type + 4);
    o.insert(o.end(), data.begin(), data.end());
    uint32_t c = ~0u;
    for (size_t i = 4; i < o.size(); i++) c = table[(c ^ o[i]) & 255] ^ (c >> 8);
    be(o, ~c);
    fwrite(o.data(), 1, o.size(), f);
  };
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  std::vector<uint8_t> hd;
  be(hd, w); be(hd, h);
  for (int v : {8, 2, 0, 0, 0}) hd.push_back(v);
  chunk("IHDR", hd);
  std::vector<uint8_t> raw;
  for (int y = 0; y < h; y++) { raw.push_back(0); raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3); }
  std::vector<uint8_t> z = {0x78, 1};
  uint32_t a = 1, b = 0;
  for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
  for (size_t i = 0; i < raw.size(); i += 65535) {
    size_t n = std::min<size_t>(65535, raw.size() - i);
    z.push_back(i + n == raw.size());
    z.push_back(n & 255); z.push_back(n >> 8); z.push_back(~n & 255); z.push_back((~n >> 8) & 255);
    z.insert(z.end(), raw.begin() + i, raw.begin() + i + n);
  }
  be(z, (b << 16) | a);
  chunk("IDAT", z);
  chunk("IEND", {});
  fclose(f);
}

static void blur(std::vector<V>& im, int w, int h, float s) {
  int R = std::max(1, (int)(s * 3));
  std::vector<float> k(R + 1);
  float sum = 0;
  for (int i = 0; i <= R; i++) { k[i] = std::exp(-i * i / (2 * s * s)); sum += i ? 2 * k[i] : k[i]; }
  for (auto& v : k) v /= sum;
  std::vector<V> t(im.size());
#pragma omp parallel for
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      V c = {0, 0, 0};
      for (int i = -R; i <= R; i++) c = c + im[(size_t)y * w + std::clamp(x + i, 0, w - 1)] * k[std::abs(i)];
      t[(size_t)y * w + x] = c;
    }
#pragma omp parallel for
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      V c = {0, 0, 0};
      for (int i = -R; i <= R; i++) c = c + t[(size_t)std::clamp(y + i, 0, h - 1) * w + x] * k[std::abs(i)];
      im[(size_t)y * w + x] = c;
    }
}

static std::vector<uint8_t> phone(std::vector<V> im, int w, int h, float ex, float noise, uint64_t seed) {
  float sc = w / 1080.f, readNoise = 0.0012f;
  for (auto& c : im) c = c * ex;
  const int q = 4;
  {
    auto src = im;
#pragma omp parallel for
    for (int y = 1; y < h - 1; y++)
      for (int x = 1; x < w - 1; x++) {
        float lo = 1e30f, hi = 0;
        for (int b = -1; b <= 1; b++)
          for (int a = -1; a <= 1; a++)
            if (a || b) { float l = lum(src[(size_t)(y + b) * w + x + a]); lo = std::min(lo, l); hi = std::max(hi, l); }
        float l = lum(src[(size_t)y * w + x]), t = clampf(l, lo, hi);
        if (l > 1e-9f) im[(size_t)y * w + x] = src[(size_t)y * w + x] * (t / l);
      }
  }
  int bw = (w + q - 1) / q, bh = (h + q - 1) / q;
  std::vector<V> small((size_t)bw * bh, V{0, 0, 0});
  std::vector<float> cnt((size_t)bw * bh, 0);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      size_t o = (size_t)(y / q) * bw + x / q;
      small[o] = small[o] + im[(size_t)y * w + x];
      cnt[o]++;
    }
  for (size_t i = 0; i < small.size(); i++) small[i] = small[i] * (1 / cnt[i]);
  auto b1 = small, b2 = small, b3 = small;
  blur(b1, bw, bh, 2.2f * sc);
  blur(b2, bw, bh, 10 * sc);
  blur(b3, bw, bh, 42 * sc);
  auto up = [&](const std::vector<V>& b, int x, int y) {
    float u = clampf((x + 0.5f) / q - 0.5f, 0, bw - 1.001f), v = clampf((y + 0.5f) / q - 0.5f, 0, bh - 1.001f);
    int i = (int)u, j = (int)v;
    u -= i; v -= j;
    return (b[(size_t)j * bw + i] * (1 - u) + b[(size_t)j * bw + i + 1] * u) * (1 - v) + (b[(size_t)(j + 1) * bw + i] * (1 - u) + b[(size_t)(j + 1) * bw + i + 1] * u) * v;
  };
  std::vector<V> o(im.size());
#pragma omp parallel for
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      size_t i = (size_t)y * w + x;
      V c = im[i] * 0.86f + up(b1, x, y) * 0.07f + up(b2, x, y) * 0.04f + up(b3, x, y) * 0.03f;
      float dx = (x + 0.5f) / w - 0.5f, dy = ((y + 0.5f) / h - 0.5f) * h / w;
      float r2 = dx * dx + dy * dy;
      o[i] = c * (1 / ((1 + 0.35f * r2) * (1 + 0.35f * r2)));
    }
  std::vector<V> nz(im.size()), nc(im.size());
  Rng r(seed);
  for (auto& v : nz) { float g = r.g(); v = {g, g, g}; }
  for (auto& v : nc) v = {r.g(), r.g() * 0.7f, r.g()};
  blur(nz, w, h, 1.05f * std::max(sc, 0.5f));
  blur(nc, w, h, 4.2f * std::max(sc, 0.5f));
  auto tone = [](float x) {
    x = std::max(x, 0.f);
    float a = 1 - std::exp(-x * (1 + 0.45f * x));
    a = a <= 0.0031308f ? 12.92f * a : 1.055f * std::pow(a, 1 / 2.4f) - 0.055f;
    return a - 0.045f * std::sin(2 * PI * clampf(a, 0, 1)) * (1 - a) - 0.004f;
  };
  std::vector<V> d(im.size());
#pragma omp parallel for
  for (size_t i = 0; i < o.size(); i++) {
    V c = o[i];
    float L = lum(c), s = noise * std::sqrt(readNoise + 0.09f * L);
    c = c + nz[i] * (s * 1.6f) + V{nc[i].x * 1.0f, nc[i].y * 0.6f, nc[i].z * 1.3f} * (s * 2.4f);
    float hi = smooth(0.8f, 3.0f, L);
    c = c * (1 - hi * 0.8f) + V{L, L, L} * (hi * 0.8f);
    
    d[i] = {tone(c.x), tone(c.y), tone(c.z)};
  }
  auto soft = d;
  blur(soft, w, h, 1.3f * std::max(sc, 0.5f));
  std::vector<uint8_t> out(im.size() * 3);
  for (size_t i = 0; i < d.size(); i++) {
    float det = clampf(lum(d[i]) - lum(soft[i]), -0.06f, 0.06f) * 0.55f;
    float v[3] = {d[i].x + det, d[i].y + det, d[i].z + det};
    for (int k = 0; k < 3; k++) out[i * 3 + k] = (uint8_t)clampf(v[k] * 255 + r.f(), 0, 255);
  }
  return out;
}

int main(int argc, char** argv) {
  auto arg = [&](int i, const char* d) { return std::string(argc > i ? argv[i] : d); };
  int w = std::stoi(arg(1, "360")), h = w * 16 / 9, spp = std::stoi(arg(2, "5")), from = std::stoi(arg(3, "0")), to = std::stoi(arg(4, "420")), skip = std::stoi(arg(5, "1"));
  h += h & 1;
  auto T0 = std::chrono::steady_clock::now();
  auto lap = [&](const std::string& s) { printf("%s %.1fs\n", s.c_str(), std::chrono::duration<float>(std::chrono::steady_clock::now() - T0).count()); fflush(stdout); };
  buildNoise();
  buildCloud();
  buildSources();
  solveLight();
  buildPane();
  softenPane();
  buildBasis({0, 0, 0});
  unit = meter({2.5f, 0.12f, 0.45f, 0.25f, 0.10f});
  buildGain();
  lap("ready");
  const float readout = 0.55f / FPS;
  for (int fr = from; fr < to; fr += skip) {
    float T = fr / (float)FPS, ex = gain[fr] * 0.77f, shutter = mix(0.42f, 0.92f, smooth(1.0f, 5.0f, gain[fr])) / FPS;
    Cam mid = cameraAt(T);
    planePos = {mid.plane, 0, 0};
    YB = 0.0022f + mid.wingBend;
    buildBasis(planePos);
    std::vector<V> im((size_t)w * h);
#pragma omp parallel for schedule(dynamic, 2)
    for (int y = 0; y < h; y++) {
      float row = T + readout * y / h;
      setLight(row, shutter);
      for (int x = 0; x < w; x++) {
        V c = {0, 0, 0};
        Rng r((((uint64_t)fr * h + y) * w + x) * 7919 + 13);
        float turn = 2 * PI * r.f();
        for (int s = 0; s < spp; s++) {
          Cam k = cameraAt(row + shutter * (s + r.f()) / spp);
          V f = norm({std::sin(k.yaw) * std::cos(k.pitch), std::sin(k.pitch), std::cos(k.yaw) * std::cos(k.pitch)});
          V rt = norm(cross({0, 1, 0}, f)), up = cross(f, rt);
          V rx = rt * std::cos(k.roll) + up * std::sin(k.roll), uy = up * std::cos(k.roll) - rt * std::sin(k.roll);
          float th = std::tan(k.hfov / 2);
          float px = ((x + 0.5f + 0.5f * r.g()) / w * 2 - 1) * th, py = (1 - (y + 0.5f + 0.5f * r.g()) / h * 2) * th * h / w;
          V d = f + rx * px + uy * py;
          float a = turn + 2.3999632f * s, q = lensR * std::sqrt((s + r.f()) / spp);
          blurNow = lensR * k.diopter;
          V of = rx * (q * std::cos(a)) + uy * (q * std::sin(a));
          V v = trace(V{k.x, k.y, k.z} + of, norm(d - of * k.diopter), r);
          if (std::isfinite(v.x + v.y + v.z)) c = c + v;
        }
        im[(size_t)y * w + x] = c * (1.f / (spp * unit));
      }
    }
    char name[64];
    snprintf(name, sizeof name, "f%04d.png", fr);
    writePng(name, phone(im, w, h, ex, 0.080f * std::pow(std::max(gain[fr], 0.8f), 0.22f), 99 + fr), w, h);
    lap(name);
  }
}
