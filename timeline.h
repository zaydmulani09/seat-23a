#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

static const int FPS = 30, FRAMES = 420;
static const float DURATION = 14.f, BUMP = 12.05f, FLASH = 5.00f, DROP = 13.35f;

struct Stroke { float t; int src; float amp, tau; };
static const Stroke STROKES[] = {
  {0.42f, 3, 0.060f, 0.05f}, {0.51f, 3, 0.130f, 0.08f}, {0.51f, 0, 0.012f, 0.06f}, {1.77f, 2, 0.050f, 0.05f}, {1.86f, 2, 0.100f, 0.07f},
  {3.10f, 3, 0.050f, 0.05f}, {3.20f, 3, 0.080f, 0.06f}, {3.42f, 3, 0.030f, 0.07f},
  {3.95f, 2, 0.060f, 0.05f}, {4.04f, 2, 0.130f, 0.06f}, {4.04f, 3, 0.030f, 0.06f}, {4.25f, 2, 0.050f, 0.08f},
  {5.00f, 0, 1.10f, 0.05f}, {5.00f, 3, 0.10f, 0.05f}, {5.09f, 0, 2.60f, 0.07f}, {5.09f, 2, 0.30f, 0.06f}, {5.09f, 4, 0.08f, 0.05f}, {5.09f, 3, 0.25f, 0.08f}, {5.23f, 0, 1.40f, 0.08f},
  {5.76f, 0, 0.80f, 0.05f}, {5.76f, 1, 0.45f, 0.05f}, {5.85f, 0, 2.20f, 0.08f}, {5.85f, 2, 0.45f, 0.06f}, {5.85f, 1, 0.22f, 0.06f}, {6.03f, 0, 0.90f, 0.08f},
  {6.86f, 0, 2.70f, 0.07f}, {6.86f, 3, 0.35f, 0.07f}, {6.86f, 4, 0.12f, 0.06f}, {6.86f, 2, 0.40f, 0.07f}, {6.96f, 0, 1.70f, 0.08f}, {6.96f, 1, 0.14f, 0.05f}, {7.11f, 0, 2.10f, 0.10f}, {7.11f, 3, 0.25f, 0.10f},
  {8.04f, 2, 0.90f, 0.06f}, {8.04f, 4, 0.10f, 0.05f}, {8.13f, 2, 0.60f, 0.07f}, {8.13f, 0, 0.60f, 0.07f},
  {12.70f, 0, 0.55f, 0.05f}, {12.70f, 3, 0.08f, 0.05f}, {12.80f, 0, 0.38f, 0.07f}, {12.80f, 2, 0.10f, 0.06f},
  {9.28f, 3, 0.55f, 0.06f}, {9.28f, 1, 0.10f, 0.05f}, {9.37f, 3, 0.85f, 0.08f}, {9.37f, 0, 0.90f, 0.07f}, {9.55f, 3, 0.50f, 0.10f}, {9.55f, 1, 0.16f, 0.06f},
  {10.52f, 0, 1.30f, 0.06f}, {10.52f, 2, 0.35f, 0.06f}, {10.62f, 0, 1.90f, 0.08f}, {10.62f, 4, 0.07f, 0.05f}, {10.80f, 0, 0.90f, 0.09f},
};

static inline float strokePower(float t, int src) {
  float p = 0;
  for (auto& s : STROKES) {
    if (s.src != src || t < s.t) continue;
    float d = t - s.t, rise = 1 - std::exp(-d / 0.004f);
    p += s.amp * rise * (std::exp(-d / s.tau) + 0.10f * std::exp(-d / 0.28f));
  }
  return p;
}

static inline float strobe(float t) {
  float q = std::fmod(t + 0.62f, 1.18f), p = 0;
  for (float s : {0.f, 0.105f}) if (q >= s && q < s + 0.035f) p = 1;
  return p;
}

static inline float hash1(int i, int seed) {
  uint32_t h = (uint32_t)i * 374761393u + (uint32_t)seed * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return ((h ^ (h >> 16)) & 0xffffff) / 8388608.f - 1.f;
}

static inline float wander(float t, float hz, int seed) {
  float x = t * hz + 100;
  int i = (int)std::floor(x);
  float f = x - i;
  f = f * f * f * (f * (f * 6 - 15) + 10);
  return hash1(i, seed) * (1 - f) + hash1(i + 1, seed) * f;
}

static inline float ease(float a, float b, float t) {
  float x = std::min(std::max((t - a) / (b - a), 0.f), 1.f);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

static inline float kick(float t, float t0, float hz, float tau) {
  return t < t0 ? 0.f : std::exp(-(t - t0) / tau) * std::sin(6.2831853f * hz * (t - t0));
}

struct Cam { float x, y, z, yaw, pitch, roll, hfov, diopter, wingBend, plane; };

static inline Cam cameraAt(float t) {
  Cam c;
  float look = ease(3.1f, 4.7f, t), start = ease(5.18f, 5.65f, t), press = ease(10.7f, 12.05f, t), drop = ease(DROP, 14.5f, t);
  c.yaw = 0.035f + 0.115f * look + 0.012f * start - 0.02f * press;
  c.pitch = -0.075f + 0.045f * look + 0.020f * start - 0.006f * press;
  c.roll = 0.062f - 0.022f * look - 0.012f * start + 0.012f * press;
  c.z = -0.292f + 0.022f * look + 0.046f * start + 0.034f * press;
  c.yaw += 0.0105f * wander(t, 0.55f, 1) + 0.0042f * wander(t, 1.7f, 2) + 0.0009f * wander(t, 9.0f, 3);
  c.pitch += 0.0090f * wander(t, 0.62f, 4) + 0.0040f * wander(t, 1.9f, 5) + 0.0010f * wander(t, 10.0f, 6);
  c.roll += 0.0110f * wander(t, 0.40f, 7) + 0.0025f * wander(t, 2.1f, 8);
  c.yaw += 0.010f * kick(t, 5.14f, 3.1f, 0.22f) + 0.006f * kick(t, BUMP, 7.5f, 0.09f);
  c.pitch += -0.014f * kick(t, 5.12f, 2.6f, 0.20f) + 0.016f * kick(t, BUMP, 6.5f, 0.10f);
  c.roll += 0.012f * kick(t, BUMP, 5.2f, 0.12f);
  c.z += -0.007f * kick(t, BUMP, 4.0f, 0.12f) + 0.0035f * wander(t, 0.5f, 9);
  c.pitch -= 0.62f * drop;
  c.yaw += 0.20f * drop;
  c.roll -= 0.25f * drop;
  c.z -= 0.07f * drop;
  c.x = c.z * std::tan(c.yaw - 0.20f * drop) * 0.98f - 0.002f + 0.0030f * wander(t, 0.7f, 10);
  c.y = c.z * std::tan(c.pitch + 0.62f * drop) * 0.9f + 0.003f + 0.0030f * wander(t, 0.6f, 11);
  float hunt = 1 - ease(1.20f, 1.70f, t);
  float over = 0.55f * kick(t, 1.57f, 1.5f, 0.28f) + 0.30f * kick(t, 5.25f, 1.8f, 0.20f) + 0.35f * kick(t, BUMP + 0.1f, 2.0f, 0.22f);
  float early = 1.1f * ease(0.25f, 0.8f, t) * hunt;
  c.diopter = std::max(0.f, 2.5f * hunt + early + std::fabs(over));
  c.hfov = 0.92f * (1 - 0.007f * c.diopter);
  c.wingBend = 0.00022f * wander(t, 0.9f, 12) + 0.00009f * wander(t, 2.3f, 13);
  c.plane = 0.235f * (t - 7.4f);
  return c;
}
