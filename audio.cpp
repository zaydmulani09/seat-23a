#include <cstdio>
#include <vector>
#include "timeline.h"

static const int SR = 48000;
static const float TAU = 6.2831853f;

struct Noise {
  uint32_t s;
  float operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (int32_t)s / 2147483648.f; }
};

struct Band {
  float b0, b2, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  Band(float hz, float q) {
    float w = TAU * hz / SR, al = std::sin(w) / (2 * q), a0 = 1 + al;
    b0 = al / a0; b2 = -al / a0; a1 = -2 * std::cos(w) / a0; a2 = (1 - al) / a0;
  }
  float operator()(float x) {
    float y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x; y2 = y1; y1 = y;
    return y;
  }
};

struct Low {
  float k, y = 0;
  explicit Low(float hz) : k(1 - std::exp(-TAU * hz / SR)) {}
  float operator()(float x) { return y += k * (x - y); }
};

int main(int argc, char** argv) {
  int n = (int)(DURATION * SR);
  std::vector<float> L(n), R(n);
  Noise w{1234567u}, wl{891011u}, wr{3344551u}, h{77123u}, rt{99817u};
  Low brown(70), brown2(260), roar(620), air1(5200), air2(5200), rub1(1500), rub2(420), out1(13500), out2(13500);
  Band vent1(2300, 0.6f), vent2(2500, 0.6f), body(410, 0.9f), rat1(1850, 9), rat2(2950, 11), rat3(1240, 8), tap1(1700, 3), tap2(640, 2.2f), hp(180, 0.35f);
  double ph[6] = {0, 0, 0, 0, 0, 0};
  const float tone[6] = {87.f, 91.5f, 174.f, 183.f, 262.f, 349.f}, ta[6] = {0.050f, 0.042f, 0.022f, 0.018f, 0.008f, 0.004f};
  float rattle = 0, agc = 1, env = 0;
  double next = 0.3;
  for (int i = 0; i < n; i++) {
    float t = i / (float)SR, a = w();
    float drone = brown(a) * 3.0f + brown2(a) * 0.95f + (roar(a) - brown2.y) * 0.42f;
    for (int k = 0; k < 6; k++) {
      ph[k] += TAU * tone[k] * (1 + 0.0025f * wander(t, 0.35f, 40 + k)) / SR;
      drone += ta[k] * (0.75f + 0.25f * wander(t, 0.8f, 50 + k)) * (float)std::sin(ph[k]);
    }
    drone *= 0.93f + 0.09f * wander(t, 0.45f, 60);
    float vl = vent1(wl()) * 0.25f + (air1(wl()) - 0.0f) * 0.028f, vr = vent2(wr()) * 0.25f + air2(wr()) * 0.028f;
    float close = 1 + 0.35f * ease(10.7f, BUMP, t);

    if (t > next) {
      rattle = 0.4f + 0.6f * std::fabs(rt());
      float busy = 0.5f + 0.5f * wander(t, 0.7f, 70);
      next = t + 0.028f + 0.055f * std::fabs(rt()) + (busy < 0.45f ? 0.35f * std::fabs(rt()) : 0);
    }
    rattle *= std::exp(-1.f / (0.0035f * SR));
    float rn = rt() * rattle, plastic = rat1(rn) * 0.55f + rat2(rn) * 0.35f + rat3(rn) * 0.4f;

    float chime = 0;
    auto bell = [&](float t0, float f, float g) {
      if (t < t0) return;
      float d = t - t0, at = 1 - std::exp(-d / 0.004f);
      chime += g * at * (std::exp(-d / 0.55f) * std::sin(TAU * f * d) + 0.28f * std::exp(-d / 0.28f) * std::sin(TAU * f * 2.003f * d) + 0.10f * std::exp(-d / 0.12f) * std::sin(TAU * f * 3.01f * d));
    };
    bell(2.95f, 587.3f, 0.055f);
    bell(3.38f, 466.2f, 0.055f);

    float handle = 0.05f + 0.5f * std::exp(-std::pow((t - 4.95f) / 0.28f, 2.f)) + 0.9f * std::exp(-std::pow((t - 7.62f) / 0.17f, 2.f)) + 0.45f * std::exp(-std::pow((t - 11.2f) / 0.35f, 2.f)) + 1.8f * ease(DROP - 0.1f, DROP + 0.3f, t);
    float hn = h(), cloth = (rub1(hn) - rub2(hn)) * handle * (0.55f + 0.45f * wander(t, 23, 80)) * 0.55f;

    float bump = 0, click = 0;
    auto thud = [&](float t0, float g) {
      if (t < t0) return;
      float d = t - t0;
      bump += g * (std::exp(-d / 0.045f) * std::sin(TAU * (118 - 260 * std::min(d, 0.1f)) * d) + 0.4f * std::exp(-d / 0.02f) * std::sin(TAU * 332 * d));
      if (d < 0.05f) click += g * h() * std::exp(-d / 0.0035f);
    };
    thud(BUMP, 0.75f);
    thud(BUMP + 0.085f, 0.28f);
    thud(DROP + 0.22f, 0.22f);
    bump += tap1(click) * 0.9f + tap2(click) * 0.8f;

    float mid = drone * 0.55f * close + body(a) * 0.10f + plastic * 0.55f + chime * 1.15f + cloth + bump;
    float l = mid + vl, r = mid * 0.97f + vr;
    env = std::max(std::fabs(mid), env * std::exp(-1.f / (0.09f * SR)));
    float want = std::min(1.f, 0.34f / std::max(env, 0.01f));
    agc += (want - agc) * (want < agc ? 1 - std::exp(-1.f / (0.004f * SR)) : 1 - std::exp(-1.f / (0.45f * SR)));
    l *= agc; r *= agc;
    float fade = std::min(1.f, t / 0.012f);
    L[i] = std::tanh(out1(l) * 1.5f) * 0.8f * fade;
    R[i] = std::tanh(out2(r) * 1.5f) * 0.8f * fade;
  }
  float lx = 0, ly = 0, rx = 0, ry = 0, k = std::exp(-TAU * 75 / SR);
  std::vector<int16_t> pcm(n * 2);
  for (int i = 0; i < n; i++) {
    ly = k * (ly + L[i] - lx); lx = L[i];
    ry = k * (ry + R[i] - rx); rx = R[i];
    pcm[i * 2] = (int16_t)(std::min(std::max(ly, -1.f), 1.f) * 32000);
    pcm[i * 2 + 1] = (int16_t)(std::min(std::max(ry, -1.f), 1.f) * 32000);
  }
  FILE* f = fopen(argc > 1 ? argv[1] : "sound.wav", "wb");
  auto u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
  auto u16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
  uint32_t bytes = pcm.size() * 2;
  fwrite("RIFF", 1, 4, f); u32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f); u32(16); u16(1); u16(2); u32(SR); u32(SR * 4); u16(4); u16(16);
  fwrite("data", 1, 4, f); u32(bytes);
  fwrite(pcm.data(), 2, pcm.size(), f);
  fclose(f);
}
