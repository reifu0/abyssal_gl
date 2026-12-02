// ============================================================================
// Abyssal Garden, OpenGL port: procedural underwater ambience (no sample files)
// A software version of source/src/audio.js of the WebGPU original (MIT, (c) 2026 Maksymilian Dendura): the same
// layers, levels and timing, computed sample by sample instead of in a Web Audio graph.
// Layers: rumble, surface wash, water rush (follows camera speed), drone, bubbles, chimes and distant whale calls.
// One difference: the original convolves with 5 s of fading noise for its reverb; this uses a comb / all-pass
// reverb with the same decay time and level, which costs far less.
// Synth::render() fills interleaved stereo float samples; Synth::camera() is told where the camera is.
// ============================================================================
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

namespace audio {

static const double PI = 3.141592653589793;
static const double VOL = 0.78; // master level: about -18.5 LUFS, peaks near -5.5 dBFS

struct Rng {
  uint32_t s = 20261110u ^ 0x9E3779B9u;
  double rnd() { s += 0x6D2B79F5u; uint32_t t = (s ^ (s >> 15)) * (1u | s); t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t; return double(t ^ (t >> 14)) / 4294967296.0; }
  double rr(double a, double b) { return a + (b - a) * rnd(); }
};
// biquad filters with the Web Audio coefficient formulas (lowpass: Q in dB, bandpass: plain Q)
struct Biquad {
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  void lowpass(double f, double qdb, double sr) {
    const double w = 2 * PI * f / sr, al = std::sin(w) / (2 * std::pow(10, qdb / 20)), c = std::cos(w), a0 = 1 + al;
    b0 = (1 - c) / 2 / a0; b1 = (1 - c) / a0; b2 = b0; a1 = -2 * c / a0; a2 = (1 - al) / a0;
  }
  void bandpass(double f, double q, double sr) {
    const double w = 2 * PI * f / sr, al = std::sin(w) / (2 * q), c = std::cos(w), a0 = 1 + al;
    b0 = al / a0; b1 = 0; b2 = -al / a0; a1 = -2 * c / a0; a2 = (1 - al) / a0;
  }
  inline double run(double x) { const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = x; y2 = y1; y1 = y; return y; }
};
// one channel of reverb: 8 damped combs into 4 all-passes
struct Reverb {
  struct Comb { std::vector<float> d; int i = 0; float fb = 0, damp = 0, lp = 0; };
  struct AP { std::vector<float> d; int i = 0; };
  Comb c[8]; AP a[4]; float scale = 1;
  void init(double sr, int spread, double rt60) {
    static const int CL[8] = { 1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116 }, AL[4] = { 225, 556, 441, 341 };
    for (int k = 0; k < 8; k++) { const int n = int((CL[k] + spread) * sr / 44100 * 1.7); c[k].d.assign(n, 0.f); c[k].fb = (float)std::pow(10, -3.0 * n / (rt60 * sr)); c[k].damp = 0.42f; c[k].i = 0; c[k].lp = 0; }
    for (int k = 0; k < 4; k++) { a[k].d.assign(int((AL[k] + spread) * sr / 44100), 0.f); a[k].i = 0; }
    // level: as loud as the original's normalized impulse response (energy 0.32 at 48 kHz)
    scale = 1; double e = 0; const int n = int(sr * 8);
    for (int i = 0; i < n; i++) { const float y = run(i ? 0.f : 1.f); e += (double)y * y; }
    for (auto& q : c) { std::fill(q.d.begin(), q.d.end(), 0.f); q.lp = 0; } for (auto& q : a) std::fill(q.d.begin(), q.d.end(), 0.f);
    scale = (float)std::sqrt(0.32 / e);
  }
  inline float run(float x) {
    float s = 0;
    for (auto& q : c) { const float y = q.d[q.i]; q.lp = y * (1 - q.damp) + q.lp * q.damp; q.d[q.i] = x + q.lp * q.fb; if (++q.i == (int)q.d.size()) q.i = 0; s += y; }
    for (auto& q : a) { const float b = q.d[q.i], y = b - s; q.d[q.i] = s + b * 0.5f; if (++q.i == (int)q.d.size()) q.i = 0; s = y; }
    return s * scale;
  }
};
// pooled voice: oscillator -> envelope -> pan -> dry + reverb
struct Note { double t, f0, f1, dur, vol, att, pan; };
struct Voice {
  Note q[8]; int qn = 0; Note cur = { -1e9, 440, 440, 1, 0, 0.01, 0 }; double phase = 0; bool on = false;
  void add(const Note& n) { if (qn < 8) q[qn++] = n; }
};

struct Synth {
  double sr = 48000, time = 0;
  std::vector<float> nb[2]; double p1 = 0, p2 = 0;   // brown noise loop, read at speed 1 and 0.63
  Biquad rumF[2], waveF[2], rushF[2];
  Reverb rev[2];
  double droneF[10], droneP[10];
  Voice bub[4], chime[3], whale[2]; int iB = 0, iC = 0, iW = 0;
  Rng r;
  // smoothed levels
  double outG = 0, outT = VOL, washG = 0.25, washT = 0.25, rushG = 0, rushT = 0, rushFq = 300, rushFT = 300, env = 0;
  bool muted = false, toggled = false;
  // scheduler (the 10 Hz timer of the original)
  double next = 0, lt = 0, tB = 1.5, tC = 5, tW = 12, lx = 0, ly = 0, lz = 0, cx = 0, cy = -40, cz = 0; bool first = true;

  void init(double rate) {
    sr = rate;
    // seamless brown noise loop (the end cross-fades into the start)
    const int n = int(sr * 11);
    for (auto& d : nb) { d.assign(n, 0.f); double b = 0; for (int i = 0; i < n + 4096; i++) { b = (b + 0.02 * (r.rnd() * 2 - 1)) / 1.02; if (i < n) d[i] = float(b * 3.5); else { const double k = (i - n) / 4096.0; d[i - n] = float(d[i - n] * k + b * 3.5 * (1 - k)); } } }
    for (int c = 0; c < 2; c++) { rumF[c].lowpass(150, 0.7, sr); waveF[c].bandpass(420, 0.5, sr); rushF[c].bandpass(300, 0.9, sr); rev[c].init(sr, c * 23, 4.6); }
    // drone: stacked fifths on D, each note a pair of slightly detuned sines that slowly beat
    static const double DF[5] = { 73.42, 110, 164.81, 246.94, 369.99 };
    for (int i = 0; i < 5; i++) { droneF[i * 2] = DF[i]; droneF[i * 2 + 1] = DF[i] + r.rr(0.03, 0.11); droneP[i * 2] = droneP[i * 2 + 1] = 0; }
  }
  void camera(double x, double y, double z) { cx = x; cy = y; cz = z; }
  void mute() { muted = !muted; toggled = true; outT = muted ? 0 : VOL; }

  void play(Voice* vs, int n, int& idx, double t, double f0, double f1, double dur, double vol, double att) {
    const double pan = r.rr(-0.7, 0.7); vs[idx].add({ t, f0, f1, dur, vol, att, pan }); idx = (idx + 1) % n;
  }
  void schedule() {
    static const int NOTES[9] = { 0, 2, 5, 7, 9, 12, 14, 17, 19 }; // D major pentatonic, in semitones above A4
    const double now = time, t = now + 0.05, dt = now - lt;
    if (first) { first = false; lt = now; lx = cx; ly = cy; lz = cz; return; }
    if (dt <= 0) return;
    double v = std::sqrt((cx - lx) * (cx - lx) + (cy - ly) * (cy - ly) + (cz - lz) * (cz - lz)) / dt; if (v > 60) v = 0; // ignore jumps to a viewpoint
    lt = now; lx = cx; ly = cy; lz = cz;
    rushT = 0.5 * std::pow(std::min(v / 26, 1.0), 1.2); rushFT = 220 + v * 14;
    double s = 1 + ly / 30; s = s < 0 ? 0 : s > 1 ? 1 : s; washT = 0.25 + 0.55 * s * s;
    if (t > tB) { // a burst of 1-6 bubbles: short rising blips, smaller bubbles higher and shorter
      double tt = t; const double a = r.rnd(), b = r.rnd();
      for (int n = int(1 + a * b * 6); n--;) { const double f = r.rr(380, 1300), up = r.rr(1.4, 2.2), vol = r.rr(0.03, 0.08); play(bub, 4, iB, tt, f, f * up, 0.05 + 40 / f, vol, 0.006); tt += r.rr(0.07, 0.2); }
      tB = tt + r.rr(0.5, 5);
    }
    if (t > tC) { const double f = 440 * std::pow(2, NOTES[int(r.rnd() * 9)] / 12.0); play(chime, 3, iC, t, f, f, 5, r.rr(0.02, 0.04), 0.03); tC = t + r.rr(2.5, 9); }
    if (t > tW) { // a phrase of 2-3 slow glides
      double tt = t;
      for (int n = int(2 + r.rnd() * 2); n--;) { const double f = r.rr(170, 380), d = r.rr(1.6, 3.2), to = r.rr(0.6, 1.7); play(whale, 2, iW, tt, f, f * to, d, 0.08, d * 0.4); tt += d * 0.8; }
      tW = tt + r.rr(20, 50);
    }
  }
  // one sample of a voice pool into dry (d) and reverb send (w)
  inline void voices(Voice* vs, int n, double send, bool tri, double& dl, double& dr, double& wl, double& wr) {
    for (int k = 0; k < n; k++) {
      Voice& v = vs[k];
      if (v.qn && time >= v.q[0].t) { v.cur = v.q[0]; for (int i = 1; i < v.qn; i++) v.q[i - 1] = v.q[i]; v.qn--; v.on = true; }
      if (!v.on) continue;
      const Note& c = v.cur; const double e = time - c.t;
      const double f = e >= c.dur ? c.f1 : c.f0 * std::pow(c.f1 / c.f0, e / c.dur);
      const double g = e < c.att ? c.vol * e / c.att : c.vol * std::exp(-(e - c.att) / ((c.dur - c.att) / 5));
      v.phase += f / sr; if (v.phase >= 1) v.phase -= 1;
      if (e > c.att && g < 1e-5) { v.on = false; continue; }
      const double o = tri ? (v.phase < 0.25 ? 4 * v.phase : v.phase < 0.75 ? 2 - 4 * v.phase : 4 * v.phase - 4) : std::sin(2 * PI * v.phase);
      const double x = (c.pan + 1) / 2 * PI / 2, l = o * g * std::cos(x), rgt = o * g * std::sin(x);
      dl += l; dr += rgt; wl += l * send; wr += rgt * send;
    }
  }
  void render(float* out, int frames) {
    const double N = (double)nb[0].size();
    for (int i = 0; i < frames; i++) {
      if (time >= next) {
        schedule(); next += 0.1;
        // the levels glide to their targets (time constants 1 s, 0.5 s, 0.3 s; mute 0.08 s); steps of 0.1 s here,
        // finer steps below
      }
      if ((i & 63) == 0) {
        const double h = 64 / sr;
        outG += (outT - outG) * (1 - std::exp(-h / (toggled ? 0.08 : 1.0)));
        washG += (washT - washG) * (1 - std::exp(-h / 0.5)); rushG += (rushT - rushG) * (1 - std::exp(-h / 0.3)); rushFq += (rushFT - rushFq) * (1 - std::exp(-h / 0.3));
        for (auto& f : rushF) f.bandpass(rushFq, 0.9, sr);
      }
      const double t = time;
      const double rumG = 0.34 + 0.11 * std::sin(2 * PI * 0.07 * t) + 0.08 * std::sin(2 * PI * 0.113 * t);
      const double waveG = 1 + 0.3 * std::sin(2 * PI * 0.09 * t) + 0.25 * std::sin(2 * PI * 0.151 * t);
      double drone = 0;
      for (int k = 0; k < 10; k++) { droneP[k] += droneF[k] / sr; if (droneP[k] >= 1) droneP[k] -= 1; drone += std::sin(2 * PI * droneP[k]) * (0.022 - (k / 2) * 0.003); }
      double d[2] = { 0, 0 }, w[2] = { 0, 0 };
      voices(bub, 4, 0.12, false, d[0], d[1], w[0], w[1]); voices(chime, 3, 1.2, false, d[0], d[1], w[0], w[1]); voices(whale, 2, 2, true, d[0], d[1], w[0], w[1]);
      const int i1 = (int)p1, i2 = (int)p2; const double f2 = p2 - i2; const int i2b = i2 + 1 < (int)N ? i2 + 1 : 0;
      double peak = 0, o[2];
      for (int c = 0; c < 2; c++) {
        const double n1 = nb[c][i1], n2 = nb[c][i2] + (nb[c][i2b] - nb[c][i2]) * f2;
        // rumble; surface wash + water rush: the same noise played at another speed, so the loops never line up
        const double s = rumF[c].run(n1) * rumG + waveF[c].run(n2) * waveG * washG + rushF[c].run(n2) * rushG + drone + d[c];
        o[c] = (s + rev[c].run(float(drone * 1.5 + w[c]))) * outG;
        peak = std::max(peak, std::fabs(o[c]));
      }
      // limiter: threshold -6 dB, ratio 20, attack 3 ms, release 0.3 s, with the make-up gain Web Audio adds
      env += (peak - env) * (peak > env ? 1 - std::exp(-1 / (0.003 * sr)) : 1 - std::exp(-1 / (0.3 * sr)));
      const double thr = 0.501, gain = (env > thr ? std::pow(env / thr, 1 / 20.0 - 1) : 1) * 1.15;
      for (int c = 0; c < 2; c++) { const double y = o[c] * gain; out[i * 2 + c] = float(y > 1 ? 1 : y < -1 ? -1 : y); }
      p1 += 1; if (p1 >= N) p1 -= N; p2 += 0.63; if (p2 >= N) p2 -= N;
      time += 1 / sr;
    }
  }
};

} // namespace audio
