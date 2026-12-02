// ============================================================================
// Abyssal Garden, OpenGL port: math + procedural world generation (load-time only)
// A C++ translation of source/src/math.js and world.js of the WebGPU original (MIT, (c) 2026 Maksymilian Dendura).
// The random stream is consumed in the same order as in the JavaScript, so the world comes out the same: every
// rnd() / rr() call sits in its own statement (or a braced list), because C++ leaves the order inside one
// expression open.
// ============================================================================
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <array>
#include <functional>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>

namespace gen {

typedef std::array<double, 3> V3;
typedef std::array<double, 4> Q4;
static const double PI = 3.141592653589793, TAU = PI * 2;

// quality level: 0 High, 1 Medium, 2 Low (see quality.js)
static int LV = 0;
static inline int THIN() { return 1 << LV; }

static uint32_t _seed = 20261110u;
static inline double rnd() {
  _seed += 0x6D2B79F5u;
  uint32_t t = (_seed ^ (_seed >> 15)) * (1u | _seed);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return double(t ^ (t >> 14)) / 4294967296.0;
}
static inline double rr(double a, double b) { double r = rnd(); return a + (b - a) * r; }
static inline void rseed(int s) { _seed = 20261110u + uint32_t(s) * 7919u; }
static inline double clampd(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static inline double mix(double a, double b, double t) { return a + (b - a) * t; }
static inline double sstep(double a, double b, double x) { x = clampd((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); }
static inline double jsround(double x) { return std::floor(x + 0.5); }
static inline double fract(double x) { return x - std::floor(x); }
static inline double hyp(double a, double b) { return std::sqrt(a * a + b * b); }
static inline double hyp(double a, double b, double c) { return std::sqrt(a * a + b * b + c * c); }

static inline double ihash(double x, double y, double z) {
  uint32_t h = uint32_t(int32_t(x)) * 374761393u + uint32_t(int32_t(y)) * 668265263u + uint32_t(int32_t(z)) * 1274126177u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return double(h ^ (h >> 16)) / 4294967296.0;
}
static double vnoise(double x, double y, double z) {
  const double ix = std::floor(x), iy = std::floor(y), iz = std::floor(z);
  double fx = x - ix, fy = y - iy, fz = z - iz;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
  const double a = mix(mix(ihash(ix, iy, iz), ihash(ix + 1, iy, iz), fx), mix(ihash(ix, iy + 1, iz), ihash(ix + 1, iy + 1, iz), fx), fy);
  const double b = mix(mix(ihash(ix, iy, iz + 1), ihash(ix + 1, iy, iz + 1), fx), mix(ihash(ix, iy + 1, iz + 1), ihash(ix + 1, iy + 1, iz + 1), fx), fy);
  return mix(a, b, fz);
}
static double fbm(double x, double y, double z, int o = 4) {
  double a = 0.5, s = 0;
  for (int i = 0; i < o; i++) { s += a * vnoise(x, y, z); x = x * 2.03 + 17.1; y = y * 2.03 + 31.7; z = z * 2.03 + 5.3; a *= 0.5; }
  return s / (1 - 2 * a);
}

// quaternions
static Q4 qAxis(double x, double y, double z, double a) { double l = hyp(x, y, z); if (l == 0) l = 1; const double s = std::sin(a / 2) / l; return { x * s, y * s, z * s, std::cos(a / 2) }; }
static Q4 qMul(const Q4& a, const Q4& b) {
  return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
           a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
           a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
           a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
static Q4 qRand() { Q4 q = { rr(-1, 1), rr(-1, 1), rr(-1, 1), rr(-1, 1) }; double l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]); if (l == 0) l = 1; for (auto& v : q) v /= l; return q; }
// shortest rotation taking +Y to n
static Q4 qFromY(double nx, double ny, double nz) {
  if (ny < -0.9999) return { 1, 0, 0, 0 };
  Q4 q = { nz, 0, -nx, 1 + ny }; const double l = std::sqrt(q[0] * q[0] + q[2] * q[2] + q[3] * q[3]); for (auto& v : q) v /= l; return q;
}

// world grid
static const int NX = 512, NY = 80, NZ = 512;
static const double VS = 0.75, OX = -192, OY = -56, OZ = -192;
static const int CELLS = 16; static const double CELLW = 24; // culling grid over XZ
static const int NCHUNK = 7; // 3 small + 3 large rock chunk meshes + pebbles
static const int NCELL = CELLS * CELLS;

// ---------------------------------------------------------------- naive surface nets
// D: scalar field (>0 inside), dims nx,ny,nz. Returns grid-space positions + triangle indices.
struct Nets { std::vector<float> pos; std::vector<uint32_t> idx; int nv = 0, ni = 0; };
static Nets surfaceNets(const float* D, int nx, int ny, int nz) {
  Nets o; const int sl = nx * ny;
  std::vector<int32_t> cur(sl, 0), prev(sl, 0);
  for (int z = 0; z < nz - 1; z++) {
    for (int y = 0; y < ny - 1; y++) {
      int i0 = nx * (y + ny * z);
      for (int x = 0; x < nx - 1; x++, i0++) {
        const double d0 = D[i0], d1 = D[i0 + 1], d2 = D[i0 + nx], d3 = D[i0 + nx + 1];
        const double d4 = D[i0 + sl], d5 = D[i0 + sl + 1], d6 = D[i0 + sl + nx], d7 = D[i0 + sl + nx + 1];
        const int m = (d0 > 0) | ((d1 > 0) << 1) | ((d2 > 0) << 2) | ((d3 > 0) << 3) | ((d4 > 0) << 4) | ((d5 > 0) << 5) | ((d6 > 0) << 6) | ((d7 > 0) << 7);
        if (m == 0 || m == 255) continue;
        double sx = 0, sy = 0, sz = 0, t; int n = 0;
        if ((d0 > 0) != (d1 > 0)) { t = d0 / (d0 - d1); sx += t; n++; }
        if ((d2 > 0) != (d3 > 0)) { t = d2 / (d2 - d3); sx += t; sy += 1; n++; }
        if ((d4 > 0) != (d5 > 0)) { t = d4 / (d4 - d5); sx += t; sz += 1; n++; }
        if ((d6 > 0) != (d7 > 0)) { t = d6 / (d6 - d7); sx += t; sy += 1; sz += 1; n++; }
        if ((d0 > 0) != (d2 > 0)) { t = d0 / (d0 - d2); sy += t; n++; }
        if ((d1 > 0) != (d3 > 0)) { t = d1 / (d1 - d3); sy += t; sx += 1; n++; }
        if ((d4 > 0) != (d6 > 0)) { t = d4 / (d4 - d6); sy += t; sz += 1; n++; }
        if ((d5 > 0) != (d7 > 0)) { t = d5 / (d5 - d7); sy += t; sx += 1; sz += 1; n++; }
        if ((d0 > 0) != (d4 > 0)) { t = d0 / (d0 - d4); sz += t; n++; }
        if ((d1 > 0) != (d5 > 0)) { t = d1 / (d1 - d5); sz += t; sx += 1; n++; }
        if ((d2 > 0) != (d6 > 0)) { t = d2 / (d2 - d6); sz += t; sy += 1; n++; }
        if ((d3 > 0) != (d7 > 0)) { t = d3 / (d3 - d7); sz += t; sx += 1; sy += 1; n++; }
        const int vi = o.nv++;
        o.pos.push_back(float(x + sx / n)); o.pos.push_back(float(y + sy / n)); o.pos.push_back(float(z + sz / n));
        const int ci = x + nx * y;
        cur[ci] = vi;
        const bool s0 = d0 > 0;
        auto quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
          if (s0) { o.idx.insert(o.idx.end(), { a, b, c, a, c, d }); } else { o.idx.insert(o.idx.end(), { a, c, b, a, d, c }); }
        };
        if ((d1 > 0) != s0 && y > 0 && z > 0) quad(vi, cur[ci - nx], prev[ci - nx], prev[ci]);
        if ((d2 > 0) != s0 && x > 0 && z > 0) quad(vi, prev[ci], prev[ci - 1], cur[ci - 1]);
        if ((d4 > 0) != s0 && x > 0 && y > 0) quad(vi, cur[ci - 1], cur[ci - 1 - nx], cur[ci - nx]);
      }
    }
    std::swap(cur, prev);
  }
  o.ni = (int)o.idx.size();
  return o;
}

// trilinear sampler over a scalar grid (grid coords)
struct Sampler3 {
  const float* D = nullptr; int nx = 0, ny = 0, nz = 0;
  double operator()(double x, double y, double z) const {
    x = clampd(x, 0, nx - 1.001); y = clampd(y, 0, ny - 1.001); z = clampd(z, 0, nz - 1.001);
    const int ix = (int)x, iy = (int)y, iz = (int)z; const double fx = x - ix, fy = y - iy, fz = z - iz;
    const int i = ix + nx * (iy + ny * iz), sl = nx * ny;
    const double a = mix(mix(D[i], D[i + 1], fx), mix(D[i + nx], D[i + nx + 1], fx), fy);
    const double b = mix(mix(D[i + sl], D[i + sl + 1], fx), mix(D[i + sl + nx], D[i + sl + nx + 1], fx), fy);
    return mix(a, b, fz);
  }
};

// ---------------------------------------------------------------- mesh builder (solid vertex format: f32x3 pos, snorm8x4 normal+aux)
struct GMesh { std::vector<uint8_t> vb; std::vector<uint32_t> ib; int nv = 0, v0 = 0, i0 = 0; };
typedef std::function<double(int)> KFn;
typedef std::function<V3(const V3&, int)> UpFn;
static KFn K(double v) { return [v](int) { return v; }; }
struct Mesh {
  std::vector<double> p, aux; std::vector<uint32_t> i;
  int v(double x, double y, double z, double a = 1) { p.push_back(x); p.push_back(y); p.push_back(z); aux.push_back(a); return (int)p.size() / 3 - 1; }
  int v(const V3& q, double a = 1) { return v(q[0], q[1], q[2], a); }
  void tri(int a, int b, int c) { i.push_back(a); i.push_back(b); i.push_back(c); }
  void quad(int a, int b, int c, int d) { tri(a, b, c); tri(a, c, d); }
  // box-section sweep along a polyline; faces get their own vertices (hard edges)
  void sweep(const std::vector<V3>& pts, KFn w, KFn h, UpFn upFn, bool caps = true) {
    std::vector<std::array<int, 8>> rings; const int np = (int)pts.size();
    for (int k = 0; k < np; k++) {
      const V3& pp = pts[k]; const V3& a = pts[std::max(k - 1, 0)]; const V3& b = pts[std::min(k + 1, np - 1)];
      double tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2]; double tl = hyp(tx, ty, tz); if (tl == 0) tl = 1; tx /= tl; ty /= tl; tz /= tl;
      const V3 u0 = upFn ? upFn(pp, k) : V3{ 0, 1, 0 };
      double sx = u0[1] * tz - u0[2] * ty, sy = u0[2] * tx - u0[0] * tz, sz = u0[0] * ty - u0[1] * tx; double sl = hyp(sx, sy, sz); if (sl == 0) sl = 1; sx /= sl; sy /= sl; sz /= sl;
      const double ux = ty * sz - tz * sy, uy = tz * sx - tx * sz, uz = tx * sy - ty * sx;
      const double ww = w(k), hh = h(k);
      static const double EF[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
      V3 c[4];
      for (int s = 0; s < 4; s++) { const double e = EF[s][0], f = EF[s][1]; c[s] = { pp[0] + sx * e * ww / 2 + ux * f * hh / 2, pp[1] + sy * e * ww / 2 + uy * f * hh / 2, pp[2] + sz * e * ww / 2 + uz * f * hh / 2 }; }
      std::array<int, 8> r;
      for (int s = 0; s < 4; s++) { r[s * 2] = v(c[s]); r[s * 2 + 1] = v(c[(s + 1) % 4]); }
      rings.push_back(r);
      if (caps && (k == 0 || k == np - 1)) {
        int q[4]; for (int s = 0; s < 4; s++) q[s] = v(c[s]);
        if (k == 0) quad(q[0], q[1], q[2], q[3]); else quad(q[3], q[2], q[1], q[0]);
      }
    }
    for (size_t k = 0; k + 1 < rings.size(); k++) for (int s = 0; s < 4; s++) {
      const int a = rings[k][s * 2], b = rings[k][s * 2 + 1], c = rings[k + 1][s * 2 + 1], d = rings[k + 1][s * 2];
      quad(a, d, c, b);
    }
  }
  // round tube along polyline with radius function
  void tube(const std::vector<V3>& pts, KFn rad, int sides = 6, bool capEnd = true, KFn auxFn = nullptr) {
    std::vector<std::vector<int>> rings; const int np = (int)pts.size();
    double ux = 0.31, uy = 0.9, uz = 0.3;
    for (int k = 0; k < np; k++) {
      const V3& pp = pts[k]; const V3& a = pts[std::max(k - 1, 0)]; const V3& b = pts[std::min(k + 1, np - 1)];
      double tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2]; double tl = hyp(tx, ty, tz); if (tl == 0) tl = 1; tx /= tl; ty /= tl; tz /= tl;
      double sx = uy * tz - uz * ty, sy = uz * tx - ux * tz, sz = ux * ty - uy * tx; double sl = hyp(sx, sy, sz); if (sl == 0) sl = 1; sx /= sl; sy /= sl; sz /= sl;
      ux = ty * sz - tz * sy; uy = tz * sx - tx * sz; uz = tx * sy - ty * sx;
      const double r = rad(k); std::vector<int> ring;
      for (int s = 0; s < sides; s++) {
        const double an = double(s) / sides * TAU, cs = std::cos(an), sn = std::sin(an);
        ring.push_back(v(pp[0] + (sx * cs + ux * sn) * r, pp[1] + (sy * cs + uy * sn) * r, pp[2] + (sz * cs + uz * sn) * r, auxFn ? auxFn(k) : std::min(1.0, 0.35 + 0.65 * k / (np - 1))));
      }
      rings.push_back(ring);
    }
    for (size_t k = 0; k + 1 < rings.size(); k++) for (int s = 0; s < sides; s++) { const int s2 = (s + 1) % sides; quad(rings[k][s], rings[k][s2], rings[k + 1][s2], rings[k + 1][s]); }
    if (capEnd) { const V3& e = pts[np - 1]; const int c = v(e[0], e[1], e[2], auxFn ? auxFn(np - 1) : 1); const auto& r = rings.back(); for (int s = 0; s < sides; s++) tri(r[s], r[(s + 1) % sides], c); }
  }
  // normals area-weighted; aux -> normal.w
  GMesh build() const {
    const int n = (int)p.size() / 3; std::vector<float> N(n * 3, 0.f);
    for (size_t t = 0; t < i.size(); t += 3) {
      const int a = i[t] * 3, b = i[t + 1] * 3, c = i[t + 2] * 3;
      const double ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (int k : { a, b, c }) { N[k] = float(N[k] + nx); N[k + 1] = float(N[k + 1] + ny); N[k + 2] = float(N[k + 2] + nz); }
    }
    GMesh g; g.nv = n; g.vb.resize(n * 16); g.ib = i;
    for (int k = 0; k < n; k++) {
      const double nx = N[k * 3], ny = N[k * 3 + 1], nz = N[k * 3 + 2]; double l = hyp(nx, ny, nz); if (l == 0) l = 1;
      float f[3] = { float(p[k * 3]), float(p[k * 3 + 1]), float(p[k * 3 + 2]) };
      memcpy(&g.vb[k * 16], f, 12);
      int8_t s[4] = { int8_t(jsround(nx / l * 127)), int8_t(jsround(ny / l * 127)), int8_t(jsround(nz / l * 127)), int8_t(jsround(clampd(aux[k], -1, 1) * 127)) };
      memcpy(&g.vb[k * 16 + 12], s, 4);
    }
    return g;
  }
};

// icosphere with shared vertices
static Mesh icosphere(int sub, const std::function<V3(double, double, double)>& fn) {
  Mesh m; const double t = (1 + std::sqrt(5.0)) / 2;
  std::vector<V3> V = { { -1, t, 0 }, { 1, t, 0 }, { -1, -t, 0 }, { 1, -t, 0 }, { 0, -1, t }, { 0, 1, t }, { 0, -1, -t }, { 0, 1, -t }, { t, 0, -1 }, { t, 0, 1 }, { -t, 0, -1 }, { -t, 0, 1 } };
  for (auto& v : V) { const double l = hyp(v[0], v[1], v[2]); for (auto& c : v) c /= l; }
  std::vector<std::array<int, 3>> F = { { 0, 11, 5 }, { 0, 5, 1 }, { 0, 1, 7 }, { 0, 7, 10 }, { 0, 10, 11 }, { 1, 5, 9 }, { 5, 11, 4 }, { 11, 10, 2 }, { 10, 7, 6 }, { 7, 1, 8 }, { 3, 9, 4 }, { 3, 4, 2 }, { 3, 2, 6 }, { 3, 6, 8 }, { 3, 8, 9 }, { 4, 9, 5 }, { 2, 4, 11 }, { 6, 2, 10 }, { 8, 6, 7 }, { 9, 8, 1 } };
  for (int s = 0; s < sub; s++) {
    std::unordered_map<int, int> cache; std::vector<std::array<int, 3>> F2;
    auto mid = [&](int a, int b) {
      const int key = a < b ? a * 65536 + b : b * 65536 + a;
      auto it = cache.find(key); if (it != cache.end()) return it->second;
      V3 q = { V[a][0] + V[b][0], V[a][1] + V[b][1], V[a][2] + V[b][2] }; const double l = hyp(q[0], q[1], q[2]); for (auto& c : q) c /= l;
      V.push_back(q); const int r = (int)V.size() - 1; cache[key] = r; return r;
    };
    for (const auto& f : F) { const int a = f[0], b = f[1], c = f[2]; const int ab = mid(a, b); const int bc = mid(b, c); const int ca = mid(c, a); F2.push_back({ a, ab, ca }); F2.push_back({ b, bc, ab }); F2.push_back({ c, ca, bc }); F2.push_back({ ab, bc, ca }); }
    F = F2;
  }
  for (const auto& v : V) { const V3 q = fn ? fn(v[0], v[1], v[2]) : v; m.v(q); }
  for (const auto& f : F) m.tri(f[0], f[1], f[2]);
  return m;
}

// ============================================================================
// world layout
// ============================================================================
// designed rock masses: ax, az, bx, bz, radius, top, overhang, waist
static const double MESAS[][8] = {
  { -37, -42, -33, -22, 9, -7, 3.5, 2 }, { -29, -15, -33, 5, 12, -14, 3, 2 }, { -36, 11, -30, 27, 9, -5, 4, 2 },   // west wall of the main canyon
  { 30, -45, 35, -27, 9, -9, 4, 2 }, { 37, -20, 31, -3, 11, -16, 3, 2 }, { 32, 5, 35, 9, 7, -8, 4, 2 },          // east wall
  { 19, -15, 19, -15, 4.4, -6, 2, 1.5 },   // pillar with window
  { 6, -88, 6, -88, 10, -34, 0, 0 },       // mound in the kelp basin
  { 0, -106, 0, -106, 8, 3, 2, 2 },        // pillar reaching the surface
  { 44, 6, 47, -8, 7, -17, 3, 1 },         // ship supports
  { 33, 29, 37, 12, 9, -19, -6.5, 0 },     // sloped sunlit wall beside the wreck
  { 74, 14, 74, 14, 8, -15, 3, 1 },
  { -84, -34, -80, -12, 10, -7, 6, 2 }, { -78, -6, -83, 12, 12, -13, 5, 2 }, { -82, 18, -79, 32, 9, -8, 6, 2 },   // sponge canyon west wall
  { -17, 62, -19, 78, 10, -6, 9, 3 }, { -21, 84, -18, 100, 11, -9, 8, 3 },     // grotto overhang cliff
  { 22, 67, 24, 80, 7, -11, 6, 2 },        // grotto coral rock
  { -16, 122, 34, 122, 9, -27, 3, 2 },     // grotto far wall
};
// vertical ring arches: cx, cy, cz, yaw, major radius, minor radius, y squash
static const double ARCHES[][7] = { { -23, -9.5, -16, 0.3, 4.2, 1.4, 1.2 }, { 0, -45, -34, 1.57, 14, 2.7, 1.2 }, { -40, -45, 44, 1.57, 10, 2.2, 1.3 } };
// carved tunnels: ax, ay, az, radius, bx, by, bz
static const double HOLES[][7] = { { 19, -21, -23, 2.5, 19, -21, -7 }, { 9, -37, 108, 4.2, 9, -34, 136 } };
// regions kept free of random mesas: ax, az, bx, bz, radius, softness
static const double CLEARS[][6] = { { 0, -45, 0, 35, 22, 10 }, { 0, -86, 0, -86, 46, 12 }, { 42, 24, 74, 6, 22, 10 }, { 72, -26, 72, -26, 26, 10 },
  { -60, -36, -60, 36, 13, 8 }, { -60, 42, -18, 46, 12, 8 }, { 4, 58, 8, 100, 24, 10 }, { -34, -74, -56, -46, 11, 8 } };
static const int NMESA = sizeof(MESAS) / sizeof(MESAS[0]), NARCH = sizeof(ARCHES) / sizeof(ARCHES[0]), NHOLE = sizeof(HOLES) / sizeof(HOLES[0]), NCLEAR = sizeof(CLEARS) / sizeof(CLEARS[0]);
static const double PURPLE[2] = { 6, 84 };
static double zoneP(double x, double z) { return sstep(44, 26, hyp(x - PURPLE[0], z - PURPLE[1])); }
static const double MAGENTA[][3] = { { 14, 6, 13 }, { -4, 20, 9 }, { 6, 84, 30 }, { -58, 8, 10 }, { 50, 30, 12 }, { 8, -70, 10 }, { -12, -98, 9 }, { -36, 44, 9 }, { -46, -60, 9 }, { 24, 42, 8 }, { -56, 26, 9 }, { -44, 38, 8 }, { -10, 44, 8 }, { 12, 24, 8 }, { -50, -45, 8 } };
static double magAt(double x, double z) {
  double m = sstep(0.54, 0.66, fbm(x * 0.03, 7, z * 0.03, 3)) * 0.9;
  for (const auto& p : MAGENTA) m = std::max(m, sstep(p[2], p[2] * 0.45, hyp(x - p[0], z - p[1])));
  return m * sstep(0.3, 0.55, fbm(x * 0.17, 1, z * 0.17, 2) + m * 0.25);
}
// the primitives as vec4 pairs for the density compute shader
static std::vector<float> primBuffer() {
  std::vector<float> a;
  for (const auto& m : MESAS) for (int k = 0; k < 8; k++) a.push_back(float(m[k]));
  for (const auto& m : ARCHES) { for (int k = 0; k < 7; k++) a.push_back(float(m[k])); a.push_back(0); }
  for (const auto& m : HOLES) { for (int k = 0; k < 7; k++) a.push_back(float(m[k])); a.push_back(0); }
  for (const auto& m : CLEARS) { for (int k = 0; k < 6; k++) a.push_back(float(m[k])); a.push_back(0); a.push_back(0); }
  return a;
}

// rock connected to the seabed: each column's unbroken run up from the bottom is, and the rock above a gap
// (overhangs, specks) is when it touches rock that is. What never connects is a speck of noise floating in
// the water (surface nets would make it a small box), so it becomes water
static void removeSpecks(std::vector<float>& D) {
  const int S = NX * NY; const size_t n = D.size();
  std::vector<uint8_t> R(n, 0), b(NX); std::vector<uint32_t> L;
  const int O[6] = { 1, -1, NX, -NX, S, -S };
  for (size_t i = 0; i < n;) { std::fill(b.begin(), b.end(), 1); for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++, i++) { if (D[i] <= 0) b[x] = 0; else if (b[x]) R[i] = 1; else L.push_back((uint32_t)i); } }
  for (int k = 1; k;) {
    k = 0;
    for (uint32_t i : L) if (!R[i]) { for (int o : O) { const long j = (long)i + o; if (j >= 0 && j < (long)n && R[j]) { R[i] = 1; k = 1; break; } } }
    std::reverse(L.begin(), L.end());
  }
  for (uint32_t i : L) if (!R[i]) D[i] = -D[i];
}

// ---------------------------------------------------------------- terrain mesh from the density grid
struct Terrain {
  std::vector<uint8_t> vb; std::vector<uint32_t> ib; int nv = 0;
  std::vector<float> wp, wn; Sampler3 smp;
  std::vector<uint32_t> start; std::vector<float> lo, hi;
};
static Terrain buildTerrain(const std::vector<float>& D) {
  Terrain T; Nets sn = surfaceNets(D.data(), NX, NY, NZ); const int nv = sn.nv; const auto& gp = sn.pos;
  T.smp = { D.data(), NX, NY, NZ }; const Sampler3& smp = T.smp;
  T.nv = nv; T.vb.resize((size_t)nv * 16); T.wp.resize((size_t)nv * 3); T.wn.resize((size_t)nv * 3);
  for (int k = 0; k < nv; k++) {
    const double x = gp[k * 3], y = gp[k * 3 + 1], z = gp[k * 3 + 2], e = 0.8;
    double nx = smp(x - e, y, z) - smp(x + e, y, z), ny = smp(x, y - e, z) - smp(x, y + e, z), nz = smp(x, y, z - e) - smp(x, y, z + e);
    double l = hyp(nx, ny, nz); if (l == 0) l = 1; nx /= l; ny /= l; nz /= l;
    const float X = float(OX + x * VS), Y = float(OY + y * VS), Z = float(OZ + z * VS);
    T.wp[k * 3] = X; T.wp[k * 3 + 1] = Y; T.wp[k * 3 + 2] = Z;
    float f[3] = { X, Y, Z }; memcpy(&T.vb[(size_t)k * 16], f, 12);
    T.wn[k * 3] = float(nx); T.wn[k * 3 + 1] = float(ny); T.wn[k * 3 + 2] = float(nz);
    int8_t s[4] = { int8_t(jsround(nx * 127)), int8_t(jsround(ny * 127)), int8_t(jsround(nz * 127)), 127 }; memcpy(&T.vb[(size_t)k * 16 + 12], s, 4);
  }
  // bucket quads into the XZ culling grid
  const int nq = sn.ni / 6; std::vector<uint8_t> key(nq); std::vector<uint32_t> cnt(NCELL + 1, 0);
  T.lo.assign(NCELL, 1e9f); T.hi.assign(NCELL, -1e9f);
  for (int q = 0; q < nq; q++) {
    const size_t a = (size_t)sn.idx[q * 6] * 3;
    const int c = (int)clampd(std::floor((T.wp[a] - OX) / CELLW), 0, CELLS - 1) + CELLS * (int)clampd(std::floor((T.wp[a + 2] - OZ) / CELLW), 0, CELLS - 1);
    key[q] = (uint8_t)c; cnt[c + 1]++;
    for (int j = 0; j < 6; j++) { const float y = T.wp[(size_t)sn.idx[q * 6 + j] * 3 + 1]; if (y < T.lo[c]) T.lo[c] = y; if (y > T.hi[c]) T.hi[c] = y; }
  }
  for (int c = 0; c < NCELL; c++) cnt[c + 1] += cnt[c];
  T.ib.resize(sn.ni); std::vector<uint32_t> fill = cnt;
  for (int q = 0; q < nq; q++) { const size_t o = (size_t)(fill[key[q]]++) * 6; for (int j = 0; j < 6; j++) T.ib[o + j] = sn.idx[q * 6 + j]; }
  T.start = cnt;
  return T;
}

// ---------------------------------------------------------------- instance stores
struct Leaf { float f[8]; uint8_t c[4]; };                   // 36 bytes: x y z len | yaw tilt wid hA | type s1 s2 bend
struct Packed { std::vector<Leaf> buf; int n = 0; std::vector<uint32_t> start; std::vector<float> lo, hi; };
struct PackedC { std::vector<float> data; int n = 0; std::vector<uint32_t> start; std::vector<float> lo, hi; };
struct World {
  std::vector<float> glints, solids, bubbles, fish, mantas, snow;
  int ranges[12][2];
  PackedC chunks[NCHUNK], props[6];
  Packed big, bigF, small;
  std::vector<uint8_t> volD, gm;
  double poseY[6];
};

static World makeWorld(const std::vector<float>& D, const Terrain& T, const std::vector<V3>& flyPts, const double POSES[6][6]) {
  World W;
  auto gi = [](int x, int y, int z) { return x + NX * (y + NY * z); };
  const Sampler3& smp = T.smp;
  auto Dw = [&](double x, double y, double z) { return smp((x - OX) / VS, (y - OY) / VS, (z - OZ) / VS); };
  auto cellOf = [](double x, double z) { return (int)clampd(std::floor((x - OX) / CELLW), 0, CELLS - 1) + CELLS * (int)clampd(std::floor((z - OZ) / CELLW), 0, CELLS - 1); };
  std::vector<std::vector<Leaf>> big(NCELL), small(NCELL);
  // Medium and Low keep every 2nd / 4th leaf (but every kelp stem), made wider; the random stream is the same
  unsigned nth = 0; const int thin = THIN();
  auto leaf = [&](std::vector<std::vector<Leaf>>& L, double x, double y, double z, double len, double yaw, double tilt, double wid, double hA, int type, double s1, double s2, double bend) {
    if (type == 1 || !(nth++ % thin)) {
      Leaf l; l.f[0] = float(x); l.f[1] = float(y); l.f[2] = float(z); l.f[3] = float(len); l.f[4] = float(yaw); l.f[5] = float(tilt); l.f[6] = float(type == 1 ? wid : wid * (1 + LV / 2.0)); l.f[7] = float(hA);
      l.c[0] = uint8_t(type); l.c[1] = uint8_t(s1 * 255); l.c[2] = uint8_t(s2 * 255); l.c[3] = uint8_t(bend * 255);
      L[cellOf(x, z)].push_back(l);
    }
  };
  std::vector<float>& glints = W.glints;
  auto glint = [&](double a, double b, double c, double d, double e, double f, double g, double h) { if (!(nth++ % thin)) for (double v : { a, b, c, d, e, f, g, h }) glints.push_back(float(v)); };
  std::vector<float> solids[12];
  std::vector<std::vector<float>> props[6], chunks[NCHUNK];
  for (auto& p : props) p.resize(NCELL);
  for (auto& p : chunks) p.resize(NCELL);
  auto push12 = [](std::vector<float>& a, double x, double y, double z, double sc, const Q4& q, double mat, double seed, double ts, double bob) {
    for (double v : { x, y, z, sc, q[0], q[1], q[2], q[3], mat, seed, ts, bob }) a.push_back(float(v));
  };
  auto solid = [&](int mesh, double x, double y, double z, double sc, const Q4& q, double mat, double seed, double ts = 1, double bob = 0) {
    push12(mesh > 3 && mesh < 10 ? props[mesh - 4][cellOf(x, z)] : solids[mesh], x, y, z, sc, q, mat, seed, ts, bob);
  };
  auto rel = [&](int i, double f, double r) { const double* p = POSES[i]; double fx = p[3] - p[0], fz = p[5] - p[2]; const double l = hyp(fx, fz); fx /= l; fz /= l; return std::array<double, 2>{ p[0] + fx * f - fz * r, p[2] + fz * f + fx * r }; };
  std::vector<float>& bubbles = W.bubbles;
  std::vector<float> kelpAbs((NX / 2) * (NY / 2) * (NZ / 2), 0.f);

  // --- surface queries
  std::vector<double> fl;
  auto floorsAt = [&](double x, double z) -> std::vector<double>& {
    const int ix = (int)clampd(jsround((x - OX) / VS), 1, NX - 2), iz = (int)clampd(jsround((z - OZ) / VS), 1, NZ - 2);
    fl.clear(); double ceil = 3;
    for (int gy = NY - 2; gy >= 0; gy--) {
      const double d = D[gi(ix, gy, iz)], da = D[gi(ix, gy + 1, iz)];
      if (da <= 0 && d > 0) { const double y = OY + (gy + d / (d - da)) * VS; fl.push_back(y); fl.push_back(std::min(ceil, 0.0) - y); } else if (da > 0 && d <= 0) ceil = OY + (gy + 0.5) * VS;
    }
    return fl;
  };
  auto grad = [&](double x, double y, double z) {
    const double e = 0.6; const double nx = Dw(x - e, y, z) - Dw(x + e, y, z), ny = Dw(x, y - e, z) - Dw(x, y + e, z), nz = Dw(x, y, z - e) - Dw(x, y, z + e);
    double l = hyp(nx, ny, nz); if (l == 0) l = 1; return V3{ nx / l, ny / l, nz / l };
  };
  // march from outside along -n to the surface
  auto snap = [&](double x, double y, double z, const V3& n, double s[6]) {
    double px = x + n[0] * 2.5, py = y + n[1] * 2.5, pz = z + n[2] * 2.5, prev = Dw(px, py, pz);
    if (prev > 0) return false;
    for (int i = 0; i < 24; i++) {
      const double qx = px - n[0] * 0.25, qy = py - n[1] * 0.25, qz = pz - n[2] * 0.25, d = Dw(qx, qy, qz);
      if (d > 0) { const double t = prev / (prev - d); s[0] = mix(px, qx, t); s[1] = mix(py, qy, t); s[2] = mix(pz, qz, t); const V3 g = grad(s[0], s[1], s[2]); s[3] = g[0]; s[4] = g[1]; s[5] = g[2]; return true; }
      px = qx; py = qy; pz = qz; prev = d;
    }
    return false;
  };
  auto pickV = [&]() { return (size_t)((int)(rnd() * T.nv)) * 3; };
  const auto& wp = T.wp; const auto& wn = T.wn;
  auto nearFly = [&](double x, double y, double z, double r) { for (const auto& p : flyPts) if (hyp(x - p[0], z - p[2]) < r && y < p[1] + 3 && y > p[1] - 13) return true; return false; };
  auto nearPose = [&](double x, double z, double r = 3) { for (int i = 0; i < 6; i++) if (hyp(x - POSES[i][0], z - POSES[i][2]) < r) return true; return false; };

  // --- kelp columns
  auto column = [&](double x, double y, double z, double H, int kind, double dens) {
    const bool e1 = rnd() < 0.6; const bool e2 = rnd() < 0.3; const int strands = 2 + e1 + e2;
    const double ph = rnd() * TAU; const double tw = rr(0.1, 0.28); const double sr = rr(0.2, 0.55); const double sc = rr(0.75, 1.25);
    const double la = rnd() * TAU; const double lm = rr(0, 0.11); const double full = rr(0.55, 1.3) * dens;
    auto stem = [&](int s, double h) { const double a = ph + s * TAU / strands + h * tw, r = sr * (1 - 0.6 * h / H), ln = lm * h * h / H; return V3{ x + std::cos(a) * r + std::cos(la) * ln, z + std::sin(a) * r + std::sin(la) * ln, a }; };
    for (int s = 0; s < strands; s++) for (double h = 0; h < H - 1; h += 1.7) { const V3 p = stem(s, h); const double s1 = rnd(); const double s2 = rnd(); leaf(big, p[0], y + h, p[1], 2.1, p[2] + PI / 2, 0.1, 0.17, h, 1, s1, s2, 0.3); }
    const int n = (int)std::floor(H * 30 * full);
    for (int i = 0; i < n; i++) {
      const double t = std::pow(rnd(), 0.9), h = t * H; const int si = (int)(rnd() * strands); const V3 p = stem(si, h);
      const double r1 = rnd(); const double r2 = rnd();
      const double L = ((0.55 + 0.75 * r1 * r2) * (1 - 0.5 * t * t) * sc + 0.25) * (kind == 1 ? 1.25 : 1.15);
      const double ta = rr(0.4, 1.0); const double tb = rr(0.15, 0.45); const double tilt = mix(ta, tb, t);
      int type = 0;
      if (kind == 1) type = rnd() < 0.8 ? 3 : 4; else if (kind == 2) type = rnd() < 0.5 ? 4 : 0;
      const double yaw = rnd() * TAU; const double wr = kind == 1 ? rr(0.09, 0.13) : rr(0.15, 0.21);
      const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.38, 0.95);
      leaf(big, p[0], y + h, p[1], L, yaw, tilt, L * wr + 0.03, h, type, s1, s2, bend);
    }
    for (int i = (int)std::floor(H * (kind == 1 ? 16 : 13)); i > 0; i--) {
      const double h = rnd() * H; const double a = rnd() * TAU; const double r = rr(0.15, 0.8) * (1 - 0.5 * h / H), ln = lm * h * h / H;
      const double g1 = rnd(); const double g2 = kind == 1 ? rnd() : rnd() * 0.6; const double g3 = rr(0.018, 0.05);
      glint(x + std::cos(a) * r + std::cos(la) * ln, y + h, z + std::sin(a) * r + std::sin(la) * ln, h, g1, g2, g3, 0);
    }
    // light absorption footprint for the skylight bake
    const int hx = (int)jsround((x - OX) / VS / 2), hz = (int)jsround((z - OZ) / VS / 2);
    for (int hy = (int)std::floor((y - OY) / VS / 2); hy <= (int)std::floor((y + H - OY) / VS / 2); hy++) {
      if (hy >= 0 && hy < NY / 2 && hx > 0 && hx < NX / 2 - 1 && hz > 0 && hz < NZ / 2 - 1) kelpAbs[hx + NX / 2 * (hy + NY / 2 * hz)] += 0.17f;
    }
  };
  static const double KELPZ[][4] = { { -32, -5, 13, 0.85 }, { 0, -86, 46, 1 }, { 72, -26, 27, 0.9 }, { -60, -4, 11, 0.8 }, { 0, -36, 12, 0.55 }, { -17, -8, 6, 0.8 }, { 15, -8, 6, 0.8 }, { -4, 120, 20, 0.4 }, { -45, -63, 15, 0.9 }, { 62, -26, 12, 0.9 }, { -100, 70, 30, 0.8 }, { 100, 60, 30, 0.8 }, { -95, -90, 32, 0.8 }, { 105, -85, 30, 0.7 } };
  static const double NOKELP[][3] = { { -5, -106.5, 8 }, { 4.6, -109.4, 10 }, { 14.2, -112.3, 12 }, { -26, -100, 6 }, { -20.5, -101.7, 4.5 }, { -14.8, -104.5, 6 }, { -7.5, -107.8, 7 }, { 4, 112, 11 }, { 2, 4, 15 }, { 42, 22, 12 }, { 6, 78, 19 }, { -58, -16, 8 }, { 9, -66, 9 }, { 8, -76, 8 } };
  auto kelpDens = [&](double x, double z) {
    for (const auto& p : NOKELP) if (hyp(x - p[0], z - p[1]) < p[2]) return 0.0;
    double d = sstep(0.52, 0.64, fbm(x * 0.022, 4, z * 0.022, 3)) * 0.5;
    for (const auto& p : KELPZ) d = std::max(d, p[3] * sstep(p[2], p[2] * 0.75, hyp(x - p[0], z - p[1])));
    return d;
  };
  std::unordered_set<long long> occ;
  rseed(1);
  auto tryColumn = [&](double x, double z, int kind, bool force, double dens) {
    const long long key = (long long)(std::floor(x / 2.3) * 4096 + std::floor(z / 2.3));
    if (occ.count(key)) return;
    const std::vector<double>& f = floorsAt(x, z); std::vector<int> c;
    for (int i = 0; i < (int)f.size(); i += 2) if (f[i + 1] > 9) c.push_back(i);
    if (c.empty()) return;
    const int i = c[(int)(rnd() * c.size())]; const double y = f[i], room = f[i + 1];
    if (grad(x, y, z)[1] < 0.55) return;
    if (!force) for (const auto& p : flyPts) if (hyp(x - p[0], z - p[2]) < 5) return;
    occ.insert(key);
    const double ha = rr(0.8, 5); const double hb = force ? rr(30, 42) : rr(15, 40);
    column(x, y - 0.3, z, std::min(room - ha, hb), kind, dens);
  };
  // hand-placed columns framing the viewpoints: pose (or -1: a, b are x, z), forward, right, kind, density
  struct HC { int pose; double a, b; int kind; double dens; };
  static const HC HAND[] = {
    { 0, 11, -8.5, 0, 1 }, { 0, 16, -10.5, 0, 1 }, { 0, 21, -9, 0, 1 }, { 0, 9, 7, 0, 1 }, { 0, 14, 9.5, 0, 1 }, { 0, 19, 8, 0, 1 }, { 0, 26, 6, 0, 1 },
    { 5, 6.5, 5.2, 1, 1 }, { 5, 12, 7, 1, 1 }, { 5, 15, -8, 0, 1 }, { 5, 22, -5, 1, 1 }, { 3, 12, -5.5, 0, 1 }, { 3, 16, 5.5, 0, 1 }, { 3, 20, -4.5, 0, 1 }, { 3, 25, 6, 0, 1 }, { 3, 13, 8, 0, 1 }, { 3, 30, -7, 0, 1 },
    { -1, 24, 62, 1, 1 }, { -1, -6, 96, 1, 1 }, { -1, 20, 96, 2, 1 }, { -1, -10, 70, 0, 1 }, { -1, 16, 52, 1, 1 },
    { 4, 15, -9, 0, 1.2 }, { 4, 19, -13, 0, 1.2 }, { 4, 23, -8.5, 0, 1.2 }, { 4, 25, -15, 0, 1.2 },
    { 4, 25, 0.5, 2, 1.2 }, { 4, 27, -3, 2, 1.2 }, { 4, 28, 3.5, 2, 1.2 }, { 4, 31, 0, 0, 1.3 }, { 4, 33, -5, 0, 1.3 }, { 4, 33, 5, 0, 1.3 }, { 4, 21, 9, 0, 1.2 }, { 4, 27, 11, 0, 1.2 },
    { 2, 6.5, -5.5, 0, 1.5 }, { 2, 9.5, -8, 0, 1.3 }, { 2, 8, 6, 0, 1.4 }, { 2, 12, 3.6, 0, 1.3 }, { 2, 17, -2.5, 0, 1.2 }, { 2, 21, 4, 0, 1.2 }, { 2, 12, -4.5, 2, 1.2 }, { 2, 27, -9, 0, 1.2 }, { 2, 30, 8.5, 0, 1.2 }, { 2, 37, -3, 0, 1.1 },
    { 2, 13.5, 6.5, 0, 1.3 }, { 2, 14.5, -7, 0, 1.3 }, { 2, 6.5, 6.5, 0, 1.3 }, { 2, 9, -8, 2, 1.3 } };
  for (const HC& h : HAND) { if (h.pose < 0) tryColumn(h.a, h.b, h.kind, true, h.dens); else { const auto p = rel(h.pose, h.a, h.b); tryColumn(p[0], p[1], h.kind, true, h.dens); } }
  // random columns across the world
  rseed(2);
  for (int i = 0; i < 15000; i++) {
    const double a = rnd() * TAU; const double r = std::sqrt(rnd()) * 170, x = std::cos(a) * r, z = std::sin(a) * r;
    if (rnd() < kelpDens(x, z)) {
      int kind;
      if (zoneP(x, z) > 0.5 && rnd() < 0.5) kind = 1; else kind = rnd() < 0.03 ? 2 : 0;
      tryColumn(x, z, kind, false, 1);
    }
  }

  // --- clusters of ribbon leaves on the ground
  auto cluster = [&](double x, double y, double z, int n, int type, double lmin, double lmax, double wmin, double wmax, double tmax, double sway) {
    for (int i = 0; i < n; i++) {
      const double a = rnd() * TAU; const double r = rnd() * 0.5; const double L = rr(lmin, lmax);
      const double tilt = rr(0.05, tmax); const double wid = rr(wmin, wmax); const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.8);
      leaf(big, x + std::cos(a) * r, y - 0.15, z + std::sin(a) * r, L, a, tilt, wid, sway, type, s1, s2, bend);
    }
  };
  static const double HOT[][3] = { { 0, 5, 30 }, { 42, 30, 24 }, { 6, 82, 34 }, { -58, 10, 24 }, { 4, -88, 30 }, { -36, 44, 18 }, { -46, -60, 20 } };
  auto hot = [&](double x, double z) { double h = 0.4; for (const auto& p : HOT) h = std::max(h, sstep(p[2], p[2] * 0.4, hyp(x - p[0], z - p[1]))); return h; };
  rseed(3);
  for (int i = 0; i < 40000; i++) {
    const size_t k = pickV(); const double x = wp[k], y = wp[k + 1], z = wp[k + 2], ny = wn[k + 1];
    if (hyp(x, z) > 172 || y > -6) continue;
    const double h = hot(x, z), zp = zoneP(x, z), u = rnd();
    if (nearFly(x, y, z, 4) || hyp(x + 1, z - 2) < 9 || nearPose(x, z, 8)) continue;
    if (ny > 0.75 && u < 0.10 * h) { const int n = (int)(8 + rnd() * 14); cluster(x, y, z, n, 2, 1.0, 3.0, 0.13, 0.26, 0.6, 2.5); }
    else if (ny > 0.6 && u < 0.10 * h + 0.07 * std::max(zp, h * 0.4)) { const int n = (int)(10 + rnd() * 18); const int ty = rnd() < 0.8 ? 3 : 4; cluster(x, y, z, n, ty, 0.9, 2.6, 0.14, 0.28, 0.9, 1.5); }
    else if (ny < -0.35 && u < 0.5 * std::max(zp, 0.2)) { // hanging fronds
      const int n = (int)(12 + rnd() * 20);
      for (int j = 0; j < n; j++) {
        const double dx = rr(-0.6, 0.6); const double dz = rr(-0.6, 0.6); const double len = rr(0.8, 3.2); const double yaw = rnd() * TAU; const double tilt = PI - rr(0, 0.4); const double wid = rr(0.08, 0.18);
        const int ty = (zp > 0.3 || rnd() < 0.5) ? 6 : 0; const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.6);
        leaf(big, x + dx, y + 0.2, z + dz, len, yaw, tilt, wid, 0, ty, s1, s2, bend);
      }
    } else if (ny > -0.2 && ny < 0.8 && u < 0.07) { // wall tufts
      const double yaw = std::atan2((double)wn[k + 2], (double)wn[k]); const int n = (int)(5 + rnd() * 7);
      for (int j = 0; j < n; j++) {
        const double len = rr(0.5, 1.4); const double yw = yaw + rr(-0.9, 0.9); const double tilt = rr(0.3, 1.1); const double wid = rr(0.06, 0.12);
        const int ty = (zp > 0.4 && rnd() < 0.6) ? 3 : 0; const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.2, 0.6);
        leaf(big, x, y, z, len, yw, tilt, wid, 0.5, ty, s1, s2, bend);
      }
    }
  }
  // --- ground cover: dense carpets of small tufts in the magenta patches
  rseed(4);
  for (const auto& p : MAGENTA) for (double i = p[2] * p[2] * PI * 45; i > 0; i--) {
    const double a = rnd() * TAU; const double r = std::sqrt(rnd()) * p[2], x = p[0] + std::cos(a) * r, z = p[1] + std::sin(a) * r;
    if (rnd() > magAt(x, z) + 0.12 || nearPose(x, z)) continue;
    const std::vector<double>& f = floorsAt(x, z); if (f.empty()) continue;
    const double y = f[f.size() - 2]; if (grad(x, y, z)[1] < 0.7) continue;
    const int nl = 2 + (int)(rnd() * 3); const double yw = rnd() * TAU;
    for (int j = 0; j < nl; j++) {
      const double len = rr(0.08, 0.26); const double yaw = yw + j * TAU / nl + rr(-0.4, 0.4); const double tilt = rr(0.15, 0.85); const double wid = rr(0.035, 0.07); const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.7);
      leaf(small, x, y - 0.03, z, len, yaw, tilt, wid, 0, 5, s1, s2, bend);
    }
    if (rnd() < 0.3) for (int j = 0; j < 2; j++) {
      const double dx = rr(-0.2, 0.2); const double dz = rr(-0.2, 0.2); const double len = rr(0.2, 0.55); const double yaw = rnd() * TAU; const double tilt = rr(0.05, 0.6); const double wid = rr(0.03, 0.06); const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.8);
      leaf(small, x + dx, y - 0.04, z + dz, len, yaw, tilt, wid, 0, 7, s1, s2, bend);
    }
    if (rnd() < 0.3) { const double dy = rr(0.08, 0.22); const double g1 = rnd(); const double g2 = 0.82 + rnd() * 0.18; const double g3 = rr(0.01, 0.02); glint(x, y + dy, z, 0, g1, g2, g3, 0); }
  }
  rseed(5);
  for (int i = 0; i < 620000; i++) {
    const size_t k = pickV(); const double ny = wn[k + 1];
    if (ny < 0.72) continue;
    const double x = wp[k] + rr(-0.45, 0.45); const double z = wp[k + 2] + rr(-0.45, 0.45); const double y = wp[k + 1];
    if (hyp(x, z) > 170 || nearPose(x, z)) continue;
    const double m = magAt(x, z), zp = zoneP(x, z), u = rnd();
    if (m > 0.3 && u < m * 0.9) for (int j = 0; j < 4; j++) {
      const double dx = rr(-0.1, 0.1); const double dz = rr(-0.1, 0.1); const double len = rr(0.12, 0.34); const double yaw = rnd() * TAU; const double tilt = rr(0.05, 0.75); const double wid = rr(0.04, 0.08); const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.7);
      leaf(small, x + dx, y - 0.05, z + dz, len, yaw, tilt, wid, 0, 5, s1, s2, bend);
    }
    else if (u < m * 0.9 + 0.5 * std::max(zp, hot(x, z)) * sstep(0.42, 0.6, fbm(x * 0.09, 9, z * 0.09, 2))) for (int j = 0; j < 3; j++) {
      const double dx = rr(-0.1, 0.1); const double dz = rr(-0.1, 0.1); const double len = rr(0.25, 0.7); const double yaw = rnd() * TAU; const double tilt = rr(0.1, 0.8); const double wid = rr(0.05, 0.1); const double s1 = rnd(); const double s2 = rnd(); const double bend = rr(0.3, 0.8);
      leaf(small, x + dx, y - 0.05, z + dz, len, yaw, tilt, wid, 0, 7, s1, s2, bend);
    }
  }

  // --- sponges and coral (clustered on rock)
  std::vector<V3> spots;
  static const double ZS[][4] = { { -58, 8, 30, 1 }, { 0, 0, 30, 0.7 }, { 6, 84, 36, 0.9 }, { 4, -88, 22, 0.6 }, { 44, 20, 24, 0.5 } };
  auto zw = [&](double x, double z) { double h = 0.45; for (const auto& p : ZS) h = std::max(h, p[3] * sstep(p[2], p[2] * 0.4, hyp(x - p[0], z - p[1]))); return h; };
  rseed(6);
  for (int i = 0; i < 13000; i++) {
    const size_t k = pickV(); const double x = wp[k], y = wp[k + 1], z = wp[k + 2];
    if (hyp(x, z) > 170 || y > -8 || wn[k + 1] < -0.15 || rnd() > zw(x, z) || nearFly(x, y, z, 3)) continue;
    const V3 n0 = { wn[k], wn[k + 1], wn[k + 2] };
    V3 t1; if (std::fabs(n0[1]) < 0.9) t1 = { n0[2], 0, -n0[0] }; else t1 = { 1, 0, 0 };
    { const double l = hyp(t1[0], t1[1], t1[2]); for (auto& v : t1) v /= l; }
    const V3 t2 = { n0[1] * t1[2] - n0[2] * t1[1], n0[2] * t1[0] - n0[0] * t1[2], n0[0] * t1[1] - n0[1] * t1[0] };
    const bool coral = wn[k + 1] > 0.85 || rnd() < 0.35; const int cnt = coral ? (int)(2 + rnd() * 5) : (int)(3 + rnd() * 9); const double sd = rnd();
    for (int j = 0; j < cnt; j++) {
      const double a = rr(-1, 1) * (0.5 + cnt * 0.13); const double b = rr(-1, 1) * (0.5 + cnt * 0.13);
      double s[6];
      if (!snap(x + t1[0] * a + t2[0] * b, y + t1[1] * a + t2[1] * b, z + t1[2] * a + t2[2] * b, n0, s)) continue;
      double ux = s[3], uy = s[4] + (coral ? 0.9 : 1.1), uz = s[5]; const double l = hyp(ux, uy, uz); ux /= l; uy /= l; uz /= l;
      const Q4 qy = qAxis(0, 1, 0, rnd() * TAU); const Q4 q = qMul(qFromY(ux, uy, uz), qy);
      double sc; if (coral) sc = rr(0.5, 1.5); else { const double s0 = rr(0.35, 0.9); sc = s0 * (rnd() < 0.1 ? 1.6 : 1); }
      const int mesh = coral ? 7 + (int)(rnd() * 3) : 4 + (int)(rnd() * 3); const double seed = fract(sd + rr(-0.03, 0.03));
      solid(mesh, s[0] - ux * 0.12 * sc, s[1] - uy * 0.12 * sc, s[2] - uz * 0.12 * sc, sc, q, coral ? 5 : 4, seed, 1, 0);
    }
    if (!coral && rnd() < 0.3) spots.push_back({ x + n0[0], y + n0[1] + 0.5, z + n0[2] });
  }

  // dense sponge / coral gardens: x, z, radius, count
  rseed(7);
  static const double GARD[][4] = { { -68, -6, 9, 260 }, { -66, 6, 7, 160 }, { 16, 72, 7, 200 }, { -6, 74, 6, 120 }, { -13, -2, 6, 80 }, { 8, -88, 8, 160 }, { 44, 12, 7, 120 }, { -62, 22, 6, 140 }, { -47, 40, 6, 140 }, { -30, 47, 6, 120 }, { -12, 48, 5, 100 }, { 14, 28, 6, 140 }, { 28, 45, 6, 120 }, { -36, -76, 6, 130 }, { -49, -58, 6, 130 }, { -58, -38, 6, 120 } };
  for (const auto& g : GARD) {
    int made = 0;
    for (int i = 0; i < 400000 && made < g[3]; i++) {
      const size_t k = pickV(); const double x = wp[k], y = wp[k + 1], z = wp[k + 2];
      if (hyp(x - g[0], z - g[1]) > g[2] || y > -14 || wn[k + 1] < -0.1 || nearFly(x, y, z, 2.2)) continue;
      made++;
      const bool coral = wn[k + 1] > 0.85 || rnd() < 0.3; const double nx = wn[k], ny = wn[k + 1] + (coral ? 0.9 : 1.1), nz = wn[k + 2], l = hyp(nx, ny, nz);
      double sc; if (coral) sc = rr(0.5, 1.4); else { const double s0 = rr(0.35, 0.9); sc = s0 * (rnd() < 0.15 ? 1.7 : 1); }
      const int mesh = coral ? 7 + (int)(rnd() * 3) : 4 + (int)(rnd() * 3);
      const Q4 qy = qAxis(0, 1, 0, rnd() * TAU); const Q4 q = qMul(qFromY(nx / l, ny / l, nz / l), qy); const double seed = rnd();
      solid(mesh, x - nx / l * 0.1 * sc, y - ny / l * 0.1 * sc, z - nz / l * 0.1 * sc, sc, q, coral ? 5 : 4, seed, 1, 0);
    }
  }
  // --- rocks: floating boulder clusters + scattered ground rocks
  std::vector<std::array<double, 5>> BOULD = { { -11, -11, -105, 14, 5 }, { -56, -19, -18, 18, 6 }, { 10, -13, -88, 22, 7 }, { 24, -15, -24, 22, 7 }, { -18, -12, 4, 14, 6 }, { 30, -14, 30, 16, 6 }, { 36, -12, -70, 22, 8 }, { -30, -13, -84, 16, 7 }, { -58, -14, 0, 14, 6 }, { 19, -13, 98, 18, 6 }, { 62, -9, 34, 14, 6 } };
  rseed(8);
  for (int i = 0; i < 9; i++) { const double a = rnd() * TAU; const double r = rr(60, 150); const double by = rr(-20, -9); const double bn = (int)(10 + rnd() * 12); const double br = rr(5, 9); BOULD.push_back({ std::cos(a) * r, by, std::sin(a) * r, bn, br }); }
  for (const auto& b : BOULD) for (int i = 0; i < b[3]; i++) {
    const double sc = rnd() < 0.12 ? rr(1.8, 3.2) : rr(0.35, 1.5);
    const double x = b[0] + rr(-1, 1) * b[4]; const double y = b[1] + rr(-1, 1) * b[4] * 0.6; const double z = b[2] + rr(-1, 1) * b[4];
    if (Dw(x, y, z) > -sc) continue;
    const double bob = rr(0.12, 0.4); const double sd = rnd();
    { const int mesh = (int)(rnd() * 4); const Q4 q = qRand(); solid(mesh, x, std::min(y, -2 - sc), z, sc, q, 1, sd, 1, bob); }
    if (sc > 1.1) for (int j = 0; j < 7; j++) {
      const int mesh = (int)(rnd() * 4); const double dx = rr(-1.6, 1.6) * sc; const double dy = rr(-1.4, 1) * sc; const double dz = rr(-1.6, 1.6) * sc; const double s2 = rr(0.1, 0.35); const Q4 q = qRand();
      solid(mesh, x + dx, std::min(y, -2 - sc) + dy, z + dz, s2, q, 1, sd, 1, bob);
    }
  }
  rseed(9);
  for (int i = 0; i < 2600; i++) {
    const size_t k = pickV(); if (wn[k + 1] < 0.7 || hyp(wp[k], wp[k + 2]) > 170 || nearFly(wp[k], wp[k + 1], wp[k + 2], 6)) continue;
    const double s0 = rr(0.25, 1.3); const double sc = s0 * (rnd() < 0.1 ? 2 : 1);
    const int mesh = (int)(rnd() * 4); const Q4 q = qRand(); const double seed = rnd();
    solid(mesh, wp[k], wp[k + 1] + sc * 0.2, wp[k + 2], sc, q, 1, seed, 1, 0);
  }

  rseed(10);
  for (int i = 0; i < 60000; i++) {
    const size_t k = pickV(); const double x = wp[k], y = wp[k + 1], z = wp[k + 2], ny = wn[k + 1];
    if (hyp(x, z) > 172 || y > -3 || (ny > 0.8 && rnd() < 0.6) || nearFly(x, y, z, 3.5)) continue;
    const double sc = (0.35 + 2.1 * std::pow(rnd(), 2.6)) * (ny > 0.8 ? 0.5 : 1); const Q4 q = qRand();
    const int ci = (sc > 1.15 ? 3 : 0) + (int)(rnd() * 3); const double seed = rnd();
    push12(chunks[ci][cellOf(x, z)], x - wn[k] * sc * 0.3, y - ny * sc * 0.3, z - wn[k + 2] * sc * 0.3, sc, q, 1, seed, sc > 1.15 ? 0 : 96, 0);
  }
  rseed(11);
  for (int i = 0; i < 170000; i++) { // pebbles and rubble on the sea floor
    const size_t k = pickV(); const double x = wp[k] + rr(-0.4, 0.4); const double z = wp[k + 2] + rr(-0.4, 0.4); const double y = wp[k + 1];
    if (wn[k + 1] < 0.8 || hyp(x, z) > 170 || nearFly(x, y, z, 1.3)) continue;
    const double sc = 0.05 + 0.3 * std::pow(rnd(), 2); const Q4 q = qRand();
    if (!(nth++ % thin)) { const double seed = rnd(); push12(chunks[6][cellOf(x, z)], x, y - sc * 0.25, z, sc, q, 1, seed, 44, 0); }
  }
  // --- set pieces
  auto gy = [&](double x, double z) { const std::vector<double>& f = floorsAt(x, z); return f.size() ? f[f.size() - 2] : -45.0; };
  solid(10, -5, gy(-5, -4) - 0.6, -4, 1, qMul(qAxis(0, 1, 0, 1.2), qMul(qAxis(0, 0, 1, 0.16), qAxis(1, 0, 0, -0.3))), 2, 0.3, 1, 0);          // whale fluke
  solid(11, 59.5, -23, 6, 1, qMul(qAxis(0, 1, 0, -PI / 2), qMul(qAxis(0, 0, 1, -0.1), qAxis(1, 0, 0, 0.32))), 3, 0.5, 1, 0); // ship hull
  // barrel sponges in front of viewpoint 4, small sponges around the fluke base
  rseed(12);
  static const double BARREL[][4] = { { 7, 3.2, 1.3, 4 }, { 8.4, 4.6, 1.0, 6 }, { 9.6, 2.6, 1.5, 4 }, { 11, 5, 1.1, 5 }, { 8, -3.6, 1.2, 4 }, { 12.5, 2, 1.2, 6 }, { 9, 3.9, 0.8, 4 } };
  for (const auto& b : BARREL) {
    const auto p = rel(3, b[0], b[1]); const double* c = POSES[3]; const double ux = (c[0] - p[0]) * 0.07, uz = (c[2] - p[1]) * 0.07; const double l = hyp(ux, 1, uz);
    const double seed = rnd(); solid((int)b[3], p[0], gy(p[0], p[1]) - 0.1, p[1], b[2], qFromY(ux / l, 1 / l, uz / l), 4, seed, 1, 0);
  }
  for (int i = 0; i < 9; i++) {
    const double a = rnd() * TAU; const double x = -5 + std::cos(a) * rr(1.2, 2.6); const double z = -4 + std::sin(a) * rr(1.5, 4);
    const double sc = rr(0.4, 0.9); const Q4 q = qAxis(0, 1, 0, rnd() * 6); const double seed = rnd();
    solid(6, x, gy(x, z) + 0.05, z, sc, q, 4, seed, 1, 0);
  }

  // --- bubbles
  std::vector<V3> VENTS = { { 4, -44, -3 }, { 4.5, -44, -3.5 }, { -1, -44, 2 }, { 2, -44, -1 }, { 5.5, -44, -7 }, { 3, -44, -9 }, { 6, -44, -90 }, { 8, -44, -84 }, { 4, -44, -93 }, { -9, -44, 3 }, { 5, -35, -86 }, { 9, -37, -92 }, { 40, -44, 20 }, { -56, -44, 12 }, { 10, -44, 80 }, { -2, -44, 30 }, { 0, -44, -30 }, { 12, -44, 2 }, { 6, -44, -2 }, { 46, -44, 30 }, { -20, -44, -103 }, { -52, -44, -12 }, { 4, -44, 70 }, { 9, -44, -74 }, { 4, -44, -78 }, { 14, -44, 26 }, { 26, -44, 40 }, { -45, -44, -64 }, { -55, -44, -40 }, { -58, -44, 22 }, { -40, -44, 40 }, { -14, -44, 45 }, { -1, -44, -9 }, { -7, -44, -6 } };
  rseed(13);
  for (const auto& s : spots) if (rnd() < 0.28) VENTS.push_back(s);
  for (const auto& v : VENTS) {
    const int n = (int)(90 + rnd() * 70); const double y0 = v[1] == -44 ? gy(v[0], v[2]) : v[1];
    for (int i = 0; i < n; i++) {
      const double sz = rnd() < 0.24 ? rr(0.1, 0.3) : rr(0.025, 0.08);
      const double bx = v[0] + rr(-0.3, 0.3); const double bz = v[2] + rr(-0.3, 0.3); const double b4 = rnd(); const double b5 = rr(1.1, 2.4) * (0.6 + sz * 3); const double b7 = rr(0.05, 0.16);
      for (double q : { bx, y0, bz, sz, b4, b5, -y0 - 0.2, b7 }) bubbles.push_back(float(q));
    }
  }

  // --- pack leaves (36 bytes: 8 floats + 4 unorm8), sorted by culling cell
  auto pack = [&](const std::vector<std::vector<Leaf>>& L, int step, float wm) {
    Packed P; P.start.resize(NCELL + 1); P.lo.assign(NCELL, 1e9f); P.hi.assign(NCELL, -1e9f);
    int n = 0;
    for (int c = 0; c < NCELL; c++) { P.start[c] = n; n += ((int)L[c].size() + step - 1) / step; }
    P.start[NCELL] = n; P.n = n; P.buf.reserve(n);
    for (int c = 0; c < NCELL; c++) for (size_t i = 0; i < L[c].size(); i += step) {
      Leaf l = L[c][i]; const float y = l.f[1], len = l.f[3];
      l.f[6] *= wm; P.buf.push_back(l);
      if (y - len < P.lo[c]) P.lo[c] = y - len; if (y + len > P.hi[c]) P.hi[c] = y + len;
    }
    return P;
  };

  // --- half-res volume: r = openness, g = skylight
  {
    const int hx = NX / 2, hy = NY / 2, hz = NZ / 2; W.volD.assign((size_t)hx * hy * hz * 2, 0);
    std::vector<float> Lp(hx * hz, 1.f), Ln(hx * hz, 0.f), tmp(hx * hz, 0.f);
    for (int y = hy - 1; y >= 0; y--) {
      for (int z = 0; z < hz; z++) for (int x = 0; x < hx; x++) { const int i = x + hx * z; tmp[i] = float(((double)Lp[x > 0 ? i - 1 : i] + 2.0 * Lp[i] + Lp[x < hx - 1 ? i + 1 : i]) * 0.25); }
      for (int z = 0; z < hz; z++) for (int x = 0; x < hx; x++) {
        const int i = x + hx * z; const double b = ((double)tmp[z > 0 ? i - hx : i] + 2.0 * tmp[i] + tmp[z < hz - 1 ? i + hx : i]) * 0.25;
        const int g0 = gi(x * 2, y * 2, z * 2);
        const double d = ((double)D[g0] + D[g0 + 1] + D[g0 + NX] + D[g0 + NX + 1] + D[g0 + NX * NY] + D[g0 + NX * NY + 1] + D[g0 + NX * NY + NX] + D[g0 + NX * NY + NX + 1]) * 0.125;
        const size_t o = x + hx * (y + (size_t)hy * z);
        const double l = b * clampd(0.5 - d / 1.5, 0, 1) * (1 - std::min((double)kelpAbs[o], 0.5));
        Ln[i] = float(l);
        W.volD[o * 2] = uint8_t(clampd(0.5 - d / 12, 0, 1) * 255); W.volD[o * 2 + 1] = uint8_t(std::min(1.0, b) * 255);
      }
      std::swap(Lp, Ln);
    }
  }

  // --- ground map: r magenta cover, b purple zone, a sand
  W.gm.assign(512 * 512 * 4, 0);
  for (int j = 0; j < 512; j++) for (int i = 0; i < 512; i++) {
    const double x = (i + 0.5) / 512 * 384 - 192, z = (j + 0.5) / 512 * 384 - 192; const int o = (i + 512 * j) * 4;
    W.gm[o] = uint8_t(magAt(x, z) * 255); W.gm[o + 2] = uint8_t(zoneP(x, z) * 255); W.gm[o + 3] = uint8_t(sstep(0.42, 0.6, fbm(x * 0.04, 3, z * 0.04, 3)) * 255);
  }

  // --- fish schools + mantas (school: x, y, z, radius, count, size, direction, optional seed)
  rseed(14);
  static const double SCH[][8] = { { -2, -36, -10, 15, 520, 0.3, 1, 0.945 }, { 8, -30, -70, 22, 420, 0.32, -1, -1 }, { 48, -30, 14, 18, 360, 0.3, 1, -1 }, { -58, -30, -8, 11, 420, 0.28, -1, 0.3 }, { 8, -36, 84, 16, 320, 0.28, 1, -1 },
    { -90, -28, -70, 25, 300, 0.3, 1, -1 }, { 95, -30, 70, 25, 300, 0.3, -1, -1 }, { 0, -22, 20, 30, 380, 0.34, -1, -1 }, { -30, -30, -100, 18, 300, 0.3, 1, -1 }, { 16, -36, 30, 12, 300, 0.3, 1, -1 }, { -48, -34, -58, 12, 300, 0.3, -1, -1 }, { -45, -35, 38, 14, 320, 0.3, 1, -1 } };
  for (const auto& s : SCH) { const double ss = s[7] < 0 ? rnd() : s[7]; for (int i = 0; i < s[4]; i++) { const double r = rnd(); for (double q : { s[0], s[1], s[2], s[3], r, s[6] * 1.9 / s[3], s[5], ss }) W.fish.push_back(float(q)); } }
  static const double MAN[][8] = { { 1, -28, 3.5, 14, 3.012, 0.085, 3.6, 0.1 }, { 49, -31, 24.5, 5, 0.029, -0.08, 3.7, 0.4 }, { 0, -14, -80, 34, 0.3, 0.06, 5.2, 0.7 }, { -50, -18, 20, 26, 5, -0.075, 3.8, 0.55 }, { 10, -16, 86, 26, 2.2, 0.07, 4.4, 0.85 }, { 20, -11, -20, 46, 4.2, -0.045, 5.6, 0.25 } };
  for (const auto& m : MAN) for (double q : m) W.mantas.push_back(float(q));

  // --- drifting particles
  W.snow.resize(9000 * 4);
  for (auto& s : W.snow) s = float(rnd());

  int si = 0;
  for (int m = 0; m < 12; m++) { const auto& a = solids[m]; W.ranges[m][0] = si; W.ranges[m][1] = (int)a.size() / 12; si += (int)a.size() / 12; W.solids.insert(W.solids.end(), a.begin(), a.end()); }
  auto packC = [&](const std::vector<std::vector<float>>& L) {
    PackedC P; P.start.resize(NCELL + 1); P.lo.assign(NCELL, 1e9f); P.hi.assign(NCELL, -1e9f);
    int n = 0;
    for (int c = 0; c < NCELL; c++) { P.start[c] = n; n += (int)L[c].size() / 12; }
    P.start[NCELL] = n; P.n = n; P.data.reserve((size_t)n * 12);
    for (int c = 0; c < NCELL; c++) { const auto& a = L[c]; for (size_t i = 0; i < a.size(); i += 12) { P.data.insert(P.data.end(), a.begin() + i, a.begin() + i + 12); P.lo[c] = std::min(P.lo[c], a[i + 1] - 3); P.hi[c] = std::max(P.hi[c], a[i + 1] + 3); } }
    return P;
  };
  for (int i = 0; i < NCHUNK; i++) W.chunks[i] = packC(chunks[i]);
  for (int i = 0; i < 6; i++) W.props[i] = packC(props[i]);
  W.big = pack(big, 1, 1.f); W.bigF = pack(big, 2, 1.5f); W.small = pack(small, 1, 1.f);
  for (int i = 0; i < 6; i++) W.poseY[i] = gy(POSES[i][0], POSES[i][2]);
  return W;
}

// ---------------------------------------------------------------- procedural meshes
static Mesh meshChunk(int sd, int sub = 2, int det = -1) {
  if (det < 0) det = sub > 2;
  if (LV > 1 && sub > 1) sub--; // Low: a quarter of the triangles
  rseed(100 + sd);
  std::vector<Q4> pl;
  for (int i = 0; i < 4; i++) { const Q4 q = qRand(); const double d = rr(0.8, 0.98); double l = hyp(q[0], q[1], q[2]); if (l == 0) l = 1; pl.push_back({ q[0] / l, q[1] / l, q[2] / l, d }); }
  return icosphere(sub, [&](double x, double y, double z) {
    const double r = 1 + (fbm(x * 1.6 + sd, y * 1.6, z * 1.6, 2) - 0.5) * 0.9 + (det ? (fbm(x * 4 + sd, y * 4, z * 4, 2) - 0.5) * 0.25 : 0);
    double px = x * r, py = y * r * 0.8, pz = z * r;
    for (const auto& p : pl) { const double d = px * p[0] + py * p[1] + pz * p[2] - p[3]; if (d > 0) { px -= p[0] * d; py -= p[1] * d; pz -= p[2] * d; } }
    return V3{ px, py, pz };
  });
}
static Mesh meshLathe(const std::vector<V3>& prof, int seg, double lump, double ribs = 0) {
  Mesh m; std::vector<std::vector<int>> rings;
  for (const auto& pr : prof) {
    const double r = pr[0], h = pr[1], ao = pr[2]; std::vector<int> ring;
    for (int s = 0; s < seg; s++) { const double a = double(s) / seg * TAU, rl = r * (1 + lump * (fbm(std::cos(a) * 1.5 + h * 2, h * 3, std::sin(a) * 1.5, 2) - 0.5) + 0.07 * std::cos(ribs * a + h * 1.5)); ring.push_back(m.v(std::cos(a) * rl, h, std::sin(a) * rl, ao)); }
    rings.push_back(ring);
  }
  for (size_t k = 0; k + 1 < rings.size(); k++) for (int s = 0; s < seg; s++) { const int s2 = (s + 1) % seg; m.quad(rings[k][s], rings[k + 1][s], rings[k + 1][s2], rings[k][s2]); }
  return m;
}
static V3 nrm3(V3 v) { double l = hyp(v[0], v[1], v[2]); if (l == 0) l = 1; return { v[0] / l, v[1] / l, v[2] / l }; }
static Mesh meshCoral(int fan, int lo = -1) {
  if (lo < 0) lo = LV > 1;
  rseed(200 + fan);
  Mesh m;
  std::function<void(V3, V3, double, double, int)> br = [&](V3 p, V3 d, double r, double len, int depth) {
    std::vector<V3> pts = { p }; V3 q = p;
    for (int i = 0; i < 3; i++) {
      const double a = rr(-0.3, 0.3); const double b = rr(-0.1, 0.3); const double c = fan ? rr(-0.05, 0.05) : rr(-0.3, 0.3);
      d = nrm3({ d[0] + a, d[1] + b, d[2] + c }); q = { q[0] + d[0] * len / 3, q[1] + d[1] * len / 3, q[2] + d[2] * len / 3 }; pts.push_back(q);
    }
    if (!depth) pts.push_back({ q[0] + d[0] * r * 1.6, q[1] + d[1] * r * 1.6, q[2] + d[2] * r * 1.6 });
    if (lo) m.tube(depth ? std::vector<V3>{ pts[0], pts[3] } : std::vector<V3>{ pts[0], pts[3], pts[4] }, [=](int k) { return (k > 1 ? r * 0.36 : r * (1 - 0.22 * k)) * 1.25; }, 3, true, [=](int k) { return clampd(1 - (depth + 1 - k) / 5.0, 0, 1); });
    else m.tube(pts, [=](int k) { return k > 3 ? r * 0.36 : r * (1 - 0.22 * k / 3.0); }, fan ? 5 : 6, true, [=](int k) { return clampd(1 - (depth + 1 - k / 3.0) / 5, 0, 1); });
    if (depth > 0) {
      const int n = 2 + (rnd() < 0.5);
      for (int i = 0; i < n; i++) {
        const double a = rr(-0.8, 0.8); const double b = rr(-0.1, 0.5); const double c = fan ? rr(-0.08, 0.08) : rr(-0.8, 0.8);
        br(q, nrm3({ d[0] + a, d[1] + b, d[2] + c }), r * 0.78, len * 0.8, depth - 1);
      }
    }
  };
  const int n0 = fan ? 1 : 2 + (int)(rnd() * 2);
  for (int i = 0; i < n0; i++) {
    const double px = rr(-0.08, 0.08); const double pz = rr(-0.08, 0.08); const double dx = rr(-0.5, 0.5); const double dz = fan ? 0 : rr(-0.5, 0.5);
    br({ px, 0, pz }, nrm3({ dx, 1, dz }), fan ? 0.06 : 0.08, fan ? 0.5 : 0.45, 3);
  }
  return m;
}
static Mesh meshTubes() {
  rseed(210);
  Mesh m;
  for (int i = 0; i < 9; i++) {
    const double a = rnd() * TAU; const double r0 = rr(0, 0.28); const double h = rr(0.45, 1.1); const double rad = rr(0.07, 0.12); const double lean = rr(0.05, 0.3);
    std::vector<V3> pts;
    for (int k = 0; k <= 4; k++) pts.push_back({ std::cos(a) * (r0 + lean * k / 4 * h), h * k / 4, std::sin(a) * (r0 + lean * k / 4 * h) });
    m.tube(pts, [=](int k) { return rad * (0.8 + 0.25 * k / 4); }, 12, false, [](int k) { return 0.35 + 0.65 * k / 4; });
    // rim + dark throat
    const V3 e = pts[4]; const int n = (int)m.p.size() / 3; const int c = m.v(e[0], e[1] - rad * 1.2, e[2], 0.05);
    for (int s2 = 0; s2 < 12; s2++) m.tri(n - 12 + s2, n - 12 + (s2 + 1) % 12, c);
  }
  return m;
}
// stone whale fluke: SDF of tapered capsules -> surface nets
static const std::vector<std::array<double, 9>>& flukeCaps() {
  static std::vector<std::array<double, 9>> C;
  if (C.empty()) {
    auto chain = [&](const std::vector<Q4>& pts, double zs) { for (size_t i = 0; i + 1 < pts.size(); i++) C.push_back({ pts[i][0], pts[i][1], pts[i][2], pts[i][3], pts[i + 1][0], pts[i + 1][1], pts[i + 1][2], pts[i + 1][3], zs }); };
    chain({ { 0, -1.6, 3.7, 1.2 }, { 0, 1.8, 2.35, 0.98 }, { 0, 4.6, 1.0, 0.76 }, { 0, 6.9, 0.1, 0.6 } }, 0.8);
    chain({ { 0, 6.6, 0.1, 0.72 }, { 1.9, 7.9, 0, 0.98 }, { 3.9, 8.8, -0.1, 0.9 }, { 5.7, 9.8, -0.25, 0.64 }, { 7.0, 11.2, -0.4, 0.38 }, { 7.7, 12.8, -0.55, 0.2 }, { 7.9, 14.1, -0.65, 0.1 } }, 0.18);
    chain({ { 0, 6.6, 0.1, 0.72 }, { -1.7, 8.3, 0.05, 0.96 }, { -3.3, 9.7, -0.05, 0.88 }, { -4.7, 11.2, -0.2, 0.64 }, { -5.6, 12.9, -0.4, 0.38 }, { -6.0, 14.6, -0.5, 0.2 }, { -5.9, 15.9, -0.6, 0.1 } }, 0.18);
  }
  return C;
}
// distance to the fluke's surface in its own coordinates (< 0 inside)
static double flukeSdf(double x, double y, double z) {
  double d = 1e9;
  for (const auto& c : flukeCaps()) {
    const double zs = c[8], pz = z / zs, az = c[2] / zs, bz = c[6] / zs;
    const double bax = c[4] - c[0], bay = c[5] - c[1], baz = bz - az, pax = x - c[0], pay = y - c[1], paz = pz - az;
    const double h = clampd((pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz), 0, 1);
    const double e = (hyp(pax - bax * h, pay - bay * h, paz - baz * h) - mix(c[3], c[7], h)) * zs;
    const double k = 0.45, hh = std::max(k - std::fabs(d - e), 0.0) / k;
    d = std::min(d, e) - hh * hh * k * 0.25;
  }
  return d;
}
static GMesh meshFluke() {
  const auto& C = flukeCaps();
  auto sdf = [&](double x, double y, double z) {
    double d = 1e9;
    for (const auto& c : C) {
      const double zs = c[8], pz = z / zs, az = c[2] / zs, bz = c[6] / zs;
      const double bax = c[4] - c[0], bay = c[5] - c[1], baz = bz - az, pax = x - c[0], pay = y - c[1], paz = pz - az;
      const double h = clampd((pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz), 0, 1);
      const double e = (hyp(pax - bax * h, pay - bay * h, paz - baz * h) - mix(c[3], c[7], h)) * zs;
      const double k = 0.45, hh = std::max(k - std::fabs(d - e), 0.0) / k;
      d = std::min(d, e) - hh * hh * k * 0.25;
    }
    return d;
  };
  const double vs = 0.09, ox = -7.6, oy = -2.6, oz = -2.2; const int nx = 186, ny = 216, nz = 76;
  std::vector<float> D((size_t)nx * ny * nz);
  for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) D[x + nx * (y + ny * z)] = float(-sdf(ox + x * vs, oy + y * vs, oz + z * vs));
  Nets sn = surfaceNets(D.data(), nx, ny, nz); Sampler3 smp = { D.data(), nx, ny, nz };
  GMesh g; g.nv = sn.nv; g.vb.resize((size_t)sn.nv * 16); g.ib = sn.idx;
  for (int k = 0; k < sn.nv; k++) {
    const double x = sn.pos[k * 3], y = sn.pos[k * 3 + 1], z = sn.pos[k * 3 + 2], e = 0.7;
    const double ax = smp(x - e, y, z) - smp(x + e, y, z), ay = smp(x, y - e, z) - smp(x, y + e, z), az = smp(x, y, z - e) - smp(x, y, z + e);
    double l = hyp(ax, ay, az); if (l == 0) l = 1;
    float f[3] = { float(ox + x * vs), float(oy + y * vs), float(oz + z * vs) }; memcpy(&g.vb[(size_t)k * 16], f, 12);
    int8_t s[4] = { int8_t(jsround(ax / l * 127)), int8_t(jsround(ay / l * 127)), int8_t(jsround(az / l * 127)), 127 }; memcpy(&g.vb[(size_t)k * 16 + 12], s, 4);
  }
  return g;
}
// sunken ship (bow at +x): keel with stem and stern posts, curved ribs, hull planking with a breach,
// raised stern castle with transom, deck remnants, two masts with yards, bowsprit
static Mesh meshShip() {
  rseed(220);
  Mesh m; const double Lh = 17, B = 5.6, Dp = 7.6;
  auto hb = [&](double x) { return B * std::pow(std::max(1 - std::pow(std::fabs(x / Lh), x < 0 ? 3.6 : 2.6), 0.0), 0.5); };
  auto dp = [&](double x) { return Dp * (1 - 0.36 * std::pow(std::fabs(x / Lh), 2.5)); };
  auto sheer = [&](double x) { return 0.5 + (x > 0 ? 3.0 : 3.8) * std::pow(std::fabs(x / Lh), 2.2); };
  auto sgn = [](double v) { return v > 0 ? 1.0 : v < 0 ? -1.0 : 0.0; };
  auto pt = [&](double x, double ph, double off = 0) { const double b = hb(x) + off, d = dp(x) + off, s = sheer(x); return V3{ x, s - (d + s) * std::pow(std::max(std::cos(ph), 0.0), 0.66), b * sgn(ph) * std::pow(std::fabs(std::sin(ph)), 0.8) }; };
  UpFn out = [](const V3& p, int) { double l = hyp(p[1] + 0.5, p[2] * 1.3); if (l == 0) l = 1; return V3{ 0, (p[1] + 0.5) / l, p[2] * 1.3 / l }; };
  UpFn up = [](const V3&, int) { return V3{ 0, 1, 0 }; };
  UpFn fwd = [](const V3&, int) { return V3{ 1, 0, 0 }; };
  std::vector<V3> keel;
  for (int i = 0; i <= 44; i++) { const double x = mix(-Lh - 1.0, Lh + 2.4, i / 44.0), e = std::max(std::fabs(x) / Lh - 0.78, 0.0) * 4.2; keel.push_back({ x, -dp(clampd(x, -Lh, Lh)) - 0.3 + e * e * e * 4.2, 0 }); }
  m.sweep(keel, K(0.55), K(0.95), up);
  for (double x = -Lh + 0.7; x < Lh - 0.3; x += 0.8) {
    const double a0 = rnd() < 0.1 ? rr(-0.9, -0.2) : -PI / 2; const double a1 = rnd() < 0.1 ? rr(0.2, 0.9) : PI / 2; std::vector<V3> pts;
    for (int i = 0; i <= 16; i++) pts.push_back(pt(x, mix(a0, a1, i / 16.0)));
    m.sweep(pts, K(0.24), K(0.3), out);
  }
  const double holeX = rr(-6, 2); const double holeS = rnd() < 0.5 ? 1 : -1;
  const double BR[4][4] = { { holeX, holeS * 0.8, 3.2, 0.42 }, { 7, -holeS * 0.95, 2.4, 0.34 }, { 12, holeS * 0.5, 1.7, 0.28 }, { -11, -holeS * 0.55, 2.1, 0.3 } };
  auto holed = [&](double x, double ph) { for (const auto& h : BR) { const double a = (x - h[0]) / h[2], b = (ph - h[1]) / h[3]; if (a * a + b * b < 1 + 0.45 * std::sin(x * 3.1 + ph * 9)) return true; } return false; };
  const int NS = 14; std::vector<double> xs; for (double x = -Lh + 0.35; x <= Lh - 0.3; x += 0.85) xs.push_back(x);
  for (int j = 0; j < NS; j++) {
    const double p0 = mix(-1.5, 1.5, double(j) / NS), p1 = mix(-1.5, 1.5, double(j + 1) / NS); const int sg = p0 + p1 < 0 ? -1 : 1; const double lo = sg < 0 ? p1 : p0, hi = sg < 0 ? p0 : p1;
    bool has = false; int pv[4] = { 0, 0, 0, 0 };
    for (double x : xs) {
      int cu[4]; cu[0] = m.v(pt(x, lo, 0.27)); cu[1] = m.v(pt(x, hi, 0.14)); cu[2] = m.v(pt(x, lo, 0.1)); cu[3] = m.v(pt(x, hi, 0.1));
      if (has && !holed(x - 0.42, (p0 + p1) / 2)) {
        if (sg > 0) { m.quad(pv[0], pv[1], cu[1], cu[0]); m.quad(pv[2], cu[2], cu[3], pv[3]); }
        else { m.quad(pv[0], cu[0], cu[1], pv[1]); m.quad(pv[2], pv[3], cu[3], cu[2]); }
      }
      for (int k = 0; k < 4; k++) pv[k] = cu[k]; has = true;
    }
  }
  for (int sg : { -1, 1 }) {
    std::vector<V3> pts; for (double x = -Lh + 0.6; x <= Lh - 0.6; x += 1) pts.push_back(pt(x, sg * PI / 2, 0.2)); m.sweep(pts, K(0.3), K(0.28), up);
    // stern castle bulwarks
    for (int j = 0; j < 3; j++) { pts.clear(); for (double x = -Lh + 0.4; x <= -Lh + 8.5 - j; x += 0.9) pts.push_back({ x, sheer(x) + 0.55 + j * 0.86, sg * (std::max(hb(x), 2.6) + 0.15) }); m.sweep(pts, K(0.82), K(0.09), [sg](const V3&, int) { return V3{ 0, 0, (double)sg }; }); }
  }
  // transom
  for (double y = -3; y < sheer(-Lh) + 3; y += 0.86) { const double w = std::max(1.2, 2.9 * sstep(-4.5, 1.5, y)); if (rnd() < 0.9) m.sweep({ { -Lh + 0.35, y, -w }, { -Lh + 0.35, y, w } }, K(0.82), K(0.1), fwd); }
  for (double x = -Lh + 2; x < Lh - 2;) { m.sweep({ { x, sheer(x) - 0.25, -hb(x) }, { x, sheer(x) - 0.2, 0 }, { x, sheer(x) - 0.25, hb(x) } }, K(0.26), K(0.26), up); x += rr(1.8, 3.2); }
  for (double z = -3.9; z <= 3.9; z += 0.62) {
    double x = -Lh + rr(1, 5);
    while (x < Lh - 4) {
      const double x1 = std::min(x + rr(3, 9), Lh - 3.5);
      if (rnd() < 0.6) { std::vector<V3> pts; for (double xx = x; xx <= x1; xx += 1) if (hb(xx) > std::fabs(z) + 0.3) pts.push_back({ xx, sheer(xx) - 0.05, z }); if (pts.size() > 1) m.sweep(pts, K(0.56), K(0.07), up); }
      x = x1 + rr(0.5, 3);
    }
  }
  // foremast with yard, broken main mast, bowsprit
  m.sweep({ { 7, -Dp + 0.6, 0 }, { 7.1, 1, 0 }, { 7.4, 8, 0.3 }, { 7.8, 15, 0.8 } }, [](int k) { return 0.62 - k * 0.1; }, [](int k) { return 0.62 - k * 0.1; }, fwd);
  m.sweep({ { 7.5, 9.5, -5.2 }, { 7.5, 9.6, 0.3 }, { 7.5, 9.2, 5.6 } }, K(0.26), K(0.26), up);
  m.sweep({ { 7.7, 13.2, -3.2 }, { 7.7, 13.3, 3.6 } }, K(0.2), K(0.2), up);
  m.sweep({ { -3, -Dp + 0.6, 0 }, { -3.2, 1, 0.2 }, { -3.9, 6, 1.0 }, { -5.2, 9.5, 2.6 } }, [](int k) { return 0.74 - k * 0.1; }, [](int k) { return 0.74 - k * 0.1; }, fwd);
  m.sweep({ { Lh + 1.4, 2.6, 0 }, { Lh + 8, 5.2, 0.2 } }, K(0.34), K(0.34), up);
  return m;
}
// manta ray: span along x (half span = 1), nose +z; aux = span coordinate for the flap animation
static Mesh meshManta() {
  Mesh m; const int NU = 72, M = 22; std::vector<std::vector<int>> rings;
  for (int j = 0; j <= NU; j++) {
    const double u = double(j) / NU * 2 - 1, au = std::fabs(u);
    double zl = 0.52 - 0.74 * std::pow(au, 1.35) + 0.07 * std::exp(-std::pow((au - 0.13) / 0.05, 2)) - 0.05 * std::exp(-std::pow(au / 0.05, 2)) - 0.08 * std::pow(au, 5);
    const double zt = -0.5 + 0.3 * std::pow(au, 0.8) + 0.02 - 0.08 * std::pow(au, 5);
    if (zl < zt + 0.004) zl = zt + 0.004;
    const double th = 0.08 * std::pow(1 - au, 1.15) + 0.004 + 0.12 * std::exp(-std::pow(u / 0.2, 2)); std::vector<int> ring;
    for (int k = 0; k < M; k++) { const double a = double(k) / M * TAU; ring.push_back(m.v(u, th * std::sin(a) * (0.62 + 0.38 * std::cos(a)), mix(zt, zl, 0.5 + 0.5 * std::cos(a)), u)); }
    rings.push_back(ring);
  }
  for (int j = 0; j < NU; j++) for (int k = 0; k < M; k++) { const int k2 = (k + 1) % M; m.quad(rings[j][k], rings[j + 1][k], rings[j + 1][k2], rings[j][k2]); }
  std::vector<V3> tail; for (int i = 0; i <= 8; i++) tail.push_back({ 0, 0, -0.42 - i * 0.19 });
  const size_t n0 = m.p.size() / 3;
  m.tube(tail, [](int k) { return 0.016 * (1 - k / 9.0); }, 4, true);
  for (size_t k = n0; k < m.aux.size(); k++) m.aux[k] = 0;
  for (int sx : { -1, 1 }) { // cephalic fins
    const size_t n1 = m.p.size() / 3;
    m.tube({ { sx * 0.12, -0.02, 0.48 }, { sx * 0.135, -0.05, 0.6 }, { sx * 0.115, -0.09, 0.69 }, { sx * 0.085, -0.125, 0.74 } }, [](int k) { return 0.045 * (1 - k / 4.4); }, 6, true);
    for (size_t k = n1; k < m.aux.size(); k++) m.aux[k] = sx * 0.1;
  }
  return m;
}
static Mesh meshFish() {
  Mesh m;
  const double X[5] = { 0.5, 0.3, 0.05, -0.22, -0.34 }, H[5] = { 0.01, 0.13, 0.17, 0.09, 0.035 }, Wd[5] = { 0.01, 0.05, 0.065, 0.03, 0.012 }; int rings[5][6];
  for (int i = 0; i < 5; i++) for (int k = 0; k < 6; k++) { const double a = k / 6.0 * TAU; rings[i][k] = m.v(X[i], std::sin(a) * H[i], std::cos(a) * Wd[i]); }
  for (int i = 0; i < 4; i++) for (int k = 0; k < 6; k++) { const int k2 = (k + 1) % 6; m.quad(rings[i][k], rings[i + 1][k], rings[i + 1][k2], rings[i][k2]); }
  const int a = m.v(-0.33, 0, 0), b = m.v(-0.56, 0.2, 0), c = m.v(-0.47, 0, 0), d = m.v(-0.56, -0.2, 0);
  m.tri(a, b, c); m.tri(a, c, d);
  return m;
}
// mesh ids: 0-3 boulders, 4-6 sponges, 7-8 coral, 9 tube sponge, 10 whale fluke, 11 ship, 12 manta, 13 fish,
// 14-20 rock chunks + pebbles, 21-22 coral LOD, 23-25 far LOD of the large rock chunks
static std::vector<GMesh> buildMeshes() {
  std::vector<GMesh> M;
  M.push_back(meshChunk(1, 3).build()); M.push_back(meshChunk(7, 3).build()); M.push_back(meshChunk(13, 3).build()); M.push_back(meshChunk(22, 3).build());
  M.push_back(meshLathe({ { 0, 0, 0.5 }, { 0.34, 0, 0.6 }, { 0.5, 0.2, 0.85 }, { 0.6, 0.6, 1 }, { 0.55, 0.95, 1 }, { 0.47, 1.08, 1 }, { 0.38, 1.1, 0.9 }, { 0.3, 1.0, 0.45 }, { 0.26, 0.6, 0.15 }, { 0, 0.35, 0.05 } }, 18, 0.3, 9).build());
  M.push_back(meshLathe({ { 0, 0, 0.5 }, { 0.2, 0, 0.6 }, { 0.26, 0.5, 0.85 }, { 0.4, 1.25, 1 }, { 0.4, 1.42, 1 }, { 0.33, 1.48, 0.9 }, { 0.26, 1.38, 0.4 }, { 0.18, 0.8, 0.12 }, { 0, 0.5, 0.05 } }, 16, 0.35, 8).build());
  M.push_back(meshLathe({ { 0, 0, 0.5 }, { 0.5, 0, 0.7 }, { 0.72, 0.18, 1 }, { 0.74, 0.38, 1 }, { 0.62, 0.5, 0.9 }, { 0.48, 0.42, 0.45 }, { 0.4, 0.2, 0.15 }, { 0, 0.14, 0.06 } }, 18, 0.25, 10).build());
  M.push_back(meshCoral(0).build()); M.push_back(meshCoral(1).build()); M.push_back(meshTubes().build());
  M.push_back(meshFluke()); M.push_back(meshShip().build()); M.push_back(meshManta().build()); M.push_back(meshFish().build());
  M.push_back(meshChunk(3).build()); M.push_back(meshChunk(11).build()); M.push_back(meshChunk(29).build());
  M.push_back(meshChunk(5, 3).build()); M.push_back(meshChunk(17, 3).build()); M.push_back(meshChunk(41, 3).build());
  M.push_back(meshChunk(9, 1).build()); M.push_back(meshCoral(0, 1).build()); M.push_back(meshCoral(1, 1).build());
  M.push_back(meshChunk(5, 2, 1).build()); M.push_back(meshChunk(17, 2, 1).build()); M.push_back(meshChunk(41, 2, 1).build());
  int nV = 0, nI = 0;
  for (auto& g : M) { g.v0 = nV; g.i0 = nI; nV += g.nv; nI += (int)g.ib.size(); }
  return M;
}

} // namespace gen
