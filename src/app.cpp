// ============================================================================
// Abyssal Garden, OpenGL port: renderer, camera and collision
// A translation of source/src/main.js of the WebGPU original (MIT, (c) 2026 Maksymilian Dendura) to OpenGL 4.5.
// ============================================================================
#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "app.hpp"
#include "gen.hpp"
#include "shaders.hpp"

#ifndef GL_TEXTURE_MAX_ANISOTROPY
#define GL_TEXTURE_MAX_ANISOTROPY 0x84FE
#endif

namespace app {
using namespace gen;

static Opts opt;
static void say(const char* m, float to) { if (opt.say) opt.say(m, to); }
[[noreturn]] static void die(const char* m) { fprintf(stderr, "abyssal: %s\n", m); exit(1); }

// ---------------------------------------------------------------- quality (quality.js)
static int SHADOW, AA, WATER, RAYN;

// ---------------------------------------------------------------- GL helpers
static std::string DEFS;
static GLuint shader(GLenum type, const std::string& extra, std::initializer_list<const char*> parts, const char* name) {
  std::string src = "#version 450 core\n" + DEFS + extra;
  for (const char* p : parts) src += p;
  const GLuint s = glCreateShader(type); const char* c = src.c_str();
  glShaderSource(s, 1, &c, nullptr); glCompileShader(s);
  GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) { static char log[8192]; glGetShaderInfoLog(s, sizeof log, nullptr, log); fprintf(stderr, "shader %s:\n%s\n", name, log); die("shader compile failed"); }
  return s;
}
static GLuint link(std::initializer_list<GLuint> sh, const char* name) {
  const GLuint p = glCreateProgram();
  for (GLuint s : sh) glAttachShader(p, s);
  glLinkProgram(p);
  GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) { static char log[8192]; glGetProgramInfoLog(p, sizeof log, nullptr, log); fprintf(stderr, "program %s:\n%s\n", name, log); die("program link failed"); }
  for (GLuint s : sh) { glDetachShader(p, s); glDeleteShader(s); }
  return p;
}
static GLuint prog(const char* name, const std::string& extra, std::initializer_list<const char*> vs, std::initializer_list<const char*> fs) {
  return link({ shader(GL_VERTEX_SHADER, extra, vs, name), shader(GL_FRAGMENT_SHADER, extra, fs, name) }, name);
}
static GLuint buf(const void* data, size_t bytes, GLenum target = GL_ARRAY_BUFFER) {
  GLuint b; glGenBuffers(1, &b); glBindBuffer(target, b); glBufferData(target, bytes ? bytes : 4, bytes ? data : nullptr, GL_STATIC_DRAW); return b;
}
template <class T> static GLuint buf(const std::vector<T>& v, GLenum target = GL_ARRAY_BUFFER) { return buf(v.data(), v.size() * sizeof(T), target); }
static GLuint tex2D(int w, int h, GLenum fmt, int mips = 1) {
  GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t); glTexStorage2D(GL_TEXTURE_2D, mips, fmt, w, h);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, mips > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  return t;
}
static GLuint fbo(GLuint color, GLuint depth = 0, GLenum target = GL_TEXTURE_2D) {
  GLuint f; glGenFramebuffers(1, &f); glBindFramebuffer(GL_FRAMEBUFFER, f);
  if (color) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, color, 0); else { glDrawBuffer(GL_NONE); glReadBuffer(GL_NONE); }
  if (depth) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, target, depth, 0);
  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) die("framebuffer incomplete");
  return f;
}
static void APIENTRY onDebug(GLenum, GLenum type, GLuint, GLenum sev, GLsizei, const GLchar* msg, const void*) {
  if (type == GL_DEBUG_TYPE_ERROR || sev == GL_DEBUG_SEVERITY_HIGH) fprintf(stderr, "GL: %s\n", msg);
}

// ---------------------------------------------------------------- resources
static GLuint sRep, sClamp, sCmp;
static GLuint tShadow, tDummy, tWater, tDetail, tVol, tMap;
static GLuint ubo, uboS;
static float UB[60], UBS[60];
static GLuint pTerrain, pSolidSh, pLeaf, pLeaf5, pLeafS, pLeafF, pLeafSh, pGl, pFish, pManta, pSurf, pBack, pBub, pSnow;
static GLuint pWater, pDown0, pDown, pUp, pRays, pRB, pPost;
static GLint uWaterTm;
static GLuint vaoTerrain, vaoMesh, vaoAnim, vaoLeaf, vaoBub, vaoSnow, vaoNone;
static GLuint fboShadow, fboWater;
static GLuint vbMesh, ibMesh, vbTerrain, ibTerrain, ibSolids, ibChunk[NCHUNK], ibProp[6], ibBig, ibBigF, ibSmall, ibFish, ibManta, ibBubbles, ibSnowB, ibGl;
static int nSolid, nGl, nFish, nManta, nBub, nSnow, nTerrainIdx;
static std::vector<GMesh> meshes;   // vertex / index data freed after upload, the ranges stay
struct Cells { std::vector<uint32_t> start; std::vector<float> lo, hi; int n = 0; };
static Cells cTerrain, cChunk[NCHUNK], cProp[6], cBig, cBigF, cSmall;
static int ranges[12][2];
// GPU time per frame from a ring of timer queries. A result arrives a few frames late (more when frames are fast), so
// several queries are in flight; one still in flight is never reused, and every result is counted exactly once.
static const int NQ = 8;
static GLuint timeQ[NQ]; static int qHead = 0, qCount = 0; static bool qOn = false;
static unsigned qGen[NQ], resGen = 0;   // resGen changes with the render size; older results do not steer the resolution
static bool qBench[NQ];                 // the query belongs to a benchmark frame
static bool isFlying = false, bench = false; static std::vector<float> logFrame, logGpu;

// ---------------------------------------------------------------- camera state (the F array of main.js)
static double CX, CY, CZ, YAW, PIT, FX, FY, FZ, RX, RZ, UXv, UYv, UZv, VX, VY, VZ, TIME, FLT, GPUMS, MX, MY, MZ;
static double POSES[6][6] = {
  { 10, 1.3, 7, -9, -31, -10 },
  { 50, 1.3, 34, 58, -23, 8 },
  { -26, 2.2, -100, 0, -9, -108 },
  { -55, 1.5, -18, -60, -30, 8 },
  { 10, 1.2, -62, 6, -22, -90 },
  { 3, 1.6, 62, 1, -28, 100 },
};
// 60 s camera path (position + look-at, Catmull-Rom): the world generator keeps it clear
static const float FLY[] = {
  10, -42.2f, 7, -9, -31, -10,
  7.5f, -41.8f, 5.5f, -10, -31, -12,
  9, -40.5f, 18, 17, -37, 42,
  22, -39.2f, 40, 48, -36, 45,
  38, -39.2f, 46, 57, -27, 18,
  50, -40.4f, 35, 58, -24, 8,
  55, -39, 20, 60, -18, -10,
  58, -34, -12, 40, -26, -60,
  50, -30, -44, 10, -26, -80,
  30, -30, -70, 4, -28, -90,
  12, -38.5f, -62, 6, -27, -90,
  -4, -36.5f, -70, 0, -14, -100,
  -16, -37, -84, 0, -22, -108,
  -29, -38, -90, -44, -34, -60,
  -41, -38, -70, -56, -34, -40,
  -53, -38, -50, -60, -34, -20,
  -58, -38, -28, -60, -32, 0,
  -57, -38, -10, -60, -30, 16,
  -60, -38, 10, -50, -36, 40,
  -52, -37, 36, -20, -35, 44,
  -22, -38, 43, 4, -38, 52,
  -6, -39.2f, 44.5f, 4, -37, 70,
  3, -40.6f, 53, 3, -35, 84,
  3, -41.5f, 62, 1, -30, 100,
  4, -39, 76, 3, -22, 100,
};
static const int FLYN = sizeof(FLY) / sizeof(float) / 6, LUTN = 1024; static const double FLYT = 60;
static float flyLUT[LUTN + 1];
static double P6[6];
// aim the camera from P6 = position + look-at point
static void aim() {
  const double dx = P6[3] - P6[0], dy = P6[4] - P6[1], dz = P6[5] - P6[2];
  CX = P6[0]; CY = P6[1]; CZ = P6[2];
  YAW = std::atan2(dx, -dz); PIT = std::atan2(dy, std::sqrt(dx * dx + dz * dz));
}
// camera spline (Catmull-Rom over position + look-at) at parameter s
static void flyRaw(double s) {
  int i = (int)std::floor(s); if (i > FLYN - 2) i = FLYN - 2;
  const double u = s - i; const int i0 = (i > 0 ? i - 1 : 0) * 6, i1 = i * 6, i2 = (i + 1) * 6, i3 = (i + 2 < FLYN ? i + 2 : FLYN - 1) * 6;
  for (int o = 0; o < 6; o++) {
    const double a = FLY[i0 + o], b = FLY[i1 + o], c = FLY[i2 + o], d = FLY[i3 + o];
    P6[o] = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u * u * u);
  }
  aim();
}
static void flyInit() { // arc-length table: flyLUT[k] = spline parameter at fraction k/LUTN of the total path length
  const int M = 4096; std::vector<float> len(M + 1, 0.f); double px = 0, py = 0, pz = 0;
  for (int k = 0; k <= M; k++) { flyRaw(double(k) / M * (FLYN - 1)); if (k) len[k] = float(len[k - 1] + hyp(CX - px, CY - py, CZ - pz)); px = CX; py = CY; pz = CZ; }
  for (int k = 0, j = 0; k <= LUTN; k++) { const double d = double(k) / LUTN * len[M]; while (j < M - 1 && len[j + 1] < d) j++; flyLUT[k] = float((j + (d - len[j]) / std::max((double)len[j + 1] - len[j], 1e-6)) / M * (FLYN - 1)); }
}
// camera on the scripted path at time FLT
static void flyAt() {
  double s = FLT / FLYT; s = s < 0 ? 0 : s > 1 ? 1 : s; s = s * s * (3 - 2 * s) * 0.25 + s * 0.75;
  s *= LUTN; int k = (int)std::floor(s); if (k > LUTN - 1) k = LUTN - 1;
  flyRaw(flyLUT[k] + ((double)flyLUT[k + 1] - flyLUT[k]) * (s - k));
}

static void collideProps();
// ---------------------------------------------------------------- collision field
// Distance to the rock, in 1/127 m (> 0 in rock, clamped to +-1 m), kept only in the 4x4x4-voxel bricks near the
// surface within the camera's reach. CI per brick: 0 all water, 1 all rock, n brick n-2 in CG.
static const int CO = 52, CN = 102;
static std::vector<uint16_t> CI; static std::vector<int8_t> CG;
static void buildCollision(const std::vector<float>& D) {
  CI.assign(CN * CN * NY / 4, 0); CG.clear(); int n = 0; int8_t blk[64];
  for (int bz = 0; bz < CN; bz++) for (int by = 1; by < NY / 4 - 1; by++) for (int bx = 0; bx < CN; bx++) {
    if (hyp(bx - CN / 2 + 0.5, bz - CN / 2 + 0.5) > 52) continue; // more than 156 m out: never reached
    int lo = 127, hi = -127;
    for (int z = 0; z < 4; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
      const int i = CO + bx * 4 + x + NX * (by * 4 + y + NY * (CO + bz * 4 + z));
      const double gz = (double)D[i + NX * NY] - D[i - NX * NY], gx = (double)D[i + 1] - D[i - 1], g = (double)D[i + NX] - D[i - NX], l = std::sqrt(gx * gx + g * g + gz * gz) / 1.5;
      const int q = (int)jsround(clampd(D[i] / std::max(l, 0.05), -1, 1) * 127);
      blk[x + 4 * y + 16 * z] = (int8_t)q; if (q < lo) lo = q; if (q > hi) hi = q;
    }
    if (lo == hi && lo * lo == 16129) CI[bx + CN * (by + NY / 4 * bz)] = lo > 0;
    else { CG.insert(CG.end(), blk, blk + 64); n++; CI[bx + CN * (by + NY / 4 * bz)] = uint16_t(n + 1); }
  }
}
static inline double cv(int x, int y, int z) {
  const int k = (x >> 2) + CN * ((y >> 2) + NY / 4 * (z >> 2));
  if (x < 0 || y < 0 || z < 0 || k < 0 || k >= (int)CI.size()) return -127;
  const int b = CI[k]; return b > 1 ? CG[b * 64 - 128 + (x & 3) + 4 * (y & 3) + 16 * (z & 3)] : b * 254 - 127;
}
static const double CE[21] = { 0, 0, 0, .375, 0, 0, -.375, 0, 0, 0, .375, 0, 0, -.375, 0, 0, 0, .375, 0, 0, -.375 };
static double CS[7];
// CS[j] = distance to the rock (metres, < 0 in water) at the camera + CE[3j..3j+2]
static void sd(int j) {
  const double x = (CX + CE[j * 3] - OX) / VS - CO, y = (CY + CE[j * 3 + 1] - OY) / VS, z = (CZ + CE[j * 3 + 2] - OZ) / VS - CO;
  const int ix = (int)x, iy = (int)y, iz = (int)z; const double u = x - ix, v = y - iy, a = cv(ix, iy, iz), b = cv(ix, iy + 1, iz), c = cv(ix, iy, iz + 1), d = cv(ix, iy + 1, iz + 1);
  const double p = a + (cv(ix + 1, iy, iz) - a) * u, q = b + (cv(ix + 1, iy + 1, iz) - b) * u, r = c + (cv(ix + 1, iy, iz + 1) - c) * u, s = d + (cv(ix + 1, iy + 1, iz + 1) - d) * u;
  const double e = p + (q - p) * v; CS[j] = (e + (r + (s - r) * v - e) * (z - iz)) / 127;
}
// Moves the camera by MX..MZ in steps shorter than its radius CR (so it can't pass through thin rock), pushing it
// back out after each step and dropping velocity into the rock, so it slides along.
static const double CR = 0.5;
static void collide() {
  const int n = (int)std::floor(std::sqrt(MX * MX + MY * MY + MZ * MZ) / 0.4) + 1;
  for (int i = 0; i < n; i++) {
    CX += MX / n; CY += MY / n; CZ += MZ / n;
    for (int k = 0; k < 2; k++) {
      sd(0); const double s = CS[0] + CR; if (s <= 0) break;
      for (int j = 1; j < 7; j++) sd(j);
      double gx = CS[1] - CS[2], gy = CS[3] - CS[4], gz = CS[5] - CS[6]; const double l = std::sqrt(gx * gx + gy * gy + gz * gz);
      if (l < 0.075) break; // flat: deep in rock
      gx /= l; gy /= l; gz /= l; const double vn = VX * gx + VY * gy + VZ * gz;
      CX -= gx * s; CY -= gy * s; CZ -= gz * s;
      if (vn > 0) { VX -= gx * vn; VY -= gy * vn; VZ -= gz * vn; }
    }
    if (!opt.softRocks) collideProps();
  }
}

// ---------------------------------------------------------------- solid loose rocks and whale tail
// Not in the original, where only the terrain is solid. Each loose rock and boulder counts as a ball (its mesh is a
// dented ball of about its scale), kept in a 4 m grid over XZ; the whale tail uses the shape it is built from.
static const int RG = 96; static const double RGW = 4;
struct Ball { float x, y, z, r; };
static std::vector<Ball> rockCell[RG * RG];
static double flukeP[3], flukeQ[4]; static bool hasFluke = false;
static void addRock(const float* in) {   // an instance: x y z scale ...
  const double sc = in[3]; if (sc < 0.45) return;                   // small stones stay swim-through
  const Ball b = { in[0], in[1], in[2], float(sc * 0.78) }; const double e = b.r + 0.6;
  const int x0 = std::max(0, (int)std::floor((b.x - e - OX) / RGW)), x1 = std::min(RG - 1, (int)std::floor((b.x + e - OX) / RGW)), z0 = std::max(0, (int)std::floor((b.z - e - OZ) / RGW)), z1 = std::min(RG - 1, (int)std::floor((b.z + e - OZ) / RGW));
  for (int z = z0; z <= z1; z++) for (int x = x0; x <= x1; x++) rockCell[x + RG * z].push_back(b);
}
static inline void qrotInv(const double* q, double& x, double& y, double& z) {   // rotate by the inverse of unit quaternion q
  const double qx = -q[0], qy = -q[1], qz = -q[2], qw = q[3];
  const double cx = qy * z - qz * y + qw * x, cy = qz * x - qx * z + qw * y, cz = qx * y - qy * x + qw * z;
  x += 2 * (qy * cz - qz * cy); y += 2 * (qz * cx - qx * cz); z += 2 * (qx * cy - qy * cx);
}
static inline void qrotFwd(const double* q, double& x, double& y, double& z) {
  const double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const double cx = qy * z - qz * y + qw * x, cy = qz * x - qx * z + qw * y, cz = qx * y - qy * x + qw * z;
  x += 2 * (qy * cz - qz * cy); y += 2 * (qz * cx - qx * cz); z += 2 * (qx * cy - qy * cx);
}
static void push(double gx, double gy, double gz, double s) {   // out of a surface along unit (gx, gy, gz) by s, velocity into it dropped
  CX += gx * s; CY += gy * s; CZ += gz * s;
  const double vn = VX * gx + VY * gy + VZ * gz; if (vn < 0) { VX -= gx * vn; VY -= gy * vn; VZ -= gz * vn; }
}
static void collideProps() {
  const double R = 0.42;   // the camera's radius against props, a little less than against the terrain
  const int cx = (int)std::floor((CX - OX) / RGW), cz = (int)std::floor((CZ - OZ) / RGW);
  if (cx >= 0 && cx < RG && cz >= 0 && cz < RG) for (const Ball& b : rockCell[cx + RG * cz]) {
    const double dx = CX - b.x, dy = CY - b.y, dz = CZ - b.z, rr = b.r + R, d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < rr * rr && d2 > 1e-8) { const double d = std::sqrt(d2); push(dx / d, dy / d, dz / d, rr - d); }
  }
  if (hasFluke) {
    double x = CX - flukeP[0], y = CY - flukeP[1], z = CZ - flukeP[2];
    if (x * x + y * y + z * z < 20 * 20) {
      qrotInv(flukeQ, x, y, z);
      const double d = flukeSdf(x, y, z) - R;
      if (d < 0) {
        const double e = 0.05; double gx = flukeSdf(x + e, y, z) - flukeSdf(x - e, y, z), gy = flukeSdf(x, y + e, z) - flukeSdf(x, y - e, z), gz = flukeSdf(x, y, z + e) - flukeSdf(x, y, z - e);
        const double l = std::sqrt(gx * gx + gy * gy + gz * gz);
        if (l > 1e-9) { gx /= l; gy /= l; gz /= l; qrotFwd(flukeQ, gx, gy, gz); push(gx, gy, gz, -d); }
      }
    }
  }
}

// ---------------------------------------------------------------- terrain density on the GPU
static std::vector<float> sculpt() {
  const size_t count = (size_t)NX * NY * NZ, size = count * 4;
  std::vector<float> D(count);
  if (opt.cache) { FILE* f = fopen(opt.cache, "rb"); if (f) { const size_t n = fread(D.data(), 1, size, f); fclose(f); if (n == size) return D; } }
  const GLuint p = link({ shader(GL_COMPUTE_SHADER, "", { S_NOISE, S_DENS }, "density") }, "density");
  const std::vector<float> prims = primBuffer();
  GLuint bd, bp, bu; glGenBuffers(1, &bd); glGenBuffers(1, &bp); glGenBuffers(1, &bu);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bd); glBufferData(GL_SHADER_STORAGE_BUFFER, size, nullptr, GL_DYNAMIC_READ);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bp); glBufferData(GL_SHADER_STORAGE_BUFFER, prims.size() * 4, prims.data(), GL_STATIC_DRAW);
  struct { uint32_t n[4]; float o[4]; uint32_t c[4]; } u = { { (uint32_t)NX, (uint32_t)NY, (uint32_t)NZ, 0 }, { (float)OX, (float)OY, (float)OZ, (float)VS }, { (uint32_t)NMESA, (uint32_t)NARCH, (uint32_t)NHOLE, (uint32_t)NCLEAR } };
  glBindBuffer(GL_UNIFORM_BUFFER, bu); glBufferData(GL_UNIFORM_BUFFER, sizeof u, &u, GL_DYNAMIC_DRAW);
  glUseProgram(p);
  glBindBufferBase(GL_UNIFORM_BUFFER, 0, bu); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bd); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bp);
  // in slabs of 16 z slices, so no single dispatch runs for long
  for (int z0 = 0; z0 < NZ; z0 += 16) {
    u.n[3] = z0; glBindBuffer(GL_UNIFORM_BUFFER, bu); glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof u, &u);
    glDispatchCompute(NX / 4, NY / 4, 4); glFinish();
    say("Sculpting the seabed...", 0.05f + 0.2f * (z0 + 16) / NZ);
  }
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, bd); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, size, D.data());
  glDeleteBuffers(1, &bd); glDeleteBuffers(1, &bp); glDeleteBuffers(1, &bu); glDeleteProgram(p);
  if (opt.cache) { FILE* f = fopen(opt.cache, "wb"); if (f) { fwrite(D.data(), 1, size, f); fclose(f); } }
  return D;
}

// ---------------------------------------------------------------- vertex layouts
static GLuint vao(bool solidVerts, int instStride, int nInstAttr, bool leafBytes = false) {
  GLuint v; glGenVertexArrays(1, &v); glBindVertexArray(v);
  int loc = 0;
  if (solidVerts) {
    glEnableVertexAttribArray(0); glVertexAttribFormat(0, 3, GL_FLOAT, GL_FALSE, 0); glVertexAttribBinding(0, 0);
    glEnableVertexAttribArray(1); glVertexAttribFormat(1, 4, GL_BYTE, GL_TRUE, 12); glVertexAttribBinding(1, 0);
    loc = 2;
  }
  const int ib = solidVerts ? 1 : 0;
  for (int k = 0; k < nInstAttr; k++) {
    glEnableVertexAttribArray(loc + k);
    if (leafBytes && k == nInstAttr - 1) glVertexAttribFormat(loc + k, 4, GL_UNSIGNED_BYTE, GL_TRUE, 16 * k); else glVertexAttribFormat(loc + k, 4, GL_FLOAT, GL_FALSE, 16 * k);
    glVertexAttribBinding(loc + k, ib);
  }
  if (nInstAttr) glVertexBindingDivisor(ib, 1);
  (void)instStride;
  return v;
}
static void instBuf(GLuint b, int stride, int binding) { glBindVertexBuffer(binding, b, 0, stride); }

// ---------------------------------------------------------------- render targets (rebuilt on resize)
// The scene is drawn at `pix` pixels and scaled up to the window. frame() tunes it and the draw distance scale `det`
// for 60 fps.
static double PIXMAX = 2560.0 * 1440, DETMAX = 1; static const double PIXMIN = 5e5, DETMIN = 0.4;
static int W = 0, H = 0, DW = 0, DH = 0;
static double pix = PIXMAX, det = 1, dynT = 0, dynG = 0; static int dynN = 0, dynGN = 0, dynBad = 0, dynOk = 0, dynWait = 3;
static const int NB = 6;
static GLuint tDp = 0, tRes = 0, tRay = 0, tRay2 = 0, tBl[NB] = {}, tOut = 0, rbMS = 0;
static GLuint fScene = 0, fRes = 0, fRay = 0, fRay2 = 0, fBl[NB] = {}, fOut = 0;
static int blW[NB], blH[NB];
static void targets() {
  const double s = std::min(1.0, std::sqrt(pix / ((double)DW * DH)));
  const int w = std::max(2, (int)jsround(DW * s) & ~1), h = std::max(2, (int)jsround(DH * s) & ~1);
  if (w == W && h == H) return;
  dynN = dynGN = 0; dynG = 0; dynT = -300; resGen++; // let the new size settle before measuring again
  W = w; H = h;
  if (tRes) {
    glDeleteTextures(1, &tDp); glDeleteTextures(1, &tRes); glDeleteTextures(1, &tRay); glDeleteTextures(1, &tRay2); glDeleteTextures(NB, tBl); glDeleteTextures(1, &tOut);
    if (rbMS) glDeleteRenderbuffers(1, &rbMS);
    glDeleteFramebuffers(1, &fScene); glDeleteFramebuffers(1, &fRes); glDeleteFramebuffers(1, &fRay); glDeleteFramebuffers(1, &fRay2); glDeleteFramebuffers(NB, fBl); glDeleteFramebuffers(1, &fOut);
    rbMS = 0;
  }
  tRes = tex2D(W, H, GL_RGBA16F); tRay = tex2D(W / 2, H / 2, GL_RGBA16F); tRay2 = tex2D(W / 2, H / 2, GL_RGBA16F); tOut = tex2D(W, H, GL_RGBA8);
  fRes = fbo(tRes); fRay = fbo(tRay); fRay2 = fbo(tRay2); fOut = fbo(tOut);
  for (int i = 0; i < NB; i++) { blW[i] = std::max(1, W >> (i + 1)); blH[i] = std::max(1, H >> (i + 1)); tBl[i] = tex2D(blW[i], blH[i], GL_RGBA16F); fBl[i] = fbo(tBl[i]); }
  if (AA > 1) {
    glGenTextures(1, &tDp); glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tDp); glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, AA, GL_DEPTH_COMPONENT32F, W, H, GL_TRUE);
    glGenRenderbuffers(1, &rbMS); glBindRenderbuffer(GL_RENDERBUFFER, rbMS); glRenderbufferStorageMultisample(GL_RENDERBUFFER, AA, GL_RGBA16F, W, H);
    glGenFramebuffers(1, &fScene); glBindFramebuffer(GL_FRAMEBUFFER, fScene);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbMS);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D_MULTISAMPLE, tDp, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) die("scene framebuffer incomplete");
  } else {
    // without anti-aliasing (Low) the scene goes straight into the resolve target
    tDp = tex2D(W, H, GL_DEPTH_COMPONENT32F);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    fScene = fbo(tRes, tDp);
  }
  UB[52] = (float)W; UB[53] = (float)H; UB[54] = 1.f / W; UB[55] = 1.f / H;
}
void resize(int winW, int winH) { DW = std::max(2, winW); DH = std::max(2, winH); if (opt.fixedRes) pix = (double)DW * DH; targets(); }

// ---------------------------------------------------------------- setup
static const double TANH = 0.6, NEAR = 0.1, EXPO = 0.62, RAYS = 0.54;
static void fullscreen() { glBindVertexArray(vaoNone); glDrawArrays(GL_TRIANGLES, 0, 3); }
static std::vector<int> meshIdx;   // index count per mesh
static void drawM(int mi, int count, int first) {
  const GMesh& m = meshes[mi];
  glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, meshIdx[mi], GL_UNSIGNED_INT, (const void*)((size_t)m.i0 * 4), count, m.v0, first);
}
template <class P> static Cells cellsOf(const P& p) { Cells c; c.start = p.start; c.lo = p.lo; c.hi = p.hi; c.n = p.n; return c; }

void init(const Opts& o) {
  opt = o; LV = o.level < 0 ? 0 : o.level > 2 ? 2 : o.level;
  SHADOW = LV ? 2048 : 4096; AA = LV > 1 ? 1 : 4; WATER = LV > 1 ? 256 : 512; RAYN = LV > 1 ? 12 : 34;
  if (LV > 1) pix = 41e4;
  if (opt.ultra && !LV) {
    GLint ms = 0, ts = 0; glGetIntegerv(GL_MAX_SAMPLES, &ms); glGetIntegerv(GL_MAX_TEXTURE_SIZE, &ts);
    SHADOW = ts >= 8192 ? 8192 : 4096; AA = ms >= 8 ? 8 : 4; RAYN = 64; PIXMAX = 3840.0 * 2160; pix = PIXMAX; DETMAX = 1.5; det = DETMAX;
  }
  char d[256]; snprintf(d, sizeof d, "#define LOW %d\n#define SHADOW %d\n#define WATER %d\n#define RAYN %d\n#define MSAA %d\n", LV > 1, SHADOW, WATER, RAYN, AA > 1); DEFS = d;
  fprintf(stderr, "abyssal: OpenGL %s on %s\n", (const char*)glGetString(GL_VERSION), (const char*)glGetString(GL_RENDERER));
  { GLint ma = 0, mi = 0; glGetIntegerv(GL_MAJOR_VERSION, &ma); glGetIntegerv(GL_MINOR_VERSION, &mi); if (ma * 10 + mi < 45) die("this scene needs OpenGL 4.5"); }
  if (getenv("ABYSSAL_GLDEBUG")) { glEnable(GL_DEBUG_OUTPUT); glDebugMessageCallback(onDebug, nullptr); }
  glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE);
  glDisable(GL_DITHER); glPixelStorei(GL_UNPACK_ALIGNMENT, 1); glPixelStorei(GL_PACK_ALIGNMENT, 1);

  // ---- static resources
  say("Compiling shaders...", 0.02f);
  glGenSamplers(1, &sRep); glGenSamplers(1, &sClamp); glGenSamplers(1, &sCmp);
  glSamplerParameteri(sRep, GL_TEXTURE_WRAP_S, GL_REPEAT); glSamplerParameteri(sRep, GL_TEXTURE_WRAP_T, GL_REPEAT);
  glSamplerParameteri(sRep, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glSamplerParameteri(sRep, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glSamplerParameterf(sRep, GL_TEXTURE_MAX_ANISOTROPY, LV > 1 ? 1.f : opt.ultra ? 16.f : 8.f);
  while (glGetError() != GL_NO_ERROR) {}   // anisotropic filtering may be missing: then it stays off
  for (GLuint s : { sClamp, sCmp }) {
    glSamplerParameteri(s, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glSamplerParameteri(s, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE); glSamplerParameteri(s, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  }
  glSamplerParameteri(sCmp, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE); glSamplerParameteri(sCmp, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
  tShadow = tex2D(SHADOW, SHADOW, GL_DEPTH_COMPONENT32F); tDummy = tex2D(1, 1, GL_DEPTH_COMPONENT32F);
  tWater = tex2D(WATER, WATER, GL_RGBA16F, 5); tDetail = tex2D(1024, 1024, GL_RGBA8, 11);
  glGenTextures(1, &tVol); glBindTexture(GL_TEXTURE_3D, tVol); glTexStorage3D(GL_TEXTURE_3D, 1, GL_RG8, NX / 2, NY / 2, NZ / 2);
  tMap = tex2D(512, 512, GL_RGBA8);
  fboShadow = fbo(0, tShadow); fboWater = fbo(tWater);
  glGenBuffers(1, &ubo); glBindBuffer(GL_UNIFORM_BUFFER, ubo); glBufferData(GL_UNIFORM_BUFFER, 240, nullptr, GL_DYNAMIC_DRAW);
  glGenBuffers(1, &uboS); glBindBuffer(GL_UNIFORM_BUFFER, uboS); glBufferData(GL_UNIFORM_BUFFER, 240, nullptr, GL_DYNAMIC_DRAW);
  glGenQueries(NQ, timeQ);

  pTerrain = prog("solid", "", { S_G, S_B, S_SOLID_VS }, { S_G, S_B, S_SOLID_FS });
  pSolidSh = prog("solid shadow", "", { S_G, S_B, S_SOLID_VS }, { S_EMPTYFS });
  auto leafP = [](const char* def, bool shadow) { return shadow ? prog("leaf shadow", def, { S_G, S_B, S_LEAF_COMMON, S_LEAF_VS }, { S_EMPTYFS }) : prog("leaf", def, { S_G, S_B, S_LEAF_COMMON, S_LEAF_VS }, { S_G, S_B, S_LEAF_FS }); };
  pLeaf = leafP("#define ROWS 9\n#define FAR 150\n", false); pLeaf5 = leafP("#define ROWS 5\n#define FAR 150\n", false);
  pLeafS = leafP("#define ROWS 3\n#define FAR 70\n", false); pLeafF = leafP("#define ROWS 3\n#define FAR 150\n", false);
  pLeafSh = leafP("#define ROWS 3\n#define FAR 150\n", true);
  pGl = prog("glints", "", { S_G, S_B, S_LEAF_COMMON, S_GLINT_VS }, { S_G, S_GLINT_FS });
  pFish = prog("fish", "", { S_G, S_B, S_ANIM_IO_VS, S_FISH_VS }, { S_G, S_B, S_ANIM_IO_FS, S_FISH_FS });
  pManta = prog("manta", "", { S_G, S_B, S_ANIM_IO_VS, S_MANTA_VS }, { S_G, S_B, S_ANIM_IO_FS, S_MANTA_FS });
  pSurf = prog("surface", "", { S_G, S_B, S_SURF_VS }, { S_G, S_B, S_SURF_FS });
  pBack = prog("backdrop", "", { S_G, S_B, S_BACK_VS }, { S_G, S_B, S_BACK_FS });
  pBub = prog("bubbles", "", { S_G, S_B, S_BUB_VS }, { S_G, S_B, S_BUB_FS });
  pSnow = prog("particles", "", { S_G, S_B, S_SNOW_VS }, { S_G, S_B, S_SNOW_FS });
  pWater = prog("water", "", { S_FSVS }, { S_WATER }); uWaterTm = glGetUniformLocation(pWater, "tm");
  pDown0 = prog("bloom 0", "#define BLIT 0\n", { S_FSVS }, { S_BLIT }); pDown = prog("bloom down", "#define BLIT 1\n", { S_FSVS }, { S_BLIT }); pUp = prog("bloom up", "#define BLIT 2\n", { S_FSVS }, { S_BLIT });
  pRays = prog("light shafts", "", { S_FSVS }, { S_G, S_RAYS }); pRB = prog("shaft blur", "", { S_FSVS }, { S_RBLUR }); pPost = prog("composite", "", { S_FSVS }, { S_G, S_POST });

  vaoTerrain = vao(true, 48, 3); vaoMesh = vao(true, 48, 3); vaoAnim = vao(true, 32, 2); vaoLeaf = vao(false, 36, 3, true); vaoBub = vao(false, 32, 2); vaoSnow = vao(false, 16, 1);
  glGenVertexArrays(1, &vaoNone);

  // ---- sun + shadow matrix
  double SUN[3] = { 0.27, 1, -0.24 }; { const double l = hyp(SUN[0], SUN[1], SUN[2]); for (double& c : SUN) c /= l; }
  {
    const double* L = SUN; double lr[3] = { L[1], -L[0], 0 }; const double ll = hyp(lr[0], lr[1], lr[2]); lr[0] /= ll; lr[1] /= ll;
    const double lu[3] = { L[1] * lr[2] - L[2] * lr[1], L[2] * lr[0] - L[0] * lr[2], L[0] * lr[1] - L[1] * lr[0] };
    const double R = 225, d0 = -175, d1 = 125; float* m = UBS;
    memset(UB, 0, sizeof UB); memset(UBS, 0, sizeof UBS);
    m[0] = float(lr[0] / R); m[4] = float(lr[1] / R); m[8] = float(lr[2] / R); m[12] = 0;
    m[1] = float(lu[0] / R); m[5] = float(lu[1] / R); m[9] = float(lu[2] / R); m[13] = 0;
    m[2] = float(-L[0] / (d1 - d0)); m[6] = float(-L[1] / (d1 - d0)); m[10] = float(-L[2] / (d1 - d0)); m[14] = float(d1 / (d1 - d0));
    m[3] = 0; m[7] = 0; m[11] = 0; m[15] = 1;
    for (int i = 0; i < 16; i++) { UBS[16 + i] = m[i]; UB[16 + i] = m[i]; }
    for (int i = 0; i < 3; i++) { UB[48 + i] = UBS[48 + i] = float(SUN[i]); }
    UBS[32] = 0; UBS[33] = -20; UBS[34] = 0; UBS[35] = 0; UBS[58] = 1;
    glBindBuffer(GL_UNIFORM_BUFFER, uboS); glBufferSubData(GL_UNIFORM_BUFFER, 0, 240, UBS);
  }

  // ---- world generation
  say("Sculpting the seabed...", 0.05f);
  std::vector<float> D = sculpt();
  removeSpecks(D);
  buildCollision(D);
  say("Carving canyons...", 0.32f);
  Terrain T = buildTerrain(D);
  flyInit();
  std::vector<V3> flyPts;
  for (int k = 0; k <= 600; k++) { FLT = k * 0.1; flyAt(); flyPts.push_back({ CX, CY, CZ }); }   // t = 0, 0.1, ... 60
  for (const auto& p : POSES) flyPts.push_back({ p[0], -40, p[2] });
  FLT = 0;
  say("Growing kelp...", 0.4f);
  World Wd = makeWorld(D, T, flyPts, POSES);
  for (int i = 0; i < 6; i++) POSES[i][1] += Wd.poseY[i];
  std::vector<float>().swap(D);

  say("Building set pieces...", 0.8f);
  meshes = buildMeshes();
  {
    int nV = 0, nI = 0; for (const auto& m : meshes) { nV += m.nv; nI += (int)m.ib.size(); }
    std::vector<uint8_t> allV((size_t)nV * 16); std::vector<uint32_t> allI(nI);
    for (auto& m : meshes) { memcpy(&allV[(size_t)m.v0 * 16], m.vb.data(), m.vb.size()); memcpy(&allI[m.i0], m.ib.data(), m.ib.size() * 4); meshIdx.push_back((int)m.ib.size()); std::vector<uint8_t>().swap(m.vb); std::vector<uint32_t>().swap(m.ib); }
    vbMesh = buf(allV); ibMesh = buf(allI, GL_ELEMENT_ARRAY_BUFFER);
  }
  vbTerrain = buf(T.vb); ibTerrain = buf(T.ib, GL_ELEMENT_ARRAY_BUFFER); nTerrainIdx = (int)T.ib.size();
  nSolid = (int)Wd.solids.size() / 12;
  { std::vector<float> sdata = Wd.solids; const float idt[12] = { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0 }; sdata.insert(sdata.end(), idt, idt + 12); ibSolids = buf(sdata); }
  for (int i = 0; i < NCHUNK; i++) { ibChunk[i] = buf(Wd.chunks[i].data); cChunk[i] = cellsOf(Wd.chunks[i]); }
  for (int i = 0; i < 6; i++) { ibProp[i] = buf(Wd.props[i].data); cProp[i] = cellsOf(Wd.props[i]); }
  ibBig = buf(Wd.big.buf); ibBigF = buf(Wd.bigF.buf); ibSmall = buf(Wd.small.buf);
  cBig = cellsOf(Wd.big); cBigF = cellsOf(Wd.bigF); cSmall = cellsOf(Wd.small);
  cTerrain.start = T.start; cTerrain.lo = T.lo; cTerrain.hi = T.hi;
  if (!opt.softRocks) {
    for (int m = 0; m < 4; m++) for (int k = 0; k < Wd.ranges[m][1]; k++) addRock(&Wd.solids[(size_t)(Wd.ranges[m][0] + k) * 12]);
    for (int i = 0; i < 6; i++) for (size_t k = 0; k + 11 < Wd.chunks[i].data.size(); k += 12) addRock(&Wd.chunks[i].data[k]);
    if (Wd.ranges[10][1]) { const float* f = &Wd.solids[(size_t)Wd.ranges[10][0] * 12]; for (int k = 0; k < 3; k++) flukeP[k] = f[k]; for (int k = 0; k < 4; k++) flukeQ[k] = f[4 + k]; hasFluke = true; }
  }
  ibFish = buf(Wd.fish); ibManta = buf(Wd.mantas); ibBubbles = buf(Wd.bubbles); ibSnowB = buf(Wd.snow); ibGl = buf(Wd.glints);
  nGl = (int)Wd.glints.size() / 8; nFish = (int)Wd.fish.size() / 8; nManta = (int)Wd.mantas.size() / 8; nBub = (int)Wd.bubbles.size() / 8; nSnow = (int)Wd.snow.size() / 4;
  memcpy(ranges, Wd.ranges, sizeof ranges);
  glBindTexture(GL_TEXTURE_3D, tVol); glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, NX / 2, NY / 2, NZ / 2, GL_RG, GL_UNSIGNED_BYTE, Wd.volD.data());
  glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glBindTexture(GL_TEXTURE_2D, tMap); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 512, 512, GL_RGBA, GL_UNSIGNED_BYTE, Wd.gm.data());
  fprintf(stderr, "abyssal: terrain %d verts, %d leaves (+%d small), %d glints, %d solids, %d bubbles\n", T.nv, Wd.big.n, Wd.small.n, nGl, nSolid, nBub);

  // element buffers belong to the vertex array objects
  glBindVertexArray(vaoTerrain); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibTerrain); instBuf(vbTerrain, 16, 0); instBuf(ibSolids, 48, 1);
  glBindVertexArray(vaoMesh); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibMesh); instBuf(vbMesh, 16, 0); instBuf(ibSolids, 48, 1);
  glBindVertexArray(vaoAnim); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibMesh); instBuf(vbMesh, 16, 0);
  glBindVertexArray(0);

  // ---- one-time bakes: detail texture, shadow map
  say("Letting the light in...", 0.9f);
  glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND); glDisable(GL_CULL_FACE);
  {
    const GLuint p = prog("rock detail", "", { S_FSVS }, { S_NOISE, S_DETAIL }), f = fbo(tDetail);
    glViewport(0, 0, 1024, 1024); glUseProgram(p); fullscreen();
    glBindTexture(GL_TEXTURE_2D, tDetail); glGenerateMipmap(GL_TEXTURE_2D);
    glDeleteFramebuffers(1, &f); glDeleteProgram(p);
  }
  glBindFramebuffer(GL_FRAMEBUFFER, fboShadow); glViewport(0, 0, SHADOW, SHADOW);
  glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDepthMask(GL_TRUE); glClearDepth(1); glClear(GL_DEPTH_BUFFER_BIT);
  glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(1.5f, 2.f);
  glBindBufferBase(GL_UNIFORM_BUFFER, 0, uboS);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tDummy); glBindSampler(0, sCmp);
  glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, tMap); glBindSampler(4, sClamp);
  glUseProgram(pSolidSh);
  glEnable(GL_CULL_FACE); glCullFace(GL_FRONT);
  glBindVertexArray(vaoTerrain); glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, nTerrainIdx, GL_UNSIGNED_INT, nullptr, 1, 0, nSolid);
  glDisable(GL_CULL_FACE);
  glBindVertexArray(vaoMesh); instBuf(ibSolids, 48, 1);
  for (int i = 0; i < 12; i++) if (ranges[i][1]) drawM(i, ranges[i][1], ranges[i][0]);
  // small rocks, sponges and corals (~35M triangles) only on High
  if (!LV && !opt.lightShadow) {
    for (int i = 0; i < NCHUNK; i++) if (cChunk[i].n) { instBuf(ibChunk[i], 48, 1); drawM(14 + i, cChunk[i].n, 0); }
    for (int i = 0; i < 6; i++) if (cProp[i].n) { instBuf(ibProp[i], 48, 1); drawM(4 + i, cProp[i].n, 0); }
  }
  glUseProgram(pLeafSh); glBindVertexArray(vaoLeaf); instBuf(ibBig, 36, 0); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 6, cBig.n);
  glDisable(GL_POLYGON_OFFSET_FILL);
  glFinish();

  pose(0);
  say("Ready", 1.f);
}

// ---------------------------------------------------------------- frame
static uint8_t rowOrd[CELLS];
// Draws the cells of a cell-sorted buffer that are in view and within [minD, maxD) (scaled by `det`, but not for the
// terrain) as merged runs, nearest rows first. mode: -2 terrain, -1 leaf strips of `verts` vertices, else a mesh id.
static void drawCells(const Cells& C, double mar, int mode, int verts, double minD, double maxD) {
  const double ds = mode == -2 ? 1 : det * det;
  const double tx = TANH * W / H, hw = CELLW * 0.5, ex = hw + mar, min2 = minD * minD * ds, max2 = maxD * maxD * ds;
  for (int k = 0; k < CELLS; k++) {
    const int rw = rowOrd[k], row = rw * CELLS; const double pz = OZ + (rw + 0.5) * CELLW - CZ, hz = std::max(std::fabs(pz) - hw, 0.0);
    int run = -1;
    for (int x = 0; x <= CELLS; x++) {
      const int c = row + x; bool v = false;
      if (x < CELLS) {
        const double l = C.lo[c], h = C.hi[c];
        if (l <= h) {
          const double px = OX + (x + 0.5) * CELLW - CX, py = (l + h) * 0.5 - CY, ey = (h - l) * 0.5 + mar, hx = std::max(std::fabs(px) - hw, 0.0), h2 = hx * hx + hz * hz;
          if (h2 < max2 && h2 >= min2) {
            const double lim = px * FX + py * FY + pz * FZ + ex * std::fabs(FX) + ey * std::fabs(FY) + ex * std::fabs(FZ);
            if (lim >= 0 && std::fabs(px * RX + pz * RZ) - ex * (std::fabs(RX) + std::fabs(RZ)) <= lim * tx) v = std::fabs(px * UXv + py * UYv + pz * UZv) - ex * (std::fabs(UXv) + std::fabs(UZv)) - ey * std::fabs(UYv) <= lim * TANH;
          }
        }
      }
      if (v) { if (run < 0) run = c; } else if (run >= 0) {
        const int a = C.start[run], n = (int)C.start[c] - a;
        if (n > 0) {
          if (mode == -2) glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, n * 6, GL_UNSIGNED_INT, (const void*)((size_t)a * 6 * 4), 1, 0, nSolid);
          else if (mode == -1) glDrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, verts, n, a);
          else drawM(mode, n, a);
        }
        run = -1;
      }
    }
  }
}
static void bindTex(int unit, GLenum target, GLuint t, GLuint sampler) { glActiveTexture(GL_TEXTURE0 + unit); glBindTexture(target, t); glBindSampler(unit, sampler); }

static void render() {
  // camera basis (right vector is horizontal)
  const double cx = CX, cy = CY, cz = CZ;
  const double cp = std::cos(PIT), fy = std::sin(PIT), rx = std::cos(YAW), rz = std::sin(YAW), fx = cp * rz, fz = -cp * rx;
  const double ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;
  FX = fx; FY = fy; FZ = fz; RX = rx; RZ = rz; UXv = ux; UYv = uy; UZv = uz;
  const double asp = (double)W / H, sx = 1 / (TANH * asp), sy = 1 / TANH; float* m = UB;
  m[0] = float(rx * sx); m[4] = 0; m[8] = float(rz * sx); m[12] = float(-(rx * cx + rz * cz) * sx);
  m[1] = float(ux * sy); m[5] = float(uy * sy); m[9] = float(uz * sy); m[13] = float(-(ux * cx + uy * cy + uz * cz) * sy);
  m[2] = 0; m[6] = 0; m[10] = 0; m[14] = float(NEAR);
  m[3] = float(fx); m[7] = float(fy); m[11] = float(fz); m[15] = float(-(fx * cx + fy * cy + fz * cz));
  m[32] = float(cx); m[33] = float(cy); m[34] = float(cz); m[35] = float(TIME);
  m[36] = float(rx); m[37] = 0; m[38] = float(rz); m[39] = float(TANH * asp);
  m[40] = float(ux); m[41] = float(uy); m[42] = float(uz); m[43] = float(TANH);
  m[44] = float(fx); m[45] = float(fy); m[46] = float(fz); m[47] = float(NEAR);
  const double zx = cx - PURPLE[0], zz = cz - PURPLE[1]; double zt = (44 - std::sqrt(zx * zx + zz * zz)) / 18; zt = zt < 0 ? 0 : zt > 1 ? 1 : zt;
  m[51] = float(zt * zt * (3 - 2 * zt));
  double ek = (-cy - 8) / 26; ek = ek < 0 ? 0 : ek > 1 ? 1 : ek;
  m[56] = float(EXPO * (0.6 + 0.4 * ek)); m[57] = float(RAYS); m[58] = float(det); m[59] = opt.sun ? 1.f : 0.f;
  glBindBuffer(GL_UNIFORM_BUFFER, ubo); glBufferSubData(GL_UNIFORM_BUFFER, 0, 240, UB);
  glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

  { int cr = (int)std::floor((cz - OZ) / CELLW); cr = cr < 0 ? 0 : cr > CELLS - 1 ? CELLS - 1 : cr; int n = 0; rowOrd[n++] = (uint8_t)cr; for (int d = 1; d < CELLS; d++) { if (cr - d >= 0) rowOrd[n++] = uint8_t(cr - d); if (cr + d < CELLS) rowOrd[n++] = uint8_t(cr + d); } }

  // GPU time of the previous frame, where it is ready
  // GPU times of earlier frames that are ready (queries finish in order, so stop at the first one that is not)
  while (qCount > 0) {
    GLint ok = 0; glGetQueryObjectiv(timeQ[qHead], GL_QUERY_RESULT_AVAILABLE, &ok); if (!ok) break;
    GLuint64 ns = 0; glGetQueryObjectui64v(timeQ[qHead], GL_QUERY_RESULT, &ns);
    const double ms = ns / 1e6; const bool cur = qGen[qHead] == resGen, bf = qBench[qHead];
    qHead = (qHead + 1) % NQ; qCount--;
    if (ms > 0 && ms < 1e3) {
      GPUMS = ms;
      if (cur && dynT > 0) { dynG += ms; dynGN++; }
      if (bf && bench) logGpu.push_back((float)ms);
    }
  }
  qOn = qCount < NQ;   // all slots busy (GPU far behind): this frame goes untimed rather than reusing a busy query
  if (qOn) { const int q = (qHead + qCount) % NQ; qGen[q] = resGen; qBench[q] = isFlying && bench; glBeginQuery(GL_TIME_ELAPSED, timeQ[q]); }

  glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE); glDepthMask(GL_TRUE);
  // animated water texture + mips
  glBindFramebuffer(GL_FRAMEBUFFER, fboWater); glViewport(0, 0, WATER, WATER);
  glUseProgram(pWater); glUniform4f(uWaterTm, (float)TIME, 0, 0, 0); fullscreen();
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, tWater); glGenerateMipmap(GL_TEXTURE_2D);

  // scene
  bindTex(0, GL_TEXTURE_2D, tShadow, sCmp); bindTex(1, GL_TEXTURE_2D, tWater, sRep); bindTex(2, GL_TEXTURE_2D, tDetail, sRep); bindTex(3, GL_TEXTURE_3D, tVol, sClamp); bindTex(4, GL_TEXTURE_2D, tMap, sClamp);
  glBindFramebuffer(GL_FRAMEBUFFER, fScene); glViewport(0, 0, W, H);
  glClearColor(0, 0, 0, 1); glClearDepth(0); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_DEPTH_TEST); glDepthFunc(GL_GREATER);
  glUseProgram(pTerrain);
  glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
  glBindVertexArray(vaoTerrain); drawCells(cTerrain, 1.5, -2, 0, 0, 240);
  glDisable(GL_CULL_FACE);
  glBindVertexArray(vaoMesh); instBuf(ibSolids, 48, 1);
  for (int i = 0; i < 12; i++) if (ranges[i][1]) drawM(i, ranges[i][1], ranges[i][0]);
  for (int i = 0; i < NCHUNK; i++) {
    const bool big = i > 2 && i < 6; instBuf(ibChunk[i], 48, 1);
    drawCells(cChunk[i], 3, 14 + i, 0, 0, i > 5 ? 30 : big ? 40 : 96);
    if (big) drawCells(cChunk[i], 3, 20 + i, 0, 40, 150);
  }
  for (int i = 0; i < 6; i++) {
    const bool lod = i == 3 || i == 4; instBuf(ibProp[i], 48, 1);
    drawCells(cProp[i], 3, 4 + i, 0, 0, lod ? 6 : 110);
    if (lod) drawCells(cProp[i], 3, 18 + i, 0, 6, 110);
  }
  glBindVertexArray(vaoAnim);
  glUseProgram(pManta); instBuf(ibManta, 32, 1); drawM(12, nManta, 0);
  glUseProgram(pFish); instBuf(ibFish, 32, 1); drawM(13, nFish, 0);
  // kelp and plants: 9-row blades up close, 5 rows mid-range, a decimated set far away
  glBindVertexArray(vaoLeaf);
  glUseProgram(pLeaf); instBuf(ibBig, 36, 0); drawCells(cBig, 5, -1, 18, 0, 24);
  glUseProgram(pLeaf5); drawCells(cBig, 5, -1, 10, 24, 58);
  glUseProgram(pLeafF); instBuf(ibBigF, 36, 0); drawCells(cBigF, 5, -1, 6, 58, 150);
  glUseProgram(pLeafS); instBuf(ibSmall, 36, 0); drawCells(cSmall, 1.5, -1, 6, 0, 70);
  glBindVertexArray(vaoNone);
  glUseProgram(pSurf); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  glUseProgram(pBack); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  glEnable(GL_BLEND); glDepthMask(GL_FALSE);
  glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
  glBindVertexArray(vaoBub); glUseProgram(pBub); instBuf(ibBubbles, 32, 0); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, nBub);
  glBlendFunc(GL_ONE, GL_ONE);
  glUseProgram(pGl); instBuf(ibGl, 32, 0); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, nGl);
  glBindVertexArray(vaoSnow); glUseProgram(pSnow); instBuf(ibSnowB, 16, 0); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, nSnow);
  glDisable(GL_BLEND); glDepthMask(GL_TRUE); glDisable(GL_DEPTH_TEST);
  if (AA > 1) { glBindFramebuffer(GL_READ_FRAMEBUFFER, fScene); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fRes); glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST); }

  // light shafts
  bindTex(5, AA > 1 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D, tDp, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, fRay); glViewport(0, 0, W / 2, H / 2); glUseProgram(pRays); fullscreen();
  bindTex(7, GL_TEXTURE_2D, tRay, sClamp);
  glBindFramebuffer(GL_FRAMEBUFFER, fRay2); glUseProgram(pRB); fullscreen();
  // bloom: down res -> b0 -> ... -> b5 ; up: b5 -> b4 (additive) ... -> b0
  for (int i = 0; i < NB; i++) { bindTex(9, GL_TEXTURE_2D, i ? tBl[i - 1] : tRes, sClamp); glBindFramebuffer(GL_FRAMEBUFFER, fBl[i]); glViewport(0, 0, blW[i], blH[i]); glUseProgram(i ? pDown : pDown0); fullscreen(); }
  glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE); glUseProgram(pUp);
  for (int i = NB - 1; i > 0; i--) { bindTex(9, GL_TEXTURE_2D, tBl[i], sClamp); glBindFramebuffer(GL_FRAMEBUFFER, fBl[i - 1]); glViewport(0, 0, blW[i - 1], blH[i - 1]); fullscreen(); }
  glDisable(GL_BLEND);
  // composite
  bindTex(6, GL_TEXTURE_2D, tRes, sClamp); bindTex(7, GL_TEXTURE_2D, tRay2, sClamp); bindTex(8, GL_TEXTURE_2D, tBl[0], sClamp);
  glBindFramebuffer(GL_FRAMEBUFFER, fOut); glViewport(0, 0, W, H); glUseProgram(pPost); fullscreen();
  bindTex(9, GL_TEXTURE_2D, 0, 0);
  if (qOn) { glEndQuery(GL_TIME_ELAPSED); qCount++; }
}

void present(unsigned target) {
  glBindFramebuffer(GL_READ_FRAMEBUFFER, fOut); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target);
  // the app's rows run top to bottom, the window's bottom to top
  glBlitFramebuffer(0, 0, W, H, 0, DH, DW, 0, GL_COLOR_BUFFER_BIT, GL_LINEAR);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
void readPixels(std::vector<uint8_t>& rgba, int& w, int& h) {
  w = W; h = H; rgba.resize((size_t)W * H * 4);
  glBindFramebuffer(GL_READ_FRAMEBUFFER, fOut); glReadBuffer(GL_COLOR_ATTACHMENT0); glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ---------------------------------------------------------------- scripted flight + benchmark (dev.js)
static void flyStop() { isFlying = bench = false; dynT = 0; }
static void report() {
  auto st = [](std::vector<float> a, const char* name) {
    if (a.empty()) { printf("%s  (no data)\n", name); return; }
    std::sort(a.begin(), a.end()); double sum = 0; for (float v : a) sum += v;
    printf("%s  avg %.2f  p99 %.2f  max %.2f ms\n", name, sum / a.size(), a[std::min(a.size() - 1, (size_t)(a.size() * 0.99))], a.back());
  };
  printf("Fly-through %dx%d, %zu frames (%zu GPU readings)\n", W, H, logFrame.size(), logGpu.size()); st(logFrame, "frame"); st(logGpu, "GPU  "); fflush(stdout);
}
void fly(bool b) {
  if (isFlying) { flyStop(); return; }
  isFlying = true; bench = b; FLT = 0; logFrame.clear(); logGpu.clear();
  if (bench) dynT = -1e300; // a benchmark holds the resolution
}
bool flying() { return isFlying; }
bool toggleSun() { opt.sun = !opt.sun; return opt.sun; }

static double lkx = 0, lky = 0, l2x = 0, l2y = 0;
void frame(double dtr, const Input& in, bool menu) {
  double dt = dtr / 1000; if (dt > 0.1) dt = 0.1;
  // Dynamic resolution for 60 fps: every second (0.4 s behind the menu) scale the load by k
  if (!opt.fixedRes && dtr < 1e3 && (dynT += dtr) > 0 && (dynN++, dynT > (menu ? 400 : 1000))) {
    const double a = dynT / dynN, g = dynGN ? dynG / dynGN : 0; double k = 1;
    // with GPU timing: keep it between 9.8 and 13.6 ms
    if (g > 0) { if (g > 13.6 || g < 9.8) k = 11.7 / g; }
    // without: slow for two periods in a row means fewer pixels, and twice as long before trying to go back up
    else if (a > 17.6) { dynOk = 0; if (++dynBad > 1) { k = 15 / a; dynBad = 0; dynWait = std::min(dynWait * 2, 60); } }
    // at the display's rate there is no telling if there is room, so try a little more now and then
    else { dynBad = 0; if (a < 12.5) k = 15 / a; else if (++dynOk > dynWait) { k = 1.17; dynOk = 0; } }
    k = k < 0.5 ? 0.5 : k > 1.7 ? 1.7 : k; const double top = std::min(PIXMAX, (double)DW * DH), mid = std::max(top / 2, PIXMIN);
    // too slow: pixels down to `mid` first, then draw distance, then the remaining pixels; faster goes back the same way
    if (k < 1 ? pix > mid || det <= DETMIN : pix < mid || det >= DETMAX) {
      const double end = k < 1 ? (det > DETMIN ? mid : PIXMIN) : det < DETMAX ? mid : top;
      pix *= k; if (k < 1 ? pix < end : pix > end) pix = end;
    } else { det *= std::sqrt(k); det = det < DETMIN ? DETMIN : det > DETMAX ? DETMAX : det; }
    dynN = dynGN = 0; dynT = dynG = 0; targets();
  }
  TIME += dt;
  if (isFlying) {
    FLT += std::min(dtr / 1000, 0.1); flyAt();
    if (bench) logFrame.push_back((float)dtr);
    if (FLT >= FLYT) { if (bench) report(); flyStop(); }
    VX = VY = VZ = 0; lkx = lky = l2x = l2y = 0;
  } else {
    // mouse look through two cascaded low-pass stages
    const double kq = 1 - std::exp(-dt * 30); lkx += in.mdx * 0.0022; lky += in.mdy * 0.0022;
    const double ax = lkx * kq, ay = lky * kq; lkx -= ax; lky -= ay; l2x += ax; l2y += ay;
    const double dyw = l2x * kq, dpt = l2y * kq; l2x -= dyw; l2y -= dpt;
    const double yaw = YAW + dyw; double pitch = PIT - dpt; pitch = pitch < -1.55 ? -1.55 : pitch > 1.55 ? 1.55 : pitch;
    const double sp = in.fast ? 26 : 7, k = 1 - std::exp(-dt * 4.5), mf = (menu ? 0 : (in.fwd ? 1 : 0) - (in.back ? 1 : 0)), mr = menu ? 0 : (in.right ? 1 : 0) - (in.left ? 1 : 0), mu = menu ? 0 : (in.up ? 1 : 0) - (in.down ? 1 : 0);
    const double cpv = std::cos(pitch), sy = std::sin(yaw), cw = std::cos(yaw);
    const double vx = VX + ((sy * cpv * mf + cw * mr) * sp - VX) * k, vy = VY + ((std::sin(pitch) * mf + mu) * sp - VY) * k, vz = VZ + ((-cw * cpv * mf + sy * mr) * sp - VZ) * k;
    double x = CX + vx * dt, y = CY + vy * dt, z = CZ + vz * dt;
    const double rad = std::sqrt(x * x + z * z); if (rad > 150) { x *= 150 / rad; z *= 150 / rad; }
    y = y < -52 ? -52 : y > -1.2 ? -1.2 : y;
    YAW = yaw; PIT = pitch; VX = vx; VY = vy; VZ = vz; MX = x - CX; MY = y - CY; MZ = z - CZ;
    collide();
  }
  render();
}
void pose(int i) { if (i < 0 || i > 5) return; if (isFlying) flyStop(); for (int k = 0; k < 6; k++) P6[k] = POSES[i][k]; aim(); VX = VY = VZ = 0; }
void setCamera(double x, double y, double z, double tx, double ty, double tz) { P6[0] = x; P6[1] = y; P6[2] = z; P6[3] = tx; P6[4] = ty; P6[5] = tz; aim(); VX = VY = VZ = 0; }
void setTime(double t) { TIME = t; }
void camera(double& x, double& y, double& z) { x = CX; y = CY; z = CZ; }
Stats stats() { Stats s; s.gpuMs = GPUMS; s.w = W; s.h = H; s.winW = DW; s.winH = DH; s.det = det; return s; }

} // namespace app
