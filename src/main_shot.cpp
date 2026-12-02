// Abyssal Garden, OpenGL port: renders still frames to PNG files without a window (EGL, any OpenGL 4.5 driver,
// Mesa's software renderer included). For checking the picture on machines without a display or GPU.
//   abyssal-shot [--level 0|1|2] [--size WxH] [--pose 1-6 | --cam x,y,z,tx,ty,tz] [--time s] [--out prefix]
//                [--cache file] [--light-shadow] [--sun]
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <zlib.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include "app.hpp"

static void png(const char* path, const std::vector<uint8_t>& rgba, int w, int h) {
  std::vector<uint8_t> raw((size_t)(w * 3 + 1) * h);
  for (int y = 0; y < h; y++) { uint8_t* r = &raw[(size_t)y * (w * 3 + 1)]; *r++ = 0; for (int x = 0; x < w; x++) { const uint8_t* p = &rgba[((size_t)y * w + x) * 4]; *r++ = p[0]; *r++ = p[1]; *r++ = p[2]; } }
  uLongf zn = compressBound(raw.size()); std::vector<uint8_t> z(zn); compress2(z.data(), &zn, raw.data(), raw.size(), 6);
  FILE* f = fopen(path, "wb"); if (!f) { perror(path); return; }
  auto be = [](uint8_t* b, uint32_t v) { b[0] = v >> 24; b[1] = v >> 16; b[2] = v >> 8; b[3] = v; };
  auto chunk = [&](const char* type, const uint8_t* d, uint32_t n) { uint8_t b[4]; be(b, n); fwrite(b, 1, 4, f); fwrite(type, 1, 4, f); if (n) fwrite(d, 1, n, f); uLong c = crc32(0, (const Bytef*)type, 4); if (n) c = crc32(c, d, n); be(b, (uint32_t)c); fwrite(b, 1, 4, f); };
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  uint8_t ih[13]; be(ih, w); be(ih + 4, h); ih[8] = 8; ih[9] = 2; ih[10] = ih[11] = ih[12] = 0;
  chunk("IHDR", ih, 13); chunk("IDAT", z.data(), (uint32_t)zn); chunk("IEND", nullptr, 0); fclose(f);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double t0;
static void say(const char* m, float to) { fprintf(stderr, "[%6.1fs] %3.0f%%  %s\n", now() - t0, to * 100, m); }

int main(int argc, char** argv) {
  app::Opts o; o.fixedRes = true; o.say = say;
  int w = 1280, h = 720, pose = 0; double time = 20, cam[6]; bool hasCam = false; std::string out = "shot";
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i]; const char* v = i + 1 < argc ? argv[i + 1] : "";
    if (a == "--level") { o.level = atoi(v); i++; } else if (a == "--size") { sscanf(v, "%dx%d", &w, &h); i++; } else if (a == "--pose") { pose = atoi(v); i++; }
    else if (a == "--time") { time = atof(v); i++; } else if (a == "--out") { out = v; i++; } else if (a == "--cache") { o.cache = argv[++i]; }
    else if (a == "--cam") { hasCam = sscanf(v, "%lf,%lf,%lf,%lf,%lf,%lf", cam, cam + 1, cam + 2, cam + 3, cam + 4, cam + 5) == 6; i++; }
    else if (a == "--light-shadow") o.lightShadow = true; else if (a == "--sun") o.sun = true; else if (a == "--ultra") o.ultra = true;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  t0 = now();
  PFNEGLGETPLATFORMDISPLAYEXTPROC gpd = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
  EGLDisplay d = gpd ? gpd(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr) : eglGetDisplay(EGL_DEFAULT_DISPLAY);
  EGLint ma, mi; if (!eglInitialize(d, &ma, &mi)) { fprintf(stderr, "EGL init failed\n"); return 1; }
  eglBindAPI(EGL_OPENGL_API);
  const EGLint ca[] = { EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5, EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE };
  EGLContext c = eglCreateContext(d, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ca);
  if (!c || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) { fprintf(stderr, "no OpenGL 4.5 context\n"); return 1; }
  app::init(o); app::resize(w, h);
  std::vector<uint8_t> px; int pw, ph; app::Input in;
  for (int p = (pose ? pose - 1 : 0); p < (pose ? pose : 6); p++) {
    if (hasCam) app::setCamera(cam[0], cam[1], cam[2], cam[3], cam[4], cam[5]); else app::pose(p);
    app::setTime(time); const double t1 = now(); app::frame(0, in, false); app::readPixels(px, pw, ph);
    const std::string f = hasCam ? out + ".png" : out + "-" + std::to_string(p + 1) + ".png";
    png(f.c_str(), px, pw, ph); fprintf(stderr, "[%6.1fs] wrote %s (%dx%d, frame %.1f s)\n", now() - t0, f.c_str(), pw, ph, now() - t1);
    if (hasCam) break;
  }
  return 0;
}
