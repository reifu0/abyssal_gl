// Abyssal Garden, OpenGL port: the scene, independent of how the window and the GL context are made
#pragma once
#include <vector>
#include <cstdint>

namespace app {

struct Opts {
  int level = 0;                 // 0 High, 1 Medium, 2 Low
  bool ultra = false;            // extra, beyond the original's High: 8192 shadow map, 8x anti-aliasing, smoother light
                                 // shafts, plants and rocks drawn 1.5x as far, up to 4K
  bool softRocks = false;        // loose rocks, boulders and the whale tail can be swum through, as in the original
  const char* cache = nullptr;   // file to keep the sculpted seabed in between runs (skips the compute step)
  bool fixedRes = false;         // no automatic resolution / draw distance tuning
  bool sun = false;              // extra, not in the original: sharper sun and glitter through the surface, finer ripples
  bool lightShadow = false;      // bake shadows without the small rocks, sponges and corals (as Medium / Low do)
  void (*say)(const char* stage, float done) = nullptr;   // loading progress
};
struct Input {
  bool fwd = false, back = false, left = false, right = false, up = false, down = false, fast = false;
  double mdx = 0, mdy = 0;       // mouse movement since the last frame, pixels
};
struct Stats { double gpuMs = 0; int w = 0, h = 0, winW = 0, winH = 0; double det = 1; };

// needs a current OpenGL 4.5 core context
void init(const Opts& o);
void resize(int winW, int winH);                        // size of the window in pixels
void frame(double dtMs, const Input& in, bool menu);    // move the camera, draw one frame into the app's own target
void present(unsigned fbo);                             // copy that frame to `fbo` (0 = the window), scaled to the window
void readPixels(std::vector<uint8_t>& rgba, int& w, int& h);   // the last frame, top row first
void pose(int i);                                       // jump to viewpoint 0-5
void setTime(double t);
void setCamera(double x, double y, double z, double tx, double ty, double tz);
void fly(bool bench);                                   // start / stop the scripted 60 s flight (bench: timed, fixed resolution)
bool flying();
bool toggleSun();                                       // switch the sun extra, returns the new state
Stats stats();
void camera(double& x, double& y, double& z);                // where the camera is

}
