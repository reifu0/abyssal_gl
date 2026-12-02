// ============================================================================
// Abyssal Garden, OpenGL port: the window, input and sound output (SDL2)
//   abyssal [--low | --medium | --high] [--fullscreen] [--window WxH] [--no-sound] [--no-vsync] [--cache file]
// Click the window to dive (the mouse is captured), Esc to release it; Esc again or closing the window quits.
// ============================================================================
#include <SDL.h>
#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "app.hpp"
#include "audio.hpp"

static SDL_Window* win = nullptr;
static audio::Synth synth;
static SDL_AudioDeviceID adev = 0;
static void onAudio(void*, Uint8* stream, int len) { synth.render((float*)stream, len / 8); }

// while the world is built: the stage in the title, and a bar across the bottom of the window
static void say(const char* stage, float done) {
  int w, h; SDL_GL_GetDrawableSize(win, &w, &h);
  const std::string t = std::string("Abyssal Garden  -  ") + stage; SDL_SetWindowTitle(win, t.c_str());
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glDisable(GL_SCISSOR_TEST); glClearColor(0.012f, 0.075f, 0.11f, 1); glClear(GL_COLOR_BUFFER_BIT);
  glEnable(GL_SCISSOR_TEST); glScissor(w / 4, h / 2 - 3, int(w / 2 * done), 6); glClearColor(0.5f, 0.92f, 1.f, 1); glClear(GL_COLOR_BUFFER_BIT); glDisable(GL_SCISSOR_TEST);
  SDL_GL_SwapWindow(win);
  SDL_Event e; while (SDL_PollEvent(&e)) if (e.type == SDL_QUIT) exit(0);
}

int main(int argc, char** argv) {
  app::Opts o; o.say = say;
  bool fullscreen = false, sound = true, vsync = true; int ww = 1600, wh = 900, frames = 0;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--low") o.level = 2; else if (a == "--medium") o.level = 1; else if (a == "--high") o.level = 0; else if (a == "--ultra") { o.level = 0; o.ultra = true; } else if (a == "--soft-rocks") o.softRocks = true;
    else if (a == "--fullscreen") fullscreen = true; else if (a == "--no-sound") sound = false; else if (a == "--no-vsync") vsync = false; else if (a == "--sun") o.sun = true;
    else if (a == "--window" && i + 1 < argc) sscanf(argv[++i], "%dx%d", &ww, &wh);
    else if (a == "--cache" && i + 1 < argc) o.cache = argv[++i];
    else if (a == "--frames" && i + 1 < argc) frames = atoi(argv[++i]);   // quit after this many frames (testing)
    else { printf("usage: abyssal [--low | --medium | --high | --ultra] [--soft-rocks] [--fullscreen] [--window WxH] [--sun] [--no-sound] [--no-vsync] [--cache file]\n"); return a == "--help" ? 0 : 1; }
  }
  if (SDL_Init(SDL_INIT_VIDEO | (sound ? SDL_INIT_AUDIO : 0)) != 0) { fprintf(stderr, "SDL: %s\n", SDL_GetError()); return 1; }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4); SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1); SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0); SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
  win = SDL_CreateWindow("Abyssal Garden", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, ww, wh,
    SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | (fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0));
  if (!win) { fprintf(stderr, "SDL: %s\n", SDL_GetError()); return 1; }
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  if (!ctx) { fprintf(stderr, "This scene needs OpenGL 4.5 (%s)\n", SDL_GetError()); return 1; }
  if (!vsync || SDL_GL_SetSwapInterval(-1) != 0) SDL_GL_SetSwapInterval(vsync ? 1 : 0);

  app::init(o);
  int dw, dh; SDL_GL_GetDrawableSize(win, &dw, &dh); app::resize(dw, dh);

  if (sound) {
    SDL_AudioSpec want, have; SDL_zero(want); want.freq = 48000; want.format = AUDIO_F32SYS; want.channels = 2; want.samples = 1024; want.callback = onAudio;
    adev = SDL_OpenAudioDevice(nullptr, 0, &want, &have, SDL_AUDIO_ALLOW_FREQUENCY_CHANGE);
    if (adev) synth.init(have.freq); else fprintf(stderr, "no sound: %s\n", SDL_GetError());
  }
  bool started = false;   // sound starts with the first dive, as in the original

  const char* HELP = "Abyssal Garden  -  click to dive  |  W A S D swim, E/Q up/down, Shift faster, 1-6 viewpoints, R sun glitter, M mute, H stats, F11 fullscreen, Esc release mouse / quit";
  SDL_SetWindowTitle(win, HELP);
  bool run = true, menu = true, hud = false; app::Input in;
  Uint64 last = SDL_GetPerformanceCounter(); const double freq = (double)SDL_GetPerformanceFrequency();
  double hudT = 0, hMax = 0; int hN = 0, nFrames = 0;
  auto capture = [&](bool on) {
    menu = !on; SDL_SetRelativeMouseMode(on ? SDL_TRUE : SDL_FALSE);
    if (on && adev && !started) { started = true; SDL_PauseAudioDevice(adev, 0); }
    if (!on) { in = app::Input(); if (!hud) SDL_SetWindowTitle(win, HELP); } else if (!hud) SDL_SetWindowTitle(win, "Abyssal Garden");
  };
  while (run) {
    in.mdx = in.mdy = 0;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      switch (e.type) {
        case SDL_QUIT: run = false; break;
        case SDL_WINDOWEVENT:
          if (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) { SDL_GL_GetDrawableSize(win, &dw, &dh); app::resize(dw, dh); }
          else if (e.window.event == SDL_WINDOWEVENT_FOCUS_LOST && !menu) capture(false);
          break;
        case SDL_MOUSEBUTTONDOWN: if (menu) capture(true); break;
        case SDL_MOUSEMOTION: if (!menu) { in.mdx += e.motion.xrel; in.mdy += e.motion.yrel; } break;
        case SDL_KEYDOWN: case SDL_KEYUP: {
          const bool v = e.type == SDL_KEYDOWN; const SDL_Scancode k = e.key.keysym.scancode;
          if (!menu) switch (k) {
            case SDL_SCANCODE_W: in.fwd = v; break; case SDL_SCANCODE_S: in.back = v; break; case SDL_SCANCODE_A: in.left = v; break; case SDL_SCANCODE_D: in.right = v; break;
            case SDL_SCANCODE_E: in.up = v; break; case SDL_SCANCODE_Q: in.down = v; break; case SDL_SCANCODE_LSHIFT: case SDL_SCANCODE_RSHIFT: in.fast = v; break;
            default: break;
          }
          if (v && !e.key.repeat) {
            if (k == SDL_SCANCODE_ESCAPE) { if (menu) run = false; else capture(false); }
            else if (k == SDL_SCANCODE_H) { hud = !hud; hudT = 0; hN = 0; hMax = 0; if (!hud) SDL_SetWindowTitle(win, menu ? HELP : "Abyssal Garden"); }
            else if (k == SDL_SCANCODE_M) { if (adev) { SDL_LockAudioDevice(adev); synth.mute(); SDL_UnlockAudioDevice(adev); } }
            else if (k == SDL_SCANCODE_F11) { fullscreen = !fullscreen; SDL_SetWindowFullscreen(win, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0); }
            else if (!menu && k >= SDL_SCANCODE_1 && k <= SDL_SCANCODE_6) app::pose(k - SDL_SCANCODE_1);
            else if (k == SDL_SCANCODE_R) { const bool on = app::toggleSun(); fprintf(stderr, "abyssal: sun extra %s\n", on ? "on" : "off"); }
            else if (!menu && k == SDL_SCANCODE_F) app::fly(false);
            else if (!menu && k == SDL_SCANCODE_B) app::fly(true);
          }
          break;
        }
      }
    }
    const Uint64 now = SDL_GetPerformanceCounter(); const double dtr = (now - last) * 1000.0 / freq; last = now;
    app::frame(dtr, in, menu);
    app::present(0);
    SDL_GL_SwapWindow(win);
    if (adev) { double x, y, z; app::camera(x, y, z); SDL_LockAudioDevice(adev); synth.camera(x, y, z); SDL_UnlockAudioDevice(adev); }
    if (hud) {
      hN++; if (dtr > hMax) hMax = dtr; hudT += dtr / 1000;
      if (hudT > 0.5) {
        const app::Stats s = app::stats(); char t[256];
        snprintf(t, sizeof t, "Abyssal Garden  -  %.0f fps  |  worst frame %.1f ms  |  GPU %.2f ms  |  %dx%d (%d%%)  |  draw distance %d%%", hN / hudT, hMax, s.gpuMs, s.w, s.h, s.w * 100 / s.winW, int(s.det * 100 + 0.5));
        SDL_SetWindowTitle(win, t); hudT = 0; hN = 0; hMax = 0;
      }
    }
    if (frames && ++nFrames >= frames) run = false;
  }
  if (adev) SDL_CloseAudioDevice(adev);
  SDL_GL_DeleteContext(ctx); SDL_DestroyWindow(win); SDL_Quit();
  return 0;
}
