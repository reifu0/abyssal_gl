# Abyssal Garden, OpenGL port

A native Linux port of [Abyssal Garden](https://github.com/Noniv/abyssal-garden) by Maksymilian Dendura: the same
procedural underwater world (kelp forests, light shafts, a sunken ship, a stone whale tail, manta rays, fish schools),
drawn with **OpenGL 4.5** instead of WebGPU, in a window of its own instead of a browser.

Everything is still made by code when the program starts: no images, no 3D models, no sound files.

![The sunken ship, Ultra level](docs/garden-2.png)

| Kelp forest, Ultra with the sun extra | sea-rt: sunlight through waves onto sand |
|---|---|
| ![Kelp forest](docs/garden-sun-5.png) | ![sea-rt light net](docs/sea-rt.png) |

*Pictures rendered with Mesa's software renderer in a virtual machine (`abyssal-shot`, `sea-rt --flat --shot`), so they
show what the program draws, not its speed. The sea-rt picture uses the no-hardware `--flat` mode.*

- [Why this port exists](#why-this-port-exists)
- [How it was converted](#how-it-was-converted)
- [Build](#build)
- [Run](#run)
- [All options](#all-options)
- [Keys](#keys)
- [Test pictures without a window](#test-pictures-without-a-window)
- [Differences from the original](#differences-from-the-original)
- [Troubleshooting](#troubleshooting)
- [What was tested](#what-was-tested)
- [The ray-tracing demo: sea-rt](#the-ray-tracing-demo-sea-rt)
- [Repository layout](#repository-layout)
- [Credits and license](#credits-and-license)

## Why this port exists

The original is one HTML file that draws with WebGPU. On a Linux desktop with two graphics chips (a Ryzen with
built-in graphics plus an NVIDIA RTX 5060 Ti) it showed a black picture in Firefox and Waterfox while the sound played.
The scene itself was fine. A diagnostic build of the original narrowed it down:

| Test | Result | Meaning |
|---|---|---|
| Official WebGPU triangle demo | Triangle shown | WebGPU can display on this machine |
| Read the finished frame back from the GPU | Frame full of colour | The scene is drawn correctly; the picture does not reach the screen |
| No CSS effects, other alpha mode, fixed resolution, exact canvas size, no GPU timestamps | All still black | Not a page, canvas or sizing problem |
| Ask the browser for the low-power GPU, or no preference | Scene appears, slowly | Drawing on the weak chip works |
| `about:support` | WebGL renderer was the CPU's built-in AMD graphics | The browser puts the screen on that chip |
| `nvidia-smi` | Driver fine, browser process on the NVIDIA card | The scene draws on NVIDIA and cannot cross over to the chip that owns the screen |
| Windows machine | Original HTML works | The scene itself is fine |

So on this Linux setup the browser's WebGPU could not hand a picture from the NVIDIA card to the chip that owns the
screen. A native program has no browser in between, and NVIDIA's Linux driver supports OpenGL well, hence this port.

OpenGL inside a browser means WebGL2, which has no compute shaders. The seabed is sculpted by a compute shader, so this
is a native program on desktop OpenGL 4.5, not a web page.

## How it was converted

The code is translated, not rewritten: the world generator and the shaders follow the original line by line, and random
numbers are drawn in the same order, so the world is the same one (same kelp columns, rocks, ship and whale tail in the
same places).

| Original (`source/src`) | This port (`src/`) | Notes |
|---|---|---|
| `math.js`, `world.js` | `gen.hpp` | JavaScript to C++. Every random call sits in its own statement, because C++ leaves the evaluation order inside one expression open. |
| `shaders.js` (WGSL) | `shaders.hpp` (GLSL) | Same formulas. `glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE)` makes clip space and texture rows match WebGPU, so none of the maths changed. |
| `main.js`, `quality.js`, `dev.js` | `app.cpp`, `app.hpp` | Render passes, cell culling, camera, collision, automatic resolution, scripted flight and benchmark. |
| browser page, input | `main_sdl.cpp` | SDL2 window, mouse capture, keys, audio output. |
| `audio.js` (Web Audio) | `audio.hpp` | Software synthesiser, same layers and levels. |
| (none) | `main_shot.cpp` | Renders still pictures to PNG without a window. |

Where OpenGL needed a different approach:

- **Seabed:** the WGSL compute shader became a GLSL compute shader, dispatched in slabs of 16 slices. The result can be
  cached in a file (`--cache`).
- **Culling:** runs of visible cells are drawn with `glDrawElementsInstancedBaseVertexBaseInstance`.
- **Timing:** GPU time comes from an OpenGL timer query.
- **Anti-aliasing:** a multisampled colour target resolved with a blit, plus a multisampled depth texture read by the
  light shafts and the final pass.
- **Sound:** the original builds a Web Audio graph; here the same layers (rumble, surface wash, water rush that follows
  speed, a drone, bubbles, chimes, whale calls) are computed sample by sample. The reverb is a comb / all-pass reverb
  with the same decay time and level, not a convolution.

## Build

You need a C++17 compiler, make and SDL2. On Ubuntu or Debian:

```bash
sudo apt install build-essential libsdl2-dev
make
```

This produces `./abyssal`. The computer needs a graphics driver with OpenGL 4.5 (NVIDIA, AMD or Intel from roughly the
last ten years); the program checks this at start and says so if it is missing.

| Command | Result |
|---|---|
| `make` | The program `abyssal` (needs SDL2). |
| `make shot` | `abyssal-shot`, the windowless picture renderer (needs EGL and zlib, not SDL2). |
| `make clean` | Removes the build output. |
| `make CXXFLAGS="-O3 -std=c++17"` | Override the compiler options. |
| `make SDL_CFLAGS=... SDL_LIBS=...` | Use an SDL2 that `sdl2-config` does not find. |

## Run

```bash
./abyssal
```

The first line printed in the terminal names the graphics card in use. This matters on a computer with two graphics
chips: if it names the built-in chip, the scene runs slowly and looks worse.

Choose the NVIDIA card:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia ./abyssal
```

If the first line still names another chip:

```bash
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json ./abyssal
```

Examples:

```bash
# the full scene, every extra, fullscreen
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia ./abyssal --ultra --sun --fullscreen

# a weaker computer
./abyssal --low --window 1280x720

# measure the real speed without waiting for the monitor, then press H in the window
./abyssal --no-vsync

# keep the sculpted seabed in a file so later starts skip that step
./abyssal --cache ~/abyssal-seabed.bin
```

## All options

### `abyssal`

| Option | Effect |
|---|---|
| `--high` | The full scene. Default. |
| `--medium` | Half the leaves, sparkles and pebbles; smaller rocks, sponges and corals cast no shadows. |
| `--low` | A quarter of the leaves, no anti-aliasing, coarser meshes, simpler lighting, 480p start. |
| `--ultra` | Beyond High: 8192 shadow map, 8x anti-aliasing, 16x texture filtering, 64 light-shaft steps, plants and rocks drawn 1.5 times as far, resolution up to 4K. Uses smaller values where the card cannot do them. |
| `--sun` | Sun extra (not in the original): finer surface ripples, a sharper glittering sun seen from below, crisper caustics, slightly stronger light shafts. `R` toggles it while running. |
| `--soft-rocks` | Loose rocks, boulders and the whale tail can be swum through, as in the original. |
| `--fullscreen` | Start in desktop fullscreen. `F11` toggles. |
| `--window WxH` | Window size, for example `1920x1080`. Default 1600x900. |
| `--no-sound` | Do not open an audio device. |
| `--no-vsync` | Do not wait for the monitor; shows the real speed of the card. |
| `--cache FILE` | Store the sculpted seabed (about 84 MB) in FILE and reuse it. |
| `--frames N` | Quit after N frames (for testing). |
| `--help` | Print the usage line. |

As in the original, the picture resolution and then the draw distance adjust themselves to hold the frame rate. The `H`
display shows both as percentages; 100% means the card has room to spare.

### Environment variables

| Variable | Effect |
|---|---|
| `__NV_PRIME_RENDER_OFFLOAD=1` with `__GLX_VENDOR_LIBRARY_NAME=nvidia` | Use the NVIDIA card on a two-GPU computer. |
| `__EGL_VENDOR_LIBRARY_FILENAMES=.../10_nvidia.json` | Alternative way to select NVIDIA. |
| `ABYSSAL_GLDEBUG=1` | Print OpenGL errors and warnings. |
| `SDL_VIDEODRIVER=offscreen`, `SDL_AUDIODRIVER=dummy` | Run without window or sound, for scripted tests. |

## Keys

| Key | Action |
|---|---|
| Click | Dive in: captures the mouse and starts the sound |
| Mouse | Look around |
| `W` `A` `S` `D` | Swim |
| `E` / `Q` | Up / down |
| `Shift` | Swim faster |
| `1` to `6` | Jump to a viewpoint |
| `R` | Sun extra on / off |
| `M` | Sound on / off |
| `H` | Stats in the window title: fps, worst frame, GPU time, resolution, draw distance |
| `F` | Scripted one-minute flight |
| `B` | The same flight as a benchmark; prints average, 99th percentile and maximum frame and GPU times in the terminal |
| `F11` | Fullscreen |
| `Esc` | Release the mouse; press again to quit |

## Test pictures without a window

`abyssal-shot` renders still frames to PNG files through EGL. It works on any OpenGL 4.5 driver, including Mesa's
software renderer, so it runs in a virtual machine with no GPU (slowly).

```bash
make shot
./abyssal-shot --size 1280x720 --out shot            # shot-1.png ... shot-6.png
./abyssal-shot --pose 2 --level 2 --time 35          # one viewpoint, Low, 35 s into the animation
./abyssal-shot --cam 0,-26,12,4.2,-10,7.5 --sun      # free camera: x,y,z, then the point to look at
```

| Option | Effect |
|---|---|
| `--level 0\|1\|2` | High, Medium or Low |
| `--ultra`, `--sun`, `--light-shadow` | Ultra level, sun extra, or shadows without small rocks and corals (faster on software) |
| `--size WxH` | Picture size, default 1280x720 |
| `--pose N` / `--cam x,y,z,tx,ty,tz` | One viewpoint (1 to 6) or a free camera; with neither, all six viewpoints are written |
| `--time S` | Seconds into the animation, default 20 |
| `--out PREFIX` | File name prefix |
| `--cache FILE` | Reuse a stored seabed |

## Differences from the original

- No start menu: the controls are in the window title, and the detail level is a command-line option. The level is not
  lowered automatically after a crash, and nothing is remembered between runs.
- No touch controls.
- Loose rocks, floating boulders and the whale tail are solid (rocks as balls, the tail by its real shape). Small
  stones, plants, corals, sponges and the ship can still be swum through. `--soft-rocks` restores the original.
- Extras: `--ultra` and `--sun`.
- The reverb in the sound is cheaper than the original's.
- Mip maps come from `glGenerateMipmap`.

## Troubleshooting

| Symptom | Try |
|---|---|
| First line names the built-in AMD or Intel chip, low fps | Start with the NVIDIA variables above |
| "this scene needs OpenGL 4.5" | Update the graphics driver; `glxinfo \| grep "OpenGL version"` (package `mesa-utils`) shows what you have |
| Build: `SDL.h` not found | `sudo apt install libsdl2-dev` |
| Slow start every time | Use `--cache FILE` |
| Stutters on a weak card | `--medium` or `--low`, or a smaller `--window` |
| Fps stuck at 60 or 30 | That is vsync; try `--no-vsync` to see the real rate |
| Stuck in or passing through a rock | Rocks are balls, so edges are approximate; `--soft-rocks` turns the collision off |

## What was tested

Tested: all six viewpoints at High and one at Medium and Low, rendered with Mesa's software renderer and compared with
the original's screenshots; Ultra and the sun extra as still pictures; collision in simulated swims; sound levels
offline. On a real desktop (Ubuntu, Ryzen 9 7950X, RTX 5060 Ti): window, mouse look, swimming, rock collision, Ultra at
60 to 65 fps with 150% view distance, and the benchmark.

Not tested: AMD and Intel GPUs, other desktops, Wayland-only setups.

## The ray-tracing demo: sea-rt

`sea-rt/` is a separate small Vulkan program: sunlight through moving waves onto a sandy sea floor, ray traced. For each
visible sand point the GPU shoots a bundle of rays up to the water surface (a triangle mesh in a ray-tracing
acceleration structure, rebuilt every frame), bends each ray by the wave it hits, and counts how well it then points at
the sun. Where the waves focus many rays, the sand is bright.

```bash
sudo apt install build-essential libsdl2-dev libvulkan-dev
cd sea-rt && make
./sea-rt
```

It needs a GPU with Vulkan ray queries (NVIDIA RTX, AMD RX 6000 or newer, Intel Arc). `./sea-rt --flat` runs on any
Vulkan GPU without ray-tracing hardware.

| Option | Effect |
|---|---|
| `--samples N` | Rays per side per sand point; default 8 (64 rays) |
| `--speed F` | Wave speed, 1 = real; default 0.5 |
| `--waves F` | Wave strength |
| `--depth M` | Water depth in metres; default 5 |
| `--scale F` | Picture scale against the window, 0.1 to 2 |
| `--gpu I` | Pick a graphics device by the number printed at start |
| `--flat` | No ray-tracing hardware |
| `--no-rt` | Start with plain light |
| `--fullscreen` | Start fullscreen |
| `--shot out.png` | One picture without a window; with `--size`, `--pitch DEG`, `--time S` |

Keys: `T` light through the waves on / off, `+` / `-` rays per point, `,` / `.` wave speed, `[` / `]` picture scale,
`P` pause, `H` stats, `F11` fullscreen. After editing `src/trace.comp`, run `make shader` (needs `glslang-tools`).

## Repository layout

```
Makefile          build rules (make, make shot, make clean)
src/              the port: gen.hpp, shaders.hpp, app.cpp/.hpp, main_sdl.cpp, main_shot.cpp, audio.hpp
sea-rt/           the Vulkan ray-tracing demo (own Makefile and README)
docs/             pictures, and guide.html (a single-page version of this README)
LICENSE           MIT, with the original author's copyright, unchanged
```

## Credits and license

The scene, its world generation, shaders, camera, collision and sound design are by
[Maksymilian Dendura](https://github.com/Noniv/abyssal-garden); this repository is a translation of that work to C++ and
OpenGL, plus the extras listed above and the `sea-rt` demo. The original's MIT license and copyright line are kept
unchanged in [LICENSE](LICENSE), and the license applies to everything here. If you use or share this, keep that file.

This is an independent port and is not affiliated with or endorsed by the original author.
