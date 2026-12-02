# sea-rt

A small Vulkan demo: sunlight passing through moving waves onto a white-yellow sandy sea floor, **ray traced**.

For every visible point of the sand the GPU shoots a bundle of rays up to the water surface. Each ray is bent by the
wave it hits, exactly as sunlight is bent on its way down, and counts by how well it then points at the sun. Where the
waves focus many rays onto one spot the sand is bright: the dancing net of light you see on a real sea floor.
Looking up you see the surface from below: the sky through a bright round window, the sea floor mirrored around it.

The water surface is a mesh of triangles that moves every frame; the GPU rebuilds a ray tracing acceleration
structure from it each frame and traces the rays with its ray tracing hardware (Vulkan `VK_KHR_ray_query`).

## Build and run

```bash
sudo apt install build-essential libsdl2-dev libvulkan-dev
make
./sea-rt
```

It needs a GPU with Vulkan ray tracing (NVIDIA RTX, AMD RX 6000 or newer, Intel Arc). The terminal lists the GPUs it
finds and which one it uses. `./sea-rt --flat` runs without ray tracing hardware on any Vulkan GPU: the same rays,
but against a flat surface that only carries the waves' slopes.

| Key | |
|---|---|
| Click | dive (capture the mouse); `Esc` releases it, `Esc` again quits |
| `W A S D`, `E`/`Q`, `Shift` | swim, up/down, faster |
| `T` | light through the waves on / off (off: plain flat light, for comparison) |
| `+` / `-` | more / fewer rays per sand point (sharper light, slower) |
| `[` / `]` | picture scale (draw fewer or more pixels than the window has) |
| `,` / `.` | waves slower / faster (starts at 50% of real speed) |
| `P` | pause the waves |
| `H` | stats in the window title |
| `F11` | fullscreen |

Options: `--samples N` (rays per side, default 8 = 64 rays per point), `--scale F`, `--depth M` (default 5 m),
`--waves F` (wave strength), `--speed F` (1 = real speed, default 0.5), `--gpu I`, `--fullscreen`, `--flat`, `--no-rt`.
`./sea-rt --shot out.png [--size WxH] [--pitch DEG] [--time S]` writes one picture without opening a window.

## Files

- `src/trace.comp`: the whole renderer, one compute shader. `src/trace_spv.h` and `src/trace_flat_spv.h` are its
  compiled forms; after changing the shader, `make shader` rebuilds them (needs `glslang-tools`).
- `src/main.cpp`: window, Vulkan setup, the wave mesh and its acceleration structure.

## What it does not do (yet)

No light shafts in the water, no objects or shadows, no fish. The sun is drawn wider than the real one so that a
modest number of rays gives a smooth result; more rays (`+`) make it narrower and the light sharper.
