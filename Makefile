# Abyssal Garden, OpenGL port
#   make            the program (needs SDL2: sudo apt install build-essential libsdl2-dev)
#   make shot       abyssal-shot: renders still frames to PNG without a window (needs EGL + zlib)
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wno-unused-function -Wno-misleading-indentation
SDL_CFLAGS ?= $(shell sdl2-config --cflags 2>/dev/null)
SDL_LIBS   ?= $(shell sdl2-config --libs 2>/dev/null || echo -lSDL2)
HDR = src/app.hpp src/gen.hpp src/shaders.hpp

all: abyssal
shot: abyssal-shot

build/app.o: src/app.cpp $(HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@
abyssal: build/app.o src/main_sdl.cpp $(wildcard src/audio.hpp)
	$(CXX) $(CXXFLAGS) $(SDL_CFLAGS) src/main_sdl.cpp build/app.o -o $@ $(SDL_LIBS) -lOpenGL
abyssal-shot: build/app.o src/main_shot.cpp
	$(CXX) $(CXXFLAGS) src/main_shot.cpp build/app.o -o $@ -lEGL -lOpenGL -lz
clean:
	rm -rf build abyssal abyssal-shot
.PHONY: all shot clean
