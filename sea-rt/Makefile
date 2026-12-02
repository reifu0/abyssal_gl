# sea-rt: ray traced sea floor caustics (Vulkan)
#   sudo apt install build-essential libsdl2-dev libvulkan-dev
#   make
# src/trace_spv.h is the compiled shader. It is included, so glslangValidator (package glslang-tools) is only
# needed after changing src/trace.comp: then "make shader" before "make".
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers
SDL_CFLAGS ?= $(shell sdl2-config --cflags 2>/dev/null)
SDL_LIBS   ?= $(shell sdl2-config --libs 2>/dev/null || echo -lSDL2)
GLSLANG  ?= glslangValidator

sea-rt: src/main.cpp src/trace_spv.h src/trace_flat_spv.h
	$(CXX) $(CXXFLAGS) $(SDL_CFLAGS) src/main.cpp -o $@ $(SDL_LIBS) -lvulkan -lz
shader:
	$(GLSLANG) -V --target-env vulkan1.2 -S comp -DRQ --vn trace_spv -o src/trace_spv.h src/trace.comp
	$(GLSLANG) -V --target-env vulkan1.2 -S comp --vn trace_flat_spv -o src/trace_flat_spv.h src/trace.comp
clean:
	rm -f sea-rt
.PHONY: shader clean
