// ============================================================================
// sea-rt: sunlight through waves onto a sandy sea floor, ray traced with Vulkan (ray queries)
//   sea-rt [--samples N] [--scale F] [--depth M] [--gpu I] [--fullscreen] [--no-rt]
//   sea-rt --shot out.png [--size WxH] [--pitch DEG] [--time S] ...      one picture, no window
// The water surface is a triangle mesh that the CPU moves every frame; the GPU rebuilds its ray tracing
// acceleration structure from it and src/trace.comp traces every ray against it.
// ============================================================================
#include <SDL.h>
#include <SDL_vulkan.h>
#include <vulkan/vulkan.h>
#include <zlib.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "trace_spv.h"
#include "trace_flat_spv.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "sea-rt: Vulkan error %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)
[[noreturn]] static void die(const char* m) { fprintf(stderr, "sea-rt: %s\n", m); exit(1); }

static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev; static uint32_t qfam = 0; static VkQueue queue;
static VkCommandPool pool; static VkCommandBuffer cmd; static VkFence fence;
static PFN_vkCreateAccelerationStructureKHR vkCreateAS; static PFN_vkGetAccelerationStructureBuildSizesKHR vkASSizes;
static PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAS; static PFN_vkGetAccelerationStructureDeviceAddressKHR vkASAddr;

// ---------------------------------------------------------------- buffers
struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void* map = nullptr; VkDeviceAddress addr = 0; };
static uint32_t memType(uint32_t bits, VkMemoryPropertyFlags f) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & f) == f) return i;
  die("no suitable memory type");
}
static Buf mkbuf(VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
  Buf o; VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; ci.size = size; ci.usage = usage; CHECK(vkCreateBuffer(dev, &ci, nullptr, &o.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, o.b, &mr);
  VkMemoryAllocateFlagsInfo fi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO }; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memType(mr.memoryTypeBits, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ai.pNext = &fi;
  CHECK(vkAllocateMemory(dev, &ai, nullptr, &o.m)); CHECK(vkBindBufferMemory(dev, o.b, o.m, 0));
  if (host) CHECK(vkMapMemory(dev, o.m, 0, VK_WHOLE_SIZE, 0, &o.map));
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) { VkBufferDeviceAddressInfo di = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO }; di.buffer = o.b; o.addr = vkGetBufferDeviceAddress(dev, &di); }
  return o;
}

// ---------------------------------------------------------------- the picture
static void png(const char* path, const uint8_t* rgba, int w, int h) {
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

// ---------------------------------------------------------------- waves (the same numbers go to the shader)
struct UBO { float cam[4], right[4], up[4], fwd[4], sun[4], p1[4], p2[4], wa[12][4], wb[12][4]; };
static UBO ub;
static void wavesInit(float strength) {
  // 6 swells the mesh follows, 6 ripples only the shader's normals have; deep water: speed from wavelength
  const double lam[12] = { 9.0, 6.1, 4.0, 2.7, 1.9, 1.3, 0.90, 0.66, 0.47, 0.34, 0.25, 0.18 };
  const double ang[12] = { 0.20, -0.45, 0.75, -0.10, 1.05, -0.80, 0.50, -1.20, 1.45, -0.30, 2.00, -1.70 };
  const double steep[12] = { 0.105, 0.10, 0.10, 0.095, 0.09, 0.085, 0.075, 0.07, 0.062, 0.055, 0.048, 0.04 };   // amplitude * k
  for (int i = 0; i < 12; i++) {
    const double k = 2 * M_PI / lam[i];
    ub.wa[i][0] = (float)cos(ang[i]); ub.wa[i][1] = (float)sin(ang[i]); ub.wa[i][2] = (float)k; ub.wa[i][3] = float(steep[i] * strength / k);
    ub.wb[i][0] = (float)sqrt(9.81 * k); ub.wb[i][1] = float(i * 1.913); ub.wb[i][2] = ub.wb[i][3] = 0;
  }
}
static inline float waveH(float x, float z, float t) {
  float h = 0; for (int i = 0; i < 6; i++) h += ub.wa[i][3] * sinf(ub.wa[i][2] * (ub.wa[i][0] * x + ub.wa[i][1] * z) - ub.wb[i][0] * t + ub.wb[i][1]);
  return h;
}

int main(int argc, char** argv) {
  int samples = 8, grid = 192, gpuPick = -1, sw = 1280, sh = 720, winW = 1600, winH = 900; float speed = 0.5f, scale = 1.f, depth = 5.f, pitchDeg = -28, shotTime = 12, strength = 1; bool fullscreen = false, rt = true, useRQ = true; const char* shot = nullptr;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i]; const char* v = i + 1 < argc ? argv[i + 1] : "";
    if (a == "--samples") { samples = atoi(v); i++; } else if (a == "--scale") { scale = (float)atof(v); i++; } else if (a == "--depth") { depth = (float)atof(v); i++; }
    else if (a == "--gpu") { gpuPick = atoi(v); i++; } else if (a == "--grid") { grid = atoi(v); i++; } else if (a == "--waves") { strength = (float)atof(v); i++; } else if (a == "--speed") { speed = (float)atof(v); i++; }
    else if (a == "--shot") { shot = argv[++i]; } else if (a == "--size") { sscanf(v, "%dx%d", &sw, &sh); i++; } else if (a == "--pitch") { pitchDeg = (float)atof(v); i++; } else if (a == "--time") { shotTime = (float)atof(v); i++; }
    else if (a == "--fullscreen") fullscreen = true; else if (a == "--no-rt") rt = false; else if (a == "--flat") useRQ = false;
    else { printf("usage: sea-rt [--samples N] [--scale F] [--depth M] [--waves F] [--speed F] [--gpu I] [--fullscreen] [--no-rt] [--flat]\n       sea-rt --shot out.png [--size WxH] [--pitch DEG] [--time S]\n"); return a == "--help" ? 0 : 1; }
  }
  samples = samples < 1 ? 1 : samples > 24 ? 24 : samples; grid = grid < 8 ? 8 : grid > 1024 ? 1024 : grid; scale = scale < 0.1f ? 0.1f : scale > 2 ? 2 : scale;

  // ---- window (not for --shot) and instance
  SDL_Window* win = nullptr; std::vector<const char*> iext;
  if (!shot) {
    if (SDL_Init(SDL_INIT_VIDEO) != 0) die(SDL_GetError());
    win = SDL_CreateWindow("sea-rt", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, winW, winH, SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | (fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0));
    if (!win) die(SDL_GetError());
    unsigned n = 0; SDL_Vulkan_GetInstanceExtensions(win, &n, nullptr); iext.resize(n); SDL_Vulkan_GetInstanceExtensions(win, &n, iext.data());
  }
  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; app.pApplicationName = "sea-rt"; app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app; ici.enabledExtensionCount = (uint32_t)iext.size(); ici.ppEnabledExtensionNames = iext.data();
  if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) die("Vulkan is not available (no instance)");
  VkSurfaceKHR surf = VK_NULL_HANDLE;
  if (win && !SDL_Vulkan_CreateSurface(win, inst, &surf)) die(SDL_GetError());

  // ---- pick a GPU that can ray trace: a separate graphics card before a built-in one before software
  {
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> ds(n); vkEnumeratePhysicalDevices(inst, &n, ds.data());
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < n; i++) {
      VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(ds[i], &p);
      uint32_t m = 0; vkEnumerateDeviceExtensionProperties(ds[i], nullptr, &m, nullptr); std::vector<VkExtensionProperties> e(m); vkEnumerateDeviceExtensionProperties(ds[i], nullptr, &m, e.data());
      bool rq = false, as = false; for (const auto& x : e) { if (!strcmp(x.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME)) rq = true; if (!strcmp(x.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) as = true; }
      uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(ds[i], &qn, nullptr); std::vector<VkQueueFamilyProperties> qs(qn); vkGetPhysicalDeviceQueueFamilyProperties(ds[i], &qn, qs.data());
      int qf = -1; for (uint32_t k = 0; k < qn; k++) { VkBool32 pres = VK_TRUE; if (surf) vkGetPhysicalDeviceSurfaceSupportKHR(ds[i], k, surf, &pres); if ((qs[k].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qs[k].queueFlags & VK_QUEUE_GRAPHICS_BIT) && pres) { qf = (int)k; break; } }
      const bool hasRT = rq && as && p.apiVersion >= VK_API_VERSION_1_2, ok = qf >= 0 && (hasRT || !useRQ);
      fprintf(stderr, "sea-rt: GPU %u: %s%s\n", i, p.deviceName, qf < 0 ? "  (cannot show to this window)" : hasRT ? "  (ray tracing)" : "  (no ray tracing)");
      if (!ok) continue;
      const int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
      if ((gpuPick < 0 && score > bestScore) || gpuPick == (int)i) { best = (int)i; bestScore = gpuPick == (int)i ? 99 : score; qfam = (uint32_t)qf; }
    }
    if (best < 0) die(useRQ ? "no GPU here can do Vulkan ray tracing (it needs VK_KHR_ray_query: NVIDIA RTX, AMD RX 6000 or newer, Intel Arc). Try --flat" : "no usable GPU");
    pd = ds[best]; VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd, &p); fprintf(stderr, "sea-rt: using GPU %d: %s, %s\n", best, p.deviceName, useRQ ? "hardware ray tracing" : "flat mode (no ray tracing hardware used)");
  }
  // ---- device
  {
    std::vector<const char*> ext; if (useRQ) ext = { VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME };
    if (surf) ext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    VkPhysicalDeviceRayQueryFeaturesKHR rq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR }; rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR }; as.accelerationStructure = VK_TRUE; as.pNext = &rq;
    VkPhysicalDeviceVulkan12Features v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; v12.bufferDeviceAddress = VK_TRUE; v12.pNext = &as;
    const float prio = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO }; if (useRQ) dci.pNext = &v12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = (uint32_t)ext.size(); dci.ppEnabledExtensionNames = ext.data();
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev)); vkGetDeviceQueue(dev, qfam, 0, &queue);
    vkCreateAS = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
    vkASSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
    vkCmdBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
    vkASAddr = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
    if (useRQ && (!vkCreateAS || !vkASSizes || !vkCmdBuildAS || !vkASAddr)) die("ray tracing functions missing");
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = qfam; CHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1; CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; fci.flags = VK_FENCE_CREATE_SIGNALED_BIT; CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
  }

  // ---- the water surface: a square grid of triangles around the camera, and its acceleration structures
  const int NV = (grid + 1) * (grid + 1), NT = grid * grid * 2; const float HALF = 26.f, CELL = 2 * HALF / grid;
  const VkBufferUsageFlags asIn = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  Buf vb, ib, instB;
  if (useRQ) { vb = mkbuf((VkDeviceSize)NV * 12, asIn, true); ib = mkbuf((VkDeviceSize)NT * 12, asIn, true); instB = mkbuf(sizeof(VkAccelerationStructureInstanceKHR), asIn, true); }
  if (useRQ) { uint32_t* I = (uint32_t*)ib.map; for (int z = 0; z < grid; z++) for (int x = 0; x < grid; x++) { const uint32_t a = x + (grid + 1) * z, b = a + 1, c = a + grid + 1, d = c + 1; *I++ = a; *I++ = c; *I++ = b; *I++ = b; *I++ = c; *I++ = d; } }
  VkAccelerationStructureGeometryKHR gB = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR }; gB.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR; gB.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  gB.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR; gB.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; gB.geometry.triangles.vertexData.deviceAddress = vb.addr;
  gB.geometry.triangles.vertexStride = 12; gB.geometry.triangles.maxVertex = NV - 1; gB.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32; gB.geometry.triangles.indexData.deviceAddress = ib.addr;
  VkAccelerationStructureGeometryKHR gT = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR }; gT.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR; gT.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  gT.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR; gT.geometry.instances.data.deviceAddress = instB.addr;
  VkAccelerationStructureBuildGeometryInfoKHR bB = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR }, bT = bB;
  bB.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; bB.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR; bB.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; bB.geometryCount = 1; bB.pGeometries = &gB;
  bT.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR; bT.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR; bT.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; bT.geometryCount = 1; bT.pGeometries = &gT;
  VkAccelerationStructureKHR blas = VK_NULL_HANDLE, tlas = VK_NULL_HANDLE; Buf blasB, tlasB, scrB, scrT;
  if (useRQ) {
    VkPhysicalDeviceAccelerationStructurePropertiesKHR ap = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR }; VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 }; p2.pNext = &ap; vkGetPhysicalDeviceProperties2(pd, &p2);
    const VkDeviceSize al = ap.minAccelerationStructureScratchOffsetAlignment ? ap.minAccelerationStructureScratchOffsetAlignment : 1;
    auto make = [&](VkAccelerationStructureBuildGeometryInfoKHR& bi, uint32_t prims, VkAccelerationStructureKHR& as, Buf& store, Buf& scratch) {
      VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR }; vkASSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &prims, &sz);
      store = mkbuf(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
      VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR }; ci.buffer = store.b; ci.size = sz.accelerationStructureSize; ci.type = bi.type; CHECK(vkCreateAS(dev, &ci, nullptr, &as));
      scratch = mkbuf(sz.buildScratchSize + al, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
      bi.dstAccelerationStructure = as; bi.scratchData.deviceAddress = (scratch.addr + al - 1) / al * al;
    };
    make(bB, (uint32_t)NT, blas, blasB, scrB); make(bT, 1, tlas, tlasB, scrT);
    VkAccelerationStructureInstanceKHR in; memset(&in, 0, sizeof in); in.transform.matrix[0][0] = in.transform.matrix[1][1] = in.transform.matrix[2][2] = 1; in.mask = 0xFF; in.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    VkAccelerationStructureDeviceAddressInfoKHR ai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR }; ai.accelerationStructure = blas; in.accelerationStructureReference = vkASAddr(dev, &ai);
    memcpy(instB.map, &in, sizeof in);
  }

  // ---- the shader
  Buf ubo = mkbuf(sizeof(UBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
  VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorSet dset;
  {
    VkDescriptorSetLayoutBinding b[3] = { { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }, { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }, { 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr } };
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; li.bindingCount = useRQ ? 3 : 2; li.pBindings = useRQ ? b : b + 1; CHECK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; smi.codeSize = useRQ ? sizeof(trace_spv) : sizeof(trace_flat_spv); smi.pCode = useRQ ? trace_spv : trace_flat_spv; VkShaderModule sm; CHECK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = sm; ci.stage.pName = "main"; ci.layout = pl;
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe));
    VkDescriptorPoolSize ps[3] = { { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 }, { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 } };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO }; dpi.maxSets = 1; dpi.poolSizeCount = useRQ ? 3 : 2; dpi.pPoolSizes = useRQ ? ps : ps + 1; VkDescriptorPool dp; CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO }; dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl; CHECK(vkAllocateDescriptorSets(dev, &dai, &dset));
    VkWriteDescriptorSetAccelerationStructureKHR wa = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR }; wa.accelerationStructureCount = 1; wa.pAccelerationStructures = &tlas;
    VkDescriptorBufferInfo bi = { ubo.b, 0, sizeof(UBO) };
    VkWriteDescriptorSet w[2] = { { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }, { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET } };
    w[0].pNext = &wa; w[0].dstSet = dset; w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    w[1].dstSet = dset; w[1].dstBinding = 2; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(dev, useRQ ? 2 : 1, useRQ ? w : w + 1, 0, nullptr);
  }

  // ---- the picture the shader writes (its own size: window size * scale), and the window's swapchain
  VkImage outI = VK_NULL_HANDLE; VkDeviceMemory outM = VK_NULL_HANDLE; VkImageView outV = VK_NULL_HANDLE; int RW = 0, RH = 0;
  auto makeOut = [&](int w, int h) {
    if (outI) { vkDestroyImageView(dev, outV, nullptr); vkDestroyImage(dev, outI, nullptr); vkFreeMemory(dev, outM, nullptr); }
    RW = w < 16 ? 16 : w; RH = h < 16 ? 16 : h;
    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO }; ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R8G8B8A8_UNORM; ci.extent = { (uint32_t)RW, (uint32_t)RH, 1 }; ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT; CHECK(vkCreateImage(dev, &ci, nullptr, &outI));
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, outI, &mr); VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; ai.allocationSize = mr.size; ai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    CHECK(vkAllocateMemory(dev, &ai, nullptr, &outM)); CHECK(vkBindImageMemory(dev, outI, outM, 0));
    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO }; vi.image = outI; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = ci.format; vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }; CHECK(vkCreateImageView(dev, &vi, nullptr, &outV));
    VkDescriptorImageInfo ii = { VK_NULL_HANDLE, outV, VK_IMAGE_LAYOUT_GENERAL }; VkWriteDescriptorSet wd = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; wd.dstSet = dset; wd.dstBinding = 1; wd.descriptorCount = 1; wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; wd.pImageInfo = &ii;
    vkUpdateDescriptorSets(dev, 1, &wd, 0, nullptr);
  };
  VkSwapchainKHR swap = VK_NULL_HANDLE; std::vector<VkImage> swapI; VkExtent2D swapE = { 0, 0 }; VkSemaphore semA = VK_NULL_HANDLE, semR = VK_NULL_HANDLE;
  auto makeSwap = [&]() {
    vkDeviceWaitIdle(dev);
    VkSurfaceCapabilitiesKHR caps; CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps));
    uint32_t n = 0; vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, nullptr); std::vector<VkSurfaceFormatKHR> fs(n); vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, fs.data());
    VkSurfaceFormatKHR f = fs[0]; for (const auto& x : fs) if (x.format == VK_FORMAT_B8G8R8A8_UNORM || x.format == VK_FORMAT_R8G8B8A8_UNORM) { f = x; break; }   // the shader does the gamma itself
    int dw, dh; SDL_Vulkan_GetDrawableSize(win, &dw, &dh);
    VkExtent2D e = caps.currentExtent; if (e.width == 0xFFFFFFFFu) { e.width = (uint32_t)dw; e.height = (uint32_t)dh; }
    e.width = std::max(caps.minImageExtent.width, std::min(caps.maxImageExtent.width, e.width)); e.height = std::max(caps.minImageExtent.height, std::min(caps.maxImageExtent.height, e.height));
    if (!e.width || !e.height) { swapE = e; return; }   // minimized
    VkSwapchainCreateInfoKHR ci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR }; ci.surface = surf; ci.minImageCount = caps.minImageCount + 1; if (caps.maxImageCount && ci.minImageCount > caps.maxImageCount) ci.minImageCount = caps.maxImageCount;
    ci.imageFormat = f.format; ci.imageColorSpace = f.colorSpace; ci.imageExtent = e; ci.imageArrayLayers = 1; ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.preTransform = caps.currentTransform; ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR; ci.presentMode = VK_PRESENT_MODE_FIFO_KHR; ci.clipped = VK_TRUE; ci.oldSwapchain = swap;
    VkSwapchainKHR ns; CHECK(vkCreateSwapchainKHR(dev, &ci, nullptr, &ns)); if (swap) vkDestroySwapchainKHR(dev, swap, nullptr); swap = ns; swapE = e;
    vkGetSwapchainImagesKHR(dev, swap, &n, nullptr); swapI.resize(n); vkGetSwapchainImagesKHR(dev, swap, &n, swapI.data());
    makeOut(int(e.width * scale) & ~1, int(e.height * scale) & ~1);
  };
  if (surf) { VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO }; CHECK(vkCreateSemaphore(dev, &si, nullptr, &semA)); CHECK(vkCreateSemaphore(dev, &si, nullptr, &semR)); makeSwap(); } else makeOut(sw, sh);
  Buf readB; if (shot) readB = mkbuf((VkDeviceSize)RW * RH * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

  // ---- scene
  wavesInit(strength);
  double cx = 0, cy = -depth + 1.6, cz = 0, yaw = 0.6, pitch = pitchDeg * M_PI / 180, vx = 0, vy = 0, vz = 0, time = shot ? shotTime : 0; uint32_t frameNo = 0;
  { const double s[3] = { 0.30, 1.0, 0.22 }, l = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); for (int k = 0; k < 3; k++) ub.sun[k] = float(s[k] / l); }

  auto barrier = [&](VkImage im, VkImageLayout a, VkImageLayout b, VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier m = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER }; m.oldLayout = a; m.newLayout = b; m.srcAccessMask = sa; m.dstAccessMask = da; m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; m.image = im; m.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &m);
  };
  // one frame: move the mesh, rebuild the acceleration structures, trace, and show or save the picture
  auto drawFrame = [&]() -> bool {
    CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    uint32_t si = 0;
    if (swap) { if (!swapE.width) return false; const VkResult r = vkAcquireNextImageKHR(dev, swap, UINT64_MAX, semA, VK_NULL_HANDLE, &si); if (r == VK_ERROR_OUT_OF_DATE_KHR) return false; if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) CHECK(r); }
    CHECK(vkResetFences(dev, 1, &fence));
    // the mesh follows the camera in whole cells, so its vertices stay put on the water
    const float ox = floorf((float)cx / CELL) * CELL - HALF, oz = floorf((float)cz / CELL) * CELL - HALF, t = (float)time; float* V = (float*)vb.map;
    if (useRQ) for (int z = 0; z <= grid; z++) for (int x = 0; x <= grid; x++) { const float X = ox + x * CELL, Z = oz + z * CELL; *V++ = X; *V++ = waveH(X, Z, t); *V++ = Z; }
    const double cp = cos(pitch), fy = sin(pitch), rx = cos(yaw), rz = sin(yaw), fx = cp * rz, fz = -cp * rx, ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy; const float tanH = 0.62f;
    ub.cam[0] = (float)cx; ub.cam[1] = (float)cy; ub.cam[2] = (float)cz; ub.cam[3] = t;
    ub.right[0] = (float)rx; ub.right[1] = 0; ub.right[2] = (float)rz; ub.right[3] = tanH * RW / RH; ub.up[0] = (float)ux; ub.up[1] = (float)uy; ub.up[2] = (float)uz; ub.up[3] = tanH;
    ub.fwd[0] = (float)fx; ub.fwd[1] = (float)fy; ub.fwd[2] = (float)fz; ub.fwd[3] = float(frameNo++ % 64);
    // rays go up in a cone just wide enough for the steepest waves; the sun is as wide as the gaps between them
    // (the real one is 0.0047 rad): more rays, sharper light
    const float tanC = 0.10f; ub.sun[3] = std::max(0.006f, 2.24f * tanC / samples);
    ub.p1[0] = depth; ub.p1[1] = (float)samples; ub.p1[2] = tanC; ub.p1[3] = 0.62f; ub.p2[0] = rt ? 1.f : 0.f; ub.p2[1] = 0.012f; ub.p2[2] = ub.p2[3] = 0;
    memcpy(ubo.map, &ub, sizeof ub);

    CHECK(vkResetCommandBuffer(cmd, 0)); VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER }; mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR; mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkAccelerationStructureBuildRangeInfoKHR rB = { (uint32_t)NT, 0, 0, 0 }, rT = { 1, 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR* pB = &rB; const VkAccelerationStructureBuildRangeInfoKHR* pT = &rT;
    if (useRQ) {
      vkCmdBuildAS(cmd, 1, &bB, &pB);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0, nullptr, 0, nullptr);
      vkCmdBuildAS(cmd, 1, &bT, &pT);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    barrier(outI, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
    vkCmdDispatch(cmd, (RW + 7) / 8, (RH + 7) / 8, 1);
    barrier(outI, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    if (swap) {
      barrier(swapI[si], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkImageBlit bl; memset(&bl, 0, sizeof bl); bl.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; bl.dstSubresource = bl.srcSubresource; bl.srcOffsets[1] = { RW, RH, 1 }; bl.dstOffsets[1] = { (int32_t)swapE.width, (int32_t)swapE.height, 1 };
      vkCmdBlitImage(cmd, outI, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapI[si], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
      barrier(swapI[si], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else {
      VkBufferImageCopy cp2; memset(&cp2, 0, sizeof cp2); cp2.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; cp2.imageExtent = { (uint32_t)RW, (uint32_t)RH, 1 };
      vkCmdCopyImageToBuffer(cmd, outI, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readB.b, 1, &cp2);
    }
    CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo sub = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT; sub.commandBufferCount = 1; sub.pCommandBuffers = &cmd;
    if (swap) { sub.waitSemaphoreCount = 1; sub.pWaitSemaphores = &semA; sub.pWaitDstStageMask = &ws; sub.signalSemaphoreCount = 1; sub.pSignalSemaphores = &semR; }
    CHECK(vkQueueSubmit(queue, 1, &sub, fence));
    if (swap) { VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR }; pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &semR; pi.swapchainCount = 1; pi.pSwapchains = &swap; pi.pImageIndices = &si; const VkResult r = vkQueuePresentKHR(queue, &pi); if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) return false; CHECK(r); }
    return true;
  };

  if (shot) {
    drawFrame(); CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    png(shot, (const uint8_t*)readB.map, RW, RH); fprintf(stderr, "sea-rt: wrote %s (%dx%d, %d x %d rays per sand pixel)\n", shot, RW, RH, samples, samples);
    return 0;
  }

  // ---- the window loop
  const char* HELP = "sea-rt  -  click to dive  |  W A S D swim, E/Q up/down, Shift faster  |  T ray tracing on/off, +/- rays, , . wave speed, [ ] picture scale, P pause waves, H stats  |  Esc release mouse / quit";
  SDL_SetWindowTitle(win, HELP);
  bool run = true, menu = true, hud = true, paused = false, kf = 0, kb = 0, kl = 0, kr = 0, ku = 0, kd = 0, ks = 0, redo = false; double lkx = 0, lky = 0;
  Uint64 last = SDL_GetPerformanceCounter(); const double freq = (double)SDL_GetPerformanceFrequency(); double hudT = 0; int hN = 0;
  while (run) {
    double mdx = 0, mdy = 0; SDL_Event e;
    while (SDL_PollEvent(&e)) switch (e.type) {
      case SDL_QUIT: run = false; break;
      case SDL_WINDOWEVENT: if (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) redo = true; else if (e.window.event == SDL_WINDOWEVENT_FOCUS_LOST && !menu) { menu = true; SDL_SetRelativeMouseMode(SDL_FALSE); } break;
      case SDL_MOUSEBUTTONDOWN: if (menu) { menu = false; SDL_SetRelativeMouseMode(SDL_TRUE); } break;
      case SDL_MOUSEMOTION: if (!menu) { mdx += e.motion.xrel; mdy += e.motion.yrel; } break;
      case SDL_KEYDOWN: case SDL_KEYUP: {
        const bool v = e.type == SDL_KEYDOWN; const SDL_Scancode k = e.key.keysym.scancode;
        switch (k) { case SDL_SCANCODE_W: kf = v; break; case SDL_SCANCODE_S: kb = v; break; case SDL_SCANCODE_A: kl = v; break; case SDL_SCANCODE_D: kr = v; break; case SDL_SCANCODE_E: ku = v; break; case SDL_SCANCODE_Q: kd = v; break; case SDL_SCANCODE_LSHIFT: case SDL_SCANCODE_RSHIFT: ks = v; break; default: break; }
        if (v && !e.key.repeat) {
          if (k == SDL_SCANCODE_ESCAPE) { if (menu) run = false; else { menu = true; SDL_SetRelativeMouseMode(SDL_FALSE); } }
          else if (k == SDL_SCANCODE_PERIOD) speed = std::min(speed * 1.25f, 4.f); else if (k == SDL_SCANCODE_COMMA) speed = std::max(speed / 1.25f, 0.05f);
          else if (k == SDL_SCANCODE_T) rt = !rt; else if (k == SDL_SCANCODE_P) paused = !paused; else if (k == SDL_SCANCODE_H) { hud = !hud; if (!hud) SDL_SetWindowTitle(win, HELP); }
          else if (k == SDL_SCANCODE_EQUALS || k == SDL_SCANCODE_KP_PLUS) samples = std::min(samples + 2, 24); else if (k == SDL_SCANCODE_MINUS || k == SDL_SCANCODE_KP_MINUS) samples = std::max(samples - 2, 2);
          else if (k == SDL_SCANCODE_RIGHTBRACKET) { scale = std::min(scale + 0.125f, 2.f); redo = true; } else if (k == SDL_SCANCODE_LEFTBRACKET) { scale = std::max(scale - 0.125f, 0.25f); redo = true; }
          else if (k == SDL_SCANCODE_F11) { fullscreen = !fullscreen; SDL_SetWindowFullscreen(win, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0); }
        }
        break;
      }
    }
    const Uint64 now = SDL_GetPerformanceCounter(); double dt = (now - last) / freq; last = now; const double fdt = dt; if (dt > 0.1) dt = 0.1;
    if (!paused) time += dt * speed;
    // camera: the same feel as Abyssal Garden
    const double kq = 1 - exp(-dt * 30); lkx += mdx * 0.0022; lky += mdy * 0.0022; const double ax = lkx * kq, ay = lky * kq; lkx -= ax; lky -= ay;
    yaw += ax; pitch -= ay; pitch = pitch < -1.55 ? -1.55 : pitch > 1.55 ? 1.55 : pitch;
    const double sp = ks ? 12 : 3.5, k = 1 - exp(-dt * 4.5), mf = menu ? 0 : (double)kf - kb, mr = menu ? 0 : (double)kr - kl, mu = menu ? 0 : (double)ku - kd, cpv = cos(pitch), sy = sin(yaw), cw = cos(yaw);
    vx += ((sy * cpv * mf + cw * mr) * sp - vx) * k; vy += ((sin(pitch) * mf + mu) * sp - vy) * k; vz += ((-cw * cpv * mf + sy * mr) * sp - vz) * k;
    cx += vx * dt; cy += vy * dt; cz += vz * dt; cy = cy < -depth + 0.35 ? -depth + 0.35 : cy > -0.7 ? -0.7 : cy;
    if (redo) { makeSwap(); redo = false; }
    if (!drawFrame()) { if (swapE.width) redo = true; else SDL_Delay(50); }
    if (hud) {
      hN++; hudT += fdt;
      if (hudT > 0.5) {
        char t[256]; const double rays = (double)RW * RH * (rt ? samples * samples * 0.75 * 0.6 + 1 : 1) * hN / hudT;
        snprintf(t, sizeof t, "sea-rt  -  %.0f fps  |  light through waves %s  |  %d x %d rays per sand point  |  about %.0f million rays per second  |  picture %dx%d  |  wave speed %d%%", hN / hudT, !rt ? "off" : useRQ ? "ON (hardware ray tracing)" : "ON (flat mode)", samples, samples, rays / 1e6, RW, RH, int(speed * 100 + .5f));
        SDL_SetWindowTitle(win, t); hudT = 0; hN = 0;
      }
    }
  }
  vkDeviceWaitIdle(dev);
  return 0;
}
