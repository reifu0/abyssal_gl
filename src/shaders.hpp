// ============================================================================
// Abyssal Garden, OpenGL port: GLSL sources
// A translation of source/src/shaders.js (WGSL) of the WebGPU original (MIT, (c) 2026 Maksymilian Dendura).
// The renderer runs OpenGL with glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE), so clip space, texture rows and
// gl_FragCoord line up with WebGPU and the formulas below are the same as in the original.
// Each program is: "#version", a block of #defines made in app.cpp (LOW, SHADOW, WATER, RAYN, MSAA, ROWS, FAR),
// then the pieces named here.
// ============================================================================
#pragma once

static const char* const S_NOISE = R"glsl(
float ss(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }
float h31(vec3 p) { vec3 q = fract(p * vec3(.1031, .1030, .0973)); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 h33(vec3 p) { vec3 q = fract(p * vec3(.1031, .1030, .0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yxx) * q.zyx); }
float vn(vec3 p) {
  vec3 i = floor(p); vec3 f = fract(p); vec3 u = f * f * (3. - 2. * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1., 0., 0.)), u.x), mix(h31(i + vec3(0., 1., 0.)), h31(i + vec3(1., 1., 0.)), u.x), u.y),
             mix(mix(h31(i + vec3(0., 0., 1.)), h31(i + vec3(1., 0., 1.)), u.x), mix(h31(i + vec3(0., 1., 1.)), h31(i + vec3(1., 1., 1.)), u.x), u.y), u.z);
}
float fbm(vec3 p, int n) {
  float a = .5; float s = 0.; vec3 q = p;
  for (int i = 0; i < n; i++) { s += a * vn(q); q = q * 2.03 + vec3(17.1, 31.7, 5.3); a *= .5; }
  return s / (1. - 2. * a);
}
float wor(vec3 p) {
  vec3 i = floor(p); vec3 f = fract(p); float d = 9.;
  for (int x = -1; x <= 1; x++) { for (int y = -1; y <= 1; y++) { for (int z = -1; z <= 1; z++) {
    vec3 o = vec3(float(x), float(y), float(z)); vec3 r = o + h33(i + o) - f; d = min(d, dot(r, r));
  } } }
  return sqrt(d);
}
)glsl";

// ---------------------------------------------------------------- terrain density (compute)
static const char* const S_DENS = R"glsl(
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std140, binding = 0) uniform UB { uvec4 n; vec4 o; uvec4 c; } u;
layout(std430, binding = 1) buffer DB { float D[]; };
layout(std430, binding = 2) readonly buffer PB { vec4 P[]; };
float smax(float a, float b, float k) { float h = max(k - abs(a - b), 0.) / k; return max(a, b) + h * h * k * .25; }
float smin(float a, float b, float k) { return -smax(-a, -b, k); }
float seg2(vec2 p, vec2 a, vec2 b) { vec2 pa = p - a; vec2 ba = b - a; float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0., 1.); return length(pa - ba * h); }
float seg3(vec3 p, vec3 a, vec3 b) { vec3 pa = p - a; vec3 ba = b - a; float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0., 1.); return length(pa - ba * h); }
float dens(vec3 p) {
  vec3 w = vec3(fbm(p * .04 + 11., 3), fbm(p * .04 + 47., 3), fbm(p * .04 + 83., 3)) - .5;
  vec3 q = p + w * vec3(15., 6., 15.);
  float g0 = -45.5 + 7. * (fbm(vec3(q.xz * .011, 3.), 4) - .5) + 1.6 * (fbm(vec3(q.xz * .07, 9.), 3) - .5);
  float tn = 3. * (fbm(vec3(q.xz * .09, 2.), 3) - .5);
  float dm = -1e3; float de = 1e3;
  uint k = 0u;
  for (uint i = 0u; i < u.c.x; i++) {
    vec4 a = P[k]; vec4 b = P[k + 1u]; k += 2u;
    float yr = clamp((p.y - g0) / (b.y - g0), 0., 1.3);
    float e = seg2(q.xz, a.xy, a.zw) - b.x;
    e -= b.z * ss(.3, .92, yr) + 3. * (1. - yr) * (1. - yr) - b.w * ss(.0, .5, yr) * (1. - ss(.5, 1., yr));
    dm = smax(dm, smin(-e, b.y + tn - p.y, 3.), 2.5);
    de = min(de, e);
  }
  float clr = 0.;
  uint kc = (u.c.x + u.c.y + u.c.z) * 2u;
  for (uint i = 0u; i < u.c.w; i++) {
    vec4 a = P[kc + i * 2u]; vec4 b = P[kc + i * 2u + 1u];
    clr = max(clr, 1. - ss(0., b.y, seg2(q.xz, a.xy, a.zw) - b.x));
  }
  float rad = length(p.xz) + w.x * 14.;
  float n = fbm(vec3(q.xz * .0125, 1.7), 4);
  float ring = ss(156., 172., rad);
  float plat = max(ss(.5, .565, n) * (1. - clr), ring);
  float th = g0 + plat * mix(26. + 17. * fbm(vec3(q.xz * .03, 5.), 2), 60., ring);
  float d = smax(g0 + 4.5 * ss(10., 0., de) - p.y, dm, 3.);
  d = smax(d, (th - p.y) * .7, 3.);
  k = u.c.x * 2u;
  for (uint i = 0u; i < u.c.y; i++) {
    vec4 a = P[k]; vec4 b = P[k + 1u]; k += 2u;
    vec3 r = p + w * 3. - a.xyz;
    float cs = cos(a.w); float sn = sin(a.w);
    r = vec3(cs * r.x + sn * r.z, r.y / b.z, -sn * r.x + cs * r.z);
    d = smax(d, b.y - length(vec2(length(r.xy) - b.x, r.z)), 1.5);
  }
  float hg = p.y - g0;
  float rk = mix(.25, 1., ss(.5, 5., hg));
  d += rk * ((.5 - wor(p * .17 + w * 2.)) * 3.4 + (.5 - wor(p * .41 + 7.)) * 1.3 + (fbm(p * .3, 3) - .5) * 2.2);
  d += rk * 2.2 * (abs(fract(p.y * .21 + w.y * 2.2) - .5) - .25);
  for (uint i = 0u; i < u.c.z; i++) {
    vec4 a = P[k]; vec4 b = P[k + 1u]; k += 2u;
    d = smin(d, seg3(p + w * 2., a.xyz, b.xyz) - a.w, 2.);
  }
  return min(d, 3. - p.y);
}
void main() {
  uvec3 id = gl_GlobalInvocationID + uvec3(0u, 0u, u.n.w);   // n.w: first z slice of this dispatch
  if (any(greaterThanEqual(id, u.n.xyz))) { return; }
  float d = dens(u.o.xyz + vec3(id) * u.o.w);
  if (id.x == 0u || id.z == 0u || id.x == u.n.x - 1u || id.z == u.n.z - 1u || id.y == u.n.y - 1u) { d = -1.; }
  D[id.x + u.n.x * (id.y + u.n.y * id.z)] = d;
}
)glsl";

// ---------------------------------------------------------------- fullscreen helpers
static const char* const S_FSVS = R"glsl(
void main() { gl_Position = vec4(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID >> 1) * 4 - 1), 0., 1.); }
)glsl";
static const char* const S_EMPTYFS = "void main() {}\n";

// rock detail texture (tileable): rg = slope, b = height, a = mottling
static const char* const S_DETAIL = R"glsl(
out vec4 o_c;
float hp(vec2 p, float per) { return h31(vec3(p - per * floor(p / per), per)); }
float tn(vec2 p, float per) {
  vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3. - 2. * f);
  return mix(mix(hp(i, per), hp(i + vec2(1., 0.), per), u.x), mix(hp(i + vec2(0., 1.), per), hp(i + vec2(1., 1.), per), u.x), u.y);
}
float tf(vec2 uv, float per, int n) { float a = .5; float s = 0.; float pr = per; for (int i = 0; i < n; i++) { s += a * tn(uv * pr + float(i) * 7.3, pr); pr *= 2.; a *= .5; } return s / (1. - 2. * a); }
vec3 tw(vec2 p, float per) {
  vec2 i = floor(p); vec2 f = fract(p); vec2 d = vec2(9.); float id = 0.;
  for (int x = -1; x <= 1; x++) { for (int y = -1; y <= 1; y++) {
    vec2 o = vec2(float(x), float(y)); vec2 c = i + o; vec2 cw = c - per * floor(c / per);
    vec3 hh = h33(vec3(cw, per)); vec2 r = o + hh.xy - f; float l = dot(r, r);
    if (l < d.x) { d.y = d.x; d.x = l; id = hh.z; } else if (l < d.y) { d.y = l; }
  } }
  return vec3(sqrt(d), id);
}
float H(vec2 uv) {
  vec2 wq = uv + .11 * (vec2(tf(uv, 3., 4), tf(uv + .5, 3., 4)) - .5);
  float f = tf(wq, 3., 8);
  float r1 = 1. - abs(tf(wq + 1.7, 5., 6) * 2. - 1.);
  float cr = min(abs(tf(wq + 4.1, 4., 5) * 2. - 1.) * 7., 1.);
  float cr2 = min(abs(tf(wq.yx + 2.3, 9., 4) * 2. - 1.) * 9., 1.);
  vec3 pt = tw(wq * 29., 29.);
  float pit = (1. - ss(.0, .34, pt.x)) * step(.62, pt.z);
  return f * .50 + r1 * r1 * .24 + cr * cr2 * .26 - pit * .07;
}
void main() {
  vec2 uv = gl_FragCoord.xy / 1024.; float e = 1. / 1024.;
  float h = H(uv);
  float gx = H(uv + vec2(e, 0.)) - H(uv - vec2(e, 0.)); float gy = H(uv + vec2(0., e)) - H(uv - vec2(0., e));
  vec2 s = clamp(vec2(gx, gy) * 1024. * .5 * .075, vec2(-1.), vec2(1.));
  o_c = vec4(-s * .5 + .5, h, tf(uv + 3.7, 3., 5));
}
)glsl";

// bloom chain; BLIT is 0 (first downsample, weighted), 1 (downsample) or 2 (upsample)
static const char* const S_BLIT = R"glsl(
layout(binding = 9) uniform sampler2D t;
out vec4 o_c;
vec2 uvOf(vec4 fc, float k) { return fc.xy * k / vec2(textureSize(t, 0)); }
vec4 kar(vec3 c) { float w = 1. / (1. + max(c.r, max(c.g, c.b))); return vec4(c * w, w); }
void main() {
  vec4 fc = gl_FragCoord;
#if BLIT == 0
  vec2 uv = uvOf(fc, 2.); vec2 e = 1. / vec2(textureSize(t, 0));
  vec4 a = kar(min(textureLod(t, uv + e * vec2(-1., -1.), 0.).rgb, vec3(24.)));
  vec4 b = kar(min(textureLod(t, uv + e * vec2(1., -1.), 0.).rgb, vec3(24.)));
  vec4 c = kar(min(textureLod(t, uv + e * vec2(-1., 1.), 0.).rgb, vec3(24.)));
  vec4 d = kar(min(textureLod(t, uv + e * vec2(1., 1.), 0.).rgb, vec3(24.)));
  vec4 m = a + b + c + d;
  o_c = vec4(m.rgb / m.a, 1.);
#else
#if BLIT == 1
  vec2 uv = uvOf(fc, 2.); vec2 e = 1. / vec2(textureSize(t, 0));
#else
  vec2 uv = uvOf(fc, .5); vec2 e = .75 / vec2(textureSize(t, 0));
#endif
  o_c = (textureLod(t, uv + e * vec2(-1., -1.), 0.) + textureLod(t, uv + e * vec2(1., -1.), 0.)
       + textureLod(t, uv + e * vec2(-1., 1.), 0.) + textureLod(t, uv + e * vec2(1., 1.), 0.)) * .25;
#endif
}
)glsl";

// animated water texture: r = caustic, ba = surface slope
static const char* const S_WATER = R"glsl(
uniform vec4 tm;
out vec4 o_c;
float caus(vec2 uv, float t) {
  vec2 p = uv * 6.2831853;
  vec2 i = p; float c = 0.;
  for (int n = 1; n <= 5; n++) {
    float tt = t * (1. - 3.5 / float(n));
    i = p + vec2(cos(tt - i.x) + sin(tt + i.y), sin(tt - i.y) + cos(tt + i.x));
    float s = sin(i.x + tt); float k = cos(i.y + tt);
    c += abs(s * k) / (1.25 * sqrt(s * s + k * k) + 1e-4);
  }
  c = 1.17 - pow(c / 5., 1.4);
  return pow(abs(c), 8.);
}
const vec3 WK[10] = vec3[10](vec3(1., 2., 1.), vec3(-2., 1., .9), vec3(3., 1., .6), vec3(1., -4., .5), vec3(4., 3., .4),
  vec3(-3., 5., .32), vec3(6., -2., .28), vec3(5., 7., .2), vec3(-8., 3., .18), vec3(2., 11., .14));
void main() {
  vec2 uv = gl_FragCoord.xy / float(WATER); float t = tm.x;
  float c = caus(uv, t * .45 + 23.);
  vec2 wu = uv + .02 * vec2(sin(6.2831853 * (uv.y * 2. + .1 * t)), cos(6.2831853 * (uv.x * 3. - .07 * t)));
  vec2 s = vec2(0.);
  for (int i = 0; i < 10; i++) {
    vec3 k = WK[i];
    s += k.xy * k.z * cos(dot(k.xy, wu) * 6.2831853 + t * (.5 + .35 * sqrt(length(k.xy))) * ((i & 1) == 0 ? 1. : -1.) + float(i) * 1.7);
  }
  o_c = vec4(c, c, s * .06);
}
)glsl";

// ---------------------------------------------------------------- shared scene code
static const char* const S_G = R"glsl(
layout(std140, binding = 0) uniform GB { mat4 vp; mat4 sm; vec4 cam; vec4 right; vec4 up; vec4 fwd; vec4 sun; vec4 res; vec4 mis; } g;
const vec3 SIG = vec3(.058, .0235, .0195);
const vec3 KD = vec3(.056, .0245, .0170);
const vec3 WCOL = vec3(.16, .58, .90);
const vec3 KDZ = vec3(.034, .023, .018);
const vec3 PCOL = vec3(.58, .66, .98);
const vec3 SUNC = vec3(1.7, 1.6, 1.45);
const float TAU = 6.2831853;
float sat(float x) { return clamp(x, 0., 1.); }
float ss(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715)))); }
float hs(float x) { return fract(sin(x * 127.1) * 43758.5453); }
vec3 kd(float z) { return mix(KD, KDZ, z); }
vec3 sg(float z) { return mix(SIG, vec3(.034, .026, .022), z); }
vec4 fin(vec3 c) { return vec4(min(max(c, vec3(0.)), vec3(40.)), 1.); }
const vec3 KDF = vec3(.043, .045, .042);
vec3 fogIn(vec3 ro, vec3 rd, float d, float z, vec3 sun) {
  vec3 k = mix(KD, KDF, z);
  vec3 a = sg(z) - k * rd.y;
  vec3 I = (1. - exp(-a * d)) / a;
  float mu = max(dot(rd, sun), 0.);
  float m2 = mu * mu;
  return mix(WCOL, PCOL, z) * sg(z) * exp(k * ro.y) * I * (1.22 + .3 * m2 * m2);
}
)glsl";

static const char* const S_B = R"glsl(
layout(binding = 0) uniform sampler2DShadow tSh;
layout(binding = 1) uniform sampler2D tW;
layout(binding = 2) uniform sampler2D tD;
layout(binding = 3) uniform sampler3D tV;
layout(binding = 4) uniform sampler2D tM;
vec3 shUV(vec3 p) { vec4 s = g.sm * vec4(p, 1.); return vec3(s.x * .5 + .5, .5 - s.y * .5, s.z - .0007); }
float shadow1(vec3 p) { vec3 s = shUV(p); return textureLod(tSh, s, 0.); }
float shadow4(vec3 p) {
  vec3 s = shUV(p); float e = 1.8 / float(SHADOW);
  return (textureLod(tSh, vec3(s.xy + vec2(-e, -e), s.z), 0.) + textureLod(tSh, vec3(s.xy + vec2(e, -e), s.z), 0.)
        + textureLod(tSh, vec3(s.xy + vec2(-e, e), s.z), 0.) + textureLod(tSh, vec3(s.xy + vec2(e, e), s.z), 0.)) * .25;
}
float shadow9(vec3 p) {
#if LOW
  return shadow1(p);
#else
  vec3 s = shUV(p); float e = 2.1 / float(SHADOW); float a = 0.;
  for (int x = -1; x <= 1; x++) { for (int y = -1; y <= 1; y++) { a += textureLod(tSh, vec3(s.xy + vec2(float(x), float(y)) * e, s.z), 0.); } }
  return a / 9.;
#endif
}
vec2 cuv(vec3 p) { return p.xz - g.sun.xz * (p.y / g.sun.y); }
vec3 caus(vec3 p, float d) {
  vec2 q = cuv(p);
  vec2 o = vec2(.004, .0025);
  vec3 a = vec3(texture(tW, q / 3.3 + o).r, texture(tW, q / 3.3).r, texture(tW, q / 3.3 - o).r);
  float b = texture(tW, q.yx / 6.9 + .37).r;
  float sn = g.mis.w;   // 1 with the sun extra: crisper, brighter caustic lines
  vec3 c = min(pow(a, vec3(2.3 + .9 * sn)) * (5. + 7. * sn) * (.45 + b * 1.3), vec3(4. + 3. * sn));
  return mix(c, vec3(.33), ss(35., 100., d));
}
float caus2(vec3 p, float d) {
  vec2 q = cuv(p);
  float sn = g.mis.w;
  float c = min(pow(texture(tW, q / 4.1).r, 1.4 + .5 * sn) * (2.6 + 1.6 * sn) * (.45 + texture(tW, q.yx / 6.9 + .37).r * 1.3), 2.6 + 1.4 * sn);
  return mix(c, .33, ss(35., 100., d));
}
vec3 sunE(float y, float z) { return SUNC * exp(kd(z) * (min(y, 0.) / g.sun.y)) * (.5 + .5 * sat(-y / 30.)); }
vec4 vol(vec3 p) { return textureLod(tV, (p - vec3(-192., -56., -192.)) / vec3(384., 60., 384.), 0.); }
vec3 amb(vec3 p, vec3 n, float sky, float z) {
  float up = n.y * .5 + .5;
  return mix(vec3(.22, .60, .80), vec3(.34, .56, .82), z) * exp(kd(z) * min(p.y, 0.) * 1.2) * (.3 + .7 * sky) * (.24 + .76 * up * up) * 1.3 * (.55 + .45 * sat(-p.y / 30.)) + vec3(.003, .010, .016);
}
float zone(vec3 p) { return mix(g.sun.w, textureLod(tM, p.xz / 384. + .5, 0.).b, .2); }
vec3 side(vec3 p, vec3 n, float open, float z) { return mix(WCOL, PCOL, z) * exp(kd(z) * min(p.y, 0.)) * open * (1. - abs(n.y)) * .7; }
// skylight at most 150 m along the ray: past that, terrain and the background behind it get the same haze
vec3 fog(vec3 c, vec3 wp, float z) {
  vec3 v = wp - g.cam.xyz; float d = length(v); vec3 rd = v / d;
  return c * exp(-sg(z) * d) * ss(230., 185., d) + fogIn(g.cam.xyz, rd, d, z, g.sun.xyz) * (.58 + .42 * vol(g.cam.xyz + rd * min(d, 150.)).g);
}
vec3 qrot(vec4 q, vec3 v) { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
)glsl";

// ---------------------------------------------------------------- solid meshes (terrain, rocks, set pieces, sponges, coral)
static const char* const S_SOLID_VS = R"glsl(
layout(location = 0) in vec3 i_p; layout(location = 1) in vec4 i_n; layout(location = 2) in vec4 i_a; layout(location = 3) in vec4 i_b; layout(location = 4) in vec4 i_c;
out vec3 v_wp; out vec3 v_n; out vec3 v_op; out vec3 v_on; flat out vec4 v_m; flat out vec4 v_q; out float v_ao;
void main() {
  float sc = i_a.w;
  if (i_c.x < 1.5 && i_c.z > 1.5 && g.res.x > 0.) { sc *= 1. - ss(i_c.z * .7, i_c.z, distance(i_a.xyz, g.cam.xyz) / g.mis.z); }
  vec3 w = i_a.xyz + qrot(i_b, i_p * sc);
  w.y += sin(g.cam.w * .3 + i_c.y * 40.) * i_c.w;
  gl_Position = g.vp * vec4(w, 1.); v_wp = w; v_n = qrot(i_b, i_n.xyz); v_op = i_p * i_a.w + i_c.y * 37.; v_on = i_n.xyz;
  v_m = i_c; v_q = i_b; v_ao = i_n.w;
}
)glsl";
static const char* const S_SOLID_FS = R"glsl(
in vec3 v_wp; in vec3 v_n; in vec3 v_op; in vec3 v_on; flat in vec4 v_m; flat in vec4 v_q; in float v_ao;
out vec4 o_c;
struct TP { float h; float c; vec3 n; };
TP tri(vec3 p, vec3 n, float s) {
  vec3 w = pow(abs(n), vec3(4.)); w /= (w.x + w.y + w.z);
  vec4 x = texture(tD, p.zy * s); vec4 y = texture(tD, p.xz * s); vec4 z = texture(tD, p.xy * s);
  TP o;
  o.h = x.b * w.x + y.b * w.y + z.b * w.z;
  o.c = x.a * w.x + y.a * w.y + z.a * w.z;
  vec2 a = x.rg * 2. - 1.; vec2 b = y.rg * 2. - 1.; vec2 c = z.rg * 2. - 1.;
  o.n = vec3(0., a.y, a.x) * w.x + vec3(b.x, 0., b.y) * w.y + vec3(c.x, c.y, 0.) * w.z;
  return o;
}
void main() {
  int mat = int(v_m.x + .5); float sd = v_m.y; float fl_ = gl_FrontFacing ? 1. : -1.;
  vec3 on = normalize(v_on) * fl_; vec3 n0 = normalize(v_n) * fl_;
  float dist = length(v_wp - g.cam.xyz);
  float ts = mat >= 2 ? v_m.z : 1.;
  TP A = tri(v_op, on, .1 * ts); TP B = tri(v_op, on, .43 * ts); TP C = tri(v_op, on, 1.9 * ts); TP F = tri(v_op, on, 6.7 * ts); float fk = ss(10., 1.5, dist) * float(mat <= 1);
  vec4 Wd = texture(tD, vec2(v_op.x * .06, (v_op.y + v_op.z) * .7));
  float big = texture(tD, v_op.xz * .013 + v_op.y * .021).a;
  float big2 = texture(tD, v_op.zx * .031 + v_op.y * .043 + .37).a;
  float sgro = 0.;
  vec4 sk = texture(tD, vec2((v_op.x + v_op.z) * .33, v_op.y * .035));
  vec4 sk2 = texture(tD, vec2((v_op.x - v_op.z) * 1.1, v_op.y * .11));
  vec4 gm = texture(tM, v_wp.xz / 384. + .5);
  vec3 ca = caus(v_wp, dist);
  float hgt = A.h * .5 + B.h * .35 + C.h * .15;
  float bump = 1.7; float gloss = .1; vec3 alb = vec3(0.); vec3 emi = vec3(0.); float vao = 1.; float flu = 0.;
  float flt = ss(.72, .93, n0.y);
  if (mat <= 1) {
    // layered rock: grey / olive / brown beds, warm encrustation patches, algae on up-facing parts
    float st = v_op.y * .55 + A.h * 1.6 + big * 5. + big2 * 3.;
    float bed = hs(floor(st)); float sf = fract(st);
    alb = mix(vec3(.11, .12, .13), vec3(.33, .30, .25), sat(A.c * 1.5 - .25));
    alb = mix(alb, mix(vec3(.26, .19, .10), vec3(.20, .22, .14), bed), ss(.42, .66, big) * .7);
    alb *= mix(.72, 1.15, bed) * (1. - .45 * ss(.12, .0, sf) * (1. - abs(on.y)));
    float enc = ss(.46, .6, big2 * .6 + B.c * .5) * ss(.3, .6, hgt);
    alb = mix(alb, mix(vec3(.34, .07, .10), vec3(.40, .25, .07), ss(.45, .6, A.c)) * (.5 + .8 * B.h), enc * .75);
    alb = mix(alb, vec3(.50, .50, .46) * (.5 + .7 * C.h), ss(.60, .70, B.c * .6 + C.c * .5) * .5);
    float alg = ss(-.1, .6, n0.y) * ss(.3, .52, B.c * .55 + big * .5);
    alb = mix(alb, vec3(.035, .14, .07), alg * .8);
    alb *= (.22 + 1.3 * hgt) * mix(1., .62 + .76 * F.h, fk);
    sgro = -ss(.14, .0, sf) * (1. - abs(on.y)) * 1.2;
    if (mat == 0) {
      alb = mix(alb, vec3(.13, .15, .14) * (.55 + .6 * B.h), flt * gm.a * .7);
      float mg = flt * sat(gm.r * 1.5 - .45 + (B.c - .5) * 1.6) * ss(.35, .6, A.h) * ss(-34., -40., v_wp.y);
      alb = mix(alb, vec3(.20, .02, .12) * (.4 + .9 * B.h), mg * .8);
      flu = mg * .35;
      alb = mix(alb, alb * vec3(.85, .8, 1.4) + vec3(.015, .0, .05), gm.b * .8);
    }
  } else if (mat == 2) {
    // whale fluke: smooth pale stone with dark streaks running along its length
    alb = mix(vec3(.42, .47, .48), vec3(.10, .13, .15), ss(.40, .62, sk.a * .6 + sk2.b * .5)) * (.75 + .3 * B.h);
    alb = mix(alb, vec3(.60, .64, .62), ss(.62, .75, sk2.a) * .5);
    gloss = .9; bump = .3;
  } else if (mat == 3) {
    alb = mix(vec3(.13, .085, .05), vec3(.36, .25, .14), Wd.b) * (.6 + .5 * B.h);
    float pk = fract(atan(v_op.z, 2. - v_op.y) * 7.);
    alb *= .35 + .65 * ss(0., .12, min(pk, 1. - pk));
    alb = mix(alb, vec3(.08, .22, .16), ss(.5, .7, A.c) * .6);
    gloss = .2; bump = .7;
  } else if (mat == 4) {
    float hue = fract(sd * 7.31);
    alb = mix(vec3(.60, .17, .08), vec3(.64, .35, .10), fract(hue * 3.));
    if (hue > .75) { alb = vec3(.44, .18, .42); }
    alb *= (.45 + .75 * B.h) * (.7 + .3 * C.h);
    vao = v_ao * v_ao; gloss = .2; bump = 1.4; flu = .55;
  } else {
    float hue = fract(sd * 5.73);
    alb = mix(vec3(.80, .08, .10), vec3(.90, .22, .40), fract(hue * 4.));
    if (hue > .7) { alb = vec3(.88, .42, .10); }
    if (hue > .9) { alb = vec3(.55, .22, .75); }
    alb *= (.4 + .8 * B.h) * (.5 + .9 * v_ao * v_ao);
    alb = mix(alb, vec3(1., .75, .6), ss(.8, 1., v_ao) * .35);
    emi = alb * .01; flu = .75; gloss = .25; bump = 1.5;
  }
  float rip = mat == 0 ? flt * gm.a * cos((v_wp.x * .8 + v_wp.z * .35) * 5. + A.c * 9.) * .65 : 0.;
  vec3 N = normalize(qrot(v_q, normalize(on + (A.n * .85 + B.n * .65 + C.n * .45 * ss(60., 12., dist) + F.n * .5 * fk) * bump + vec3(.8, sgro, .35) * vec3(rip, 1., rip))));
  vec3 L = g.sun.xyz; vec3 V = normalize(g.cam.xyz - v_wp);
  vec4 v1 = vol(v_wp + n0 * 1.5); vec4 v2 = vol(v_wp + n0 * 4.5);
  float ao = (sat((v1.r - .5) * 8.) * .55 + sat((v2.r - .5) * 2.7) * .45) * vao * ss(.12, .6, hgt);
  float z = zone(v_wp);
  vec3 E = sunE(v_wp.y, z) * shadow9(v_wp + n0 * .35);
  float ndl = sat(dot(N, L));
  vec3 am = (amb(v_wp, N, v1.g, z) + side(v_wp, N, sat((v2.r - .5) * 2.7), z)) * ao;
  vec3 dl = E * ndl * (.10 + mix(vec3(.33), ca, ss(.1, .45, dot(n0, L))) * 2.5);
  vec3 c = alb * (dl + am) + emi + alb * flu * dot(dl + am, vec3(.1, .5, .5));
  vec3 H = normalize(V + L);
  c += E * (.25 + ca) * pow(sat(dot(N, H)), mix(10., 70., gloss)) * gloss * ndl * 1.8;
  c += (amb(v_wp, reflect(-V, N), v1.g, z) + side(v_wp, reflect(-V, N), sat((v2.r - .5) * 2.7), z)) * ao * (.08 + gloss) * .6 * pow(1. - sat(dot(N, V)), 2.5);
  o_c = fin(fog(c, v_wp, z));
}
)glsl";

// ---------------------------------------------------------------- leaves (kelp, grasses, ground cover)
static const char* const S_LEAF_COMMON = R"glsl(
vec2 sway(vec2 p, float h, float t) {
  float ph = dot(p, vec2(.031, .017));
  float a = .024 * pow(max(h, 0.), 1.25);
  return a * (vec2(sin(t * .5 + ph + h * .09), cos(t * .37 + ph * 1.3 + h * .07)) + .35 * vec2(sin(t * 1.3 + ph * 3. + h * .3), cos(t * 1.1 + ph * 2. + h * .23)));
}
float shape2(float v) { return sin(3.14159 * sat(v)); }
vec3 pal(float h) {
  if (h < .3) { return vec3(1., .62, .08); }
  if (h < .6) { return vec3(.12, 1., .22); }
  if (h < .8) { return vec3(.2, .85, 1.); }
  return vec3(1., .3, .8);
}
)glsl";
static const char* const S_LEAF_VS = R"glsl(
layout(location = 0) in vec4 i_a; layout(location = 1) in vec4 i_b; layout(location = 2) in vec4 i_c;
out vec3 v_wp; out vec3 v_n; out vec2 v_uv; flat out vec3 v_col; flat out vec4 v_pr; flat out vec2 v_sd; flat out vec3 v_spc;
void main() {
  int vi = gl_VertexID;
  float u = float(vi & 1) * 2. - 1.; float v = sin(float(vi >> 1) / (float(ROWS) - 1.) * 1.5708);
  int ty = int(i_c.x * 255. + .5); float s1 = i_c.y; float s2 = i_c.z;
  float t = g.cam.w;
  float len = i_a.w; float hA = i_b.w;
  float cy = cos(i_b.x); float sy = sin(i_b.x); float ct = cos(i_b.y); float st = sin(i_b.y);
  vec3 d = vec3(st * cy, ct, st * sy); vec3 pe = vec3(ct * cy, -st, ct * sy); vec3 sd = vec3(-sy, 0., cy);
  // per type: x sparkle prob, y translucency, z iridescence, w emissive
  vec3 col = vec3(0.); vec4 pr = vec4(0.); vec3 spc = vec3(0.); vec2 shp = vec2(.75, .7); float wav = 1.; float fls = 1.;
  float hsel = hs(s1 * 13.7 + s2 * 71.3);
  switch (ty) {
    case 0: col = mix(vec3(.11, .125, .022), vec3(.04, .10, .04), s1); col = mix(col, vec3(.25, .17, .025), step(.72, s2)); pr = vec4(.24, .9, 0., 0.); spc = pal(hsel * .72); shp = vec2(.5, .32); wav = 1.9; break;
    case 1: col = vec3(.10, .11, .035); pr = vec4(0., .2, 0., 0.); shp = vec2(.05, .1); wav = .3; fls = .3; break;
    case 2: col = mix(vec3(.05, .20, .16), vec3(.12, .26, .22), s1); col = mix(col, vec3(.30, .14, .24), step(.85, s2)); pr = vec4(.05, 1.0, .25, 0.); spc = vec3(.6, 1., .9); shp = vec2(.45, .35); wav = 2.2; break;
    case 3: col = mix(vec3(.02, .05, .065), vec3(.05, .03, .08), s1); col = mix(col, vec3(.09, .03, .09), step(.8, s2)); pr = vec4(.2, .85, .55, .02); spc = mix(vec3(.5, .35, 1.), vec3(.2, 1., .7), step(.6, hsel)); shp = vec2(.7, .6); wav = 2.4; break;
    case 4: col = mix(vec3(.30, .15, .02), vec3(.42, .25, .04), s1); pr = vec4(.2, 1., .1, 0.); spc = vec3(1., .85, .5); shp = vec2(.5, .4); wav = 1.8; break;
    case 5: col = mix(vec3(.85, .05, .40), vec3(.60, .10, .80), step(.7, s1)); col = mix(col, vec3(.95, .25, .55), step(.75, s2)); pr = vec4(.22, .8, 0., .30); spc = vec3(1., .35, .8); shp = vec2(.6, .6); fls = 2.; break;
    case 6: col = mix(vec3(.80, .16, .16), vec3(.92, .36, .42), s1); pr = vec4(.06, 1., 0., .10); spc = vec3(1., .5, .5); shp = vec2(.4, .3); wav = 2.; break;
    default: col = mix(vec3(.05, .40, .36), vec3(.10, .52, .58), s1); pr = vec4(.1, .9, .2, .04); spc = vec3(.3, 1., .9); shp = vec2(.6, .5); break;
  }
  pr.x = step(hs(s1 * 91.7 + s2 * 37.1 + i_b.x), pr.x);
  float k = (i_c.w - .3) * 2.0 + sin(t * (.8 + s1) * fls + s2 * 40. + hA * .25) * .10 * fls;
  float wph = v * (3. + 5. * s2) + s1 * 30. + t * 1.1;
  float wv = sin(wph) * .12 * wav;
  float kq = k * 1.7; float ka = abs(kq) < .06 ? .06 : kq;
  float sK = sin(ka * v); float cK = cos(ka * v);
  vec3 c = i_a.xyz + len * (d * (sK / ka) + pe * ((1. - cK) / ka + wv * v));
  float sl = sK + wv + cos(wph) * .10 * wav * v * (3. + 5. * s2);
  vec3 N = normalize(pe * cK - d * sl); vec3 T0 = normalize(d * cK + pe * sl);
  float tw = (s1 - .5) * 2.4 * v + sin(t * .9 + s2 * 20.) * .25 * v;
  vec3 S = sd * cos(tw) + N * sin(tw); vec3 N2 = N * cos(tw) - sd * sin(tw);
  float shape = pow(max(sin(3.14159 * pow(v, shp.x)), 0.), shp.y);
  bool shp_ = g.res.x == 0.;
  float cd = distance(i_a.xyz, g.cam.xyz); float farD = float(FAR) * g.mis.z;
  float nearK = shp_ ? 0. : 1. - ss(26., 40., cd);
  float farK = shp_ ? 1. : (1. - ss(farD * .8, farD, cd)) * ss(.6, 2.2, distance(c, g.cam.xyz)) * ss(len * 1.1 + .5, len * 2.2 + 1.2, distance(i_a.xyz + d * (len * .5), g.cam.xyz));
  float ruf = sin(v * 10. + s2 * 30. + t * .6) * i_b.z * .36 * u * shape2(v) * nearK;
  vec3 p = c + S * (u * farK * (shp_ ? (ty == 1 ? 0. : max(i_b.z * .5, .09) * shape) : i_b.z * .5 * shape));
  p += N2 * ruf;
  vec2 sw = sway(i_a.xz, hA + (p.y - i_a.y), t);
  p.x += sw.x; p.z += sw.y;
  gl_Position = g.vp * vec4(p, 1.); v_wp = p; v_n = normalize(N2 + S * u * .55 - T0 * cos(v * 10. + s2 * 30. + t * .6) * u * .7 * nearK); v_uv = vec2(u, v);
  v_col = col; v_pr = pr; v_sd = vec2(s1, s2); v_spc = spc;
}
)glsl";
static const char* const S_GLINT_VS = R"glsl(
layout(location = 0) in vec4 a; layout(location = 1) in vec4 b;
out vec2 v_uv; flat out vec3 v_col;
void main() {
  int vi = gl_VertexID;
  vec2 q = vec2(float(vi & 1), float(vi >> 1)) * 2. - 1.; float t = g.cam.w;
  vec3 p = a.xyz; vec2 sw = sway(a.xz, a.w, t); p.x += sw.x; p.z += sw.y;
  p += .1 * vec3(sin(t * .7 + b.x * 50.), sin(t * .9 + b.x * 70.), cos(t * .8 + b.x * 90.));
  float d = length(p - g.cam.xyz);
  v_uv = vec2(0.); v_col = vec3(0.);
  if (d > 120. || dot(p - g.cam.xyz, g.fwd.xyz) < -1.) { gl_Position = vec4(0., 0., 2., 1.); return; }
  float tw = pow(.5 + .5 * sin(t * (.35 + .9 * hs(b.x)) + b.x * 100.), 4.);
  float sz = min(max(b.z, d * .0026), d * .0045);
  vec3 w = p + (g.right.xyz * q.x + g.up.xyz * q.y) * sz;
  gl_Position = g.vp * vec4(w, 1.); v_uv = q;
  float z = zone(p);
  float lit = .3 + 1.8 * shadow1(p) * sunE(p.y, z).g;
  float e = b.z / sz;
  v_col = pal(b.y) * (.12 + tw * 1.7) * lit * e * e * exp(-SIG.g * d) * ss(.4, 1.5, d) * 17.;
}
)glsl";
static const char* const S_GLINT_FS = R"glsl(
in vec2 v_uv; flat in vec3 v_col;
out vec4 o_c;
void main() {
  float r = dot(v_uv, v_uv);
  o_c = vec4(min(v_col * exp(-r * 7.) * (1. - ss(.7, 1., r)), vec3(10.)), 0.);
}
)glsl";
static const char* const S_LEAF_FS = R"glsl(
in vec3 v_wp; in vec3 v_n; in vec2 v_uv; flat in vec3 v_col; flat in vec4 v_pr; flat in vec2 v_sd; flat in vec3 v_spc;
out vec4 o_c;
void main() {
  float dist = length(v_wp - g.cam.xyz);
  float ca = caus2(v_wp, dist);
  vec3 n = normalize(v_n); if (!gl_FrontFacing) { n = -n; }
  vec3 V = normalize(g.cam.xyz - v_wp); vec3 L = g.sun.xyz;
  float z = zone(v_wp);
  vec4 lt = texture(tD, vec2(v_uv.x * .13 + v_sd.x * 3.7, v_uv.y * .8 + v_sd.y * 5.3));
  vec4 vv = vol(v_wp + vec3(0., .8, 0.));
  vec3 E = sunE(v_wp.y, z) * shadow1(v_wp + L * .3);
  float ndl = dot(n, L);
  vec3 alb = v_col * (.72 + .28 * ss(0., .25, abs(v_uv.x))) * mix(.5, 1.12, v_uv.y) * (1. - .45 * ss(30., 8., dist) * ss(.6, 1., sin(v_uv.y * 40. - abs(v_uv.x) * 7. + v_sd.x * 40.))) * (.58 + .42 * ss(0., .13, abs(v_uv.x))) * (.5 + 1.0 * lt.b) * (.65 + .7 * lt.a);
  float ndv = sat(dot(n, V));
  vec3 ir = .5 + .5 * cos(TAU * (vec3(0., .33, .67) + ndv * 1.1 + v_sd.x * .22 + v_uv.y * .5 + .55));
  alb = mix(alb, alb * .5 + ir * vec3(.15, .13, .30), v_pr.z * (1. - ndv) * .8);
  float tr = (max(-ndl, 0.) * .85 + .15) * v_pr.y;
  vec3 trc = alb * mix(vec3(1.), vec3(1.5, 1.4, .75), sat(v_pr.y) * (1. - v_pr.z));
  float aov = sat((vv.r - .5) * 6.) * mix(.4, 1., v_uv.y);
  vec3 am = (amb(v_wp, n, vv.g, z) + amb(v_wp, -n, vv.g, z) * v_pr.y * .55 * vec3(1.1, 1.15, .7) + side(v_wp, n, sat((vv.r - .5) * 4.), z) * .6) * (.3 + .7 * aov);
  vec3 c = E * (.06 + ca * 1.5) * (alb * max(ndl, 0.) + trc * tr) + alb * am;
  vec3 H = normalize(V + L);
  c += E * (pow(sat(dot(n, H)), 40.) * (.45 + ir * v_pr.z * 2.) + pow(sat(dot(n, H)), 9.) * .07) + am * ir * v_pr.z * pow(1. - ndv, 3.) * 1.5;
  c += E * trc * v_pr.y * pow(sat(dot(-V, L)), 3.) * 1.2;
  c += alb * v_pr.w * (.5 + 3. * dot(am + E * .3, vec3(.1, .5, .5)));
  // sparkle: whole-leaf glints that twinkle slowly
  float tw = pow(.5 + .5 * sin(g.cam.w * (.5 + v_sd.y * 1.4) + v_sd.x * 90.), 5.);
  float m = ss(.2, .0, abs(v_uv.y - (.35 + .45 * v_sd.y))) * (1. - v_uv.x * v_uv.x);
  float lit = .35 + E.g * 1.2;
  c += v_spc * v_pr.x * (.1 + tw) * m * lit * .6;
  o_c = fin(fog(c, v_wp, z));
}
)glsl";

// ---------------------------------------------------------------- fish + mantas
static const char* const S_ANIM_IO_VS = R"glsl(
layout(location = 0) in vec3 i_p; layout(location = 1) in vec4 i_n; layout(location = 2) in vec4 i_a; layout(location = 3) in vec4 i_b;
out vec3 v_wp; out vec3 v_n; out vec3 v_op; flat out float v_sd; out float v_lt;
)glsl";
static const char* const S_ANIM_IO_FS = R"glsl(
in vec3 v_wp; in vec3 v_n; in vec3 v_op; flat in float v_sd; in float v_lt;
out vec4 o_c;
)glsl";
static const char* const S_FISH_VS = R"glsl(
void main() {
  float s = i_b.x; vec3 h = vec3(hs(s), hs(s + .37), hs(s + .71));
  float R = i_a.w; float t = g.cam.w;
  float ta = t * i_b.y + i_b.w * 6.3 + (h.x - .5) * (26. / R);
  float ph = i_b.w * 17.;
  vec3 P = i_a.xyz + vec3(R * cos(ta), 2.2 * sin(3. * ta + ph), R * .6 * sin(ta));
  vec3 T = normalize(vec3(-R * sin(ta), 6.6 * cos(3. * ta + ph), R * .6 * cos(ta))) * sign(i_b.y);
  vec3 S = normalize(cross(vec3(0., 1., 0.), T)); vec3 Up = cross(T, S);
  vec3 off = S * ((h.y - .5) * 5. + sin(t * .6 + s * 40.) * .5) + Up * ((h.z - .5) * 3.2 + cos(t * .5 + s * 31.) * .4);
  vec3 l = i_p * i_b.z * (.75 + .5 * h.z);
  l.z += sin(t * 9. + s * 50. + l.x * 5.) * .22 * (.25 * i_b.z - l.x);
  vec3 w = P + off + T * l.x + Up * l.y + S * l.z;
  gl_Position = g.vp * vec4(w, 1.); v_wp = w; v_n = T * i_n.x + Up * i_n.y + S * i_n.z; v_op = i_p; v_sd = s;
  v_lt = shadow1(w);
}
)glsl";
static const char* const S_FISH_FS = R"glsl(
void main() {
  vec3 n = normalize(v_n); vec3 L = g.sun.xyz; vec3 V = normalize(g.cam.xyz - v_wp);
  float z = zone(v_wp); vec4 vv = vol(v_wp);
  vec3 alb = mix(vec3(.50, .68, .80), vec3(.10, .22, .40), ss(-.05, .2, v_op.y));
  alb = mix(alb, vec3(.95, .8, .3), step(.86, fract(v_sd * 7.7)) * .6);
  vec3 E = sunE(v_wp.y, z) * v_lt;
  vec3 c = alb * (E * (.25 + .75 * sat(dot(n, L))) + amb(v_wp, n, vv.g, z) * 1.3);
  c += E * pow(sat(dot(n, normalize(V + L))), 24.) * 1.6 + vec3(.3, .6, .7) * pow(1. - sat(dot(n, V)), 3.) * .25 * vv.g;
  o_c = fin(fog(c, v_wp, z));
}
)glsl";
static const char* const S_MANTA_VS = R"glsl(
void main() {
  float t = g.cam.w; float R = i_a.w; float sz = i_b.z;
  float ta = t * i_b.y + i_b.x;
  vec3 P = i_a.xyz + vec3(R * cos(ta), 2.5 * sin(2. * ta + i_b.w), R * .75 * sin(ta));
  vec3 T = normalize(vec3(-R * sin(ta), 5. * cos(2. * ta + i_b.w) * 1., R * .75 * cos(ta))) * sign(i_b.y);
  vec3 S = normalize(cross(vec3(0., 1., 0.), T)); vec3 Up = cross(T, S);
  float bank = -.28 * sign(i_b.y);
  vec3 S2 = S * cos(bank) + Up * sin(bank); Up = Up * cos(bank) - S * sin(bank); S = S2;
  float u = i_n.w; float au = abs(u);
  float fp = t * 1.25 + i_b.w * 5. - au * 1.2;
  float amp = .36 * pow(au, 1.6);
  vec3 l = i_p;
  l.y += amp * sin(fp) - .1 * sin(t * 1.25 + i_b.w * 5.);
  float tail = ss(-.5, -1.9, l.z) * step(au, .001);
  l.x += tail * sin(t * .8 + l.z * 2.) * .12;
  float sl = (.576 * pow(au, .6) * sin(fp) - .43 * pow(au, 1.6) * cos(fp)) * sign(u);
  vec3 ln = normalize(vec3(i_n.x - sl * i_n.y, i_n.y + sl * i_n.x, i_n.z));
  vec3 w = P + (S * l.x + Up * l.y + T * l.z) * sz;
  gl_Position = g.vp * vec4(w, 1.); v_wp = w; v_n = S * ln.x + Up * ln.y + T * ln.z; v_op = i_p; v_sd = i_b.w;
  v_lt = 1.;
}
)glsl";
static const char* const S_MANTA_FS = R"glsl(
void main() {
  float dist = length(v_wp - g.cam.xyz);
  vec3 ca = caus(v_wp, dist);
  vec4 tx = texture(tD, v_op.xz * .9 + v_sd);
  vec3 n = normalize(v_n + (vec3(tx.r, 0., tx.g) - vec3(.5, 0., .5)) * .5); vec3 L = g.sun.xyz; vec3 V = normalize(g.cam.xyz - v_wp);
  float z = zone(v_wp); vec4 vv = vol(v_wp);
  float top = ss(-.2, .25, normalize(v_n).y);
  float au = abs(v_op.x);
  float gill = ss(.25, .0, abs(au - .13) * 8.) * ss(.04, .12, v_op.z) * ss(.34, .26, v_op.z) * ss(.2, .8, sin(v_op.z * 110.));
  vec3 belly = vec3(.13, .17, .21) * (.6 + .6 * tx.b) * (1. - .7 * gill);
  belly = mix(belly, vec3(.05, .08, .11), sat(ss(.45, .9, au + tx.a * .35) + ss(-.1, -.4, v_op.z + tx.b * .2) * .7));
  vec3 back = vec3(.04, .065, .10) + vec3(.10, .16, .2) * ss(.5, .75, tx.a);
  back = mix(back, vec3(.36, .46, .52), ss(.25, .0, abs(au - .26) * 3.5 + abs(v_op.z - .12) * 5.) * .8);
  vec3 alb = mix(belly, back, top);
  vec3 E = sunE(v_wp.y, z) * shadow4(v_wp + n * .3);
  float ndv = sat(dot(n, V));
  vec3 ir = .5 + .5 * cos(TAU * (vec3(0., .33, .67) + ndv * 1.1 + tx.a * 1.5 + .55));
  vec3 fillN = vec3(n.x, abs(n.y) * .55 + .25, n.z);
  vec3 c = alb * (E * sat(dot(n, L)) * (.3 + ca) + amb(v_wp, fillN, vv.g, z) * 1.1 + side(v_wp, n, 1., z) * .8);
  c += ir * vec3(.35, .16, .6) * (.07 + .22 * tx.b) * (.4 + E.g * .2 * ca.g) * (1. - top * .3);
  c += E * pow(sat(dot(n, normalize(V + L))), 30.) * .5 * (.3 + ca);
  vec3 sky = amb(v_wp, vec3(0., 1., 0.), vv.g, z);
  c += alb * sky * ca * .45 * (1. - top) + sky * pow(1. - ndv, 3.) * .35;
  o_c = fin(fog(c, v_wp, z));
}
)glsl";

// ---------------------------------------------------------------- water surface seen from below
static const char* const S_SURF_VS = R"glsl(
out vec3 v_wp;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2. - 1.;
  v_wp = vec3(g.cam.x + p.x * 900., 0., g.cam.z + p.y * 900.);
  gl_Position = g.vp * vec4(v_wp, 1.);
}
)glsl";
static const char* const S_SURF_FS = R"glsl(
in vec3 v_wp;
out vec4 o_c;
void main() {
  vec3 v = v_wp - g.cam.xyz; float d = length(v); vec3 V = v / d;
  float fl = ss(260., 60., d);
  vec2 s = (texture(tW, v_wp.xz / 13.).ba + texture(tW, v_wp.zx / 4.7 + .2).ba * .7 + texture(tW, v_wp.xz / 37. + .6).ba * .8) * fl;
  // sun extra: fine ripples on top of the swell, fading with distance
  if (g.mis.w > 0.) { s += (texture(tW, v_wp.xz / 1.9 + .13).ba * .5 + texture(tW, v_wp.zx / .83 + .51).ba * .32) * ss(140., 15., d) * g.mis.w; }
  vec3 n = normalize(vec3(-s.x * .8, -1., -s.y * .8));
  float ci = sat(dot(V, -n));
  float k = 1. - 1.769 * (1. - ci * ci);
  float win = ss(0., .22, k);
  vec3 rr = refract(V, n, 1.33);
  float sd = max(dot(rr, g.sun.xyz), 0.);
  float fr = pow(1. - sqrt(max(k, 0.)), 5.);
  vec3 sky = (vec3(.30, .78, 1.) * 1.3 * clamp(1. + (3.8 + 3.4 * g.mis.w) * (s.x * .6 - s.y * .8), .25 - .13 * g.mis.w, 3. + 1.5 * g.mis.w) * (1. - .22 * g.mis.w) + vec3(1., .95, .85) * (pow(sd, 60.) * 1.3 + pow(sd, 500.) * 12.
    // sun extra: the sun's disk seen through the waves, broken into glittering pieces, with a wide glow around it
    + g.mis.w * (pow(sd, 6000.) * 260. + pow(sd, 1200.) * 14.))) * (1. - fr);
  float z = zone(v_wp);
  vec3 R = reflect(V, n);
  vec3 refl = fogIn(v_wp, R, 300., z, g.sun.xyz) * 1.15;
  vec3 c = mix(refl, sky, win);
  o_c = fin(fog(c, v_wp, z));
}
)glsl";
// behind everything: where no terrain is drawn (it stops at ~240 m) the water looks as it does at that distance
static const char* const S_BACK_VS = R"glsl(
out vec3 v_wp;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2. - 1.;
  v_wp = g.cam.xyz + g.fwd.xyz + g.right.xyz * (p.x * g.right.w) + g.up.xyz * (p.y * g.up.w);
  gl_Position = vec4(p, 1e-7, 1.);
}
)glsl";
static const char* const S_BACK_FS = R"glsl(
in vec3 v_wp;
out vec4 o_c;
void main() {
  vec3 p = g.cam.xyz + normalize(v_wp - g.cam.xyz) * 240.;
  o_c = fin(fog(vec3(0.), p, zone(p)));
}
)glsl";

// ---------------------------------------------------------------- sprites: bubbles (alpha) and drifting particles (additive)
static const char* const S_BUB_VS = R"glsl(
layout(location = 0) in vec4 a; layout(location = 1) in vec4 b;
out vec2 v_uv; flat out vec4 v_pr; out vec3 v_wp;
void main() {
  vec2 q = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2. - 1.; float t = g.cam.w;
  float life = fract(t * b.y / b.z + b.x);
  float h = life * b.z;
  vec3 p = a.xyz + vec3(0., h, 0.);
  float wob = b.w * (.3 + h * .035);
  p.x += sin(t * 1.7 + b.x * 50. + h * .6) * wob + sin(h * .13 + b.x * 9.) * b.w * 2.;
  p.z += cos(t * 1.3 + b.x * 33. + h * .5) * wob + cos(h * .11 + b.x * 7.) * b.w * 2.;
  float sz = a.w * (.55 + .7 * life) * ss(0., .03, life) * ss(0., -1.2, p.y);
  vec3 w = p + (g.right.xyz * q.x + g.up.xyz * q.y) * sz;
  gl_Position = g.vp * vec4(w, 1.); v_uv = q; v_wp = p;
  v_pr = vec4(b.x, sz, shadow1(p), 0.);
}
)glsl";
static const char* const S_BUB_FS = R"glsl(
in vec2 v_uv; flat in vec4 v_pr; in vec3 v_wp;
out vec4 o_c;
void main() {
  float t = g.cam.w;
  float an = atan(v_uv.y, v_uv.x + 1e-4);
  float big = ss(.04, .22, v_pr.y);
  float r = length(v_uv) / (.9 + big * .05 * sin(an * 3. + t * 5. + v_pr.x * 40.) + big * .02 * sin(an * 5. - t * 7.));
  float aa = fwidth(r) * 1.5;
  float disc = 1. - ss(1. - aa, 1., r);
  float rim = ss(.55, .98, r);
  float hl = ss(.34, .0, length(v_uv - vec2(-.36, .42))) + .5 * ss(.2, .0, length(v_uv - vec2(.4, -.42)));
  float z = zone(v_wp);
  vec3 E = sunE(v_wp.y, z) * (.25 + .75 * v_pr.z);
  vec3 hi = fogIn(v_wp, vec3(0., 1., 0.), 80., z, g.sun.xyz) * 1.5;
  vec3 lo = fogIn(v_wp, vec3(0., -1., 0.), 80., z, g.sun.xyz);
  vec3 c = mix(lo, hi, ss(-.5, .8, v_uv.y + rim * .4)) * (.5 + 1.2 * rim) + E * hl * 1.6;
  float al = disc * sat(.03 + rim * rim * rim * .9 + hl);
  vec3 v = v_wp - g.cam.xyz; float d = length(v);
  float T = exp(-SIG.g * d) * ss(1.2, 3., d);
  c = c * T + fogIn(g.cam.xyz, v / d, d, z, g.sun.xyz) * (1. - T);
  al *= mix(.35, 1., T);
  o_c = vec4(min(max(c * al, vec3(0.)), vec3(20.)), al);
}
)glsl";
static const char* const S_SNOW_VS = R"glsl(
layout(location = 0) in vec4 a;
out vec2 v_uv; flat out vec4 v_pr; out vec3 v_wp;
void main() {
  vec2 q = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2. - 1.; float t = g.cam.w;
  float B = 44.;
  vec3 p = a.xyz * B + vec3(t * .22, t * .05, t * .13) + .5 * vec3(sin(t * .3 + a.x * 60.), sin(t * .23 + a.y * 50.), cos(t * .27 + a.z * 70.));
  p = g.cam.xyz + (fract((p - g.cam.xyz) / B + .5) - .5) * B;
  float d = length(p - g.cam.xyz);
  float sz = (.012 + .045 * a.w * a.w * a.w);
  vec3 w = p + (g.right.xyz * q.x + g.up.xyz * q.y) * max(sz, d * .0011);
  gl_Position = g.vp * vec4(w, 1.); v_uv = q; v_wp = p;
  float fade = ss(B * .5, B * .32, d) * ss(.6, 2.5, d) * min(1., sz / (d * .0011)) * ss(-.3, -1.5, p.y);
  float tw = .6 + .4 * sin(t * (1. + a.w * 2.) + a.x * 100.);
  v_pr = vec4(fade * tw, shadow1(p), a.w, d);
}
)glsl";
static const char* const S_SNOW_FS = R"glsl(
in vec2 v_uv; flat in vec4 v_pr; in vec3 v_wp;
out vec4 o_c;
void main() {
  float r = length(v_uv);
  float m = ss(1., .2, r);
  float z = zone(v_wp);
  vec3 c = (sunE(v_wp.y, z) * v_pr.y * .8 + amb(v_wp, vec3(0., 1., 0.), 1., z) * .3) * mix(vec3(1.), vec3(.7, 1., .9), v_pr.z);
  o_c = vec4(min(max(c * m * m * v_pr.x * exp(-SIG.g * v_pr.w), vec3(0.)), vec3(8.)), 0.);
}
)glsl";

// ---------------------------------------------------------------- volumetric light shafts (half res)
static const char* const S_RAYS = R"glsl(
layout(binding = 0) uniform sampler2DShadow tSh;
layout(binding = 1) uniform sampler2D tW;
layout(binding = 3) uniform sampler3D tV;
#if MSAA
layout(binding = 5) uniform sampler2DMS tDp;
#else
layout(binding = 5) uniform sampler2D tDp;
#endif
out vec4 o_c;
void main() {
  vec4 fc = gl_FragCoord;
  float dp = texelFetch(tDp, ivec2(fc.xy) * 2, 0).r;
  vec2 uv = fc.xy * 2. * g.res.zw;
  vec2 nd = vec2(uv.x * 2. - 1., 1. - uv.y * 2.);
  vec3 rv = g.fwd.xyz + g.right.xyz * (nd.x * g.right.w) + g.up.xyz * (nd.y * g.up.w);
  float rl = length(rv); vec3 rd = rv / rl;
  float zl = g.fwd.w / max(dp, 1e-6);
  float tm = min(zl * rl, 120.);
  if (rd.y > 1e-4) { tm = min(tm, -g.cam.y / rd.y); }
  vec3 ro = g.cam.xyz; vec3 sx = g.sun.xyz; vec3 k = kd(g.sun.w); vec3 sgz = sg(g.sun.w);
  float dt = tm / float(RAYN);
  float j = ign(fc.xy);
  vec3 acc = vec3(0.);
  for (int n = 0; n < RAYN; n++) {
    float t = (float(n) + j) * dt;
    vec3 p = ro + rd * t;
    vec4 s = g.sm * vec4(p, 1.);
    float vis = textureLod(tSh, vec3(s.x * .5 + .5, .5 - s.y * .5, s.z - .0006), 0.);
    vec2 q = p.xz - sx.xz * (p.y / sx.y);
    float pat = ss(.3, .7, textureLod(tW, q / 27., 2.5).r) * ss(.15, .6, textureLod(tW, q.yx / 11. + .3, 2.).r);
    float o = textureLod(tV, (p - vec3(-192., -56., -192.)) / vec3(384., 60., 384.), 0.).r;
    float mist = sat(1. - (o - .5) * 3.4);
    acc += exp(-sgz * t + k * (p.y / sx.y)) * (vis * (.012 + pat * (6. + 1.5 * g.mis.w)) * (1. + 1.2 * mist * mist));
  }
  float mu = max(dot(rd, sx), 0.);
  float ph = mix(.2 + 2.0 * mu * mu * mu, .8, g.sun.w);
  vec3 wc = mix(WCOL + vec3(.04, .07, .05), PCOL + vec3(.28, .16, .12), g.sun.w);
  o_c = vec4(min(acc * dt * sgz * wc * SUNC * ph * g.mis.y * (1. - .55 * g.sun.w), vec3(20.)), zl);
}
)glsl";
// depth-aware 3x3 blur of the half-res shafts (hides the sampling dither)
static const char* const S_RBLUR = R"glsl(
layout(binding = 7) uniform sampler2D tR;
out vec4 o_c;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); ivec2 mx = textureSize(tR, 0) - 1;
  vec4 c = texelFetch(tR, p, 0);
  vec3 acc = vec3(0.); float ws = 0.;
  for (int y = -1; y <= 1; y++) { for (int x = -1; x <= 1; x++) {
    vec4 r = texelFetch(tR, clamp(p + ivec2(x, y), ivec2(0), mx), 0);
    float w = 1. / (.03 + abs(r.a - c.a) / c.a);
    acc += r.rgb * w; ws += w;
  } }
  o_c = vec4(acc / ws, c.a);
}
)glsl";

// ---------------------------------------------------------------- final composite
static const char* const S_POST = R"glsl(
layout(binding = 6) uniform sampler2D tS;
layout(binding = 7) uniform sampler2D tR;
layout(binding = 8) uniform sampler2D tB;
#if MSAA
layout(binding = 5) uniform sampler2DMS tDp;
#else
layout(binding = 5) uniform sampler2D tDp;
#endif
out vec4 o_c;
vec3 sat3(vec3 x) { return clamp(x, vec3(0.), vec3(1.)); }
vec3 tmap(vec3 x) { return sat3((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14)); }
void main() {
  vec4 fc = gl_FragCoord;
  ivec2 px = ivec2(fc.xy);
  vec2 uv = fc.xy * g.res.zw;
  float zf = g.fwd.w / max(texelFetch(tDp, px, 0).r, 1e-6);
  // depth-aware upsample of the half-res shafts
  vec2 h = fc.xy * .5 - .5; vec2 b = floor(h); vec2 f = h - b; ivec2 bi = ivec2(b);
  ivec2 mx = textureSize(tR, 0) - 1;
  vec3 acc = vec3(0.); float ws = 0.;
  for (int k = 0; k < 4; k++) {
    ivec2 o = ivec2(k & 1, k >> 1);
    vec4 r = texelFetch(tR, clamp(bi + o, ivec2(0), mx), 0);
    float bw = mix(1. - f.x, f.x, float(o.x)) * mix(1. - f.y, f.y, float(o.y));
    float w = (bw + .02) / (.02 + abs(r.a - zf) / zf);
    acc += r.rgb * w; ws += w;
  }
  vec3 c = texelFetch(tS, px, 0).rgb + acc / ws;
  vec3 bl = textureLod(tB, uv, 0.).rgb;
  c = mix(c, bl, .06) + bl * .03;
  c *= g.mis.x;
  vec2 q = uv - .5;
  c *= 1. - dot(q, q) * .55;
  c = tmap(c);
  float l0 = dot(c, vec3(.2126, .7152, .0722));
  float l = mix(l0, l0 * l0 * (3. - 2. * l0), .55);
  c *= l / max(l0, 1e-4);
  c = mix(c, vec3(l), ss(.55, 1., l) * .1);
  c = mix(vec3(l), c, .93) + vec3(.008, .002, 0.);
  c = pow(max(c, vec3(0.)), vec3(1. / 2.2));
  float n = ign(fc.xy) + ign(fc.xy + 37.) - 1.;
  o_c = vec4(c + n / 255., 1.);
}
)glsl";
