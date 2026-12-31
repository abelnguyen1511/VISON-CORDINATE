// Máy chụp ảo: dò đường đi của ánh sáng (path tracing) trên GPU Jetson, viết bằng CUDA thuần, không cần thư viện ngoài.
// Đơn vị mm. ve.py dịch tệp này thành libve.so rồi gọi các hàm ve_* ở cuối tệp.
//   - Nhựa/giấy/gỗ: khuếch tán có lớp bóng GGX. Kim loại: GGX. Nhựa trong: khúc xạ thật (đuôi và thân trước của bút).
//   - Đèn: một bản đồ trời (phòng, trần, cửa sổ) lấy mẫu theo độ sáng, cộng tối đa 4 tấm đèn gần.
//   - Khử hạt: lọc à-trous trên độ rọi (đã chia màu bề mặt nên vân không bị nhoè), có chặn mép.
//   - Ảnh số hiệu bắn tia riêng, không nhoè, không ngẫu nhiên: đó là nguồn duy nhất của nhãn.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define KT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return (int)e_ ? (int)e_ : 1; } } while (0)
typedef unsigned int u32;
#define PI 3.14159265358979f
#define TB __device__ __forceinline__

// ---------- véc-tơ ----------
TB float3 v3(float x, float y, float z) { return make_float3(x, y, z); }
TB float3 v3(float4 a) { return make_float3(a.x, a.y, a.z); }
TB float3 operator+(float3 a, float3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
TB float3 operator-(float3 a, float3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
TB float3 operator-(float3 a) { return v3(-a.x, -a.y, -a.z); }
TB float3 operator*(float3 a, float3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
TB float3 operator*(float3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
TB float3 operator*(float s, float3 a) { return a * s; }
TB void operator+=(float3 &a, float3 b) { a = a + b; }
TB void operator*=(float3 &a, float3 b) { a = a * b; }
TB void operator*=(float3 &a, float s) { a = a * s; }
TB float cham(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
TB float3 cheo(float3 a, float3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
TB float dai(float3 a) { return sqrtf(cham(a, a)); }
TB float3 chuan(float3 a) { return a * (1.f / sqrtf(fmaxf(cham(a, a), 1e-20f))); }
TB float sang(float3 a) { return .2126f * a.x + .7152f * a.y + .0722f * a.z; }
TB float kep(float x, float a, float b) { return fminf(fmaxf(x, a), b); }

// ---------- dữ liệu cảnh ----------
struct Nut { float4 a, b, z; int4 c; };                         // hộp hai con: a = x,x,y,y con trái; b = con phải; z = z,z trái, z,z phải; c = số con (<0: lá)
struct TG { float4 v0, e1, e2; };                               // w: vật liệu | số hiệu | -
struct TS { float4 n0, n1, n2, v; };                            // pháp tuyến đỉnh + u ở w; v = ba toạ độ v
struct VL {                                                     // vật liệu
    float mau[3]; int loai;                                     // 0 nhựa/giấy, 1 kim loại, 2 trong suốt, 3 tự sáng
    float nham, bong, duc, n;                                   // độ nhám, hệ số bóng, độ đục, chiết suất
    float hut[3]; int van;                                      // hút sáng mỗi mm (chất trong), số vân (-1: không)
    float gai; int cho; float du, dv;                           // độ gồ từ vân, 1 = ảnh số hiệu nhìn xuyên qua, bước lấy gồ
};
struct Den { float4 c, u, v, L; };                              // tâm + diện tích, hai nửa cạnh, pháp tuyến ngầm = u x v, độ chói
struct Cam { float fx, fy, cx, cy, R[9], C[3], lo, net; };      // lo = bán kính lỗ ống kính, net = khoảng cách lấy nét

struct Canh {
    const Nut *nut; const TG *tg; const TS *ts; const VL *vl;
    const float *cdf_h, *cdf_c; int tw, th; float tsum; cudaTextureObject_t troi;
    cudaTextureObject_t van[32];
    Den den[4]; int nden; float p_troi;
};

struct Cham { float t, u, v; int i; };

// ---------- bắn tia ----------
template <bool BONG>
TB float ban(const Canh &s, float3 o, float3 d, float tmax, Cham *h, int loc)
{
    int ch[48], sp = 0, cur = 0;
    const float e = 1e-12f;
    float ix = 1.f / (fabsf(d.x) > e ? d.x : copysignf(e, d.x)), iy = 1.f / (fabsf(d.y) > e ? d.y : copysignf(e, d.y)), iz = 1.f / (fabsf(d.z) > e ? d.z : copysignf(e, d.z));
    float ox = o.x * ix, oy = o.y * iy, oz = o.z * iz, T = 1.f;
    if (!BONG) h->i = -1;
    for (;;) {
        while (cur >= 0) {
            const Nut n = s.nut[cur];
            float x0 = n.a.x * ix - ox, x1 = n.a.y * ix - ox, y0 = n.a.z * iy - oy, y1 = n.a.w * iy - oy, z0 = n.z.x * iz - oz, z1 = n.z.y * iz - oz;
            float a0 = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.f)), a1 = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
            x0 = n.b.x * ix - ox, x1 = n.b.y * ix - ox, y0 = n.b.z * iy - oy, y1 = n.b.w * iy - oy, z0 = n.z.z * iz - oz, z1 = n.z.w * iz - oz;
            float b0 = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.f)), b1 = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tmax));
            bool A = a0 <= a1 * 1.0000004f, B = b0 <= b1 * 1.0000004f;
            if (A && B) {
                int gan = n.c.x, xa = n.c.y;
                if (b0 < a0) { gan = n.c.y; xa = n.c.x; }
                if (sp < 48) ch[sp++] = xa;
                cur = gan;
            } else if (A) cur = n.c.x;
            else if (B) cur = n.c.y;
            else { if (!sp) return T; cur = ch[--sp]; }
        }
        int k = ~cur, i0 = k >> 3, m = k & 7;
        for (int i = i0; i < i0 + m; i++) {
            const TG g = s.tg[i];
            float3 e1 = v3(g.e1), e2 = v3(g.e2), p = cheo(d, e2);
            float det = cham(e1, p);
            if (fabsf(det) < 1e-12f) continue;
            float inv = 1.f / det;
            float3 q = o - v3(g.v0);
            float u = cham(q, p) * inv;
            if (u < 0.f || u > 1.f) continue;
            q = cheo(q, e1);
            float v = cham(d, q) * inv;
            if (v < 0.f || u + v > 1.f) continue;
            float t = cham(e2, q) * inv;
            if (t <= 1e-4f || t >= tmax) continue;
            if (BONG) {                                          // tia bóng: chất trong cho qua gần hết, chất đục chặn
                const VL &m = s.vl[__float_as_int(g.v0.w)];
                if (m.loai == 2) T *= .93f;
                else if (m.loai == 3) continue;
                else T *= 1.f - m.duc;
                if (T < .01f) return 0.f;
            } else {
                if (loc && __float_as_int(g.e1.w) != loc) continue;
                tmax = t; h->t = t; h->u = u; h->v = v; h->i = i;
            }
        }
        if (!sp) return T;
        cur = ch[--sp];
    }
}

// ---------- số ngẫu nhiên trải đều ----------
TB u32 bam(u32 v) { u32 s = v * 747796405u + 2891336453u; u32 w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
struct Ngau {
    u32 px, i, dim, n1;
    TB float2 d2()
    {
        u32 h = bam(px + dim * 0x9E3779B9u), h2 = bam(h ^ 0x5bd1e995u), h3 = bam(h2);
        dim++;
        float k = (float)((i * ((h2 >> 8) | 1u) + (h2 & 255u)) & n1);
        float a = h * 2.3283064365e-10f + k * .7548776662466927f, b = h3 * 2.3283064365e-10f + k * .5698402909980532f;
        return make_float2(fminf(a - floorf(a), .999999f), fminf(b - floorf(b), .999999f));
    }
    TB float d1() { return d2().x; }
};

// ---------- bản đồ trời ----------
TB float2 huong_uv(float3 d) { return make_float2(atan2f(d.y, d.x) * (.5f / PI) + .5f, acosf(kep(d.z, -1.f, 1.f)) / PI); }
TB float3 troi(const Canh &s, float3 d) { float2 q = huong_uv(d); return v3(tex2D<float4>(s.troi, q.x, q.y)); }
TB float troi_pdf(const Canh &s, float3 d)
{
    float2 q = huong_uv(d);
    int x = min((int)(q.x * s.tw), s.tw - 1), y = min((int)(q.y * s.th), s.th - 1);
    float ph = s.cdf_h[y + 1] - s.cdf_h[y], pc = s.cdf_c[y * (s.tw + 1) + x + 1] - s.cdf_c[y * (s.tw + 1) + x], st = sinf(q.y * PI);
    return ph * pc * s.tw * s.th / (2.f * PI * PI * fmaxf(st, 1e-4f));
}
TB int tim(const float *c, int n, float u) { int a = 0, b = n; while (b - a > 1) { int m = (a + b) >> 1; if (c[m] <= u) a = m; else b = m; } return a; }
TB float3 troi_mau(const Canh &s, float2 u, float &pdf)
{
    int y = tim(s.cdf_h, s.th, u.y);
    const float *c = s.cdf_c + y * (s.tw + 1);
    int x = tim(c, s.tw, u.x);
    float ph = s.cdf_h[y + 1] - s.cdf_h[y], pc = c[x + 1] - c[x];
    float fx = (x + (u.x - c[x]) / fmaxf(pc, 1e-12f)) / s.tw, fy = (y + (u.y - s.cdf_h[y]) / fmaxf(ph, 1e-12f)) / s.th;
    float th = fy * PI, ph_ = (fx - .5f) * 2.f * PI, st = sinf(th);
    pdf = ph * pc * s.tw * s.th / (2.f * PI * PI * fmaxf(st, 1e-4f));
    return v3(st * cosf(ph_), st * sinf(ph_), cosf(th));
}

// ---------- mặt bóng GGX ----------
TB void khung_n(float3 n, float3 &t, float3 &b) { float s = copysignf(1.f, n.z), a = -1.f / (s + n.z), c = n.x * n.y * a; t = v3(1.f + s * n.x * n.x * a, s * c, -s * n.x); b = v3(c, s + n.y * n.y * a, -n.y); }
TB float D_(float nh, float a) { float a2 = a * a, q = nh * nh * (a2 - 1.f) + 1.f; return a2 / (PI * q * q); }
TB float L_(float c, float a) { float c2 = c * c; return .5f * (sqrtf(1.f + a * a * (1.f - c2) / fmaxf(c2, 1e-6f)) - 1.f); }
TB float3 vndf(float3 v, float a, float2 u)                      // lấy mẫu pháp tuyến nhìn thấy được
{
    float3 h = chuan(v3(a * v.x, a * v.y, v.z));
    float l = h.x * h.x + h.y * h.y;
    float3 T1 = l > 1e-12f ? v3(-h.y, h.x, 0.f) * (1.f / sqrtf(l)) : v3(1.f, 0.f, 0.f), T2 = cheo(h, T1);
    float r = sqrtf(u.x), f = 2.f * PI * u.y, t1 = r * cosf(f), t2 = r * sinf(f), s = .5f * (1.f + h.z);
    t2 = (1.f - s) * sqrtf(fmaxf(0.f, 1.f - t1 * t1)) + s * t2;
    float3 n = T1 * t1 + T2 * t2 + h * sqrtf(fmaxf(0.f, 1.f - t1 * t1 - t2 * t2));
    return chuan(v3(a * n.x, a * n.y, fmaxf(1e-6f, n.z)));
}
struct Mat { float3 kd, f0; float a, ps; };                      // màu khuếch tán, phản xạ thẳng góc, nhám^2, xác suất chọn lớp bóng
TB float3 F_(float3 f0, float c) { float m = 1.f - c, m2 = m * m, q = m2 * m2 * m; return f0 + (v3(1.f, 1.f, 1.f) - f0) * q; }
// giá trị BSDF * cos, tách phần khuếch tán và phần bóng; trả về pdf
TB float tinh(const Mat &m, float3 wo, float3 wi, float3 &fd, float3 &fs)
{
    fd = fs = v3(0.f, 0.f, 0.f);
    if (wi.z <= 0.f || wo.z <= 0.f) return 0.f;
    float3 h = chuan(wo + wi);
    float vh = fmaxf(cham(wo, h), 1e-5f);
    float3 F = F_(m.f0, vh);
    float D = D_(h.z, m.a), lo = L_(wo.z, m.a), li = L_(wi.z, m.a);
    fs = F * (D / ((1.f + lo + li) * 4.f * wo.z));
    float t = (1.f - F_(m.f0, wo.z).y) * (1.f - F_(m.f0, wi.z).y);
    fd = m.kd * (t * wi.z / PI);
    return m.ps * D / ((1.f + lo) * 4.f * wo.z) + (1.f - m.ps) * wi.z / PI;
}

// ---------- một đường sáng ----------
struct Diem { float3 dif, spe, alb, nrm; float z, vl, nh; };

TB float3 lay_mau(const Canh &s, const VL &m, float2 uv) { float3 c = v3(m.mau[0], m.mau[1], m.mau[2]); if (m.van >= 0) c *= v3(tex2D<float4>(s.van[m.van], uv.x, uv.y)); return c; }

TB bool den_cham(const Canh &s, float3 o, float3 d, float &t, int &k)
{
    bool co = false;
    for (int i = 0; i < s.nden; i++) {
        const Den &l = s.den[i];
        float3 u = v3(l.u), v = v3(l.v), n = cheo(u, v);
        float dn = cham(d, n);
        if (fabsf(dn) < 1e-9f) continue;
        float q = cham(v3(l.c) - o, n) / dn;
        if (q < 1e-3f || q >= t) continue;
        float3 p = o + d * q - v3(l.c);
        if (fabsf(cham(p, u)) > cham(u, u) || fabsf(cham(p, v)) > cham(v, v)) continue;
        t = q; k = i; co = true;
    }
    return co;
}

__device__ void duong(const Canh &s, const Cam &c, float x, float y, Ngau &r, int sau, Diem &ra)
{
    float2 j = r.d2(), a = r.d2();
    float3 ex = v3(c.R[0], c.R[1], c.R[2]), ey = v3(c.R[3], c.R[4], c.R[5]), ez = v3(c.R[6], c.R[7], c.R[8]), o = v3(c.C[0], c.C[1], c.C[2]);
    float3 d = ex * ((x + j.x - c.cx) / c.fx) + ey * ((y + j.y - c.cy) / c.fy) + ez;
    if (c.lo > 0.f) { float q = sqrtf(a.x) * c.lo, f = 2.f * PI * a.y; float3 l = ex * (q * cosf(f)) + ey * (q * sinf(f)); d = d * c.net - l; o += l; }
    d = chuan(d);
    float3 be = v3(1.f, 1.f, 1.f);
    int lop = -1;                                                // tia đầu: chưa biết; 0 khuếch tán, 1 bóng / xuyên
    bool guong = true;
    float pdf = 0.f;
    int nay = 0, xuyen = 0;
    bool dau = true;
#define CONG(q) do { float3 q_ = (q); float m_ = sang(q_); if (!(m_ == m_)) q_ = v3(0.f, 0.f, 0.f); else if (nay > 0 && m_ > 6.f) q_ *= 6.f / m_; if (lop == 0) ra.dif += q_; else ra.spe += q_; } while (0)
    for (;;) {
        Cham h;
        ban<false>(s, o, d, 1e30f, &h, 0);
        float td = h.i >= 0 ? h.t : 1e30f; int kd = -1;
        if (s.nden && den_cham(s, o, d, td, kd)) {
            const Den &l = s.den[kd];
            float3 n = cheo(v3(l.u), v3(l.v));
            if (cham(d, n) < 0.f) {
                float w = 1.f;
                if (!guong) { float pl = (1.f - s.p_troi) / s.nden * td * td / (fabsf(cham(d, chuan(n))) * l.c.w); w = pdf * pdf / (pdf * pdf + pl * pl); }
                CONG(be * v3(l.L) * w);
            }
            if (dau) { ra.nrm = -d; ra.z = td; ra.vl = -2.f; ra.nh = 0.f; }
            return;
        }
        if (h.i < 0) {
            float w = 1.f;
            if (!guong) { float pl = troi_pdf(s, d) * s.p_troi; w = pdf * pdf / (pdf * pdf + pl * pl); }
            CONG(be * troi(s, d) * w);
            if (dau) { ra.nrm = -d; ra.z = 1e4f; ra.vl = -1.f; ra.nh = 0.f; }
            return;
        }
        const TG g = s.tg[h.i];
        const TS t = s.ts[h.i];
        const VL &m = s.vl[__float_as_int(g.v0.w)];
        float w0 = 1.f - h.u - h.v;
        float2 uv = make_float2(t.n0.w * w0 + t.n1.w * h.u + t.n2.w * h.v, t.v.x * w0 + t.v.y * h.u + t.v.z * h.v);
        float3 P = o + d * h.t, Ng = chuan(cheo(v3(g.e1), v3(g.e2))), N = chuan(v3(t.n0) * w0 + v3(t.n1) * h.u + v3(t.n2) * h.v);
        if (m.duc < 1.f && m.loai != 2 && r.d1() > m.duc) {     // màng / nhựa mờ: một phần tia đi thẳng qua
            o = P + d * 1e-2f; if (lop < 0) lop = 1;
            if (++xuyen > 14) return;
            continue;
        }
        if (m.loai == 3) { CONG(be * lay_mau(s, m, uv)); if (dau) { ra.nrm = Ng; ra.z = h.t; ra.vl = __float_as_int(g.v0.w); ra.nh = 0.f; } return; }
        if (m.loai == 2) {                                       // nhựa trong: pháp tuyến luôn chỉ từ nhựa ra không khí
            bool vao = cham(Ng, d) < 0.f;
            if (cham(N, Ng) < 0.f) N = -N;
            float3 n = vao ? N : -N;
            float ci = -cham(d, n);
            if (ci <= 0.f) { n = vao ? Ng : -Ng; ci = fmaxf(-cham(d, n), 1e-4f); }
            if (!vao) be *= v3(expf(-m.hut[0] * h.t), expf(-m.hut[1] * h.t), expf(-m.hut[2] * h.t));
            float eta = vao ? 1.f / m.n : m.n, k = 1.f - eta * eta * (1.f - ci * ci), F = 1.f;
            if (k > 0.f) { float ct = sqrtf(k), rs = (eta * ci - ct) / (eta * ci + ct), rp = (ci - eta * ct) / (ci + eta * ct); F = .5f * (rs * rs + rp * rp); }
            if (dau) { ra.nrm = vao ? Ng : -Ng; ra.z = h.t; ra.vl = __float_as_int(g.v0.w); ra.nh = 0.f; dau = false; }
            if (r.d1() < F) d = chuan(d + n * (2.f * ci));
            else d = chuan(d * eta + n * (eta * ci - sqrtf(k)));
            o = P + d * 2e-3f;
            guong = true; if (lop < 0) lop = 1;
            if (++xuyen > 14) return;
            continue;
        }
        if (cham(Ng, d) > 0.f) Ng = -Ng;
        if (cham(N, Ng) < 0.f) N = -N;
        float3 kd3 = lay_mau(s, m, uv);
        if (m.gai != 0.f && m.van >= 0 && nay == 0) {            // gồ ghề nhỏ lấy từ độ sáng của vân
            float q0 = sang(v3(tex2D<float4>(s.van[m.van], uv.x, uv.y)));
            float qu = sang(v3(tex2D<float4>(s.van[m.van], uv.x + m.du, uv.y))) - q0, qv = sang(v3(tex2D<float4>(s.van[m.van], uv.x, uv.y + m.dv))) - q0;
            float3 T, B; khung_n(N, T, B);
            N = chuan(N - T * (qu * m.gai) - B * (qv * m.gai));
        }
        float3 wo_ = -d;
        if (cham(N, wo_) < .02f) N = chuan(N + wo_ * (.02f - cham(N, wo_)));
        Mat b;
        float nh = fmaxf(m.nham, .04f);
        b.a = nh * nh;
        if (m.loai == 1) { b.kd = v3(0.f, 0.f, 0.f); b.f0 = kd3; b.ps = 1.f; }
        else {
            b.kd = kd3; b.f0 = v3(1.f, 1.f, 1.f) * (.04f * m.bong);
            float F = F_(b.f0, fmaxf(cham(N, wo_), 0.f)).y, q = sang(kd3) * (1.f - F);
            b.ps = m.bong <= 0.f ? 0.f : kep(F / (F + q + 1e-4f), .12f, .85f);
        }
        if (dau) { ra.alb = b.kd; ra.nrm = N; ra.z = h.t; ra.vl = __float_as_int(g.v0.w); ra.nh = m.nham; dau = false; }
        float3 T, B; khung_n(N, T, B);
        float3 wo = v3(cham(wo_, T), cham(wo_, B), cham(wo_, N));
        float3 Po = P + Ng * 4e-3f;
        // hỏi thẳng đèn
        {
            float2 u = r.d2();
            float3 L, wi_, fd, fs; float pl = 0.f, xa = 1e30f;
            bool tr = true;
            if (s.nden) {
                float q = r.d1();
                if (q >= s.p_troi) {
                    tr = false;
                    int k = min((int)((q - s.p_troi) / (1.f - s.p_troi) * s.nden), s.nden - 1);
                    const Den &l = s.den[k];
                    float3 q3 = v3(l.c) + v3(l.u) * (2.f * u.x - 1.f) + v3(l.v) * (2.f * u.y - 1.f) - Po, n = chuan(cheo(v3(l.u), v3(l.v)));
                    float r2 = cham(q3, q3); xa = sqrtf(r2); wi_ = q3 * (1.f / xa);
                    float cl = -cham(wi_, n);
                    L = v3(l.L);
                    if (cl > 1e-4f) pl = (1.f - s.p_troi) / s.nden * r2 / (cl * l.c.w);
                    xa *= .999f;
                }
            }
            if (tr) { wi_ = troi_mau(s, u, pl); pl *= s.p_troi; L = troi(s, wi_); }
            float3 wi = v3(cham(wi_, T), cham(wi_, B), cham(wi_, N));
            if (pl > 0.f && wi.z > 0.f && cham(wi_, Ng) > 0.f) {
                float pb = tinh(b, wo, wi, fd, fs);
                float V = ban<true>(s, Po, wi_, xa, (Cham *)0, 0);
                if (V > 0.f) {
                    float w = pl * pl / (pl * pl + pb * pb) / pl * V;
                    if (lop < 0) { int l0 = lop; lop = 0; CONG(be * L * fd * w); lop = 1; CONG(be * L * fs * w); lop = l0; }
                    else CONG(be * L * (fd + fs) * w);
                }
            }
        }
        // nảy tiếp
        if (++nay >= sau) return;
        float2 u = r.d2();
        float3 wi, fd, fs;
        bool bo = r.d1() < b.ps;
        if (bo) { float3 hv = vndf(wo, b.a, u); wi = hv * (2.f * cham(wo, hv)) - wo; }
        else { float q = sqrtf(u.x), f = 2.f * PI * u.y; wi = v3(q * cosf(f), q * sinf(f), sqrtf(fmaxf(0.f, 1.f - u.x))); }
        pdf = tinh(b, wo, wi, fd, fs);
        if (!(pdf > 1e-8f)) return;
        if (lop < 0) {                                           // tách hai lớp ngay ở mặt đầu tiên: chọn lớp theo phần đóng góp
            float sd = sang(fd), ss = sang(fs), q = ss / (sd + ss + 1e-12f);
            if (r.d1() < q) { lop = 1; be *= fs * (1.f / (pdf * fmaxf(q, 1e-6f))); }
            else { lop = 0; be *= fd * (1.f / (pdf * fmaxf(1.f - q, 1e-6f))); }
        } else be *= (fd + fs) * (1.f / pdf);
        d = T * wi.x + B * wi.y + N * wi.z;
        if (cham(d, Ng) <= 0.f) return;
        d = chuan(d); o = Po; guong = false;
        float q = fmaxf(be.x, fmaxf(be.y, be.z));
        if (nay >= 2) { q = kep(q, .05f, .95f); if (r.d1() > q) return; be *= 1.f / q; }
        if (!(q > 1e-5f)) return;
    }
#undef CONG
}

// ---------- các nhân chạy trên GPU ----------
struct Dem { float4 *dif, *spe, *alb, *nrm; float2 *m2; };       // dif.w, spe.w: tổng bình phương độ sáng (để biết còn hạt nhiều hay ít); alb.w: độ nhám; nrm.w: xa

// chon: NULL = vẽ hết; không thì chỉ vẽ điểm ảnh có chon != 0, điểm bỏ qua mang vật liệu -9 để bộ lọc không lấy nhầm
__global__ void k_ve(Canh s, Cam c, int W, int H, int s0, int s1, int n1, u32 hat, int sau, Dem o, const unsigned char *chon)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int k = y * W + x;
    if (chon && !chon[k]) { o.m2[k].x = -9.f; return; }
    float4 a = o.dif[k], b = o.spe[k], e = o.alb[k], n = o.nrm[k];
    float2 m2 = o.m2[k];
    for (int i = s0; i < s1; i++) {
        Ngau r; r.px = bam((u32)k * 9781u + hat * 6271u); r.i = i; r.dim = 0; r.n1 = n1;
        Diem q; q.dif = q.spe = q.alb = q.nrm = make_float3(0, 0, 0); q.z = q.vl = q.nh = 0;
        duong(s, c, (float)x, (float)y, r, sau, q);
        a.x += q.dif.x; a.y += q.dif.y; a.z += q.dif.z;
        b.x += q.spe.x; b.y += q.spe.y; b.z += q.spe.z;
        float ld = sang(q.dif), ls = sang(q.spe);
        a.w += ld * ld; b.w += ls * ls;
        e.x += q.alb.x; e.y += q.alb.y; e.z += q.alb.z; e.w += q.nh;
        n.x += q.nrm.x; n.y += q.nrm.y; n.z += q.nrm.z; n.w += q.z;
        if (i == 0) m2.x = q.vl;
    }
    o.dif[k] = a; o.spe[k] = b; o.alb[k] = e; o.nrm[k] = n; o.m2[k] = m2;
}

// chuẩn bị lọc: chia cho số mẫu, đổi khuếch tán thành độ rọi, w = phương sai của số trung bình
__global__ void k_chia(int n, float N, Dem o)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    float4 a = o.dif[k], b = o.spe[k], e = o.alb[k], q = o.nrm[k];
    float i = 1.f / N;
    float ea = fmaxf(sang(v3(e)) * i, 1e-3f);
    float ma = sang(v3(a)) * i, mb = sang(v3(b)) * i;
    float va = fmaxf(a.w * i - ma * ma, 0.f) * i / (ea * ea), vb = fmaxf(b.w * i - mb * mb, 0.f) * i;
    e.x = fmaxf(e.x * i, 1e-3f); e.y = fmaxf(e.y * i, 1e-3f); e.z = fmaxf(e.z * i, 1e-3f); e.w *= i;
    float3 nn = chuan(v3(q));
    o.dif[k] = make_float4(a.x * i / e.x, a.y * i / e.y, a.z * i / e.z, va);
    o.spe[k] = make_float4(b.x * i, b.y * i, b.z * i, vb);
    o.alb[k] = e; o.nrm[k] = make_float4(nn.x, nn.y, nn.z, q.w * i);
}

__global__ void k_loc(int W, int H, int buoc, Dem o, const float4 *Di, const float4 *Si, float4 *Do, float4 *So, float kd, float ks)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int k = y * W + x;
    float4 d0 = Di[k], s0 = Si[k], n0 = o.nrm[k];
    float vl = o.m2[k].x, nh = o.alb[k].w;
    if (vl == -9.f) { Do[k] = d0; So[k] = s0; return; }
    // phương sai làm mượt 3x3
    float vd = 0, vs = 0, w3 = 0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        int X = min(max(x + i, 0), W - 1), Y = min(max(y + j, 0), H - 1); float w = (i ? .5f : 1.f) * (j ? .5f : 1.f);
        vd += w * Di[Y * W + X].w; vs += w * Si[Y * W + X].w; w3 += w;
    }
    float id = 1.f / (kd * sqrtf(vd / w3) + 1e-4f), is = 1.f / (ks * sqrtf(vs / w3) + 1e-4f), l0 = sang(v3(d0)), r0 = sang(v3(s0));
    // độ dốc của khoảng cách, để mặt bàn nhìn xiên không bị coi là mép
    float zx = .5f * fabsf(o.nrm[y * W + min(x + 1, W - 1)].w - o.nrm[y * W + max(x - 1, 0)].w), zy = .5f * fabsf(o.nrm[min(y + 1, H - 1) * W + x].w - o.nrm[max(y - 1, 0) * W + x].w);
    float3 D = v3(0, 0, 0), S = v3(0, 0, 0); float wd = 0, ws = 0, VD = 0, VS = 0;
    const float g[3] = {.375f, .25f, .0625f};
    bool loc_s = nh > .12f || buoc == 1;                          // mặt bóng như gương thì chỉ lọc rất nhẹ
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
        int X = x + i * buoc, Y = y + j * buoc;
        if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
        int q = Y * W + X;
        float4 n = o.nrm[q];
        float w = g[abs(i)] * g[abs(j)];
        if (i || j) {
            if (o.m2[q].x != vl) continue;
            float c = kep(n.x * n0.x + n.y * n0.y + n.z * n0.z, 0.f, 1.f);
            c *= c; c *= c; c *= c; c *= c; c *= c;               // mũ 32
            float dz = fabsf(n.w - n0.w), sz = (zx * abs(i) + zy * abs(j)) * buoc * 1.6f + .003f * n0.w + .3f;
            w *= c * expf(-dz / sz);
        }
        float4 d = Di[q], s = Si[q];
        float a = w * expf(-fabsf(sang(v3(d)) - l0) * id);
        D += v3(d) * a; wd += a; VD += a * a * d.w;
        if (loc_s || (!i && !j)) { float b = w * expf(-fabsf(sang(v3(s)) - r0) * is); S += v3(s) * b; ws += b; VS += b * b * s.w; }
    }
    wd = 1.f / fmaxf(wd, 1e-8f); ws = 1.f / fmaxf(ws, 1e-8f);
    Do[k] = make_float4(D.x * wd, D.y * wd, D.z * wd, VD * wd * wd);
    So[k] = make_float4(S.x * ws, S.y * ws, S.z * ws, VS * ws * ws);
}

__global__ void k_ghep(int n, Dem o, const float4 *D, const float4 *S, float3 *ra)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) ra[k] = v3(D[k]) * v3(o.alb[k]) + v3(S[k]);
}

TB float3 tia_giua(const Cam &c, float x, float y)
{
    return chuan(v3(c.R[0], c.R[1], c.R[2]) * ((x - c.cx) / c.fx) + v3(c.R[3], c.R[4], c.R[5]) * ((y - c.cy) / c.fy) + v3(c.R[6], c.R[7], c.R[8]));
}

// ảnh số hiệu: mỗi điểm ảnh bắn ss x ss tia đều nhau, đếm mỗi số hiệu trúng mấy tia
__global__ void k_ma(Canh s, Cam c, int W, int H, int ss, uchar4 *ra)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int d[4] = {0, 0, 0, 0};
    for (int j = 0; j < ss; j++) for (int i = 0; i < ss; i++) {
        float3 o = v3(c.C[0], c.C[1], c.C[2]), r = tia_giua(c, x + (i + .5f) / ss, y + (j + .5f) / ss);
        for (int k = 0; k < 8; k++) {
            Cham h; ban<false>(s, o, r, 1e30f, &h, 0);
            if (h.i < 0) break;
            const TG g = s.tg[h.i];
            if (s.vl[__float_as_int(g.v0.w)].cho) { o = o + r * (h.t + 1e-2f); continue; }
            int m = __float_as_int(g.e1.w);
            if (m > 0 && m < 5) d[m - 1]++;
            break;
        }
    }
    ra[y * W + x] = make_uchar4(d[0], d[1], d[2], d[3]);
}

// diện tích nếu không bị gì che, kể cả phần ngoài mép hình: chỉ xét các tam giác mang số hiệu ma
__global__ void k_ca(Canh s, Cam c, int W, int H, int ma, int *ra)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 3 * W || y >= 3 * H) return;
    Cham h; ban<false>(s, v3(c.C[0], c.C[1], c.C[2]), tia_giua(c, x - W + .5f, y - H + .5f), 1e30f, &h, ma);
    if (h.i >= 0) atomicAdd(ra, 1);
}

// ---------- phía CPU: dựng cây hộp (SAH chia ngăn) ----------
struct Hop3 { float a[3], b[3]; void rong() { for (int i = 0; i < 3; i++) { a[i] = 1e30f; b[i] = -1e30f; } }
    void them(const Hop3 &o) { for (int i = 0; i < 3; i++) { a[i] = std::min(a[i], o.a[i]); b[i] = std::max(b[i], o.b[i]); } }
    float dt() const { float x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2]; return x < 0 ? 0 : x * y + y * z + z * x; } };
struct Dung {
    std::vector<Hop3> h; std::vector<float> g; std::vector<int> id; std::vector<Nut> nut;
    int la(int i, int n) { return ~((i << 3) | n); }
    int xay(int i0, int n, const Hop3 &hop, int sau)
    {
        if (n <= 2 || sau > 40) { if (n <= 7) return la(i0, n); }
        Hop3 gt; gt.rong();
        for (int i = i0; i < i0 + n; i++) for (int k = 0; k < 3; k++) { float q = g[id[i] * 3 + k]; gt.a[k] = std::min(gt.a[k], q); gt.b[k] = std::max(gt.b[k], q); }
        const int B = 16; float tot = 1e30f; int tr = -1, vt = 0;
        for (int k = 0; k < 3; k++) {
            float w = gt.b[k] - gt.a[k]; if (w < 1e-6f) continue;
            Hop3 hb[B]; int nb[B] = {0}; for (int i = 0; i < B; i++) hb[i].rong();
            for (int i = i0; i < i0 + n; i++) { int q = std::min(B - 1, (int)((g[id[i] * 3 + k] - gt.a[k]) / w * B)); nb[q]++; hb[q].them(h[id[i]]); }
            float ph[B]; Hop3 t; t.rong(); int m = 0;
            for (int i = B - 1; i > 0; i--) { t.them(hb[i]); m += nb[i]; ph[i] = t.dt() * m; }
            t.rong(); m = 0;
            for (int i = 0; i < B - 1; i++) { t.them(hb[i]); m += nb[i]; float c = t.dt() * m + ph[i + 1]; if (m && m < n && c < tot) { tot = c; tr = k; vt = i; } }
        }
        if (n <= 7 && (tr < 0 || tot * 1.f + hop.dt() * 1.2f >= hop.dt() * n)) return la(i0, n);
        int gi;
        if (tr < 0) gi = i0 + n / 2;
        else {
            float w = gt.b[tr] - gt.a[tr], a = gt.a[tr];
            gi = std::partition(id.begin() + i0, id.begin() + i0 + n, [&](int t) { return std::min(B - 1, (int)((g[t * 3 + tr] - a) / w * B)) <= vt; }) - id.begin();
            if (gi == i0 || gi == i0 + n) gi = i0 + n / 2;
        }
        Hop3 A, C; A.rong(); C.rong();
        for (int i = i0; i < gi; i++) A.them(h[id[i]]);
        for (int i = gi; i < i0 + n; i++) C.them(h[id[i]]);
        int o = nut.size(); nut.emplace_back();
        int l = xay(i0, gi - i0, A, sau + 1), r = xay(gi, i0 + n - gi, C, sau + 1);
        Nut &u = nut[o];
        u.a = make_float4(A.a[0], A.b[0], A.a[1], A.b[1]); u.b = make_float4(C.a[0], C.b[0], C.a[1], C.b[1]); u.z = make_float4(A.a[2], A.b[2], C.a[2], C.b[2]); u.c = make_int4(l, r, 0, 0);
        return o;
    }
};

// ---------- trạng thái và các hàm Python gọi ----------
static Canh S; static Dem DM; static float4 *DP[2]; static float3 *RA; static int ND = 0;
static Nut *g_nut; static TG *g_tg; static TS *g_ts; static VL *g_vl; static float *g_ch, *g_cc;
static size_t c_nut, c_tg, c_vl, c_ch, c_cc; static cudaArray_t g_tr, g_va[32]; static uchar4 *g_ma; static size_t c_ma; static int *g_dem;
static unsigned char *g_chon; static size_t c_chon; static bool co_chon = false;

template <class T> static int cho(T *&p, size_t &c, size_t n) { if (n > c) { if (p) cudaFree(p); c = n + n / 4 + 16; KT(cudaMalloc(&p, c * sizeof(T))); } return 0; }

extern "C" int ve_mo() { KT(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)); KT(cudaSetDevice(0)); memset(&S, 0, sizeof S); KT(cudaMalloc(&g_dem, 4)); return 0; }

extern "C" int ve_van(int i, int w, int h, const unsigned char *rgba, int lap)
{
    if (S.van[i]) { KT(cudaDestroyTextureObject(S.van[i])); KT(cudaFreeArray(g_va[i])); S.van[i] = 0; }
    cudaChannelFormatDesc f = cudaCreateChannelDesc<uchar4>();
    KT(cudaMallocArray(&g_va[i], &f, w, h));
    KT(cudaMemcpy2DToArray(g_va[i], 0, 0, rgba, w * 4, w * 4, h, cudaMemcpyHostToDevice));
    cudaResourceDesc r; memset(&r, 0, sizeof r); r.resType = cudaResourceTypeArray; r.res.array.array = g_va[i];
    cudaTextureDesc t; memset(&t, 0, sizeof t);
    t.addressMode[0] = t.addressMode[1] = lap == 2 ? cudaAddressModeMirror : lap ? cudaAddressModeWrap : cudaAddressModeClamp;
    t.filterMode = cudaFilterModeLinear; t.readMode = cudaReadModeNormalizedFloat; t.sRGB = 1; t.normalizedCoords = 1;
    KT(cudaCreateTextureObject(&S.van[i], &r, &t, NULL));
    return 0;
}

extern "C" int ve_troi(int w, int h, const float *rgba)
{
    if (S.troi) { KT(cudaDestroyTextureObject(S.troi)); KT(cudaFreeArray(g_tr)); S.troi = 0; }
    cudaChannelFormatDesc f = cudaCreateChannelDesc<float4>();
    KT(cudaMallocArray(&g_tr, &f, w, h));
    KT(cudaMemcpy2DToArray(g_tr, 0, 0, rgba, w * 16, w * 16, h, cudaMemcpyHostToDevice));
    cudaResourceDesc r; memset(&r, 0, sizeof r); r.resType = cudaResourceTypeArray; r.res.array.array = g_tr;
    cudaTextureDesc t; memset(&t, 0, sizeof t);
    t.addressMode[0] = cudaAddressModeWrap; t.addressMode[1] = cudaAddressModeClamp; t.filterMode = cudaFilterModeLinear; t.readMode = cudaReadModeElementType; t.normalizedCoords = 1;
    KT(cudaCreateTextureObject(&S.troi, &r, &t, NULL));
    std::vector<float> ch(h + 1), cc(h * (w + 1));
    double T = 0; std::vector<double> hg(h);
    for (int y = 0; y < h; y++) {
        double q = 0, st = sin((y + .5) * M_PI / h);
        std::vector<double> c(w);
        for (int x = 0; x < w; x++) {                            // độ sáng cao nhất quanh ô, để chỗ nội suy sát mép đèn không bị lấy mẫu thiếu
            double m = 0;
            for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { const float *p = rgba + 4 * (std::min(std::max(y + j, 0), h - 1) * w + (x + i + w) % w); m = std::max(m, (.2126 * p[0] + .7152 * p[1] + .0722 * p[2]) * (i || j ? .5 : 1.)); }
            c[x] = m * st + 1e-6; q += c[x];
        }
        double a = 0; float *o = &cc[y * (w + 1)]; o[0] = 0;
        for (int x = 0; x < w; x++) { a += c[x]; o[x + 1] = (float)(a / q); } o[w] = 1.f;
        hg[y] = q; T += q;
    }
    double a = 0; ch[0] = 0; for (int y = 0; y < h; y++) { a += hg[y]; ch[y + 1] = (float)(a / T); } ch[h] = 1.f;
    if (cho(g_ch, c_ch, ch.size()) || cho(g_cc, c_cc, cc.size())) return 1;
    KT(cudaMemcpy(g_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice)); KT(cudaMemcpy(g_cc, cc.data(), cc.size() * 4, cudaMemcpyHostToDevice));
    S.cdf_h = g_ch; S.cdf_c = g_cc; S.tw = w; S.th = h;
    return 0;
}

extern "C" int ve_den(int n, const float *d, float p_troi) { S.nden = std::min(n, 4); S.p_troi = n ? p_troi : 1.f; memcpy(S.den, d, S.nden * sizeof(Den)); return 0; }

extern "C" int ve_canh(int n, const float *V, const float *N, const float *UV, const int *vl, const int *ma, int nvl, const void *VLs)
{
    Dung D; D.h.resize(n); D.g.resize(n * 3); D.id.resize(n); D.nut.reserve(n);
    Hop3 g; g.rong();
    for (int i = 0; i < n; i++) {
        Hop3 b; b.rong();
        for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) { float q = V[i * 9 + j * 3 + k]; b.a[k] = std::min(b.a[k], q); b.b[k] = std::max(b.b[k], q); }
        D.h[i] = b; D.id[i] = i; g.them(b);
        for (int k = 0; k < 3; k++) D.g[i * 3 + k] = .5f * (b.a[k] + b.b[k]);
    }
    if (n < 8) return 2;
    if (D.xay(0, n, g, 0) != 0) return 3;
    std::vector<TG> t(n); std::vector<TS> s(n);
    for (int q = 0; q < n; q++) {
        int i = D.id[q]; const float *v = V + i * 9, *m = N + i * 9, *u = UV + i * 6;
        union { int i; float f; } a, b; a.i = vl[i]; b.i = ma[i];
        t[q].v0 = make_float4(v[0], v[1], v[2], a.f); t[q].e1 = make_float4(v[3] - v[0], v[4] - v[1], v[5] - v[2], b.f); t[q].e2 = make_float4(v[6] - v[0], v[7] - v[1], v[8] - v[2], 0);
        s[q].n0 = make_float4(m[0], m[1], m[2], u[0]); s[q].n1 = make_float4(m[3], m[4], m[5], u[2]); s[q].n2 = make_float4(m[6], m[7], m[8], u[4]); s[q].v = make_float4(u[1], u[3], u[5], 0);
    }
    if (c_tg < (size_t)n && g_ts) { cudaFree(g_ts); g_ts = 0; }
    if (cho(g_nut, c_nut, D.nut.size()) || cho(g_tg, c_tg, n) || cho(g_vl, c_vl, nvl)) return 1;
    if (!g_ts) KT(cudaMalloc(&g_ts, c_tg * sizeof(TS)));
    KT(cudaMemcpy(g_nut, D.nut.data(), D.nut.size() * sizeof(Nut), cudaMemcpyHostToDevice));
    KT(cudaMemcpy(g_tg, t.data(), n * sizeof(TG), cudaMemcpyHostToDevice)); KT(cudaMemcpy(g_ts, s.data(), n * sizeof(TS), cudaMemcpyHostToDevice));
    KT(cudaMemcpy(g_vl, VLs, nvl * sizeof(VL), cudaMemcpyHostToDevice));
    S.nut = g_nut; S.tg = g_tg; S.ts = g_ts; S.vl = g_vl;
    return 0;
}

static dim3 luoi(int W, int H) { return dim3((W + 7) / 8, (H + 7) / 8); }

// chọn vùng cho các lần ve_chup sau; m = NULL: vẽ cả hình
extern "C" int ve_chon(int n, const unsigned char *m)
{
    co_chon = m != NULL;
    if (!m) return 0;
    if (cho(g_chon, c_chon, (size_t)n)) return 1;
    KT(cudaMemcpy(g_chon, m, n, cudaMemcpyHostToDevice));
    return 0;
}

// spp phải là luỹ thừa của 2. loc = số lượt lọc hạt (0: để nguyên). ra: H x W x 3 số thực, tuyến tính, RGB. s0..s1: các mẫu chụp ở lượt này (nhoè động thì chia nhiều lượt, ra = NULL cho tới lượt cuối).
extern "C" int ve_chup(const Cam *c, int W, int H, int spp, int s0, int s1, int sau, unsigned hat, int loc, float *ra)
{
    int n = W * H; dim3 b(8, 8), g = luoi(W, H), b1(256), g1((n + 255) / 256);
    if (n > ND) {
        for (float4 **p : {&DM.dif, &DM.spe, &DM.alb, &DM.nrm, &DP[0], &DP[1]}) { if (*p) cudaFree(*p); KT(cudaMalloc(p, n * 16)); }
        if (DM.m2) cudaFree(DM.m2); KT(cudaMalloc(&DM.m2, n * 8)); if (RA) cudaFree(RA); KT(cudaMalloc(&RA, n * 12)); ND = n;
    }
    if (s0 == 0) { for (float4 *p : {DM.dif, DM.spe, DM.alb, DM.nrm}) KT(cudaMemset(p, 0, n * 16)); KT(cudaMemset(DM.m2, 0, n * 8)); }
    for (int i = s0; i < s1; i += 2) { k_ve<<<g, b>>>(S, *c, W, H, i, std::min(i + 2, s1), spp - 1, hat, sau, DM, co_chon ? g_chon : NULL); KT(cudaDeviceSynchronize()); }
    if (!ra) return 0;
    k_chia<<<g1, b1>>>(n, (float)s1, DM);
    float4 *A = DM.dif, *B = DM.spe, *C = DP[0], *D = DP[1];
    for (int i = 0; i < loc; i++) { k_loc<<<g, b>>>(W, H, 1 << i, DM, A, B, C, D, 3.f, 2.5f); std::swap(A, C); std::swap(B, D); }
    k_ghep<<<g1, b1>>>(n, DM, A, B, RA);
    KT(cudaMemcpy(ra, RA, n * 12, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int ve_ma(const Cam *c, int W, int H, int ss, unsigned char *ra)
{
    if (cho(g_ma, c_ma, (size_t)W * H)) return 1;
    k_ma<<<luoi(W, H), dim3(8, 8)>>>(S, *c, W, H, ss, g_ma);
    KT(cudaMemcpy(ra, g_ma, (size_t)W * H * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int ve_ca(const Cam *c, int W, int H, int ma, int *ra)
{
    KT(cudaMemset(g_dem, 0, 4));
    k_ca<<<luoi(3 * W, 3 * H), dim3(8, 8)>>>(S, *c, W, H, ma, g_dem);
    KT(cudaMemcpy(ra, g_dem, 4, cudaMemcpyDeviceToHost));
    return 0;
}
