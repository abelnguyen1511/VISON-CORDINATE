/* BỘ VẼ NHẸ của cảnh mô phỏng: chỉ vẽ hình hai camera thấy, chỉ vẽ lại chỗ có đổi, chạy trên CPU. Dữ liệu nướng sẵn đọc từ san/ (nuong.py).

   Một lần dời vật:
     1. đổ bóng của vật xuống nền và lên tường, theo các hướng sáng chính. Vật chỉ trượt ngang thì bóng y nguyên, dời theo là xong
     2. tìm những ô 32 x 32 điểm ảnh có đổi: có vật vừa tới hay vừa rời, hoặc bóng đậm nhạt khác đi
     3. ô chỉ có bóng đổi: lấy ảnh cảnh trống làm tối đi, tra bảng
     4. ô có vật: chiếu lưới qua đúng ống kính (có méo), 4 mẫu mỗi điểm ảnh, rồi qua nhoè ống kính, tối góc, lưới màu Bayer, nội suy màu, đường cong như camera thật
   Vẽ kỹ như vậy tốn chừng 80 ms, vật đang bay thì không kịp mà cũng không cần. Nên có hai mức, như game:
     nháp   lúc có vật đang dời: bớt hướng sáng, bóng tính thưa rồi nội suy, màu tính ở đỉnh lưới rồi tô thẳng (1 mẫu mỗi điểm ảnh, bỏ các bước của cảm biến). Chừng 10 ms
     nét    lúc mọi thứ vừa đứng yên: vẽ lại một lần cho đủ các bước ở trên, đúng chỗ đã vẽ nháp
   Hình ra chưa có nhiễu; nhe_pha cộng nhiễu cảm biến và nén, cũng chỉ ở chỗ có đổi.
   Nguồn gốc: bộ vẽ của phòng thí nghiệm bàn dài (stereo_rig/gap_5m_ban_dai), thêm tường, thêm camera đứng gần, bỏ cánh tay. */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nen_anh.h"

enum { SC = 2,                  /* 2 x 2 mẫu một điểm ảnh */
       LG = 8,                  /* lưới thưa từ điểm ảnh ra mặt nhận bóng */
       NV = 8,                  /* nhiều nhất chừng này vật */
       OMAX = 2112,             /* số ô 32 x 32 của một camera, nhiều nhất (1640 x 1232: 52 x 39) */
       DAI = 32, LE = 4,        /* cỡ một ô, lề của ô: nhoè 2 điểm, nội suy màu 1 điểm */
       RB = 8,                  /* vẽ tam giác theo từng dải 8 hàng cho vừa bộ nhớ đệm */
       N = DAI + 2 * LE,
       THUA = 3,                /* bản nháp: cứ chừng này hướng sáng lấy một */
       PHA = 9,                 /* giữ sẵn chừng này khung khác nhiễu cho mỗi camera; khung cuối để riêng cho người xem */
       DOAN = 160 };            /* nén JPEG từng đoạn rộng chừng này */

typedef struct { float f[2], c[2], d[4], R[9], C[3], nhoe, goc, sang[3], can[3]; } ThongSo;
typedef struct { int x0, y0, x1, y1; } O4;
typedef struct { float x, y, w, m[3]; int lung; unsigned lan; } Dinh; /* m: màu, ánh sáng thẳng lúc vẽ nét, sẵn Y U V lúc vẽ nháp; lung: mặt này quay lưng về camera; lan: màu tính ở lượt vẽ nào */
typedef struct {
    ThongSo p; int W, H, kieu;                                      /* kieu 0: NV12, sáng 16..235; 1: 4:2:2, sáng 0..255 như trong JPEG */
    const uint16_t *nen; const uint8_t *phu[2]; float thang;        /* cảnh trống; mỗi điểm ảnh có mấy phần 16 là nền, là tường */
    uint8_t *tinh, *ra;                                             /* cảnh trống, và hình đang có */
    float *mat[2]; int bw, bh; float g[3];                          /* nút lưới thưa rơi vào đâu trên nền (x, y), trên tường (x, z) */
    int tw, th; uint8_t doi[OMAX], phu_o[NV][OMAX], co_mat[2][OMAX], *dung[2]; O4 bong_cu[NV][2];      /* ô nào phải vẽ lại; mỗi vật chiếm những ô nào; ô nào có nền, có tường; nút lưới thưa nào cần tính */
    float *sn[2], *sd[2];                                           /* nền và tường còn mấy phần sáng ở từng nút: lúc này, và lúc vẽ ô đó lần cuối */
    Dinh *dinh[NV]; float *mau, *bz, *bm; int *ke, *dau; unsigned lan;
    int sc; uint8_t no[OMAX];                                       /* chỗ của đỉnh đang tính theo mấy mẫu một điểm ảnh (1: nháp, SC: nét); ô nào đang là bản nháp */
    unsigned ban, ban_o[OMAX];                                      /* đã vẽ mấy lượt, và ô nào đổi lần cuối ở lượt mấy */
    uint8_t toi[256][256], nhat[256][256];                          /* bảng: làm tối một mức sáng, làm nhạt một mức màu */
} Cam;
typedef struct { int nv, nt, nbv, nbt; const float *v; const uint8_t *vl; const int *t; const float *bv; const int *bt; float px; } Luoi;
typedef struct { float R[9], t[3]; int hien, doi; } The;            /* doi: bit 0 đã đổi chỗ, bit 1 đã đổi cả hướng */
typedef struct { float nham, bong; const float *soi; } Vl;
typedef struct { float u0, v0, o; int nu, nv; float *a; int co; float bb[4]; int ky, x0, y0, x1, y1; float R[9], t[3]; } Bong;      /* ky: 0 chưa tính, 1 tính cho bản nháp, 2 tính đủ; R, t: vật đứng thế nào lúc tính */

static Cam CAM[2];
static Luoi LU[NV]; static The TH[NV]; static int nl, maxv;
static Vl VL[16];
static Bong BO[NV][2]; static float DAY[NV]; static int *dau_vet; static float *chieu_b;
static const float *HUONG[2], *ROI; static int nh[2], nr, ns; static float Y0;
static const int8_t *NHY, *NHUV; static uint8_t he_nhieu[2][16], cong8[65536];

static inline float kep(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline int kepi(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
static float cong(float x) { x = x < 0 ? 0 : x < .8f ? x : .8f + .2f * (1 - expf(-(x - .8f) / .2f)); return x <= .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f; }
static float mo_cong(float y) { float x = y <= .04045f ? y / 12.92f : powf((y + .055f) / 1.055f, 2.4f); return x < .8f ? x : x > .9999f ? 2.6f : .8f - .2f * logf(1 - (x - .8f) / .2f); }

/* ---------- mở ---------- */
static void mat_cua(const Cam *c, float u, float v, float *n, float *t) {      /* điểm ảnh -> chỗ trên nền, chỗ trên tường */
    const ThongSo *p = &c->p; float X = (u - p->c[0]) / p->f[0], Y = (v - p->c[1]) / p->f[1], x = X, y = Y;
    for (int i = 0; i < 20; i++) { float r = x * x + y * y, g = 1 + r * (p->d[0] + r * p->d[1]); float a = (X - 2 * p->d[2] * x * y - p->d[3] * (r + 2 * x * x)) / g, b = (Y - p->d[2] * (r + 2 * y * y) - 2 * p->d[3] * x * y) / g; x = a; y = b; }
    const float *R = p->R; float d[3] = {R[0] * x + R[3] * y + R[6], R[1] * x + R[4] * y + R[7], R[2] * x + R[5] * y + R[8]};
    float k = d[2] < -.02f ? -p->C[2] / d[2] : 1e4f, q = d[1] > .05f ? (Y0 - p->C[1]) / d[1] : 1e4f;
    n[0] = p->C[0] + k * d[0]; n[1] = p->C[1] + k * d[1]; t[0] = p->C[0] + q * d[0]; t[1] = p->C[2] + q * d[2];
}

static void dung_tinh(Cam *c);
static size_t co_hinh(const Cam *c) { return (size_t)c->W * c->H * (c->kieu ? 4 : 3) / 2; }

void nhe_cam(int b, const float *p, int W, int H, int kieu, const uint16_t *nen, const uint8_t *phu_n, const uint8_t *phu_t, float thang) {
    Cam *c = &CAM[b]; memset(c, 0, sizeof *c); memcpy(&c->p, p, sizeof c->p); c->W = W; c->H = H; c->kieu = kieu; c->nen = nen; c->phu[0] = phu_n; c->phu[1] = phu_t; c->thang = 1 / thang;
    float s = 0, k[3]; for (int i = 0; i < 3; i++) { k[i] = expf(-.5f * i * i / (c->p.nhoe * c->p.nhoe)); s += i ? 2 * k[i] : k[i]; } for (int i = 0; i < 3; i++) c->g[i] = k[i] / s;
    c->sc = SC; c->ban = 1; c->bw = W / LG + 2; c->bh = H / LG + 2; for (int k = 0; k < 2; k++) c->mat[k] = malloc(sizeof(float) * 2 * c->bw * c->bh);
    for (int j = 0; j < c->bh; j++) for (int i = 0; i < c->bw; i++) { int q = 2 * (j * c->bw + i); mat_cua(c, i * LG, j * LG, c->mat[0] + q, c->mat[1] + q); }
    c->tinh = malloc(co_hinh(c)); c->ra = malloc(co_hinh(c)); c->tw = (W + DAI - 1) / DAI; c->th = (H + DAI - 1) / DAI; if (c->tw * c->th > OMAX) abort(); for (int i = 0; i < OMAX; i++) c->ban_o[i] = 1;
    for (int k = 0; k < 2; k++) {
        int nn = c->bw * c->bh, nt = c->tw * c->th, B = DAI / LG; c->dung[k] = calloc(nn, 1); c->sn[k] = malloc(4 * nn); c->sd[k] = malloc(4 * 25 * nt); for (int i = 0; i < nn; i++) c->sn[k][i] = 1; for (int i = 0; i < 25 * nt; i++) c->sd[k][i] = 1;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (c->phu[k][(size_t)y * W + x]) c->co_mat[k][y / DAI * c->tw + x / DAI] = 1;
        for (int i = 0; i < nt; i++) if (c->co_mat[k][i]) for (int j = 0; j <= B; j++) for (int e = 0; e <= B; e++) { int y = i / c->tw * B + j, x = i % c->tw * B + e; if (y < c->bh && x < c->bw) c->dung[k][y * c->bw + x] = 1; }
    }
    if (!cong8[65535]) for (int i = 0; i < 65536; i++) cong8[i] = (uint8_t)kep(cong(i / 30000.f) * 255 + .5f, 0, 255);
    float d = kieu ? 0 : 16, r = kieu ? 255 : 219;
    for (int s = 0; s < 256; s++) for (int y = 0; y < 256; y++) { float v = kep((y - d) / r, 0, 1), q = powf(s / 255.f, 1 / 2.35f); c->toi[s][y] = (uint8_t)kep(d + .5f + r * cong(mo_cong(v) * s / 255.f), 0, 255); c->nhat[s][y] = (uint8_t)(128.5f + (y - 128) * q); }
}
void nhe_den(int n0, const float *huong_nen, int n1, const float *huong_tuong, int r, const float *roi, int s, float y0) { nh[0] = n0; HUONG[0] = huong_nen; nh[1] = n1; HUONG[1] = huong_tuong; nr = r; ROI = roi; ns = s; Y0 = y0; }
void nhe_vl(int i, float nham, float bong, const float *soi) { VL[i] = (Vl){nham, bong, soi}; }
int nhe_luoi(int nv, const float *v, const uint8_t *vl, int nt, const int *t, int nbv, const float *bv, int nbt, const int *bt, float px) {
    LU[nl] = (Luoi){nv, nt, nbv, nbt, v, vl, t, bv, bt, px}; TH[nl] = (The){{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}, 0, 1}; maxv = nv > maxv ? nv : maxv; return nl++;
}
void nhe_nhieu(const int8_t *y, const int8_t *uv, const float *he) { NHY = y; NHUV = uv; for (int b = 0; b < 2; b++) for (int i = 0; i < 16; i++) he_nhieu[b][i] = (uint8_t)kep(he[16 * b + i] * 16 + .5f, 1, 120); }

void nhe_san(void) {                                                /* đã nạp đủ: cấp chỗ làm việc, dựng ảnh cảnh trống */
    na_san();
    for (int i = 0; i < nl; i++) for (int k = 0; k < 2; k++) { Bong *b = &BO[i][k]; b->o = 2; b->nu = 200; b->nv = k ? 130 : 200; b->a = calloc(b->nu * b->nv, 4); }
    dau_vet = calloc(200 * 200, 4); chieu_b = malloc(8 * maxv);
    for (int b = 0; b < 2; b++) {
        Cam *c = &CAM[b]; dung_tinh(c); memcpy(c->ra, c->tinh, co_hinh(c)); c->bz = malloc(4 * SC * SC * RB * (c->W + 1)); c->bm = malloc(12 * SC * SC * RB * (c->W + 1)); c->mau = malloc(16 * N * c->W); c->dau = malloc(4 * (c->th * DAI / RB + 1));
        int nt = 0; for (int i = 0; i < nl; i++) { nt += LU[i].nt; c->dinh[i] = calloc(LU[i].nv, sizeof(Dinh)); } c->ke = malloc(4 * nt + 4);
    }
}
void nhe_dat(int i, const float *R, const float *t, int hien) { The *h = &TH[i]; if (h->hien == hien && !memcmp(h->R, R, 36) && !memcmp(h->t, t, 12)) return; h->doi |= memcmp(h->R, R, 36) || h->hien != hien ? 3 : 1; memcpy(h->R, R, 36); memcpy(h->t, t, 12); h->hien = hien; }
float nhe_day(int i, const float *R) { const Luoi *l = &LU[i]; float m = 1e9f; for (int k = 0; k < l->nv; k++) { const float *v = l->v + 10 * k; float z = R[6] * v[0] + R[7] * v[1] + R[8] * v[2]; m = z < m ? z : m; } return m; }

/* ---------- bóng trên nền (k = 0) và trên tường (k = 1) ---------- */
static float bong_tai(const Bong *b, float x, float y) {
    if (!b->co) return 0; float u = (x - b->u0) / b->o - .5f, v = (y - b->v0) / b->o - .5f; if (u < 0 || v < 0 || u >= b->nu - 1 || v >= b->nv - 1) return 0;
    int i = u, j = v; float p = u - i, q = v - j; const float *a = b->a + j * b->nu + i; return (a[0] * (1 - p) + a[1] * p) * (1 - q) + (a[b->nu] * (1 - p) + a[b->nu + 1] * p) * q;
}

static void hop_bong(Bong *b) { b->bb[0] = b->u0 + (b->x0 - .5f) * b->o; b->bb[1] = b->v0 + (b->y0 - .5f) * b->o; b->bb[2] = b->u0 + (b->x1 + 1.5f) * b->o; b->bb[3] = b->v0 + (b->y1 + 1.5f) * b->o; }
static void do_bong(int i, int k, int nhap) {
    Bong *b = &BO[i][k]; const Luoi *l = &LU[i]; const The *h = &TH[i]; if (!h->hien) { b->co = b->ky = 0; return; }
    int truot = b->ky > !nhap && !memcmp(b->R, h->R, 36) && b->t[2] == h->t[2] && (!k || b->t[1] == h->t[1]);      /* đèn ở xa: trượt ngang mặt nhận bóng thì bóng không đổi hình */
    b->u0 = h->t[0] - b->nu * b->o / 2; b->v0 = k ? -2 * b->o : h->t[1] - b->nv * b->o / 2; memcpy(b->t, h->t, 12); if (truot) { hop_bong(b); return; }
    memcpy(b->R, h->R, 36); b->ky = nhap ? 1 : 2; memset(b->a, 0, 4 * b->nu * b->nv); b->co = 1; memset(dau_vet, 0, 4 * b->nu * b->nv);
    int buoc = nhap ? THUA : 1; float du = 0, bu = 0; for (int n = 0; n < nh[k]; n++) { du += HUONG[k][5 * n + 3]; if (n % buoc == 0) bu += HUONG[k][5 * n + 3]; } bu = du / bu;
    for (int n = 0; n < nh[k]; n += buoc) {
        const float *d = HUONG[k] + 5 * n; float w = (d[3] - l->px * .55f * d[4]) * bu; w = w > 0 ? w : 0;                  /* phần sáng bị chắn, trừ phần chính vật ấy hắt lại */
        for (int e = 0; e < l->nbv; e++) {
            const float *v = l->bv + 3 * e; float X = h->R[0] * v[0] + h->R[1] * v[1] + h->R[2] * v[2] + h->t[0], Y = h->R[3] * v[0] + h->R[4] * v[1] + h->R[5] * v[2] + h->t[1], Z = h->R[6] * v[0] + h->R[7] * v[1] + h->R[8] * v[2] + h->t[2];
            float t = k ? fmaxf((Y - Y0) / d[1], 0) : Z / d[2], p = X - t * d[0], q = (k ? Z - t * d[2] : Y - t * d[1]); chieu_b[2 * e] = (p - b->u0) / b->o - .5f; chieu_b[2 * e + 1] = (q - b->v0) / b->o - .5f;
        }
        for (int e = 0; e < l->nbt; e++) {                          /* chỉ mặt quay về phía đèn: khối kín thì bóng vẫn đủ */
            const float *p = chieu_b + 2 * l->bt[3 * e], *q = chieu_b + 2 * l->bt[3 * e + 1], *r = chieu_b + 2 * l->bt[3 * e + 2]; float S = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]); if (S < 1e-4f) continue;
            int y0 = (int)ceilf(fmaxf(fminf(p[1], fminf(q[1], r[1])), 0)), y1 = (int)floorf(fminf(fmaxf(p[1], fmaxf(q[1], r[1])), b->nv - 1)); if (y1 < y0) continue;
            float mx = fminf(p[0], fminf(q[0], r[0])), Mx = fmaxf(p[0], fmaxf(q[0], r[0])), L[3][2], R[3][2]; const float *E[4] = {p, q, r, p}; int nl_ = 0, nr_ = 0;      /* cạnh trái, cạnh phải: chỗ cắt hàng 0, và dời bao nhiêu mỗi hàng */
            for (int s = 0; s < 3; s++) { float dy = E[s + 1][1] - E[s][1]; if (fabsf(dy) <= 1e-7f) continue; float g = (E[s + 1][0] - E[s][0]) / dy, *o = dy > 0 ? R[nr_++] : L[nl_++]; o[0] = E[s][0] - g * E[s][1]; o[1] = g; }
            for (int y = y0; y <= y1; y++) {
                float lo = fmaxf(mx, 0), hi = fminf(Mx, b->nu - 1); for (int s = 0; s < nl_; s++) lo = fmaxf(lo, L[s][0] + L[s][1] * y); for (int s = 0; s < nr_; s++) hi = fminf(hi, R[s][0] + R[s][1] * y);
                int x0 = (int)ceilf(lo - 1e-4f), x1 = (int)floorf(hi + 1e-4f); x0 = x0 < 0 ? 0 : x0; x1 = x1 >= b->nu ? b->nu - 1 : x1; int *m = dau_vet + y * b->nu; float *a = b->a + y * b->nu; for (int x = x0; x <= x1; x++) if (m[x] != n + 1) { m[x] = n + 1; a[x] += w; }
            }
        }
    }
    int X0 = b->nu, X1 = -1, Y0_ = b->nv, Y1 = -1;
    for (int j = 0; j < b->nv; j++) for (int x = 0; x < b->nu; x++) { float *a = b->a + j * b->nu + x; if (*a < .005f) { *a = 0; continue; } *a = *a > .97f ? .97f : *a; if (x < X0) X0 = x; if (x > X1) X1 = x; if (j < Y0_) Y0_ = j; if (j > Y1) Y1 = j; }
    if (X1 < 0) { b->co = 0; return; } b->x0 = X0; b->y0 = Y0_; b->x1 = X1; b->y1 = Y1; hop_bong(b);
}

/* ---------- chiếu ---------- */
static int chieu(const Cam *c, const float *P, float *u, float *v, float *w) {
    const ThongSo *p = &c->p; float a = P[0] - p->C[0], b = P[1] - p->C[1], d = P[2] - p->C[2], X = p->R[0] * a + p->R[1] * b + p->R[2] * d, Y = p->R[3] * a + p->R[4] * b + p->R[5] * d, Z = p->R[6] * a + p->R[7] * b + p->R[8] * d; if (Z < 20) return 0;
    float iz = 1 / Z, x = X * iz, y = Y * iz, r = x * x + y * y; if (r > .95f) return 0; float g = 1 + r * (p->d[0] + r * p->d[1]);
    *u = p->f[0] * (x * g + 2 * p->d[2] * x * y + p->d[3] * (r + 2 * x * x)) + p->c[0] + .5f; *v = p->f[1] * (y * g + p->d[2] * (r + 2 * y * y) + 2 * p->d[3] * x * y) + p->c[1] + .5f; *w = 1000 * iz; return 1;
}
static O4 vao_khung(const Cam *c, float x0, float y0, float x1, float y1) { O4 o = {kepi((int)floorf(x0), 0, c->W) & ~1, kepi((int)floorf(y0), 0, c->H) & ~1, (kepi((int)ceilf(x1), 0, c->W) + 1) & ~1, (kepi((int)ceilf(y1), 0, c->H) + 1) & ~1}; if (o.x1 <= o.x0 || o.y1 <= o.y0) o = (O4){0, 0, 0, 0}; return o; }
static O4 o_bong(const Cam *c, const Bong *b, int k) {              /* chỗ có bóng, trên ảnh */
    float m[4] = {1e9f, 1e9f, -1e9f, -1e9f}; if (!b->co) return (O4){0, 0, 0, 0};
    for (int j = 0; j <= 8; j++) for (int i = 0; i <= 8; i++) {
        if (i % 8 && j % 8) continue; float U = b->bb[0] + (b->bb[2] - b->bb[0]) * i / 8, V = b->bb[1] + (b->bb[3] - b->bb[1]) * j / 8, P[3] = {U, k ? Y0 : fminf(V, Y0), k ? fmaxf(V, 0) : 0}, u, v, w;
        if (!chieu(c, P, &u, &v, &w)) { const float *R = c->p.R; float a = P[0] - c->p.C[0], e = P[1] - c->p.C[1], d = P[2] - c->p.C[2]; u = R[0] * a + R[1] * e + R[2] * d > 0 ? c->W + 9 : -9; v = R[3] * a + R[4] * e + R[5] * d > 0 ? c->H + 9 : -9; }      /* ngoài tầm ống kính: coi như tới sát mép hình */
        m[0] = fminf(m[0], u); m[1] = fminf(m[1], v); m[2] = fmaxf(m[2], u); m[3] = fmaxf(m[3], v);
    }
    return vao_khung(c, m[0] - 2, m[1] - 2, m[2] + 2, m[3] + 2);
}

/* Tam giác này có thấy không, và (nới ra vừa đủ cho ống kính làm nhoè) chạm những ô nào: x0..x1, y0..y1, tính cả hai đầu. */
static inline int o_tam_giac(const Cam *c, const Dinh *a, const Dinh *b, const Dinh *e, O4 *o) {
    if (a->w == 0 || b->w == 0 || e->w == 0 || (a->lung & b->lung & e->lung)) return 0;
    float x0 = fminf(a->x, fminf(b->x, e->x)), x1 = fmaxf(a->x, fmaxf(b->x, e->x)), y0 = fminf(a->y, fminf(b->y, e->y)), y1 = fmaxf(a->y, fmaxf(b->y, e->y)); if (x1 <= 0 || y1 <= 0 || x0 >= c->W * c->sc || y0 >= c->H * c->sc) return 0;
    const float k = 1.f / (c->sc * DAI), le = (LE + 1.f) / DAI; *o = (O4){kepi((int)floorf(x0 * k - le), 0, c->tw - 1), kepi((int)floorf(y0 * k - le), 0, c->th - 1), kepi((int)floorf(x1 * k + le), 0, c->tw - 1), kepi((int)floorf(y1 * k + le), 0, c->th - 1)}; return 1;
}

/* ---------- màu của từng đỉnh ---------- */
static inline void tra(const float *M, int n, const float *d, float *o) {      /* bản đồ gấp tám mặt */
    float s = 1 / (fabsf(d[0]) + fabsf(d[1]) + fabsf(d[2]) + 1e-9f), x = d[0] * s, y = d[1] * s; if (d[2] < 0) { float a = (1 - fabsf(y)) * (x >= 0 ? 1 : -1), b = (1 - fabsf(x)) * (y >= 0 ? 1 : -1); x = a; y = b; }
    float u = (x + 1) * .5f * (n - 1), v = (y + 1) * .5f * (n - 1); int i = kepi((int)u, 0, n - 2), j = kepi((int)v, 0, n - 2); float p = u - i, q = v - j; const float *t = M + 3 * (j * n + i), *e = t + 3 * n;
    for (int c = 0; c < 3; c++) o[c] = (t[c] * (1 - p) + t[c + 3] * p) * (1 - q) + (e[c] * (1 - p) + e[c + 3] * p) * q;
}
static inline void dat_dinh(const The *h, const float *v, float *P, float *M) { const float *R = h->R; for (int e = 0; e < 3; e++) { P[e] = R[3 * e] * v[0] + R[3 * e + 1] * v[1] + R[3 * e + 2] * v[2] + h->t[e]; M[e] = R[3 * e] * v[3] + R[3 * e + 1] * v[4] + R[3 * e + 2] * v[5]; } }
static void cho_dinh(Cam *c, int li, int quen) {                    /* mọi đỉnh của lưới nằm đâu trên ảnh, và lưới chiếm những ô nào. quen: màu đã tính không dùng lại được */
    const Luoi *l = &LU[li]; Dinh *D = c->dinh[li]; uint8_t *p = c->phu_o[li]; const float sc = c->sc;
    for (int k = 0; k < l->nv; k++) {
        float P[3], M[3]; Dinh *o = D + k; dat_dinh(&TH[li], l->v + 10 * k, P, M); if (quen) o->lan = 0; if (!chieu(c, P, &o->x, &o->y, &o->w)) { o->w = 0; continue; } o->x *= sc; o->y *= sc;
        float V[3] = {c->p.C[0] - P[0], c->p.C[1] - P[1], c->p.C[2] - P[2]}; o->lung = V[0] * M[0] + V[1] * M[1] + V[2] * M[2] < -.02f * sqrtf(V[0] * V[0] + V[1] * V[1] + V[2] * V[2]);
    }
    for (int i = 0; i < l->nt; i++) { O4 o; if (o_tam_giac(c, D + l->t[3 * i], D + l->t[3 * i + 1], D + l->t[3 * i + 2], &o)) for (int y = o.y0; y <= o.y1; y++) memset(p + y * c->tw + o.x0, 1, o.x1 - o.x0 + 1); }
}
/* Ánh sáng tới một chỗ trên vật: từ trên xuống bị vật treo phía trên che, từ nền hắt lên thì yếu đi ở chỗ nền có bóng. */
static void sang_quanh(int li, const float *P, const float *M, float *tren, float *duoi) {
    *tren = *duoi = 1; float k = P[2] + 2; for (int g = 0; g < nl; g++) { if (P[2] < 160) *duoi *= 1 - bong_tai(&BO[g][0], P[0] + M[0] * k, P[1] + M[1] * k); if (g != li && TH[g].hien && DAY[g] > P[2]) *tren *= 1 - bong_tai(&BO[g][0], P[0], P[1]); }
}
static void mau_dinh(const Cam *c, int li, int k, Dinh *o) {
    const Luoi *l = &LU[li]; const float *v = l->v + 10 * k; float P[3], M[3]; dat_dinh(&TH[li], v, P, M);
    const Vl *m = &VL[l->vl[k]]; float V[3] = {c->p.C[0] - P[0], c->p.C[1] - P[1], c->p.C[2] - P[2]}, q = 1 / sqrtf(V[0] * V[0] + V[1] * V[1] + V[2] * V[2]); for (int e = 0; e < 3; e++) V[e] *= q;
    float nv = V[0] * M[0] + V[1] * M[1] + V[2] * M[2], ao = v[9], Et[3], Ed[3], S[3], T[3], tren, duoi; if (nv < 0) { for (int e = 0; e < 3; e++) M[e] = -M[e]; nv = -nv; } nv = nv < .04f ? .04f : nv; for (int e = 0; e < 3; e++) T[e] = 2 * nv * M[e] - V[e];
    sang_quanh(li, P, M, &tren, &duoi); tra(ROI, nr, M, Et); tra(ROI + 3 * nr * nr, nr, M, Ed); tra(m->soi, ns, T, S);
    float r0 = 1 - m->nham, r1 = -.0275f * m->nham + .0425f, r2 = -.572f * m->nham + 1.04f, r3 = .022f * m->nham - .04f, a4 = fminf(r0 * r0, exp2f(-9.28f * nv)) * r0 + r1, A = -1.04f * a4 + r2, B = 1.04f * a4 + r3, so = kep(ao * (.35f + .65f * (T[2] > 0 ? tren : duoi)), 0, 1), f = .04f * m->bong, u5 = 1 - nv, F = f + (1 - f) * u5 * u5 * u5 * u5 * u5; B = B < 0 ? 0 : B;
    for (int e = 0; e < 3; e++) o->m[e] = v[6 + e] * (Et[e] * tren + Ed[e] * duoi) * ao * .3183099f * (1 - F) * .955f + (f * A + B * kep(m->bong, 0, 1)) * S[e] * so;
}

/* Bản nháp: qua luôn đường cong của camera ngay ở đỉnh, còn lại chỉ là nội suy Y U V */
static void mau_nhap(const Cam *c, int li, int k, Dinh *o) {
    mau_dinh(c, li, k, o); const ThongSo *p = &c->p; float u = (o->x - p->c[0]) / p->f[0], v = (o->y - p->c[1]) / p->f[1], g = 1 - p->goc * (u * u + v * v), r[3];
    for (int e = 0; e < 3; e++) r[e] = cong8[(int)kep(kep(o->m[e] * g * p->sang[e], 0, 1.6f) * p->can[e] * 30000, 0, 65535)];
    static const float M[2][3][4] = {{{66, 129, 25, 4096}, {-38, -74, 112, 32768}, {112, -94, -18, 32768}}, {{77, 150, 29, 0}, {-43, -85, 128, 32768}, {128, -107, -21, 32768}}};
    for (int e = 0; e < 3; e++) { const float *m = M[c->kieu][e]; o->m[e] = kep((m[0] * r[0] + m[1] * r[1] + m[2] * r[2] + m[3]) * (1 / 256.f), 0, 255); }
}

/* ---------- vẽ tam giác lên bộ mẫu của một dải: mỗi hàng tính ngay đoạn nằm trong tam giác rồi tô bốn mẫu một lần ---------- */
static void tam_giac(float *bz, float *bm, int rw, int ya, int yb, int xa, int xb, const Dinh *a, const Dinh *b, const Dinh *c) {
    float X1 = b->x - a->x, Y1 = b->y - a->y, X2 = c->x - a->x, Y2 = c->y - a->y, S = X1 * Y2 - X2 * Y1; if (fabsf(S) < 1e-5f) return; float k = 1 / S;
    int y0 = (int)ceilf(fminf(a->y, fminf(b->y, c->y)) - .5f), y1 = (int)floorf(fmaxf(a->y, fmaxf(b->y, c->y)) - .5f); y0 = y0 < ya ? ya : y0; y1 = y1 >= yb ? yb - 1 : y1; if (y1 < y0) return;
    float mx = fminf(a->x, fminf(b->x, c->x)) - .5f, Mx = fmaxf(a->x, fmaxf(b->x, c->x)) - .5f, du = Y2 * k, dv = -Y1 * k, dw = du * (b->w - a->w) + dv * (c->w - a->w), dm[3]; for (int e = 0; e < 3; e++) dm[e] = du * (b->m[e] - a->m[e]) + dv * (c->m[e] - a->m[e]);
    int gx = (int)ceilf(mx), n0 = 0, n1 = 0, nb = 0;
    float px = gx + .5f - a->x, py = y0 + .5f - a->y, u0 = (px * Y2 - X2 * py) * k, v0 = (X1 * py - px * Y1) * k, uy = -X2 * k, vy = X1 * k, wb = b->w - a->w, wc = c->w - a->w, md[3], my[3], w0 = a->w + u0 * wb + v0 * wc, wy = uy * wb + vy * wc;
    for (int e = 0; e < 3; e++) { float B = b->m[e] - a->m[e], C = c->m[e] - a->m[e]; md[e] = a->m[e] + u0 * B + v0 * C; my[e] = uy * B + vy * C; }
    float K[3][3] = {{u0, uy, du}, {v0, vy, dv}, {1 - u0 - v0, -uy - vy, -du - dv}}, L[3][2], H[3][2], P[3][2];      /* ba cạnh: giá trị ở góc, đổi theo y, đổi theo x */
    for (int s = 0; s < 3; s++) { float *q = K[s], *r; if (fabsf(q[2]) > 1e-9f) { float d = 1 / q[2]; r = q[2] > 0 ? L[n0++] : H[n1++]; r[0] = (-1e-5f - q[0]) * d; r[1] = -q[1] * d; } else { r = P[nb++]; r[0] = q[0] + 1e-5f; r[1] = q[1]; } }
    const float32x4_t so = {0, 1, 2, 3}; float mn = fmaxf(xa - gx, 0), Mn = fminf(Mx, xb - 1) - gx;
    for (int y = 0; y <= y1 - y0; y++) {
        float lo = mn, hi = Mn; int bo = 0; for (int s = 0; s < n0; s++) lo = fmaxf(lo, L[s][0] + L[s][1] * y); for (int s = 0; s < n1; s++) hi = fminf(hi, H[s][0] + H[s][1] * y); for (int s = 0; s < nb; s++) bo |= P[s][0] + P[s][1] * y < 0; if (bo || hi < lo) continue;
        int x0 = (int)ceilf(lo), n = (int)floorf(hi) - x0 + 1; if (n <= 0) continue;
        float *z = bz + (y0 + y - ya) * rw + (gx + x0 - xa), *q = bm + 3 * ((y0 + y - ya) * rw + (gx + x0 - xa)); float32x4_t X = vaddq_f32(so, vdupq_n_f32(x0)), W = vdupq_n_f32(w0 + wy * y), M[3]; for (int e = 0; e < 3; e++) M[e] = vdupq_n_f32(md[e] + my[e] * y);
        for (; n > 0; n -= 4, z += 4, q += 12, X = vaddq_f32(X, vdupq_n_f32(4))) {
            float32x4_t cu = vld1q_f32(z), w = vfmaq_n_f32(W, X, dw); uint32x4_t co = vcgtq_f32(w, cu); if (n < 4) co = vandq_u32(co, vcltq_f32(so, vdupq_n_f32(n))); if (!vmaxvq_u32(co)) continue;
            float32x4x3_t r = vld3q_f32(q); vst1q_f32(z, vbslq_f32(co, w, cu)); for (int e = 0; e < 3; e++) r.val[e] = vbslq_f32(co, vfmaq_n_f32(M[e], X, dm[e]), r.val[e]); vst3q_f32(q, r);
        }
    }
}

/* ---------- bóng lên ảnh ---------- */
static inline void sang_anh(const Cam *c, int x, int y, const int *co, int n, float *s) {      /* s[0]: nền ở điểm ảnh này còn mấy phần sáng, s[1]: tường */
    int i = x / LG, j = y / LG; float p = (x - i * LG) * (1.f / LG), q = (y - j * LG) * (1.f / LG);
    for (int k = 0; k < 2; k++) {
        const float *a = c->mat[k] + 2 * (j * c->bw + i), *b = a + 2 * c->bw; float X = (a[0] * (1 - p) + a[2] * p) * (1 - q) + (b[0] * (1 - p) + b[2] * p) * q, Y = (a[1] * (1 - p) + a[3] * p) * (1 - q) + (b[1] * (1 - p) + b[3] * p) * q; s[k] = 1;
        for (int e = 0; e < n; e++) s[k] *= 1 - bong_tai(&BO[co[e]][k], X, Y);
    }
}
static void ve_bong(Cam *c, O4 r, const int *co, int n) {
    int W = c->W, doc = c->kieu ? 1 : 2; const uint8_t *TU = c->tinh + (size_t)W * c->H; uint8_t *RU = c->ra + (size_t)W * c->H;
    for (int y = r.y0; y < r.y1; y += 2) {
        const uint8_t *a = c->tinh + y * W, *f = c->phu[0] + y * W, *h = c->phu[1] + y * W; uint8_t *o = c->ra + y * W; int nu = c->kieu ? 2 : 1;
        for (int e = 0; e < 2; e++) memcpy(o + e * W + r.x0, a + e * W + r.x0, r.x1 - r.x0); for (int e = 0; e < nu; e++) memcpy(RU + (y / doc + e) * W + r.x0, TU + (y / doc + e) * W + r.x0, r.x1 - r.x0);
        if (n) for (int x = r.x0; x < r.x1; x += 2) {
            int d[4] = {x, x + 1, x + W, x + W + 1}, co_n = f[d[0]] | f[d[1]] | f[d[2]] | f[d[3]], co_t = h[d[0]] | h[d[1]] | h[d[2]] | h[d[3]], tb = 0; if (!(co_n | co_t)) continue;
            float s[2]; sang_anh(c, x, y, co, n, s); if ((!co_n || s[0] > .997f) && (!co_t || s[1] > .997f)) continue;
            float t0 = (1 - s[0]) * (255 / 16.f), t1 = (1 - s[1]) * (255 / 16.f); for (int k = 0; k < 4; k++) { int z = 255 - (int)(t0 * f[d[k]] + t1 * h[d[k]] + .5f); tb += z; o[d[k]] = c->toi[z][a[d[k]]]; }
            for (int e = 0; e < nu; e++) { const uint8_t *u = TU + (y / doc + e) * W + x; uint8_t *v = RU + (y / doc + e) * W + x; v[0] = c->nhat[tb / 4][u[0]]; v[1] = c->nhat[tb / 4][u[1]]; }
        }
    }
}

static void ve_bong_nhap(Cam *c, O4 r) {                            /* độ sáng đã có sẵn ở các nút cách nhau 8 điểm ảnh, ở giữa thì nội suy */
    int W = c->W, doc = c->kieu ? 1 : 2, nu = c->kieu ? 2 : 1, bw = c->bw; const uint8_t *TU = c->tinh + (size_t)W * c->H; uint8_t *RU = c->ra + (size_t)W * c->H;
    for (int y = r.y0; y < r.y1; y++) memcpy(c->ra + y * W + r.x0, c->tinh + y * W + r.x0, r.x1 - r.x0); for (int y = r.y0 / doc; y < r.y1 / doc; y++) memcpy(RU + y * W + r.x0, TU + y * W + r.x0, r.x1 - r.x0);
    for (int y = r.y0; y < r.y1; y += LG) for (int x = r.x0; x < r.x1; x += LG) {
        int q = y / LG * bw + x / LG, toi = 0; float s[2][4]; for (int k = 0; k < 2; k++) { const float *a = c->sn[k] + q; int co = c->dung[k][q]; for (int e = 0; e < 4; e++) { s[k][e] = co ? 1 - a[e / 2 * bw + e % 2] : 0; toi |= s[k][e] > .003f; } } if (!toi) continue;
        for (int j = 0; j < LG; j += 2) {
            float g = (j + .5f) / LG, v[2], d[2]; for (int k = 0; k < 2; k++) { float a = (s[k][0] * (1 - g) + s[k][2] * g) * (255 / 16.f), b = (s[k][1] * (1 - g) + s[k][3] * g) * (255 / 16.f); d[k] = (b - a) * (2.f / LG); v[k] = a + .25f * d[k]; }
            const uint8_t *a = c->tinh + (y + j) * W + x, *f = c->phu[0] + (y + j) * W + x, *h = c->phu[1] + (y + j) * W + x; uint8_t *o = c->ra + (y + j) * W + x;
            for (int e = 0; e < LG; e += 2, v[0] += d[0], v[1] += d[1]) {
                int i[4] = {e, e + 1, e + W, e + W + 1}, tb = 0; for (int k = 0; k < 4; k++) { int z = 255 - (int)(v[0] * f[i[k]] + v[1] * h[i[k]] + .5f); tb += z; o[i[k]] = c->toi[z][a[i[k]]]; } const uint8_t *m = c->nhat[tb / 4];
                for (int k = 0; k < nu; k++) { size_t n = ((y + j) / doc + k) * (size_t)W + x + e; RU[n] = m[TU[n]]; RU[n + 1] = m[TU[n + 1]]; }
            }
        }
    }
}

/* ---------- từ ánh sáng tới hình của camera: một ô ---------- */
static void o_cam_bien(const Cam *c, const float *lin /* N x N x 3 */, int x0, int y0, int x1, int y1, uint8_t *ra) {
    static __thread float a[N * N * 3], b[N * N * 3], t[N * N]; const float *g = c->g; const ThongSo *p = &c->p;
    for (int j = 0; j < N; j++) for (int i = 2; i < N - 2; i++) for (int e = 0; e < 3; e++) { const float *q = lin + 3 * (j * N + i) + e; a[3 * (j * N + i) + e] = g[0] * q[0] + g[1] * (q[-3] + q[3]) + g[2] * (q[-6] + q[6]); }
    for (int j = 2; j < N - 2; j++) for (int i = 6; i < 3 * (N - 2); i++) { const float *q = a + 3 * j * N + i; b[3 * j * N + i] = g[0] * q[0] + g[1] * (q[-3 * N] + q[3 * N]) + g[2] * (q[-6 * N] + q[6 * N]); }
    for (int j = 2; j < N - 2; j++) for (int i = 2; i < N - 2; i++) {                                                /* mỗi điểm chỉ thấy một màu: RGGB */
        int X = x0 + i - LE, Y = y0 + j - LE, k = (X & 1) + (Y & 1); float u = (X - p->c[0]) / p->f[0], v = (Y - p->c[1]) / p->f[1]; t[j * N + i] = kep(b[3 * (j * N + i) + k] * (1 - p->goc * (u * u + v * v)) * p->sang[k], 0, 1.6f) * p->can[k];
    }
    uint8_t m[DAI * DAI * 3]; int w = x1 - x0, h = y1 - y0, W = c->W;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        const float *q = t + (j + LE) * N + i + LE; int X = x0 + i, Y = y0 + j; float r[3];
        if ((X ^ Y) & 1) { r[1] = q[0]; float n = .5f * (q[-1] + q[1]), d = .5f * (q[-N] + q[N]); r[Y & 1 ? 2 : 0] = n; r[Y & 1 ? 0 : 2] = d; }
        else { float dn = fabsf(q[-1] - q[1]), dd = fabsf(q[-N] - q[N]); int k = X & 1 ? 2 : 0; r[1] = dn > dd ? .5f * (q[-N] + q[N]) : .5f * (q[-1] + q[1]); r[k] = q[0]; r[2 - k] = .25f * (q[-N - 1] + q[-N + 1] + q[N - 1] + q[N + 1]); }
        for (int e = 0; e < 3; e++) m[3 * (j * DAI + i) + e] = cong8[(int)kep(r[e] * 30000, 0, 65535)];
    }
    uint8_t *U = ra + (size_t)W * c->H;
    if (c->kieu) {                                                   /* YCbCr của JPEG, màu lấy trung bình từng cặp điểm ngang */
        for (int j = 0; j < h; j++) {
            uint8_t *o = ra + (y0 + j) * W + x0, *v = U + (y0 + j) * W + x0; const uint8_t *q = m + 3 * j * DAI;
            for (int i = 0; i < w; i++) o[i] = (uint8_t)((77 * q[3 * i] + 150 * q[3 * i + 1] + 29 * q[3 * i + 2] + 128) >> 8);
            for (int i = 0; i < w; i += 2, q += 6) { int r = q[0] + q[3], gg = q[1] + q[4], bb = q[2] + q[5]; v[i] = (uint8_t)kepi((-43 * r - 85 * gg + 128 * bb + 65792) >> 9, 0, 255); v[i + 1] = (uint8_t)kepi((128 * r - 107 * gg - 21 * bb + 65792) >> 9, 0, 255); }
        }
        return;
    }
    for (int j = 0; j < h; j++) { uint8_t *o = ra + (y0 + j) * W + x0; const uint8_t *q = m + 3 * j * DAI; for (int i = 0; i < w; i++, q += 3) o[i] = (uint8_t)((66 * q[0] + 129 * q[1] + 25 * q[2] + 4224) >> 8); }
    for (int j = 0; j < h; j += 2) { uint8_t *o = U + (y0 + j) / 2 * W + x0; for (int i = 0; i < w; i += 2) { const uint8_t *q = m + 3 * (j * DAI + i), *s = q + 3 * DAI; int r = q[0] + q[3] + s[0] + s[3], gg = q[1] + q[4] + s[1] + s[4], bb = q[2] + q[5] + s[2] + s[5]; o[i] = (uint8_t)((-38 * r - 74 * gg + 112 * bb + 131584) >> 10); o[i + 1] = (uint8_t)((112 * r - 94 * gg - 18 * bb + 131584) >> 10); } }
}
static void lay_nen(const Cam *c, int x, int y, const float *s, float *o) {
    x = kepi(x, 0, c->W - 1); y = kepi(y, 0, c->H - 1); size_t i = (size_t)y * c->W + x; const uint16_t *q = c->nen + 3 * i; float k = c->thang * (s ? 1 - ((1 - s[0]) * c->phu[0][i] + (1 - s[1]) * c->phu[1][i]) * .0625f : 1); o[0] = q[0] * k; o[1] = q[1] * k; o[2] = q[2] * k;
}
static void dung_tinh(Cam *c) {
    float *lin = malloc(12 * N * N);
    for (int y = 0; y < c->H; y += DAI) for (int x = 0; x < c->W; x += DAI) { for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) lay_nen(c, x + i - LE, y + j - LE, 0, lin + 3 * (j * N + i)); o_cam_bien(c, lin, x, y, kepi(x + DAI, 0, c->W), kepi(y + DAI, 0, c->H), c->tinh); }
    free(lin);
}

/* ---------- vẽ vật ---------- */
static int cham(O4 o, O4 r) { return o.x0 < r.x1 + LE && r.x0 - LE < o.x1 && o.y0 < r.y1 + LE && r.y0 - LE < o.y1; }
static int bong_cham(const Cam *c, O4 r, int *co) { int n = 0; for (int g = 0; g < nl; g++) if (cham(c->bong_cu[g][0], r) || cham(c->bong_cu[g][1], r)) co[n++] = g; return n; }
static O4 o_so(const Cam *c, int i) { int x = i % c->tw * DAI, y = i / c->tw * DAI; return (O4){x, y, kepi(x + DAI, 0, c->W), kepi(y + DAI, 0, c->H)}; }

/* Màu một ô có vật: cảnh trống cộng vật, qua ống kính và cảm biến. Mẫu của 40 hàng quanh ô nằm trong vòng c->mau, hàng y ở chỗ (y + LE) % 40. */
static void to_o(Cam *c, O4 r, const int *co, int ng) {
    static __thread float lin[N * N * 3]; int W = c->W, thay = 0, xa = kepi(r.x0 - LE, 0, W), xb = kepi(r.x1 + LE, 0, W);
    for (int j = 0; j < N && !thay; j++) { const float *m = c->mau + 4 * W * ((r.y0 + j) % N); for (int x = xa; x < xb; x++) if (m[4 * x + 3] > 0) { thay = 1; break; } } if (!thay) return;
    for (int j = 0; j < N; j += 2) for (int i = 0; i < N; i += 2) {
        int X = r.x0 + i - LE, Y = r.y0 + j - LE;
        if (X >= 0 && X + 1 < W && Y >= 0 && Y + 1 < c->H) { const float *m = c->mau + 4 * (W * ((r.y0 + j) % N) + X), *d = c->mau + 4 * (W * ((r.y0 + j + 1) % N) + X); if (m[3] + m[7] + d[3] + d[7] >= 4 * SC * SC - .01f) { for (int a = 0; a < 2; a++) for (int e = 0; e < 3; e++) lin[3 * (j * N + i + a) + e] = m[4 * a + e] / (SC * SC), lin[3 * ((j + 1) * N + i + a) + e] = d[4 * a + e] / (SC * SC); continue; } }      /* vật che kín: khỏi tính nền */
        float s[2]; sang_anh(c, kepi(X, 0, W - 1), kepi(Y, 0, c->H - 1), co, ng, s);
        for (int b = 0; b < 2; b++) for (int a = 0; a < 2; a++) { float *o = lin + 3 * ((j + b) * N + i + a); lay_nen(c, X + a, Y + b, s, o); if (X + a < 0 || X + a >= W || Y + b < 0 || Y + b >= c->H) continue; const float *m = c->mau + 4 * (W * ((r.y0 + j + b) % N) + X + a); if (m[3] == 0) continue; float k = 1 - m[3] / (SC * SC); for (int e = 0; e < 3; e++) o[e] = o[e] * k + m[e] / (SC * SC); }
    }
    o_cam_bien(c, lin, r.x0, r.y0, r.x1, r.y1, c->ra);
}

/* Bản nháp: tô thẳng một dải vừa vẽ lên hình, chỉ trong các ô đang vẽ lại. bz, bm: độ sâu và Y U V của dải, x0 là cột đầu, rw là bề rộng */
static void to_nhap(Cam *c, int y0, int y1, int x0, int rw) {
    int W = c->W;
    for (int y = y0; y < y1; y++) {
        const float *z = c->bz + (size_t)(y - y0) * rw, *m = c->bm + 3 * (size_t)(y - y0) * rw; const uint8_t *oo = c->doi + y / DAI * c->tw; uint8_t *o = c->ra + (size_t)y * W + x0, *u = c->kieu || !(y & 1) ? c->ra + (size_t)(c->H + (c->kieu ? y : y / 2)) * W + x0 : 0;
        for (int x = 0; x < rw; x += 4) {
            uint32x4_t co = vcgtzq_f32(vld1q_f32(z + x)); if (!oo[(x0 + x) / DAI] || !vmaxvq_u32(co)) continue;
            float32x4x3_t v = vld3q_f32(m + 3 * x); uint32x4_t q[3]; for (int e = 0; e < 3; e++) q[e] = vcvtnq_u32_f32(v.val[e]); uint32_t a; memcpy(&a, o + x, 4);
            #define BYTE(v) vmovn_u16(vcombine_u16(vmovn_u32(v), vdup_n_u16(0)))
            a = vget_lane_u32(vreinterpret_u32_u8(vbsl_u8(BYTE(co), BYTE(q[0]), vreinterpret_u8_u32(vdup_n_u32(a)))), 0); memcpy(o + x, &a, 4); if (!u) continue; memcpy(&a, u + x, 4);
            a = vget_lane_u32(vreinterpret_u32_u8(vbsl_u8(BYTE(vtrn1q_u32(co, co)), BYTE(vtrn1q_u32(q[1], q[2])), vreinterpret_u8_u32(vdup_n_u32(a)))), 0); memcpy(u + x, &a, 4);
        }
    }
}

/* Vẽ lại các ô trong c->doi. Tam giác vẽ theo dải rb hàng, dải d gồm các hàng d * rb - le trở đi. Vẽ nét: dải 8 hàng, đủ năm dải là tô được một hàng ô. Vẽ nháp: mỗi dải là một hàng ô. */
static void ve_khoi(Cam *c) {
    const int sc = c->sc, nhap = sc == 1, rb = nhap ? DAI : RB, le = nhap ? 0 : LE;
    int ve[NV], tt[NV], n = 0, st = 0, nd = c->th * DAI / rb + 1, W = c->W; O4 X[OMAX / 16]; memset(c->dau, -1, 4 * nd); c->lan++;
    for (int y = 0; y < c->th; y++) { O4 *r = &X[y]; *r = (O4){W, 0, 0, 0}; for (int x = 0; x < c->tw; x++) if (c->doi[y * c->tw + x]) { if (x * DAI < r->x0) r->x0 = x * DAI; r->x1 = (x + 1) * DAI; } if (r->x1) { r->x0 = kepi(r->x0 - LE, 0, W); r->x1 = kepi(r->x1 + LE, 0, W); } }
    for (int i = 0; i < nl; i++) {
        if (!TH[i].hien) continue; int co = 0; for (int k = 0; k < c->tw * c->th && !co; k++) co = c->phu_o[i][k] & c->doi[k]; if (!co) continue;
        const Luoi *l = &LU[i]; const Dinh *D = c->dinh[i]; const unsigned giu = TH[i].doi & 2 ? 4 : 8; ve[n] = i; tt[n++] = st;
        for (int k = 0; k < l->nt; k++) {
            const Dinh *a = D + l->t[3 * k], *b = D + l->t[3 * k + 1], *e = D + l->t[3 * k + 2]; O4 o; if (!o_tam_giac(c, a, b, e, &o)) continue;
            int can = 0; for (int y = o.y0; y <= o.y1 && !can; y++) for (int x = o.x0; x <= o.x1; x++) can |= c->doi[y * c->tw + x]; if (!can) continue;
            for (int s = 0; s < 3; s++) {                           /* bản nháp: màu của một đỉnh dùng lại được vài lượt, mỗi lượt chỉ tính lại một phần số đỉnh */
                int q = l->t[3 * k + s]; Dinh *d = c->dinh[i] + q; if (d->lan == c->lan || (nhap && d->lan && c->lan - d->lan <= giu && (q + c->lan) % giu)) continue;
                if (nhap) mau_nhap(c, i, q, d); else mau_dinh(c, i, q, d);
                d->lan = c->lan;
            }
            float lo = fminf(a->y, fminf(b->y, e->y)); int d = lo <= 0 ? 0 : ((int)lo / sc + le) / rb; c->ke[st + k] = c->dau[d]; c->dau[d] = st + k;
        }
        st += l->nt;
    }
    if (!n) return;
    for (int d = 0; d < nd; d++) {
        int o = d * rb / DAI, tren = !nhap && d * rb % DAI == 0 && d; O4 r = o < c->th ? X[o] : (O4){W, 0, 0, 0}; if (tren && X[o - 1].x1) { r.x0 = kepi(r.x0, 0, X[o - 1].x0); r.x1 = r.x1 > X[o - 1].x1 ? r.x1 : X[o - 1].x1; }
        int y0 = kepi(d * rb - le, 0, c->H), y1 = kepi(d * rb - le + rb, 0, c->H), ya = y0 * sc, yb = y1 * sc, xa = r.x0 * sc, xb = r.x1 * sc, rw = xb - xa, can = rw > 0 && yb > ya; float tu = 1e9f, toi = -1e9f;
        if (can) memset(c->bz, 0, 4 * rw * (yb - ya)); if (rw > 0 && !nhap) for (int j = 0; j < RB; j++) memset(c->mau + 4 * (W * ((d * RB + j) % N) + r.x0), 0, 16 * (r.x1 - r.x0));
        for (int i = c->dau[d], ke; i >= 0; i = ke) {
            ke = c->ke[i]; int k = n - 1; while (tt[k] > i) k--; const Luoi *l = &LU[ve[k]]; const int *t = l->t + 3 * (i - tt[k]); const Dinh *D = c->dinh[ve[k]], *a = D + t[0], *b = D + t[1], *e = D + t[2];
            if (can) { tu = fminf(tu, fminf(a->x, fminf(b->x, e->x))); toi = fmaxf(toi, fmaxf(a->x, fmaxf(b->x, e->x))); tam_giac(c->bz, c->bm, rw, ya, yb, xa, xb, a, b, e); }
            if (d + 1 < nd && fmaxf(a->y, fmaxf(b->y, e->y)) > yb) { c->ke[i] = c->dau[d + 1]; c->dau[d + 1] = i; }
        }
        if (nhap) { if (can && toi > tu) to_nhap(c, y0, y1, xa, rw); continue; }
        if (can) for (int y = y0; y < y1; y++) for (int x = kepi((int)tu / SC - 1, r.x0, r.x1), xe = kepi((int)toi / SC + 2, r.x0, r.x1); x < xe; x++) {
            float *m = c->mau + 4 * (W * ((y + LE) % N) + x); for (int j = 0; j < SC; j++) { int q = (y * SC + j - ya) * rw + x * SC - xa; for (int i = 0; i < SC; i++, q++) { if (c->bz[q] == 0) continue; const float *b = c->bm + 3 * q; m[0] += b[0]; m[1] += b[1]; m[2] += b[2]; m[3] += 1; } }
        }
        if (tren && X[o - 1].x1) for (int x = 0; x < c->tw; x++) { int i = (o - 1) * c->tw + x, co[NV]; if (c->doi[i]) { O4 q = o_so(c, i); to_o(c, q, co, bong_cham(c, q, co)); } }
    }
}

static int sang_doi[NV], bong_doi[NV], tat_ca, nhap_;               /* trong lượt này: vật đứng yên nào có ánh sáng quanh nó đổi, vật nào có bóng mới; vẽ lại tất cả; vẽ nháp */
static void *ve_cam(void *v) {
    Cam *c = v; int nt = c->tw * c->th, sc = nhap_ ? 1 : SC, khac_muc = c->sc != sc; float nguong = nhap_ ? .008f : .003f; c->sc = sc; memset(c->doi, tat_ca, nt); if (!nhap_) for (int k = 0; k < nt; k++) { c->doi[k] |= c->no[k]; c->no[k] = 0; }
    for (int i = 0; i < nl; i++) {
        uint8_t *p = c->phu_o[i]; if (TH[i].doi || khac_muc) { if (TH[i].doi) for (int k = 0; k < nt; k++) c->doi[k] |= p[k]; memset(p, 0, nt); if (TH[i].hien) cho_dinh(c, i, khac_muc); }
        if (TH[i].doi || sang_doi[i]) for (int k = 0; k < nt; k++) c->doi[k] |= p[k];
    }
    for (int i = 0; i < nl; i++) if (bong_doi[i]) for (int k = 0; k < 2; k++) c->bong_cu[i][k] = o_bong(c, &BO[i][k], k);
    for (int k = 0, B = DAI / LG, bw = c->bw; k < 2; k++) {          /* bóng rộng mà nhạt: chỉ vẽ lại ô nào sáng tối đổi thấy được */
        float *s = c->sn[k]; const float *m = c->mat[k]; const uint8_t *co = c->dung[k]; for (int i = 0; i < bw * c->bh; i++) s[i] = 1;
        for (int g = 0; g < nl; g++) {
            O4 r = c->bong_cu[g][k]; if (r.x1 <= r.x0) continue; int x0 = kepi(r.x0 / LG - 1, 0, bw), x1 = kepi(r.x1 / LG + 2, 0, bw), y0 = kepi(r.y0 / LG - 1, 0, c->bh), y1 = kepi(r.y1 / LG + 2, 0, c->bh);
            for (int y = y0; y < y1; y++) for (int i = y * bw + x0; i < y * bw + x1; i++) if (co[i]) s[i] *= 1 - bong_tai(&BO[g][k], m[2 * i], m[2 * i + 1]);
        }
        for (int i = 0; i < nt; i++) if (c->co_mat[k][i] && !c->doi[i]) {
            int ty = i / c->tw * B, hang = kepi(c->bh - ty, 0, B + 1); const float *a = s + ty * bw + i % c->tw * B, *b = c->sd[k] + 25 * i; float32x4_t x = vdupq_n_f32(0), y = x;
            for (int j = 0; j < hang; j++, a += bw, b += 5) { x = vmaxq_f32(x, vabdq_f32(vld1q_f32(a), vld1q_f32(b))); y = vmaxq_f32(y, vabdq_f32(vld1q_dup_f32(a + B), vld1q_dup_f32(b + B))); } c->doi[i] = vmaxvq_f32(vmaxq_f32(x, y)) > nguong;
        }
    }
    for (int k = 0, B = DAI / LG; k < 2; k++) for (int i = 0; i < nt; i++) if (c->doi[i]) { const float *a = c->sn[k] + i / c->tw * B * c->bw + i % c->tw * B; int hang = kepi(c->bh - i / c->tw * B, 0, B + 1); for (int j = 0; j < hang; j++) memcpy(c->sd[k] + 25 * i + 5 * j, a + j * c->bw, 20); }
    c->ban++; for (int i = 0; i < nt; i++) if (c->doi[i]) { int co[NV]; O4 q = o_so(c, i); if (nhap_) ve_bong_nhap(c, q); else ve_bong(c, q, co, bong_cham(c, q, co)); c->no[i] = nhap_; c->ban_o[i] = c->ban; }
    ve_khoi(c); return 0;
}
void nhe_het(void) { tat_ca = 1; }                                  /* lượt sau vẽ lại cả hình, để kiểm: hình phải y như cũ */

/* Vẽ lại những chỗ đã đổi. nhap: đang có vật dời, vẽ nhanh thôi. Vật dừng rồi thì phải gọi thêm một lượt với nhap = 0. Trả về hình có đổi không. */
int nhe_ve(int nhap) {
    static int con_nhap; static float AS[NV][512]; int doi = tat_ca || (con_nhap && !nhap); for (int i = 0; i < nl; i++) doi |= TH[i].doi; if (!doi) return 0;
    nhap_ = nhap; con_nhap = nhap;
    for (int i = 0; i < nl; i++) {
        const The *h = &TH[i]; bong_doi[i] = h->doi || (!nhap && h->hien && (BO[i][0].ky < 2 || BO[i][1].ky < 2)); if (!bong_doi[i]) continue; do_bong(i, 0, nhap); do_bong(i, 1, nhap);
        const Luoi *l = &LU[i]; float m = 1e9f; for (int k = 0; k < l->nbv; k++) { const float *v = l->bv + 3 * k; float z = h->R[6] * v[0] + h->R[7] * v[1] + h->R[8] * v[2]; m = z < m ? z : m; } DAY[i] = m + h->t[2];
    }
    for (int i = 0; i < nl; i++) {                                   /* vật nằm yên mà bóng của vật khác lướt qua nó thì cũng phải vẽ lại: dò ở 256 đỉnh của nó */
        sang_doi[i] = 0; if (!TH[i].hien) continue; float a[512]; for (int k = 0; k < 256; k++) { float P[3], M[3]; dat_dinh(&TH[i], LU[i].v + 10 * (k * LU[i].nv / 256), P, M); sang_quanh(i, P, M, a + 2 * k, a + 2 * k + 1); }
        for (int k = 0; k < 512; k++) sang_doi[i] |= fabsf(a[k] - AS[i][k]) > .01f; if (sang_doi[i] || TH[i].doi) memcpy(AS[i], a, sizeof a);
    }
    pthread_t t; int hai = !pthread_create(&t, 0, ve_cam, &CAM[1]); ve_cam(&CAM[0]); if (hai) pthread_join(t, 0); else ve_cam(&CAM[1]);
    for (int i = 0; i < nl; i++) TH[i].doi = 0; tat_ca = 0; return 1;
}

/* ---------- một khung như camera thật đưa ra: hình đang có cộng nhiễu cảm biến ---------- */
static void cong_nhieu(const uint8_t *a, uint8_t *o, int W, const int8_t *t, int dx, uint8x16_t he) {
    for (int x = 0; x < W; x += 16) {
        int k = (x + dx) & 511, le = W - x < 16; int8_t tam[16]; uint8_t v0[16], r[16]; const int8_t *q = t + k; if (k > 496) { for (int i = 0; i < 16; i++) tam[i] = t[(k + i) & 511]; q = tam; } if (le) memcpy(v0, a + x, W - x);
        uint8x16_t v = vld1q_u8(le ? v0 : a + x); int8x16_t e = vld1q_s8(q), g = vreinterpretq_s8_u8(vqtbl1q_u8(he, vshrq_n_u8(v, 4))); int16x8_t l = vrshrq_n_s16(vmull_s8(vget_low_s8(e), vget_low_s8(g)), 9), h = vrshrq_n_s16(vmull_high_s8(e, g), 9);
        vst1q_u8(le ? r : o + x, vcombine_u8(vqmovun_s16(vaddq_s16(l, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))))), vqmovun_s16(vaddq_s16(h, vreinterpretq_s16_u16(vmovl_high_u8(v)))))); if (le) memcpy(o + x, r, W - x);
    }
}
void nhe_sach(int b, uint8_t *ra) { memcpy(ra, CAM[b].ra, co_hinh(&CAM[b])); }      /* hình chưa có nhiễu, để kiểm */

/* Cộng nhiễu rồi nén cả hình cho từng khung thì tốn máy suốt dù cảnh đứng yên. Nên mỗi camera giữ sẵn PHA khung, mỗi khung một kiểu nhiễu, phát xen nhau theo thứ tự xáo trộn.
   Sắp phát khung nào mới xem khung đó cũ ở những ô nào (so số lượt vẽ của từng ô) mà làm lại đúng các ô ấy. Cảnh đứng yên thì không còn gì phải làm. */
typedef struct { uint8_t *b; int n; unsigned ban, ban_o[OMAX]; Hang *h; } Khung;
static Khung KH[2][PHA], XEM;
static void o_nhieu(const Cam *c, int k, int x0, int x1, int y0, int y1, uint8_t *Y, uint8_t *U, int buoc) {      /* hình đang có cộng kiểu nhiễu thứ k, trong một ô; Y, U: chỗ ghi của góc trên trái */
    int b = c - CAM, W = c->W, doc = c->kieu ? 1 : 2; unsigned r = (k * 2 + b) * 2654435761u; r ^= r >> 15; r *= 2246822519u; int dx = (r >> 8) & 510, dy = (r >> 18) & 510; uint8x16_t he = vld1q_u8(he_nhieu[b]), deu = vdupq_n_u8(he_nhieu[b][8]);
    for (int y = y0; y < y1; y++) cong_nhieu(c->ra + (size_t)y * W + x0, Y + (size_t)(y - y0) * buoc, x1 - x0, NHY + ((y + dy) & 511) * 512, dx + x0, he);
    for (int y = y0 / doc; y < y1 / doc; y++) cong_nhieu(c->ra + (size_t)(c->H + y) * W + x0, U + (size_t)(y - y0 / doc) * buoc, x1 - x0, NHUV + (((c->kieu ? y / 2 : y) + dy / 2) & 255) * 512, dx + x0, deu);
}
static int cu_o(const Cam *c, Khung *h, int x0, int x1, int y) {    /* trong hàng ô y, các ô x0..x1 có ô nào đã vẽ lại từ lần trước không */
    int cu = 0; for (int i = y * c->tw + x0; i < y * c->tw + x1; i++) cu |= h->ban_o[i] != c->ban_o[i]; return cu;
}
/* Khung thứ k của camera b, đủ byte như camera thật đưa ra. Gọi trong lúc không ai vẽ, và không ai đang đọc khung đó */
const uint8_t *nhe_pha(int b, int k, int *n) {
    Cam *c = &CAM[b]; Khung *h = &KH[b][k]; int W = c->W, H = c->H; if (h->ban == c->ban) { *n = h->n; return h->b; }
    if (!h->b) { h->b = malloc(co_hinh(c)); if (c->kieu) h->h = calloc((size_t)W / DOAN * H / 8, sizeof(Hang)); if (!h->b || (c->kieu && !h->h)) abort(); }
    if (!c->kieu) {
        for (int y = 0; y < c->th; y++) for (int x = 0; x < c->tw; x++) {
            if (!cu_o(c, h, x, x + 1, y)) continue; int e = x + 1; while (e < c->tw && cu_o(c, h, e, e + 1, y)) e++;      /* các ô liền nhau thì làm một lượt */
            int x0 = x * DAI, y0 = y * DAI; o_nhieu(c, k, x0, kepi(e * DAI, 0, W), y0, kepi(y0 + DAI, 0, H), h->b + (size_t)y0 * W + x0, h->b + (size_t)(H + y0 / 2) * W + x0, W); x = e - 1;
        }
        h->n = (int)co_hinh(c);
    } else {
        for (int j = 0; j < H / 8; j++) for (int i = 0; i < W / DOAN; i++) if (cu_o(c, h, i * DOAN / DAI, (i + 1) * DOAN / DAI, j * 8 / DAI)) {
            uint8_t Y[8 * DOAN], U[8 * DOAN]; const uint8_t *hy[8], *hu[8]; o_nhieu(c, k, i * DOAN, (i + 1) * DOAN, j * 8, j * 8 + 8, Y, U, DOAN); for (int e = 0; e < 8; e++) { hy[e] = Y + e * DOAN; hu[e] = U + e * DOAN; } na_hang(&h->h[j * (W / DOAN) + i], hy, hu, DOAN);
        }
        h->n = na_ghep(h->h, W / DOAN * H / 8, W, H, h->b, (int)co_hinh(c));
    }
    memcpy(h->ban_o, c->ban_o, sizeof h->ban_o); h->ban = c->ban; *n = h->n; return h->b;
}
/* Hình camera ngang thu nhỏ một nửa, chưa có nhiễu, cho trang của người thử. Cũng chỉ nén lại đoạn có đổi */
const uint8_t *nhe_xem(int *n, int *w, int *cao) {
    Cam *c = &CAM[0]; Khung *h = &XEM; int W = c->W, m = W / (2 * DOAN), nh = c->H / 16; *w = m * DOAN; *cao = nh * 8; if (h->ban == c->ban) { *n = h->n; return h->b; }
    if (!h->b) { h->b = malloc(co_hinh(c)); h->h = calloc((size_t)m * nh, sizeof(Hang)); if (!h->b || !h->h) abort(); }
    for (int j = 0; j < nh; j++) for (int i = 0; i < m; i++) if (cu_o(c, h, i * 2 * DOAN / DAI, (i + 1) * 2 * DOAN / DAI, j * 16 / DAI)) {
        uint8_t Y[8][DOAN], U[8][DOAN]; const uint8_t *hy[8], *hu[8];
        for (int e = 0; e < 8; e++) {
            const uint8_t *a = c->ra + (size_t)(j * 16 + 2 * e) * W + i * 2 * DOAN, *q = a + W, *u = c->ra + (size_t)(c->H + j * 8 + e) * W + i * 2 * DOAN; hy[e] = Y[e]; hu[e] = U[e];
            for (int x = 0; x < DOAN; x++) Y[e][x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + q[2 * x] + q[2 * x + 1] + 2) >> 2); for (int x = 0; x < DOAN; x += 2) for (int g = 0; g < 2; g++) U[e][x + g] = (uint8_t)((u[2 * x + g] + u[2 * x + 2 + g] + 1) >> 1);
        }
        na_hang(&h->h[j * m + i], hy, hu, DOAN);
    }
    h->n = na_ghep(h->h, m * nh, *w, *cao, h->b, (int)co_hinh(c)); memcpy(h->ban_o, c->ban_o, sizeof h->ban_o); h->ban = c->ban; *n = h->n; return h->b;
}
int nhe_so_pha(void) { return PHA; }

/* ---------- lúc nướng: từng đỉnh bị chính vật ấy che khuất bao nhiêu ---------- */
void nhe_khuat(int nv, const float *v, int nt, const int *t, int n, float *ra) {
    enum { G = 160 }; float *z = malloc(4 * G * G), *q = malloc(12 * nv), *tong = calloc(nv, 4); float m = 0; memset(ra, 0, 4 * nv); for (int i = 0; i < nv; i++) for (int e = 0; e < 3; e++) m = fmaxf(m, fabsf(v[9 * i + e])); float o = G / (3.6f * m), le = 1.2f;
    for (int k = 0; k < n; k++) {
        float d2 = 1 - (2 * k + 1.f) / n, s = sqrtf(1 - d2 * d2), f = k * 2.399963f, d[3] = {s * cosf(f), s * sinf(f), d2}, a[3], b[3]; float l[3] = {fabsf(d[2]) < .9f ? 0 : 1, 0, fabsf(d[2]) < .9f ? 1 : 0}; a[0] = l[1] * d[2] - l[2] * d[1]; a[1] = l[2] * d[0] - l[0] * d[2]; a[2] = l[0] * d[1] - l[1] * d[0]; float r = 1 / sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); for (int e = 0; e < 3; e++) a[e] *= r; b[0] = d[1] * a[2] - d[2] * a[1]; b[1] = d[2] * a[0] - d[0] * a[2]; b[2] = d[0] * a[1] - d[1] * a[0];
        for (int i = 0; i < G * G; i++) z[i] = -1e9f; for (int i = 0; i < nv; i++) { const float *p = v + 9 * i; q[3 * i] = (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]) * o + G / 2; q[3 * i + 1] = (p[0] * b[0] + p[1] * b[1] + p[2] * b[2]) * o + G / 2; q[3 * i + 2] = p[0] * d[0] + p[1] * d[1] + p[2] * d[2]; }
        for (int i = 0; i < nt; i++) { const float *A = q + 3 * t[3 * i], *B = q + 3 * t[3 * i + 1], *C = q + 3 * t[3 * i + 2]; float S = (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1]); if (fabsf(S) < 1e-6f) continue; int x0 = kepi(ceilf(fminf(A[0], fminf(B[0], C[0])) - .5f), 0, G - 1), x1 = kepi(floorf(fmaxf(A[0], fmaxf(B[0], C[0])) - .5f), 0, G - 1), y0 = kepi(ceilf(fminf(A[1], fminf(B[1], C[1])) - .5f), 0, G - 1), y1 = kepi(floorf(fmaxf(A[1], fmaxf(B[1], C[1])) - .5f), 0, G - 1);
            for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) { float px = x + .5f - A[0], py = y + .5f - A[1], u = (px * (C[1] - A[1]) - (C[0] - A[0]) * py) / S, w = ((B[0] - A[0]) * py - px * (B[1] - A[1])) / S; if (u < -1e-4f || w < -1e-4f || u + w > 1.0001f) continue; float h = A[2] + u * (B[2] - A[2]) + w * (C[2] - A[2]); if (h > z[y * G + x]) z[y * G + x] = h; } }
        for (int i = 0; i < nv; i++) { const float *p = v + 9 * i; float c = p[3] * d[0] + p[4] * d[1] + p[5] * d[2]; if (c <= .02f) continue; tong[i] += c; float dx = p[3] * .6f, dy = p[4] * .6f, dz = p[5] * .6f; int x = kepi(q[3 * i] + (dx * a[0] + dy * a[1] + dz * a[2]) * o, 0, G - 1), y = kepi(q[3 * i + 1] + (dx * b[0] + dy * b[1] + dz * b[2]) * o, 0, G - 1); if (z[y * G + x] <= q[3 * i + 2] + .6f * c + le) ra[i] += c; }
    }
    for (int i = 0; i < nv; i++) ra[i] = tong[i] > 0 ? ra[i] / tong[i] : 1; free(z); free(q); free(tong);
}
