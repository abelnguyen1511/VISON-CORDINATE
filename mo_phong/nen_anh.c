/* NÉN JPEG THEO TỪNG HÀNG, để đưa hình đi 30 lần mỗi giây mà gần như không tốn máy.

   Hai khung liền nhau thường chỉ khác vài hàng, hoặc không khác gì. Vậy mỗi hàng khối (16 x 8 điểm ảnh một khối) nén riêng và giữ lại chuỗi bit của nó;
   khung sau chỉ nén lại hàng có đổi rồi ghép các chuỗi bit thành một tệp. Số DC trong JPEG ghi bằng hiệu với khối đứng trước, nên ba số DC ở đầu hàng để trống,
   lúc ghép mới điền: chuỗi bit của một hàng vì vậy dùng lại được dù hàng trên nó đổi.

   Tệp ra giống tệp của camera USB thật: 4:2:2, đúng hai bảng lượng tử của nó (gần chất lượng 89), các đoạn đúng thứ tự SOF0, DQT, DHT (bốn bảng), SOS, không ghi chú gì. */
#include <arm_neon.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "nen_anh.h"

/* ---------- các bảng, theo thứ tự zigzag ---------- */
static const uint8_t LT[2][64] = {{3,2,2,3,2,2,3,3,3,3,4,3,3,4,5,9,5,5,4,4,5,11,7,7,6,9,13,11,13,13,12,11,12,12,14,15,20,17,14,15,19,15,12,12,17,24,17,19,21,22,23,23,23,13,16,25,26,24,22,26,20,22,23,22},
                                  {3,4,4,5,4,5,10,5,5,10,22,14,12,14,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22,22}};
static const uint8_t ZZ[64] = {0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63};
/* bảng Huffman chuẩn (phụ lục K của JPEG): mười sáu số đếm theo độ dài mã, rồi các ký hiệu */
static const uint8_t DC[2][28] = {{0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0, 0,1,2,3,4,5,6,7,8,9,10,11}, {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0, 0,1,2,3,4,5,6,7,8,9,10,11}};
static const uint8_t AC[2][178] = {
    {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d,
     0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,
     0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,
     0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa},
    {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77,
     0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,
     0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,
     0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa}};

typedef struct { uint16_t ma[256]; uint8_t dai[256]; } Ma;
static Ma MDC[2], MAC[2];
static uint16_t NGH[2][64], NUA[2][64];                             /* chia cho bảng lượng tử: nhân với 65536/d, sau khi cộng nửa bước. Xếp theo cột vì biến đổi xong thì khối nằm xoay ngang */
static uint8x16_t XEP[2][8];                                        /* đổi khối sang thứ tự zigzag bằng tra bảng */

static void dung_ma(Ma *m, const uint8_t *b) { int k = 0, c = 0; for (int l = 1; l <= 16; l++, c <<= 1) for (int i = 0; i < b[l - 1]; i++) { int s = b[16 + k++]; m->ma[s] = (uint16_t)c++; m->dai[s] = (uint8_t)l; } }

void na_san(void) {
    static const double A[8] = {1, 1.387039845, 1.306562965, 1.175875602, 1, .785694958, .541196100, .275899379};      /* phép biến đổi nhanh (AAN) để lại các hệ số này, gộp luôn vào phép chia */
    for (int t = 0; t < 2; t++) {
        dung_ma(&MDC[t], DC[t]); dung_ma(&MAC[t], AC[t]);
        for (int i = 0; i < 64; i++) { int r = ZZ[i] / 8, c = ZZ[i] % 8; double d = LT[t][i] * 8 * A[r] * A[c]; NGH[t][c * 8 + r] = (uint16_t)(65536 / d + .5); NUA[t][c * 8 + r] = (uint16_t)(d / 2 + .5); }
    }
    uint8_t x[2][128]; for (int i = 0; i < 64; i++) { int q = 2 * (ZZ[i] % 8 * 8 + ZZ[i] / 8); for (int b = 0; b < 2; b++) { x[0][2 * i + b] = (uint8_t)(q + b); x[1][2 * i + b] = (uint8_t)(q + b - 64); } }
    for (int h = 0; h < 2; h++) for (int i = 0; i < 8; i++) XEP[h][i] = vld1q_u8(x[h] + 16 * i);
}

/* ---------- ghi bit, bit cao trước ---------- */
typedef struct { uint64_t *p, a; int con; } But;                    /* con: chữ đang ghi dở còn trống mấy bit */
static inline void ghi(But *b, uint64_t v, int n) { b->con -= n; if (b->con < 0) { *b->p++ = b->a | v >> -b->con; b->con += 64; b->a = v << b->con; } else b->a |= v << b->con; }
static inline void ghi_so(But *b, const Ma *m, int truoc, int v) { int t = v < 0 ? -v : v, s = t ? 32 - __builtin_clz((unsigned)t) : 0, k = truoc << 4 | s; ghi(b, (uint64_t)m->ma[k] << s | (uint64_t)(v < 0 ? v + (1 << s) - 1 : v), m->dai[k] + s); }
static void noi(But *b, const uint64_t *w, int n) {                 /* chép n bit từ w */
    int c = b->con; uint64_t a = b->a, *p = b->p;
    if (c == 64) { memcpy(p, w, (size_t)(n >> 6) * 8); p += n >> 6; w += n >> 6; } else if (c == 0) { for (int i = n >> 6; i; i--) { *p++ = a; a = *w++; } } else for (int i = n >> 6; i; i--, w++) { *p++ = a | *w >> (64 - c); a = *w << c; }
    b->a = a; b->p = p; if (n & 63) ghi(b, *w >> (64 - (n & 63)), n & 63);
}

/* ---------- một khối 8 x 8 ---------- */
static inline void bien_doi(int16x8_t *r) {                         /* biến đổi cosin một chiều, tám cột một lúc */
    int16x8_t a0 = vaddq_s16(r[0], r[7]), a7 = vsubq_s16(r[0], r[7]), a1 = vaddq_s16(r[1], r[6]), a6 = vsubq_s16(r[1], r[6]), a2 = vaddq_s16(r[2], r[5]), a5 = vsubq_s16(r[2], r[5]), a3 = vaddq_s16(r[3], r[4]), a4 = vsubq_s16(r[3], r[4]);
    int16x8_t b0 = vaddq_s16(a0, a3), b3 = vsubq_s16(a0, a3), b1 = vaddq_s16(a1, a2), b2 = vsubq_s16(a1, a2), z = vqrdmulhq_n_s16(vaddq_s16(b2, b3), 23170);
    r[0] = vaddq_s16(b0, b1); r[4] = vsubq_s16(b0, b1); r[2] = vaddq_s16(b3, z); r[6] = vsubq_s16(b3, z);
    b0 = vaddq_s16(a4, a5); b1 = vaddq_s16(a5, a6); b2 = vaddq_s16(a6, a7); z = vqrdmulhq_n_s16(vsubq_s16(b0, b2), 12540);
    int16x8_t z2 = vaddq_s16(vqrdmulhq_n_s16(b0, 17734), z), z4 = vaddq_s16(vaddq_s16(b2, vqrdmulhq_n_s16(b2, 10045)), z), z3 = vqrdmulhq_n_s16(b1, 23170), c = vaddq_s16(a7, z3), d = vsubq_s16(a7, z3);
    r[5] = vaddq_s16(d, z2); r[3] = vsubq_s16(d, z2); r[1] = vaddq_s16(c, z4); r[7] = vsubq_s16(c, z4);
}
static inline void xoay_ngang(int16x8_t *r) {
    int16x8x2_t a = vtrnq_s16(r[0], r[1]), b = vtrnq_s16(r[2], r[3]), c = vtrnq_s16(r[4], r[5]), d = vtrnq_s16(r[6], r[7]); int32x4x2_t e[4];
    e[0] = vtrnq_s32(vreinterpretq_s32_s16(a.val[0]), vreinterpretq_s32_s16(b.val[0])); e[1] = vtrnq_s32(vreinterpretq_s32_s16(a.val[1]), vreinterpretq_s32_s16(b.val[1])); e[2] = vtrnq_s32(vreinterpretq_s32_s16(c.val[0]), vreinterpretq_s32_s16(d.val[0])); e[3] = vtrnq_s32(vreinterpretq_s32_s16(c.val[1]), vreinterpretq_s32_s16(d.val[1]));
    for (int i = 0; i < 4; i++) { int64x2_t p = vreinterpretq_s64_s32(e[i & 1].val[i >> 1]), q = vreinterpretq_s64_s32(e[2 + (i & 1)].val[i >> 1]); r[i] = vreinterpretq_s16_s64(vtrn1q_s64(p, q)); r[i + 4] = vreinterpretq_s16_s64(vtrn2q_s64(p, q)); }
}
/* r: tám hàng của khối, đã trừ 128. Ra các hệ số theo zigzag; trả về bit nào là hệ số khác không */
static inline uint64_t he_so(int16x8_t *r, int t, int16_t *z) {
    bien_doi(r); xoay_ngang(r); bien_doi(r); uint8x16x4_t H[2];
    for (int i = 0; i < 8; i++) {
        uint16x8_t a = vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(r[i])), vld1q_u16(NUA[t] + 8 * i)), k = vld1q_u16(NGH[t] + 8 * i), q = vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(k))), vreinterpretq_u16_u32(vmull_high_u16(a, k)));
        int16x8_t d = vshrq_n_s16(r[i], 15); H[i >> 2].val[i & 3] = vreinterpretq_u8_s16(vsubq_s16(veorq_s16(vreinterpretq_s16_u16(q), d), d));
    }
    const uint8x8_t bit = {1, 2, 4, 8, 16, 32, 64, 128}; uint8x8_t m[8];
    for (int i = 0; i < 8; i++) { int16x8_t v = vreinterpretq_s16_u8(vqtbx4q_u8(vqtbl4q_u8(H[0], XEP[0][i]), H[1], XEP[1][i])); vst1q_s16(z + 8 * i, v); m[i] = vand_u8(vmovn_u16(vtstq_s16(v, v)), bit); }
    uint8x8_t a = vpadd_u8(vpadd_u8(m[0], m[1]), vpadd_u8(m[2], m[3])), b = vpadd_u8(vpadd_u8(m[4], m[5]), vpadd_u8(m[6], m[7])); return vget_lane_u64(vreinterpret_u64_u8(vpadd_u8(a, b)), 0);
}
static inline void ghi_ac(But *b, const Ma *m, const int16_t *z, uint64_t co) {
    int k0 = 0; for (co &= ~1ull; co; co &= co - 1) { int k = __builtin_ctzll(co), r = k - k0 - 1; k0 = k; for (; r > 15; r -= 16) ghi(b, m->ma[0xf0], m->dai[0xf0]); ghi_so(b, m, r, z[k]); }
    if (k0 != 63) ghi(b, m->ma[0], m->dai[0]);
}

/* ---------- một hàng khối ---------- */
void na_hang(Hang *h, const uint8_t *const *Y, const uint8_t *const *C, int w) {
    static __thread uint64_t *T; if (!T && !(T = malloc(8 << 14))) abort();      /* đủ cho hàng rộng 1280 ở cỡ xấu nhất */
    But b = {T, 0, 64}; int16_t z[64]; int cu[3] = {0}, doan = 0, tu[3] = {0};
    for (int x = 0; x < w; x += 16) for (int k = 0; k < 4; k++) {
        int t = k > 1, m = k < 2 ? 0 : k - 1; int16x8_t r[8]; const uint8x8_t nua = vdup_n_u8(128);
        for (int i = 0; i < 8; i++) r[i] = vreinterpretq_s16_u16(vsubl_u8(k < 2 ? vld1_u8(Y[i] + x + 8 * k) : vld2_u8(C[i] + x).val[k - 2], nua));
        uint64_t co = he_so(r, t, z);
        if (x == 0 && k != 1) {                                      /* số DC đầu hàng: để trống, bắt đầu một đoạn mới ở đầu chữ kế */
            if (k) { h->n[doan] = (int)(b.p - T - tu[doan]) * 64 + 64 - b.con; *b.p++ = b.a; tu[++doan] = (int)(b.p - T); b.a = 0; b.con = 64; }
            h->dau[m] = z[0];
        } else ghi_so(&b, &MDC[t], 0, z[0] - cu[m]);
        cu[m] = z[0]; ghi_ac(&b, &MAC[t], z, co);
    }
    h->n[2] = (int)(b.p - T - tu[2]) * 64 + 64 - b.con; *b.p++ = b.a; int n = (int)(b.p - T); for (int m = 0; m < 3; m++) { h->cuoi[m] = (int16_t)cu[m]; h->tu[m] = tu[m]; }
    if (n > h->co) { free(h->w); h->co = n + n / 4; if (!(h->w = malloc(8 * (size_t)h->co))) abort(); } memcpy(h->w, T, 8 * (size_t)n);
}

/* ---------- ghép các hàng thành một tệp ---------- */
static int dau_tep(uint8_t *o, int w, int h) {
    uint8_t *d = o; const uint8_t a[] = {0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, (uint8_t)(h >> 8), (uint8_t)h, (uint8_t)(w >> 8), (uint8_t)w, 3, 1, 0x21, 0, 2, 0x11, 1, 3, 0x11, 1, 0xff, 0xdb, 0, 132}; memcpy(o, a, sizeof a); o += sizeof a;
    for (int t = 0; t < 2; t++) { *o++ = (uint8_t)t; memcpy(o, LT[t], 64); o += 64; }
    const uint8_t b[] = {0xff, 0xc4, 418 >> 8, 418 & 255}; memcpy(o, b, 4); o += 4; for (int t = 0; t < 2; t++) { *o++ = (uint8_t)t; memcpy(o, DC[t], 28); o += 28; } for (int t = 0; t < 2; t++) { *o++ = (uint8_t)(16 + t); memcpy(o, AC[t], 178); o += 178; }
    const uint8_t c[] = {0xff, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0}; memcpy(o, c, sizeof c); return (int)(o + sizeof c - d);
}
int na_ghep(const Hang *h, int n, int w, int cao, uint8_t *ra, int cap) {
    static __thread uint64_t *T; static __thread size_t co; size_t can = 64; for (int i = 0; i < n; i++) can += (size_t)(h[i].tu[2] + h[i].n[2] / 64 + 2); if (can > co) { free(T); co = can + can / 4; if (!(T = malloc(8 * co))) abort(); }
    But b = {T, 0, 64}; int cu[3] = {0}; for (int i = 0; i < n; i++) for (int m = 0; m < 3; m++) { ghi_so(&b, &MDC[m > 0], 0, h[i].dau[m] - cu[m]); noi(&b, h[i].w + h[i].tu[m], h[i].n[m]); cu[m] = h[i].cuoi[m]; }
    int le = b.con & 7; if (le) ghi(&b, (1u << le) - 1, le); int byte = (int)(b.p - T) * 8 + (64 - b.con) / 8; *b.p = b.a; if (cap < 700 + 2 * byte) return 0;
    uint8_t *o = ra + dau_tep(ra, w, cao); const uint64_t *q = T;
    for (; byte >= 8; byte -= 8, q++) {                              /* trong phần hình, sau mỗi byte 0xff phải chèn một byte 0 */
        uint64_t x = *q, y = __builtin_bswap64(x); if (!(((x & 0x7f7f7f7f7f7f7f7full) + 0x0101010101010101ull) & x & 0x8080808080808080ull)) { memcpy(o, &y, 8); o += 8; continue; }
        for (int s = 56; s >= 0; s -= 8) if ((*o++ = (uint8_t)(x >> s)) == 0xff) *o++ = 0;
    }
    for (int s = 56; byte > 0; byte--, s -= 8) if ((*o++ = (uint8_t)(*q >> s)) == 0xff) *o++ = 0;
    *o++ = 0xff; *o++ = 0xd9; return (int)(o - ra);
}
