/* Sai lệch hai chiều giữa bóng khối (tư thế bất kỳ) và mặt nạ, và dò mép trên hình. gcc -O3 -march=native -fopenmp -shared -fPIC sau.c -o sau.so -lm */
#include <math.h>
#include <string.h>
typedef struct { double x, y; } D;
#define MH 16
#define MP 700
static double cheo(D a, D b, D c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
typedef struct { int k; D q[MP]; double nx[MP], ny[MP], c[MP], b[4]; } Bao;

static int cmp_in(D *u, int n) { for (int g = n / 2; g > 0; g /= 2) for (int i = g; i < n; i++) { D t = u[i]; int j = i; for (; j >= g && (u[j - g].x > t.x || (u[j - g].x == t.x && u[j - g].y > t.y)); j -= g) u[j] = u[j - g]; u[j] = t; } return 0; }

static int bao(const double *X, int n, const double *P, Bao *B) {
    D u[MP], *q = B->q; int k = 0;
    if (n > MP - 4) return 0;
    for (int i = 0; i < n; i++) {
        const double *v = X + 3 * i;
        double t = P[8] * v[0] + P[9] * v[1] + P[10] * v[2] + P[11];
        if (t < 5) return 0;
        u[i].x = (P[0] * v[0] + P[1] * v[1] + P[2] * v[2] + P[3]) / t; u[i].y = (P[4] * v[0] + P[5] * v[1] + P[6] * v[2] + P[7]) / t;
    }
    cmp_in(u, n);
    D h[2 * MP];
    for (int i = 0; i < n; i++) { while (k >= 2 && cheo(h[k - 2], h[k - 1], u[i]) <= 0) k--; h[k++] = u[i]; }
    for (int i = n - 2, t = k + 1; i >= 0; i--) { while (k >= t && cheo(h[k - 2], h[k - 1], u[i]) <= 0) k--; h[k++] = u[i]; }
    if (k > MP) return 0;
    memcpy(q, h, k * sizeof(D));
    B->k = k - 1; B->b[0] = B->b[1] = 1e9; B->b[2] = B->b[3] = -1e9;
    for (int i = 0; i < k - 1; i++) {
        double dx = q[i + 1].x - q[i].x, dy = q[i + 1].y - q[i].y, l = sqrt(dx * dx + dy * dy); if (l < 1e-9) l = 1e-9;
        B->nx[i] = dy / l; B->ny[i] = -dx / l; B->c[i] = B->nx[i] * q[i].x + B->ny[i] * q[i].y;
        if (q[i].x < B->b[0]) B->b[0] = q[i].x; if (q[i].y < B->b[1]) B->b[1] = q[i].y;
        if (q[i].x > B->b[2]) B->b[2] = q[i].x; if (q[i].y > B->b[3]) B->b[3] = q[i].y;
    }
    return 1;
}
static double cach(const Bao *B, double x, double y) { double m = -1e18; for (int i = 0; i < B->k; i++) { double d = B->nx[i] * x + B->ny[i] * y - B->c[i]; if (d > m) m = d; } return m; }

/* a[nv]: điểm viền cách bóng khối; b[nb]: điểm mép bóng cách viền (đọc từ sd). q[2 nb], n[2 nb]: điểm mép và pháp tuyến ra ngoài (có thể NULL). Trả về 0 nếu khối ra sau camera.
   day (có thể NULL): mép dưới của mặt nạ ở từng cột hình, dùng khi chân vật bị thứ khác che. Khối được thò xuống dưới mép đó mà không bị tính là sai; chỗ không tính ghi BO. */
#define BO 1e6
int sai(const double *X, const int *cat, int sm, const double *P, const double *V, int nv, const float *sd, int w, int h, double ox, double oy, int W, int H, int nb, double *a, double *b, double *qo, double *no, const float *day) {
    Bao B[MH];
    if (sm > MH) return 0;
    for (int m = 0; m < sm; m++) if (!bao(X + 3 * cat[m], cat[m + 1] - cat[m], P, B + m)) return 0;
    for (int i = 0; i < nv; i++) { double g = 1e18; for (int m = 0; m < sm; m++) { double d = cach(B + m, V[2 * i], V[2 * i + 1]); if (d < g) g = d; }
        if (day && g < 0) { int x = (int)(V[2 * i] + .5); x = x < 0 ? 0 : x > W - 1 ? W - 1 : x; if (V[2 * i + 1] > day[x] - 2.5) g = BO; }
        a[i] = g; }
    double tong = 0;
    for (int m = 0; m < sm; m++) for (int i = 0; i < B[m].k; i++) tong += hypot(B[m].q[i + 1].x - B[m].q[i].x, B[m].q[i + 1].y - B[m].q[i].y);
    static __thread double Q[4096][4]; int k = 0;
    double buoc = tong / 1200; if (buoc < .25) buoc = .25;
    double du = 0;
    for (int m = 0; m < sm; m++) for (int i = 0; i < B[m].k; i++) {
        D p = B[m].q[i], r = B[m].q[i + 1]; double l = hypot(r.x - p.x, r.y - p.y), s = du;
        for (; s < l; s += buoc) {
            double x = p.x + (r.x - p.x) * s / l, y = p.y + (r.y - p.y) * s / l; int trong = 0;
            for (int o = 0; o < sm && !trong; o++) if (o != m && x > B[o].b[0] && x < B[o].b[2] && y > B[o].b[1] && y < B[o].b[3] && cach(B + o, x, y) < -.4) trong = 1;
            if (!trong && k < 4096) { Q[k][0] = x; Q[k][1] = y; Q[k][2] = B[m].nx[i]; Q[k++][3] = B[m].ny[i]; }
        }
        du = s - l;
    }
    if (k < 8) return 0;
    for (int i = 0; i < nb; i++) {
        const double *q = Q[(long)i * k / nb];
        if (qo) { qo[2 * i] = q[0]; qo[2 * i + 1] = q[1]; no[2 * i] = q[2]; no[2 * i + 1] = q[3]; }
        if (!b) continue;
        if (q[0] < 2.5 || q[1] < 2.5 || q[0] > W - 3.5 || q[1] > H - 3.5) { b[i] = 0; continue; }
        if (day && q[1] > day[(int)q[0]] - 1.5) { b[i] = BO; continue; }
        double x = q[0] - ox, y = q[1] - oy, them = 0;
        if (x < 0) { them -= x; x = 0; } if (y < 0) { them -= y; y = 0; }
        if (x > w - 1.001) { them += x - w + 1.001; x = w - 1.001; } if (y > h - 1.001) { them += y - h + 1.001; y = h - 1.001; }
        int ix = (int)x, iy = (int)y; double fx = x - ix, fy = y - iy; const float *g = sd + (long)iy * w + ix;
        b[i] = them + (1 - fy) * ((1 - fx) * g[0] + fx * g[1]) + fy * ((1 - fx) * g[w] + fx * g[w + 1]);
    }
    return 1;
}

/* ---- Bộ giải 6 bậc chạy hẳn trong C ---- */
typedef struct { double R[9], t[3], K[9]; const double *V; int nv; const float *sd; int w, h; double ox, oy; int W, H; const float *day; } Cam;
static void nhan(const double *A, const double *B, double *C) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]; }
static void rod(const double *w, double *R) {
    double t = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]), a = t < 1e-9 ? 1 : sin(t) / t, b = t < 1e-6 ? .5 : (1 - cos(t)) / (t * t);
    double x = w[0], y = w[1], z = w[2];
    double Q[9] = {1 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y, b * x * y + a * z, 1 - b * (x * x + z * z), b * y * z - a * x, b * x * z - a * y, b * y * z + a * x, 1 - b * (x * x + y * y)};
    memcpy(R, Q, sizeof Q);
}
static void ap(const double *R, const double *t, const double *d, double *R2, double *t2) { double Q[9], S[9]; rod(d, Q); nhan(Q, R, S); memcpy(R2, S, sizeof S); for (int i = 0; i < 3; i++) t2[i] = t[i] + d[3 + i]; }
#define NR 1600
static int du(const double *X, const int *cat, int sm, const Cam *C, int nc, const double *R, const double *t, int buoc, int nb, double *r) {
    int n = 0; double a[1024], b[256], V[2048];
    for (int c = 0; c < nc; c++) {
        const Cam *k = C + c; double M[9], N[9], T[3], P[12]; nhan(k->R, R, M);
        for (int i = 0; i < 3; i++) T[i] = k->R[3 * i] * t[0] + k->R[3 * i + 1] * t[1] + k->R[3 * i + 2] * t[2] + k->t[i];
        nhan(k->K, M, N);
        for (int i = 0; i < 3; i++) { P[4 * i] = N[3 * i]; P[4 * i + 1] = N[3 * i + 1]; P[4 * i + 2] = N[3 * i + 2]; P[4 * i + 3] = k->K[3 * i] * T[0] + k->K[3 * i + 1] * T[1] + k->K[3 * i + 2] * T[2]; }
        int nv = 0; for (int i = 0; i < k->nv; i += buoc) { V[2 * nv] = k->V[2 * i]; V[2 * nv + 1] = k->V[2 * i + 1]; nv++; }
        double mm = fabs(T[2] / k->K[0]), fa = 10 * mm / sqrt(nv + 1.), fb = 10 * mm / sqrt((double)nb);
        int ok = sai(X, cat, sm, P, V, nv, k->sd, k->w, k->h, k->ox, k->oy, k->W, k->H, nb, a, b, 0, 0, k->day);
        for (int i = 0; i < nv; i++) r[n++] = ok ? a[i] == BO ? 0 : a[i] * fa : 1e4;
        for (int i = 0; i < nb; i++) r[n++] = ok ? b[i] == BO ? 0 : b[i] * fb : 1e4;
    }
    return n;
}
#define NG 1.5
int loai = 0;   /* 0: Huber; 1: Cauchy, điểm sai xa gần như bị bỏ (vật bị che) */
void dat_loai(int l) { loai = l; }
static double gia(const double *r, int n) { double g = 0; if (loai) { for (int i = 0; i < n; i++) g += log1p(r[i] * r[i] / (NG * NG)); return g * NG * NG / 2; } for (int i = 0; i < n; i++) { double k = fabs(r[i]); g += k < NG ? k * k / 2 : NG * k - NG * NG / 2; } return g; }
static int giai6(double *A, double *b, int n) {
    for (int i = 0; i < n; i++) {
        int p = i; for (int j = i + 1; j < n; j++) if (fabs(A[j * n + i]) > fabs(A[p * n + i])) p = j;
        if (fabs(A[p * n + i]) < 1e-15) return 0;
        if (p != i) { for (int k = 0; k < n; k++) { double t = A[i * n + k]; A[i * n + k] = A[p * n + k]; A[p * n + k] = t; } double t = b[i]; b[i] = b[p]; b[p] = t; }
        for (int j = i + 1; j < n; j++) { double f = A[j * n + i] / A[i * n + i]; for (int k = i; k < n; k++) A[j * n + k] -= f * A[i * n + k]; b[j] -= f * b[i]; }
    }
    for (int i = n - 1; i >= 0; i--) { for (int k = i + 1; k < n; k++) b[i] -= A[i * n + k] * b[k]; b[i] /= A[i * n + i]; }
    return 1;
}
/* dau: 0 = chỉnh cả 6 số, 3 = chỉ chỉnh chỗ, giữ hướng */
static double lm(const double *X, const int *cat, int sm, const Cam *C, int nc, double *R, double *t, int dau, int vong, int buoc, int nb) {
    static __thread double r[NR], z[NR], J[6][NR];
    int n = du(X, cat, sm, C, nc, R, t, buoc, nb, r), m = 6 - dau; double g = gia(r, n), lam = 1e-3;
    for (int v = 0; v < vong; v++) {
        double H[36] = {0}, y[6] = {0}, R2[9], t2[3];
        for (int i = 0; i < m; i++) { double d[6] = {0}, h = i + dau < 3 ? .003 : .1; d[i + dau] = h; ap(R, t, d, R2, t2); du(X, cat, sm, C, nc, R2, t2, buoc, nb, z); for (int k = 0; k < n; k++) J[i][k] = (z[k] - r[k]) / h; }
        for (int k = 0; k < n; k++) { double q = fabs(r[k]) / NG, w = loai ? 1 / (1 + q * q) : q > 1 ? 1 / q : 1; for (int i = 0; i < m; i++) { double f = w * J[i][k]; y[i] += f * r[k]; for (int j = 0; j <= i; j++) H[i * m + j] += f * J[j][k]; } }
        for (int i = 0; i < m; i++) for (int j = i + 1; j < m; j++) H[i * m + j] = H[j * m + i];
        int duoc = 0, het = 0; double d[6];
        for (int l = 0; l < 6 && !duoc; l++) {
            double A[36], b[6]; memcpy(A, H, sizeof A);
            for (int i = 0; i < m; i++) { A[i * m + i] += lam * (H[i * m + i] + 1e-9); b[i] = -y[i]; }
            memset(d, 0, sizeof d);
            if (giai6(A, b, m)) {
                memcpy(d + dau, b, m * sizeof(double));
                double q = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); if (q > .4) for (int i = 0; i < 6; i++) d[i] *= .4 / q;
                ap(R, t, d, R2, t2); du(X, cat, sm, C, nc, R2, t2, buoc, nb, z); double g2 = gia(z, n);
                if (g2 < g) { het = g - g2 < 1e-4 * g; g = g2; memcpy(r, z, n * sizeof(double)); memcpy(R, R2, sizeof R2); memcpy(t, t2, sizeof t2); lam /= 5; duoc = 1; }
            }
            if (!duoc) lam *= 6;
        }
        if (!duoc || het) break;
        double a = 0, b = 0; for (int i = 0; i < 3; i++) { a = fmax(a, fabs(d[i])); b = fmax(b, fabs(d[3 + i])); }
        if (a < 2e-4 && b < .01) break;
    }
    return g;
}
/* Rs: n x 9, ts: n x 3 (sửa tại chỗ), g: giá từng chỗ */
void nhieu_lm(const double *X, const int *cat, int sm, const Cam *C, int nc, double *Rs, double *ts, int n, int dau, int vong, int buoc, int nb, double *g, int luong) {
#pragma omp parallel for schedule(dynamic, 4) num_threads(luong)
    for (int i = 0; i < n; i++) g[i] = lm(X, cat, sm, C, nc, Rs + 9 * i, ts + 3 * i, dau, vong, buoc, nb);
}
