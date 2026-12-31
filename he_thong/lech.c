/* Từng điểm viền cách mép bóng của khối bao nhiêu mm (ngoài là dương). Giống hệt _lech trong khop.py, nhanh hơn vài chục lần.
   gcc -O3 -march=native -shared -fPIC lech.c -o lech.so -lm   (chay.sh tự làm) */
#include <math.h>
typedef struct { double x, y; } D;
static double cheo(D a, D b, D c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

/* X: đỉnh trong toạ độ của vật; cat: mảnh i là các đỉnh cat[i]..cat[i+1]; p: x, y, góc; P: K[R|t]; q: các điểm viền */
void lech(const double *X, const int *cat, int so_manh, const double *p, const double *P, const double *q, int nq, double mm, double *ra) {
    double c = cos(p[2]), s = sin(p[2]);
    for (int k = 0; k < nq; k++) ra[k] = INFINITY;
    for (int m = 0; m < so_manh; m++) {
        int n = cat[m + 1] - cat[m];
        D u[64], h[130];
        if (n > 64) return;
        for (int i = 0; i < n; i++) {
            const double *v = X + 3 * (cat[m] + i);
            double x = v[0] * c - v[1] * s + p[0], y = v[0] * s + v[1] * c + p[1], z = v[2];
            double w = P[8] * x + P[9] * y + P[10] * z + P[11];
            D d = {(P[0] * x + P[1] * y + P[2] * z + P[3]) / w, (P[4] * x + P[5] * y + P[6] * z + P[7]) / w};
            int j = i;
            for (; j > 0 && (u[j - 1].x > d.x || (u[j - 1].x == d.x && u[j - 1].y > d.y)); j--) u[j] = u[j - 1];
            u[j] = d;
        }
        int k = 0;                              /* bao lồi, ngược chiều kim đồng hồ */
        for (int i = 0; i < n; i++) { while (k >= 2 && cheo(h[k - 2], h[k - 1], u[i]) <= 0) k--; h[k++] = u[i]; }
        for (int i = n - 2, t = k + 1; i >= 0; i--) { while (k >= t && cheo(h[k - 2], h[k - 1], u[i]) <= 0) k--; h[k++] = u[i]; }
        k--;
        double a[130], b[130], e[130];
        for (int i = 0; i < k; i++) {
            double dx = h[i + 1].x - h[i].x, dy = h[i + 1].y - h[i].y, l = sqrt(dx * dx + dy * dy);
            if (l < 1e-9) l = 1e-9;
            a[i] = dy / l; b[i] = -dx / l; e[i] = a[i] * h[i].x + b[i] * h[i].y;
        }
        for (int g = 0; g < nq; g++) {
            double t = -INFINITY;
            for (int i = 0; i < k; i++) { double d = a[i] * q[2 * g] + b[i] * q[2 * g + 1] - e[i]; if (d > t) t = d; }
            if (t < ra[g]) ra[g] = t;
        }
    }
    for (int g = 0; g < nq; g++) ra[g] *= mm;
}
