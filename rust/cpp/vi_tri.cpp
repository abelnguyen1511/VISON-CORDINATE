// Các hàm OpenCV mà phần đo 3D (src/vi_tri) cần. Mặt nạ là ảnh đầy đủ W x H, một byte mỗi điểm, 0 hoặc 1. Chỉ dùng core và imgproc.
#include <opencv2/imgproc.hpp>
using cv::Mat;
typedef unsigned char u8;
static Mat M(const void* p, int h, int w, int k) { return Mat(h, w, k, (void*)p); }

extern "C" {
void vt_mo() { cv::setNumThreads(1); }

// Mặt nạ thô của mạng (mw x mh, mỗi ô 4 điểm ảnh vào 640 x 384, đệm 12 hàng trên dưới) ra cỡ hình thật, trong hộp o = x0 y0 x1 y1. Chỉ giữ mảnh lớn nhất. 0: không có gì đáng kể.
int vt_mat_na(const float* z, int mw, int mh, double sx, double sy, const int* o, int W, int H, u8* m) {
    Mat a, l, st, c;
    double k[6] = {4 * sx, 0, 2 * sx - .5 - o[0], 0, 4 * sy, -10 * sy - .5 - o[1]};
    cv::Size s(o[2] - o[0], o[3] - o[1]);
    cv::warpAffine(M(z, mh, mw, CV_32F), a, M(k, 2, 3, CV_64F), s, cv::INTER_LINEAR, cv::BORDER_CONSTANT, -9);
    Mat b = (a > 0) & 1;
    int n = cv::connectedComponentsWithStats(b, l, st, c), t = 0;
    for (int i = 1; i < n; i++) if (!t || st.at<int>(i, 4) > st.at<int>(t, 4)) t = i;
    if (!t || st.at<int>(t, 4) <= 60) return 0;
    Mat((l == t) & 1).copyTo(M(m, H, W, CV_8U)(cv::Rect({o[0], o[1]}, s)));
    return 1;
}
// Hộp bao, tâm và diện tích của mặt nạ. 0: rỗng.
int vt_tam(const u8* m, int W, int H, int* bb, double* t) {
    Mat a = M(m, H, W, CV_8U);
    cv::Rect r = cv::boundingRect(a);
    if (!r.area()) return 0;
    auto q = cv::moments(a(r), true);
    bb[0] = r.x, bb[1] = r.y, bb[2] = r.width, bb[3] = r.height, t[0] = q.m10 / q.m00 + r.x, t[1] = q.m01 / q.m00 + r.y, t[2] = q.m00;
    return 1;
}
// Bảng khoảng cách tới đường khoanh (âm ở trong) quanh mặt nạ, và đường khoanh đã làm mượt, rút còn nhiều nhất so điểm. o: góc và cỡ của bảng. Trả về số điểm.
int vt_nhin(const u8* m, int W, int H, const int* bb, int so, int* o, float* sd, double* v) {
    cv::Rect r = cv::Rect(bb[0] - 60, bb[1] - 60, bb[2] + 120, bb[3] + 120) & cv::Rect(0, 0, W, H);
    o[0] = r.x, o[1] = r.y, o[2] = r.width, o[3] = r.height;
    Mat z = M(m, H, W, CV_8U)(r).clone(), a, b, e;
    cv::distanceTransform(1 - z, a, cv::DIST_L2, 5), cv::distanceTransform(z, b, cv::DIST_L2, 5);
    for (int y = 0; y < r.height; y++) {
        const float *p = a.ptr<float>(y), *q = b.ptr<float>(y);
        const u8* k = z.ptr(y);
        float* d = sd + (size_t)y * r.width;
        for (int x = 0; x < r.width; x++) d[x] = p[x] - q[x] + (k[x] ? .5f : -.5f);
    }
    cv::Rect g = cv::Rect(bb[0] - r.x - 1, bb[1] - r.y - 1, bb[2] + 2, bb[3] + 2) & cv::Rect(0, 0, r.width, r.height);
    std::vector<std::vector<cv::Point>> c;
    cv::resize(z(g), e, {}, 2, 2, cv::INTER_NEAREST);
    cv::findContours(e, c, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    size_t t = 0;
    for (size_t i = 1; i < c.size(); i++) if (cv::contourArea(c[i]) > cv::contourArea(c[t])) t = i;
    if (c.empty() || c[t].size() <= 6) return 0;
    std::vector<cv::Point2d> L;
    int n = c[t].size(), k = 0, cu = -1;
    for (int j = 0; j < n; j++) {
        double x = 0, y = 0;
        for (int i = -3; i <= 3; i++) { auto& p = c[t][(j + i + n) % n]; x += p.x, y += p.y; }
        L.emplace_back(x / 14 - .25 + g.x + r.x, y / 14 - .25 + g.y + r.y);
    }
    for (int i = 0; i < so; i++) {
        int j = (int)((double)(n - 1) * i / (so - 1));
        if (j != cu) v[2 * k] = L[j].x, v[2 * k + 1] = L[j].y, k++, cu = j;
    }
    return k;
}
// Nở mặt nạ bằng ô vuông cạnh k, chỉ tính trong vùng r = x y w h.
void vt_no(const u8* a, int W, int H, const int* r, int k, u8* ra) {
    cv::Rect q = cv::Rect(r[0], r[1], r[2], r[3]) & cv::Rect(0, 0, W, H);
    if (!q.area()) return;
    Mat d = M(ra, H, W, CV_8U)(q);
    cv::dilate(M(a, H, W, CV_8U)(q), d, Mat::ones(k, k, CV_8U));
}
void vt_da_giac(u8* m, int W, int H, const int* q, int n, int dich) { Mat a = M(m, H, W, CV_8U); cv::fillConvexPoly(a, (const cv::Point*)q, n, 1, cv::LINE_8, dich); }
// Hình chữ nhật nhỏ nhất bao các điểm: tâm x y, hai cạnh, góc (độ).
void vt_hop(const float* q, int n, double* ra) { cv::RotatedRect r = cv::minAreaRect(M(q, n, 1, CV_32FC2)); ra[0] = r.center.x, ra[1] = r.center.y, ra[2] = r.size.width, ra[3] = r.size.height, ra[4] = r.angle; }
void vt_lab(const u8* bgr, int w, int h, u8* ra) { Mat r = M(ra, h, w, CV_8UC3); cv::cvtColor(M(bgr, h, w, CV_8UC3), r, cv::COLOR_BGR2Lab); }
}
