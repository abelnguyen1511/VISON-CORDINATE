// Khử méo ống kính trên GPU bằng thư viện VPI của NVIDIA: cùng lưới toạ độ 16 pixel như src/meo.rs, nên hình ra như bản CPU (99% điểm giống hệt, lệch nhiều nhất 6 mức).
// CPU chỉ còn chép hình vào và chép hình ra: khoảng 1 ms thay vì 6 ms mỗi khung.
#include <vpi/VPI.h>
#include <vpi/algo/Remap.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
struct Doan { int a, b; };
struct Doan2 { double x, y; };

struct Nan {
    VPIContext ngu = nullptr;
    VPIStream s = nullptr;
    VPIPayload p = nullptr;
    VPIImage vao = nullptr, ra = nullptr;
    VPIWarpMap m{};
    int w, h, x0, y0, rw, rh;
    // mỗi hàng của lớp Y, lớp UV chỉ lấy từ cột a tới trước cột b: ngoài đó không có hình của camera
    std::vector<Doan> dy, du;
    ~Nan() {
        if (ngu) vpiContextSetCurrent(ngu);
        if (s) vpiStreamSync(s);
        vpiPayloadDestroy(p);
        vpiImageDestroy(vao);
        vpiImageDestroy(ra);
        vpiStreamDestroy(s);
        vpiWarpMapFreeData(&m);
        if (ngu) { vpiContextSetCurrent(nullptr); vpiContextDestroy(ngu); }
    }
};

bool on(VPIStatus r, const char *viec) {
    if (r == VPI_SUCCESS) return true;
    char b[VPI_MAX_STATUS_MESSAGE_LENGTH];
    vpiGetLastStatusMessage(b, sizeof b);
    fprintf(stderr, "Nắn ảnh trên GPU, %s: %s\n", viec, b);
    return false;
}
}  // namespace

// kd: 9 số ma trận camera rồi 5 hệ số méo. vao: phần ảnh gốc mà camera đưa (x, y, w, h). ra: khung cần nắn (x, y, w, h), w và h chia hết cho 16.
extern "C" void *nan_mo(const double *kd, const int *vao, const int *ra) {
    Nan *n = new Nan;
    n->w = vao[2]; n->h = vao[3]; n->x0 = ra[0]; n->y0 = ra[1]; n->rw = ra[2]; n->rh = ra[3];
    auto meo = [&](double u, double v) {
        double x = (u - kd[2]) / kd[0], y = (v - kd[5]) / kd[4], r = x * x + y * y;
        const double *d = kd + 9;
        double t = 1 + r * (d[0] + r * (d[1] + r * d[4]));
        return Doan2{(x * t + 2 * d[2] * x * y + d[3] * (r + 2 * x * x)) * kd[0] + kd[2] - vao[0],
                     (y * t + d[2] * (r + 2 * y * y) + 2 * d[3] * x * y) * kd[4] + kd[5] - vao[1]};
    };
    const uint64_t noi = VPI_BACKEND_CUDA | VPI_BACKEND_CPU;
    n->m.grid.numHorizRegions = n->m.grid.numVertRegions = 1;
    n->m.grid.horizInterval[0] = n->m.grid.vertInterval[0] = 16;
    n->m.grid.regionWidth[0] = n->rw;
    n->m.grid.regionHeight[0] = n->rh;
    if (!on(vpiContextCreate(noi, &n->ngu), "mở") || !on(vpiContextSetCurrent(n->ngu), "mở") || !on(vpiWarpMapAllocData(&n->m), "lưới")) { delete n; return nullptr; }
    for (int j = 0; j < n->m.numVertPoints; j++) {
        auto *q = (VPIKeypointF32 *)((char *)n->m.keypoints + (size_t)j * n->m.pitchBytes);
        for (int i = 0; i < n->m.numHorizPoints; i++) {
            auto p = meo(n->x0 + i * 16, n->y0 + j * 16);
            q[i].x = p.x; q[i].y = p.y;
        }
    }
    if (!on(vpiStreamCreate(noi, &n->s), "luồng") || !on(vpiCreateRemap(VPI_BACKEND_CUDA, &n->m, &n->p), "bảng nắn") ||
        !on(vpiImageCreate(n->w, n->h, VPI_IMAGE_FORMAT_NV12, noi, &n->vao), "ảnh vào") || !on(vpiImageCreate(n->rw, n->rh, VPI_IMAGE_FORMAT_NV12, noi, &n->ra), "ảnh ra")) {
        delete n;
        return nullptr;
    }
    auto tim = [](int rong, auto trong) {
        Doan d{rong, rong};
        for (int i = 0; i < rong; i++) if (trong(i)) { if (d.a == rong) d.a = i; d.b = i + 1; }
        return d;
    };
    for (int j = 0; j < n->rh; j++) n->dy.push_back(tim(n->rw, [&](int i) {
        auto p = meo(n->x0 + i, n->y0 + j);
        return p.x >= 0 && p.y >= 0 && p.x < n->w - 1 && p.y < n->h - 1;
    }));
    for (int j = 0; j < n->rh / 2; j++) n->du.push_back(tim(n->rw / 2, [&](int i) {
        auto p = meo(n->x0 + 2 * i + 0.5, n->y0 + 2 * j + 0.5);
        double x = (p.x - 0.5) / 2, y = (p.y - 0.5) / 2;
        return x >= 0 && y >= 0 && x < n->w / 2 - 1 && y < n->h / 2 - 1;
    }));
    return n;
}

// y, uv: hình camera, mỗi hàng by, buv byte. ry, ruv: cả khung hình ra, mỗi hàng `buoc` byte. Chỉ ghi vào chỗ có hình thật. Trả về 0 nếu xong.
extern "C" int nan_chay(void *x, const uint8_t *y, int by, const uint8_t *uv, int buv, uint8_t *ry, uint8_t *ruv, int buoc) {
    Nan *n = (Nan *)x;
    VPIImageData d;
    if (!on(vpiContextSetCurrent(n->ngu), "ngữ cảnh") || !on(vpiImageLockData(n->vao, VPI_LOCK_WRITE, VPI_IMAGE_BUFFER_HOST_PITCH_LINEAR, &d), "chép vào")) return 1;
    auto *l = d.buffer.pitch.planes;
    for (int j = 0; j < n->h; j++) memcpy((uint8_t *)l[0].data + (size_t)j * l[0].pitchBytes, y + (size_t)j * by, n->w);
    for (int j = 0; j < n->h / 2; j++) memcpy((uint8_t *)l[1].data + (size_t)j * l[1].pitchBytes, uv + (size_t)j * buv, n->w);
    if (!on(vpiImageUnlock(n->vao), "chép vào") || !on(vpiSubmitRemap(n->s, VPI_BACKEND_CUDA, n->p, n->vao, n->ra, VPI_INTERP_LINEAR, VPI_BORDER_ZERO, 0), "nắn") ||
        !on(vpiStreamSync(n->s), "nắn") || !on(vpiImageLockData(n->ra, VPI_LOCK_READ, VPI_IMAGE_BUFFER_HOST_PITCH_LINEAR, &d), "chép ra")) return 1;
    for (int j = 0; j < n->rh; j++) {
        auto o = n->dy[j];
        memcpy(ry + (size_t)(n->y0 + j) * buoc + n->x0 + o.a, (uint8_t *)l[0].data + (size_t)j * l[0].pitchBytes + o.a, o.b - o.a);
    }
    for (int j = 0; j < n->rh / 2; j++) {
        auto o = n->du[j];
        memcpy(ruv + (size_t)(n->y0 / 2 + j) * buoc + n->x0 + 2 * o.a, (uint8_t *)l[1].data + (size_t)j * l[1].pitchBytes + 2 * o.a, 2 * (o.b - o.a));
    }
    return on(vpiImageUnlock(n->ra), "chép ra") ? 0 : 1;
}

extern "C" void nan_dong(void *x) { delete (Nan *)x; }
