// Chạy mạng đo độ sâu (engine TensorRT dựng sẵn) cho phần Rust gọi. Một engine, một luồng dùng.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
struct Ghi : nvinfer1::ILogger {
    std::string loi;
    void log(Severity s, const char* m) noexcept override {
        if (s <= Severity::kERROR) loi = m;
    }
};

struct Mang {
    Ghi ghi;
    nvinfer1::IRuntime* rt = nullptr;
    nvinfer1::ICudaEngine* eng = nullptr;
    nvinfer1::IExecutionContext* ctx = nullptr;
    cudaStream_t luong = nullptr;
    void *vao_h = nullptr, *vao_d = nullptr, *ra_h = nullptr, *ra_d = nullptr;
    size_t vao_n = 0, ra_n = 0;
    int w = 0, h = 0;
    ~Mang() {
        delete ctx;
        delete eng;
        delete rt;
        if (luong) cudaStreamDestroy(luong);
        cudaFree(vao_d);
        cudaFree(ra_d);
        cudaFreeHost(vao_h);
        cudaFreeHost(ra_h);
    }
};

int bao(char* loi, int n, const std::string& s) {
    std::snprintf(loi, n, "%s", s.c_str());
    return 0;
}

bool bo_nho(size_t n, void** h, void** d) { return cudaMallocHost(h, n) == cudaSuccess && cudaMalloc(d, n) == cudaSuccess; }
}  // namespace

extern "C" {
void mang_dong(Mang* m) { delete m; }

// Mở engine có đầu vào uint8 [1, H, W, 3] (B, G, R) và đầu ra float32 [1, 1, H, W]. Hỏng thì trả về null, lý do ghi vào loi.
Mang* mang_mo(const char* tep, char* loi, int n) {
    std::ifstream f(tep, std::ios::binary | std::ios::ate);
    if (!f) return bao(loi, n, std::string("không mở được ") + tep), nullptr;
    std::vector<char> d(f.tellg());
    f.seekg(0);
    f.read(d.data(), d.size());
    Mang* m = new Mang;
    auto hong = [&](const std::string& s) { bao(loi, n, s + (m->ghi.loi.empty() ? "" : ": " + m->ghi.loi)); delete m; return nullptr; };
    m->rt = nvinfer1::createInferRuntime(m->ghi);
    if (!m->rt) return hong("không khởi động được TensorRT");
    m->eng = m->rt->deserializeCudaEngine(d.data(), d.size());
    if (!m->eng) return hong("engine không dùng được với TensorRT trên máy này");
    if (m->eng->getNbIOTensors() != 2) return hong("engine phải có đúng một đầu vào, một đầu ra");
    const char *vao = nullptr, *ra = nullptr;
    for (int i = 0; i < 2; i++) {
        const char* t = m->eng->getIOTensorName(i);
        (m->eng->getTensorIOMode(t) == nvinfer1::TensorIOMode::kINPUT ? vao : ra) = t;
    }
    if (!vao || !ra) return hong("engine phải có đúng một đầu vào, một đầu ra");
    auto a = m->eng->getTensorShape(vao), b = m->eng->getTensorShape(ra);
    if (a.nbDims != 4 || a.d[3] != 3 || m->eng->getTensorDataType(vao) != nvinfer1::DataType::kUINT8) return hong("đầu vào phải là uint8 [1, H, W, 3]");
    m->h = (int)a.d[1];
    m->w = (int)a.d[2];
    long so = 1;
    for (int i = 0; i < b.nbDims; i++) so *= b.d[i];
    if (so != (long)m->w * m->h || m->eng->getTensorDataType(ra) != nvinfer1::DataType::kFLOAT) return hong("đầu ra phải là float32 cùng cỡ ảnh");
    m->vao_n = (size_t)so * 3;
    m->ra_n = (size_t)so * 4;
    if (!bo_nho(m->vao_n, &m->vao_h, &m->vao_d) || !bo_nho(m->ra_n, &m->ra_h, &m->ra_d)) return hong("không đủ bộ nhớ GPU");
    m->ctx = m->eng->createExecutionContext();
    if (!m->ctx) return hong("không đủ bộ nhớ GPU cho mạng");
    cudaStreamCreate(&m->luong);
    if (!m->ctx->setTensorAddress(vao, m->vao_d) || !m->ctx->setTensorAddress(ra, m->ra_d)) return hong("không gắn được đầu vào, đầu ra");
    return m;
}

void mang_co(const Mang* m, int* w, int* h) { *w = m->w; *h = m->h; }

unsigned char* mang_vao(Mang* m) { return (unsigned char*)m->vao_h; }

// Chạy với ảnh đang nằm ở mang_vao. Trả về độ sâu (mét), null nếu hỏng.
const float* mang_chay(Mang* m) {
    bool ok = cudaMemcpyAsync(m->vao_d, m->vao_h, m->vao_n, cudaMemcpyHostToDevice, m->luong) == cudaSuccess && m->ctx->enqueueV3(m->luong) &&
              cudaMemcpyAsync(m->ra_h, m->ra_d, m->ra_n, cudaMemcpyDeviceToHost, m->luong) == cudaSuccess && cudaStreamSynchronize(m->luong) == cudaSuccess;
    return ok ? (const float*)m->ra_h : nullptr;
}
}
