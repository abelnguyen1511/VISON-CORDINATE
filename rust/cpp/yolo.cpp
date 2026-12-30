// Chạy mạng khoanh vật (YOLO hoặc mạng mini của mình, engine TensorRT dựng sẵn) cho phần Rust gọi. Một luồng dùng.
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

struct Yolo {
    Ghi ghi;
    nvinfer1::IRuntime* rt = nullptr;
    nvinfer1::ICudaEngine* may = nullptr;
    nvinfer1::IExecutionContext* ctx = nullptr;
    cudaStream_t luong = nullptr;
    std::vector<void*> gpu;
    // 0: ảnh vào, 1: các ô đoán, 2: các mặt nạ gốc
    void *d[3] = {}, *h[3] = {};
    size_t n[3] = {};
    int co[7] = {};
    ~Yolo() {
        delete ctx;
        delete may;
        delete rt;
        if (luong) cudaStreamDestroy(luong);
        for (void* p : gpu) cudaFree(p);
        for (void* p : h) cudaFreeHost(p);
    }
};
}  // namespace

extern "C" {
void yolo_dong(Yolo* m) { delete m; }

// Mạng mini: "images" -> "vat" float [1, N, 6] (hộp, điểm, lớp) và "mat_na" float [1, N, Hm, Wm]; yolo_co khi đó báo N, 6, N.
// YOLO: "images" float [1, 3, H, W] -> "output0" float [1, 4 + lớp + G, N] và "output1" float [1, G, Hm, Wm]. Hỏng thì trả về null, lý do ghi vào loi.
Yolo* yolo_mo(const char* tep, char* loi, int nl) {
    Yolo* m = new Yolo;
    auto hong = [&](const std::string& s) -> Yolo* {
        std::snprintf(loi, nl, "%s", (s + (m->ghi.loi.empty() ? "" : ": " + m->ghi.loi)).c_str());
        delete m;
        return nullptr;
    };
    m->rt = nvinfer1::createInferRuntime(m->ghi);
    if (!m->rt) return hong("không khởi động được TensorRT");
    std::ifstream f(tep, std::ios::binary | std::ios::ate);
    if (!f) return hong(std::string("không mở được ") + tep);
    std::vector<char> b(f.tellg());
    f.seekg(0);
    f.read(b.data(), b.size());
    m->may = m->rt->deserializeCudaEngine(b.data(), b.size());
    if (!m->may) return hong("engine YOLO không dùng được với TensorRT trên máy này");
    m->ctx = m->may->createExecutionContext();
    if (!m->ctx) return hong("không đủ bộ nhớ GPU cho YOLO");
    const char *ten[3] = {"images", "output0", "output1"}, *ten_mini[3] = {"images", "vat", "mat_na"};
    bool mini = false;
    nvinfer1::Dims c[3] = {};
    for (int i = 0; i < m->may->getNbIOTensors(); i++) {
        const char* t = m->may->getIOTensorName(i);
        auto s = m->may->getTensorShape(t);
        if (m->may->getTensorDataType(t) != nvinfer1::DataType::kFLOAT) return hong("engine YOLO phải dùng float");
        size_t so = 4;
        for (int k = 0; k < s.nbDims; k++) {
            if (s.d[k] <= 0) return hong("engine YOLO phải có cỡ cố định");
            so *= s.d[k];
        }
        void* p = nullptr;
        if (cudaMalloc(&p, so) != cudaSuccess) return hong("không đủ bộ nhớ GPU");
        m->gpu.push_back(p);
        if (!m->ctx->setTensorAddress(t, p)) return hong("không gắn được đầu vào, đầu ra");
        for (int j = 0; j < 3; j++)
            if (!std::strcmp(t, ten[j]) || !std::strcmp(t, ten_mini[j])) {
                mini |= !std::strcmp(t, "vat");
                if (cudaMallocHost(&m->h[j], so) != cudaSuccess) return hong("không đủ bộ nhớ GPU");
                m->d[j] = p, m->n[j] = so, c[j] = s;
            }
    }
    if (!m->d[0] || !m->d[1] || !m->d[2] || c[0].nbDims != 4 || c[0].d[1] != 3 || c[1].nbDims != 3 || c[2].nbDims != 4 || (mini ? c[1].d[2] != 6 || c[1].d[1] != c[2].d[1] : c[1].d[1] <= 4 + c[2].d[1])) return hong("engine không phải mạng khoanh vật");
    const int co[7] = {(int)c[0].d[3], (int)c[0].d[2], (int)c[1].d[1], (int)c[1].d[2], (int)c[2].d[1], (int)c[2].d[3], (int)c[2].d[2]};
    std::memcpy(m->co, co, sizeof co);
    cudaStreamCreate(&m->luong);
    return m;
}

// co: W, H, số hàng của output0, số ô đoán, số mặt nạ gốc, Wm, Hm
void yolo_co(const Yolo* m, int* co) { std::memcpy(co, m->co, sizeof m->co); }
float* yolo_anh(Yolo* m) { return (float*)m->h[0]; }

int yolo_chay(Yolo* m, const float** o, const float** p) {
    *o = (const float*)m->h[1];
    *p = (const float*)m->h[2];
    return cudaMemcpyAsync(m->d[0], m->h[0], m->n[0], cudaMemcpyHostToDevice, m->luong) == cudaSuccess && m->ctx->enqueueV3(m->luong) &&
           cudaMemcpyAsync(m->h[1], m->d[1], m->n[1], cudaMemcpyDeviceToHost, m->luong) == cudaSuccess &&
           cudaMemcpyAsync(m->h[2], m->d[2], m->n[2], cudaMemcpyDeviceToHost, m->luong) == cudaSuccess && cudaStreamSynchronize(m->luong) == cudaSuccess;
}
}
