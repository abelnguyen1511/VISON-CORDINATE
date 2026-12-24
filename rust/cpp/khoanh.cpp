// Chạy mạng khoanh vật (EfficientViT-SAM, hai engine TensorRT dựng sẵn) cho phần Rust gọi. Một luồng dùng.
// Bộ nhìn đọc một ô ảnh vuông, để lại đặc trưng ngay trên GPU. Bộ khoanh đọc đặc trưng đó cùng một loạt câu hỏi (điểm, hộp), trả về mỗi câu bốn mặt nạ.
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

struct Bo {
    void *h = nullptr, *d = nullptr;
    size_t n = 0;
    bool mo(size_t co, bool may_chu = true) {
        n = co;
        return cudaMalloc(&d, n) == cudaSuccess && (!may_chu || cudaMallocHost(&h, n) == cudaSuccess);
    }
    ~Bo() {
        cudaFree(d);
        cudaFreeHost(h);
    }
};

struct Khoanh {
    Ghi ghi;
    nvinfer1::IRuntime* rt = nullptr;
    nvinfer1::ICudaEngine* may[2] = {};
    nvinfer1::IExecutionContext* ctx[2] = {};
    cudaStream_t luong = nullptr;
    Bo anh, dac, diem, nhan, mat, tin;
    int n = 0, cau = 0, cho = 0, canh = 0;
    ~Khoanh() {
        for (auto* c : ctx) delete c;
        for (auto* e : may) delete e;
        delete rt;
        if (luong) cudaStreamDestroy(luong);
    }
};

size_t so(const nvinfer1::Dims& d) {
    size_t t = 1;
    for (int i = 0; i < d.nbDims; i++) t *= d.d[i];
    return t;
}

bool len(const Bo& b, cudaStream_t s) { return cudaMemcpyAsync(b.d, b.h, b.n, cudaMemcpyHostToDevice, s) == cudaSuccess; }
bool xuong(const Bo& b, cudaStream_t s) { return cudaMemcpyAsync(b.h, b.d, b.n, cudaMemcpyDeviceToHost, s) == cudaSuccess; }
}  // namespace

extern "C" {
void khoanh_dong(Khoanh* m) { delete m; }

// Mở hai engine. Bộ nhìn: "anh" uint8 [1, N, N, 3] (B, G, R) -> "image_embeddings" float. Bộ khoanh: "image_embeddings", "point_coords" [P, K, 2],
// "point_labels" [P, K] -> "mat_na" [P, 4, S, S], "tin" [P, 4]. Hỏng thì trả về null, lý do ghi vào loi.
Khoanh* khoanh_mo(const char* nhin, const char* hoi, char* loi, int n) {
    Khoanh* m = new Khoanh;
    auto hong = [&](const std::string& s) -> Khoanh* {
        std::snprintf(loi, n, "%s", (s + (m->ghi.loi.empty() ? "" : ": " + m->ghi.loi)).c_str());
        delete m;
        return nullptr;
    };
    m->rt = nvinfer1::createInferRuntime(m->ghi);
    if (!m->rt) return hong("không khởi động được TensorRT");
    const char* tep[2] = {nhin, hoi};
    for (int i = 0; i < 2; i++) {
        std::ifstream f(tep[i], std::ios::binary | std::ios::ate);
        if (!f) return hong(std::string("không mở được ") + tep[i]);
        std::vector<char> d(f.tellg());
        f.seekg(0);
        f.read(d.data(), d.size());
        m->may[i] = m->rt->deserializeCudaEngine(d.data(), d.size());
        if (!m->may[i]) return hong(std::string("engine không dùng được với TensorRT trên máy này: ") + tep[i]);
    }
    using K = nvinfer1::DataType;
    struct Cong {
        int may;
        const char* ten;
        K kieu;
        int chieu;
    };
    const Cong cong[] = {{0, "anh", K::kUINT8, 4}, {0, "image_embeddings", K::kFLOAT, 4}, {1, "image_embeddings", K::kFLOAT, 4},
                         {1, "point_coords", K::kFLOAT, 3}, {1, "point_labels", K::kFLOAT, 2}, {1, "mat_na", K::kFLOAT, 4}, {1, "tin", K::kFLOAT, 2}};
    nvinfer1::Dims h[7] = {};
    for (int i = 0; i < 7; i++) {
        h[i] = m->may[cong[i].may]->getTensorShape(cong[i].ten);
        if (h[i].nbDims != cong[i].chieu || m->may[cong[i].may]->getTensorDataType(cong[i].ten) != cong[i].kieu)
            return hong(std::string("engine không đúng loại, sai ở \"") + cong[i].ten + "\"");
    }
    m->n = (int)h[0].d[1];
    m->cau = (int)h[3].d[0];
    m->cho = (int)h[3].d[1];
    m->canh = (int)h[5].d[3];
    if (h[0].d[2] != m->n || h[0].d[3] != 3 || so(h[1]) != so(h[2]) || h[4].d[0] != m->cau || h[4].d[1] != m->cho || h[5].d[0] != m->cau || h[5].d[1] != 4 ||
        h[5].d[2] != m->canh || h[6].d[0] != m->cau || h[6].d[1] != 4)
        return hong("hai engine không khớp nhau");
    if (!m->anh.mo(so(h[0])) || !m->dac.mo(4 * so(h[1]), false) || !m->diem.mo(4 * so(h[3])) || !m->nhan.mo(4 * so(h[4])) || !m->mat.mo(4 * so(h[5])) || !m->tin.mo(4 * so(h[6])))
        return hong("không đủ bộ nhớ GPU");
    for (int i = 0; i < 2; i++) {
        m->ctx[i] = m->may[i]->createExecutionContext();
        if (!m->ctx[i]) return hong("không đủ bộ nhớ GPU cho mạng");
    }
    cudaStreamCreate(&m->luong);
    void* cho[7] = {m->anh.d, m->dac.d, m->dac.d, m->diem.d, m->nhan.d, m->mat.d, m->tin.d};
    for (int i = 0; i < 7; i++)
        if (!m->ctx[cong[i].may]->setTensorAddress(cong[i].ten, cho[i])) return hong("không gắn được đầu vào, đầu ra");
    return m;
}

// n: cạnh ô ảnh; cau x cho: số câu hỏi mỗi lượt x số chỗ điểm mỗi câu; canh: cạnh mặt nạ trả về.
void khoanh_co(const Khoanh* m, int* n, int* cau, int* cho, int* canh) {
    *n = m->n;
    *cau = m->cau;
    *cho = m->cho;
    *canh = m->canh;
}

unsigned char* khoanh_anh(Khoanh* m) { return (unsigned char*)m->anh.h; }
float* khoanh_diem(Khoanh* m) { return (float*)m->diem.h; }
float* khoanh_nhan(Khoanh* m) { return (float*)m->nhan.h; }

// Nhìn ô ảnh đang nằm ở khoanh_anh. Chờ xong mới về để chỗ đó ghi được ô khác. 1: được.
int khoanh_nhin(Khoanh* m) { return len(m->anh, m->luong) && m->ctx[0]->enqueueV3(m->luong) && cudaStreamSynchronize(m->luong) == cudaSuccess; }

// Trả lời các câu hỏi đang nằm ở khoanh_diem, khoanh_nhan về ô ảnh vừa nhìn. 1: được.
int khoanh_hoi(Khoanh* m, const float** mat, const float** tin) {
    *mat = (const float*)m->mat.h;
    *tin = (const float*)m->tin.h;
    return len(m->diem, m->luong) && len(m->nhan, m->luong) && m->ctx[1]->enqueueV3(m->luong) && xuong(m->mat, m->luong) && xuong(m->tin, m->luong) &&
           cudaStreamSynchronize(m->luong) == cudaSuccess;
}
}
