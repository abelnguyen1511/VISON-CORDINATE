// Chạy một nhóm engine TensorRT dựng sẵn mà đầu ra của cái này là đầu vào của cái kia, cho phần Rust gọi. Một luồng dùng.
// Hai engine có cổng cùng tên cùng cỡ thì dùng chung một chỗ nhớ trên GPU, khỏi chép qua lại. Cổng còn lại có chỗ nhớ bên CPU để Rust ghi vào, đọc ra.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
struct Ghi : nvinfer1::ILogger {
    std::string loi;
    void log(Severity s, const char* m) noexcept override {
        if (s <= Severity::kERROR) loi = m;
    }
};

struct Cong {
    std::string ten;
    int may;
    bool vao, chung = false;
    size_t n;
    nvinfer1::Dims co;
    void *h = nullptr, *d = nullptr;
};

struct Nhom {
    Ghi ghi;
    std::unique_ptr<nvinfer1::IRuntime> rt;
    std::vector<std::unique_ptr<nvinfer1::ICudaEngine>> may;
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> ctx;
    std::vector<Cong> cong;
    std::vector<void*> gpu, cpu;
    cudaStream_t luong = nullptr;
    ~Nhom() {
        ctx.clear();
        may.clear();
        for (void* d : gpu) cudaFree(d);
        for (void* h : cpu) cudaFreeHost(h);
        if (luong) cudaStreamDestroy(luong);
    }
};

size_t byte(const nvinfer1::Dims& d, nvinfer1::DataType k) {
    size_t t = k == nvinfer1::DataType::kUINT8 || k == nvinfer1::DataType::kINT8 || k == nvinfer1::DataType::kBOOL ? 1 : k == nvinfer1::DataType::kHALF ? 2 : 4;
    for (int i = 0; i < d.nbDims; i++) t *= d.d[i];
    return t;
}
}  // namespace

extern "C" {
void nhom_dong(Nhom* m) { delete m; }

// Mở các engine. Hỏng thì trả về null, lý do ghi vào loi.
Nhom* nhom_mo(const char* const* tep, int so, char* loi, int n) {
    std::unique_ptr<Nhom> m(new Nhom);
    auto hong = [&](const std::string& s) -> Nhom* {
        std::snprintf(loi, n, "%s", (s + (m->ghi.loi.empty() ? "" : ": " + m->ghi.loi)).c_str());
        return nullptr;
    };
    m->rt.reset(nvinfer1::createInferRuntime(m->ghi));
    if (!m->rt) return hong("không khởi động được TensorRT");
    for (int i = 0; i < so; i++) {
        std::ifstream f(tep[i], std::ios::binary | std::ios::ate);
        if (!f) return hong(std::string("không mở được ") + tep[i]);
        std::vector<char> d(f.tellg());
        f.seekg(0);
        f.read(d.data(), d.size());
        m->may.emplace_back(m->rt->deserializeCudaEngine(d.data(), d.size()));
        if (!m->may[i]) return hong(std::string("engine không dùng được với TensorRT trên máy này: ") + tep[i]);
        for (int k = 0; k < m->may[i]->getNbIOTensors(); k++) {
            const char* ten = m->may[i]->getIOTensorName(k);
            Cong c;
            c.ten = ten;
            c.may = i;
            c.vao = m->may[i]->getTensorIOMode(ten) == nvinfer1::TensorIOMode::kINPUT;
            c.co = m->may[i]->getTensorShape(ten);
            c.n = byte(c.co, m->may[i]->getTensorDataType(ten));
            for (auto& o : m->cong)
                if (c.vao && !o.vao && o.may < i && o.ten == c.ten && o.n == c.n) {
                    c.d = o.d;
                    c.chung = o.chung = true;
                }
            if (!c.d) {
                if (cudaMalloc(&c.d, c.n) != cudaSuccess) return hong("không đủ bộ nhớ GPU");
                m->gpu.push_back(c.d);
            }
            m->cong.push_back(c);
        }
        m->ctx.emplace_back(m->may[i]->createExecutionContext());
        if (!m->ctx[i]) return hong("không đủ bộ nhớ GPU cho mạng");
    }
    for (auto& c : m->cong) {
        if (!c.chung) {
            if (cudaMallocHost(&c.h, c.n) != cudaSuccess) return hong("không đủ bộ nhớ");
            m->cpu.push_back(c.h);
        }
        if (!m->ctx[c.may]->setTensorAddress(c.ten.c_str(), c.d)) return hong("không gắn được " + c.ten);
    }
    cudaStreamCreate(&m->luong);
    return m.release();
}

// Chỗ nhớ bên CPU của một cổng: số byte ghi vào n, các chiều ghi vào co (nhiều nhất 8). Không có cổng đó, hay nó nằm hẳn trên GPU, thì trả về null.
void* nhom_cong(Nhom* m, int may, const char* ten, size_t* n, int* co) {
    for (auto& c : m->cong)
        if (c.may == may && c.ten == ten) {
            *n = c.n;
            for (int i = 0; i < 8; i++) co[i] = i < c.co.nbDims ? (int)c.co.d[i] : 0;
            return c.h;
        }
    return nullptr;
}

// Chạy một engine: đưa đầu vào lên, chạy, lấy đầu ra về. 1: được.
int nhom_chay(Nhom* m, int may) {
    for (auto& c : m->cong)
        if (c.may == may && c.vao && c.h && cudaMemcpyAsync(c.d, c.h, c.n, cudaMemcpyHostToDevice, m->luong) != cudaSuccess) return 0;
    if (!m->ctx[may]->enqueueV3(m->luong)) return 0;
    for (auto& c : m->cong)
        if (c.may == may && !c.vao && c.h && cudaMemcpyAsync(c.h, c.d, c.n, cudaMemcpyDeviceToHost, m->luong) != cudaSuccess) return 0;
    return cudaStreamSynchronize(m->luong) == cudaSuccess;
}
}
