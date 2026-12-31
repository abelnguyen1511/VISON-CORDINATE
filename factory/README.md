# Factory: sinh hình, train và chạy model mini

Model mini nhìn một tấm hình và khoanh viền ba loại vật: `camera_mount`, `but` (bút), `hop_tai_nghe`. Thư mục này có đủ ba phần để
làm ra nó:

| Thư mục | Có gì |
|---|---|
| [`model/`](model) | model đã train (`mini.onnx` để chạy, `mini.pt` để train tiếp) và `chay_thu.py` |
| [`sinh_hinh/`](sinh_hinh) | code dựng cảnh 3D ngẫu nhiên, chụp bằng camera ảo và tự ghi nhãn |
| [`train/`](train) | code mạng, train, chấm điểm, xuất ONNX |
| [`khoi/`](khoi) | khối 3D của ba vật, đơn vị mm |

Thứ tự làm từ đầu: **cài → sinh hình → nối hình → train → chấm → xuất**. Chỉ muốn dùng model có sẵn thì đọc hai mục đầu là đủ.

## 1. Cài

Cần Python 3.10 trở lên. Trong thư mục `factory`:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 onnxruntime
```

Bấy nhiêu đủ để chạy model, không cần GPU. Muốn sinh hình và train thì cần thêm:

- GPU NVIDIA và CUDA có `nvcc` (đã chạy với CUDA 12.6 trên Jetson Orin Nano 8 GB).
- PyTorch bản có CUDA, cài **trước** theo hướng dẫn của [pytorch.org](https://pytorch.org/get-started/locally/); trên Jetson thì
  dùng bản dành cho JetPack. Bản đã dùng: 2.8.0.
- Các gói còn lại:

```bash
pip install -r requirements.txt
```

Mở cửa sổ dòng lệnh mới thì gọi lại `. .venv/bin/activate`. Mọi lệnh dưới đây chạy từ thư mục `factory`.

## 2. Chạy model có sẵn

```bash
python model/chay_thu.py hinh1.jpg hinh2.jpg --ra ket_qua_thu
```

Lệnh in tên vật kèm điểm, và ghi hình đã vẽ viền vào `ket_qua_thu/`. Hình nên có tỉ lệ 16:9. Ngưỡng mặc định là 0,46, chọn trên
tập val; đổi bằng `--nguong`.

Dùng trong chương trình của bạn:

```python
import sys; sys.path.insert(0, "model")
import cv2, onnxruntime as ort
from chay_thu import khoanh

phien = ort.InferenceSession("model/mini.onnx", providers=["CPUExecutionProvider"])
for ten, diem, hop, vien in khoanh(phien, cv2.imread("hinh1.jpg")):
    print(ten, diem, hop)          # vien: các đường viền, toạ độ điểm ảnh của hình gốc
```

**Đầu vào và đầu ra của `mini.onnx`**, nếu bạn tự viết phần chạy:

| Tên | Kích thước | Nghĩa |
|---|---|---|
| `images` | 1 x 3 x 384 x 640 | RGB từ 0 tới 1. Hình thu về 640 x 360, thêm 12 hàng xám (114) ở trên và dưới |
| `vat` | 1 x 10 x 6 | x1, y1, x2, y2, điểm, lớp (0 mount, 1 bút, 2 hộp). Bỏ dòng có điểm dưới ngưỡng |
| `mat_na` | 1 x 10 x 96 x 160 | mặt nạ của từng vật: phóng lên 4 lần, chỗ lớn hơn 0 là vật, cắt theo hộp |

Không cần lọc trùng (NMS).

**Chạy nhanh trên Jetson** bằng TensorRT. Engine chỉ đúng trên máy đã dựng ra nó nên không có trong kho:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=model/mini.onnx --fp16 --saveEngine=model/mini.engine --skipInference
python train/so_engine.py model/mini.onnx model/mini.engine hinh1.jpg      # so engine với ONNX
python train/do_mang.py model/mini.engine                                  # đo thời gian
```

Hai lệnh sau cần PyTorch bản CUDA và gói `tensorrt` của JetPack. Venv không thấy gói đó thì tạo bằng
`python3 -m venv --system-site-packages .venv`.

### Model này tốt tới đâu

| Tập test, model chưa từng thấy | Tìm ra | Báo thừa | Điểm viền dễ (AP50) | Điểm viền chặt (AP50-95) |
|---|---|---|---|---|
| Hình thật, 18 hình | 51/52 vật | 1 | 1,000 | 0,950 |
| Hình giả lập, 200 hình | 286/313 vật | 33 | 0,940 | 0,809 |

- 18 hình thật là quá ít để kết luận chắc, và chúng chụp cùng một góc bàn với hình train.
- Bút là chỗ yếu nhất: điểm viền chặt 0,672 trên hình giả lập.
- Model chỉ biết đúng ba vật này. Chưa có bản nào train mà không dùng hình giả lập, nên chưa đo được riêng hình giả lập giúp bao nhiêu.

## 3. Sinh hình

Thử trước với vài hình:

```bash
sinh_hinh/tao.sh --so 10 3 3 --tien_trinh 2
```

Lần đầu mất thêm khoảng 2 phút để dịch bộ vẽ và dựng sẵn khối. Với đúng số hạt giống, bộ sinh này ra lại y hệt từng byte những hình đã
dùng để train (đã thử 4 hình).

Bộ đầy đủ như lúc train model này (2.500 train, 200 val, 200 test; khoảng 42 phút trên Orin Nano khi máy không chạy việc khác):

```bash
sinh_hinh/tao.sh
```

Đứt giữa chừng thì chạy lại đúng lệnh cũ, nó làm tiếp phần còn thiếu.

| Tuỳ chọn | Việc |
|---|---|
| `--so 2500 200 200` | số hình train, val, test. Tăng số này là thêm hình mới, hình cũ giữ nguyên |
| `--tien_trinh 4` | số tiến trình chạy song song. Ít RAM thì giảm xuống |
| `--ra /đường/dẫn/đầy/đủ` | ghi ra chỗ khác. Mặc định `factory/du_lieu/gia_lap` |

Mỗi hình có số riêng làm hạt giống, nên cùng code thì hình số 7 lần nào cũng là cảnh đó. Muốn một bộ khác hẳn thì xin thêm hình
(tăng `--so`), hoặc sửa hạt giống trong `canh.py`.

Kết quả trong `du_lieu/gia_lap`:

- `images/`, `labels/`, `data.yaml`: hình 640 x 360 và nhãn viền kiểu YOLO-seg. `coco_*.json`: cùng nhãn, kiểu COCO.
- `xem_truoc_1..4.jpg`: **mở mấy hình này trước** để nhìn nhanh hình và viền nhãn.
- `DOC_TRUOC.md`, `thong_ke.json`: số đếm và kết quả kiểm. `sinh_hinh/tam/kiem.log`: dòng cuối phải là `KHÔNG LỖI`.
- `id/`, `meta/`: ảnh số hiệu của từng vật; camera, đèn và thế đặt của từng cảnh.

Những thứ được làm ngẫu nhiên: vị trí và thế nằm của vật (thả rơi bằng MuJoCo), đèn, mặt bàn, đồ lạ, tay người và tay kẹp, camera
lệch nhẹ quanh ba góc đặt thật (trái, phải, trên).

| Muốn đổi | Sửa ở |
|---|---|
| Số vật, đồ lạ, loại bàn, bố cục cảnh | `canh.py` |
| Góc đặt camera | `CAM` trong `canh.py` |
| Đèn / vân mặt bàn / đồ lạ / tay | `den.py` / `van.py` / `do_la.py` / `tay.py` |
| Màu, chất liệu ba vật | `vat_dich.py` |
| Nhiễu, độ nét của máy ảnh | `may_anh.py` |

**Thêm vật mới:** đặt khối vào `khoi/<tên>/khoi.obj` (mm, gốc giữa đáy, Z hướng lên), thêm tên vào `TEN` và viết hàm chất liệu trong
`vat_dich.py`, rồi rà các chỗ đang viết cứng ba lớp trong `canh.py`, `kiem.py`, `train/du_lieu.py` (`TEN`), `train/mang.py` (`lop=3`)
và `train/cham_ky.py`. Số lớp đổi thì phải train từ đầu, `--hoc_tiep_tu` không dùng được.

## 4. Train

Nối bộ hình vừa sinh vào chỗ `train.py` đọc (tạo liên kết, không chép):

```bash
python train/chia_bo.py
```

Tải phần thân đã học sẵn trên ImageNet (RepVGG-A1, giấy phép MIT, 57 MB), một lần:

```bash
curl -L -o train/repvgg_a1.safetensors https://huggingface.co/timm/repvgg_a1.rvgg_in1k/resolve/main/model.safetensors
```

Chạy thử cả vòng với vài hình, mất khoảng một phút:

```bash
python train/train.py --ra ket_qua_thu_train --than train/repvgg_a1.safetensors --it 16 --epochs 1 --batch 4
```

Đổi code mạng hay hàm loss thì chạy `python train/kiem.py train/repvgg_a1.safetensors` để kiểm bằng số trước khi train.

Train thật từ đầu:

```bash
python train/train.py --ra ket_qua_mini --than train/repvgg_a1.safetensors
```

Hoặc bắt đầu từ model có sẵn, hợp khi chỉ thêm hình mới cho ba vật cũ:

```bash
python train/train.py --ra ket_qua_mini --than train/repvgg_a1.safetensors --hoc_tiep_tu model/mini.pt --lr 3e-4 --epochs 20
```

`--lr 3e-4 --epochs 20` là mức gợi ý để bắt đầu, chưa thử.

- Đứt giữa chừng thì chạy lại đúng lệnh cũ, nó học tiếp từ `cuoi.pt`. Muốn làm lại từ đầu thì đổi `--ra`.
- `ket_qua_mini/tot.pt` là bản có điểm cao nhất, `nhat_ky.txt` là nhật ký. Cứ 5 vòng chấm một lần.
- Thời gian một vòng với 3.308 hình: khoảng 166 giây trên Orin Nano, 44 giây trên RTX 3060. Mặc định 56 vòng.
- `--batch 8` dùng khoảng 1,5 GB bộ nhớ GPU. Máy khoẻ thì tăng `--tho` (số tiến trình nạp hình).

**Dùng thêm hình thật.** Model có sẵn học 2.500 hình giả lập cùng 202 hình thật, mỗi hình thật lặp 4 lần. Hình thật **không có trong
kho này**, nên chỉ chạy các lệnh trên thì không ra đúng model đó. Có hình của bạn thì đặt như sau, `train.py` tự học lẫn:

```
du_lieu/that_train/images/*.jpg    du_lieu/that_train/labels/*.txt
du_lieu/that_val/images/*.jpg      du_lieu/that_val/labels/*.txt
du_lieu/that_test/images/*.jpg     du_lieu/that_test/labels/*.txt
```

Hình 16:9, nhãn YOLO-seg cùng tên: mỗi vật một dòng `lớp x1 y1 x2 y2 ...`, toạ độ từ 0 tới 1. Hình không có vật thì để tệp nhãn rỗng.
Tập test đừng lấy hình gần giống hình train.

## 5. Chấm và xuất

```bash
python train/cham_ky.py ket_qua_mini/tot.pt ket_qua_mini/diem.json 0.46
python train/xuat.py ket_qua_mini/tot.pt ket_qua_mini/mini.onnx
python model/chay_thu.py hinh1.jpg --model ket_qua_mini/mini.onnx
```

Lệnh đầu in điểm từng tập và ngưỡng tốt nhất từng lớp (`nguong_tot_f1`). Lấy ngưỡng từ `gia_val`, đừng lấy từ hai tập test.

## Gặp lỗi

| Thấy | Làm |
|---|---|
| `nvcc` không tìm thấy | cài CUDA Toolkit, hoặc thêm thư mục có `nvcc` vào `PATH` |
| `Unsupported gpu architecture` | đặt kiến trúc của card, ví dụ RTX 3060: `NVCC_ARCH=sm_86 sinh_hinh/tao.sh` |
| Sinh hình đứng yên, không báo gì | RAM trống dưới 1 GB thì nó đợi. Tắt bớt chương trình hoặc giảm `--tien_trinh` |
| `NVML ... assert` hoặc `out of memory` lúc train | hết bộ nhớ GPU: tắt chương trình camera, giảm `--batch` |
| `Chưa có hình` | chạy bước 3, rồi `python train/chia_bo.py` |

## Chỗ hình giả lập còn khác thật

Bàn tay trơn như nhựa. Đồ lạ là khối đơn giản. Chữ trên bút và hộp chỉ gần đúng. Vật đang di chuyển không có độ nhoè riêng. Đường
kính bút (10 mm) và kích thước hộp tai nghe chưa đo lại bằng thước.
