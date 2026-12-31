# Factory: mỗi tác vụ một model

Đưa khối 3D của các vật vào, chạy một lệnh, nhận về một model nhỏ khoanh viền đúng các vật đó. Mạng đã thiết kế sẵn cho Jetson Orin
Nano, không phải thiết kế lại, chỉ train.

```bash
python factory.py moi  lap_rap  oc_vit tua_vit      # tạo tác vụ "lap_rap" gồm hai vật
python factory.py chay lap_rap                      # sinh hình -> train -> chấm -> xuất
python factory.py thu  lap_rap  hinh1.jpg           # thử trên hình của bạn
python factory.py xem                               # đang có vật nào, tác vụ nào, tới đâu rồi
```

`chay` đứt giữa chừng thì gọi lại đúng lệnh đó, nó làm tiếp chỗ dở.

## Làm một tác vụ mới

**1. Thêm vật** (vật đã có trong [`vat/`](vat) thì bỏ qua). Mỗi vật một thư mục, tên không dấu cách:

```
vat/tua_vit/
    khoi.obj      khối 3D (.obj, .stl hoặc .ply), tính bằng mm
    vat.json      màu và chất liệu
```

```json
{"mau": "#d9541e", "chat": "nhua"}
```

Vật nhiều màu thì tách mỗi màu một tệp, cùng một hệ toạ độ:

```json
{
  "nang_g": 60,
  "phan": [
    {"tep": "can.obj",  "mau": "#d9541e", "chat": "nhua"},
    {"tep": "than.obj", "mau": "#c8c8cc", "chat": "kim_loai"}
  ]
}
```

| Ghi trong `vat.json` | Nghĩa |
|---|---|
| `mau` | màu `#rrggbb`. Mỗi hình tự lệch đi một ít |
| `chat` | `nhua`, `kim_loai` hoặc `trong` (nhựa trong, kính) |
| `nang_g` | nặng bao nhiêu gam. Không ghi thì tự ước |
| `nham`, `bong`, `lech_mau`, `goc_sac` | chỉnh kỹ hơn, xem `thuong` trong `sinh_hinh/vat_dich.py`. Không cần cũng được |

Nhờ Claude dựng khối thì đưa: file thiết kế nếu có, không thì vài ảnh và **số đo thước** dài, rộng, cao.

**2. Tạo và chạy tác vụ** bằng hai lệnh `moi` và `chay` ở trên. Ước trên Orin Nano với cỡ mặc định, máy không chạy việc khác: sinh
hình khoảng 20 phút, train khoảng 30 phút.

**3. Xem lại trước khi dùng.** Mọi thứ nằm trong `tac_vu/<tên>/`:

| Tệp | Để làm gì |
|---|---|
| `gia_lap/xem_truoc_1.jpg` | nhìn thử hình sinh ra: vật đúng dáng, đúng màu chưa |
| `model/DIEM.md` | điểm của model |
| `model/<tên>.onnx` | model, đã ghi sẵn tên vật và ngưỡng |
| `model/<tên>.engine` | bản chạy nhanh bằng TensorRT, chỉ dùng trên đúng máy đã làm ra nó |
| `model/<tên>.pt` | trọng số, để train tiếp |

Điểm trên hình giả lập không thay được việc thử với camera thật.

## Thêm hình thật (nên có)

Vài chục hình thật giúp model quen với camera thật, và là cách duy nhất để biết nó chạy thật tốt tới đâu. Đặt vào rồi gọi lại `chay`:

```
tac_vu/<tên>/that_train/images/*.jpg     labels/*.txt     để học
tac_vu/<tên>/that_val/images/*.jpg       labels/*.txt     để chọn bản tốt
tac_vu/<tên>/that_test/images/*.jpg      labels/*.txt     để chấm, đừng lấy hình gần giống hình học
```

Hình 16:9. Nhãn kiểu YOLO-seg, mỗi vật một dòng: `số_lớp x1 y1 x2 y2 ...`, toạ độ từ 0 tới 1. Số lớp là thứ tự trong `vat.txt`, đếm
từ 0. Hình không có vật thì tệp nhãn để rỗng. Hình thật nằm ngoài git, không lên GitHub.

## Tuỳ chọn của `chay`

| Tuỳ chọn | Mặc định | Khi nào đổi |
|---|---|---|
| `--so TRAIN VAL TEST` | `1000 100 100` | thêm hình khi điểm chưa đủ. `0 0 0`: chỉ học hình thật, không cần khối 3D |
| `--vong` | `30` | tăng khi điểm ở các vòng cuối vẫn còn lên |
| `--tu_dau` | tắt | học từ thân ImageNet thay vì từ model mini. Nên thêm `--vong 56` |
| `--batch` | `8` | giảm khi hết bộ nhớ GPU |
| `--tien_trinh` | `4` | giảm khi thiếu RAM |

Hình được vẽ có chọn lọc như trong game: vùng có vật vẽ đủ cỡ và đủ tia, nền vẽ nửa cỡ với một nửa số tia. Muốn vẽ kỹ cả hình để đối chiếu
(chậm hơn) thì thêm `VE=ky` trước lệnh: `VE=ky python factory.py chay lap_rap`.

Đổi khối, màu, số hình hay số vòng rồi gọi lại `chay` thì nó tự làm lại phần bị ảnh hưởng. Bản cũ được dời sang thư mục có đuôi `_cu_`,
không bị xoá.

## Cài

Cần Python 3.10 trở lên, GPU NVIDIA và CUDA có `nvcc`.

```bash
python3 -m venv .venv && . .venv/bin/activate
```

Cài PyTorch bản có CUDA **trước**, theo [pytorch.org](https://pytorch.org/get-started/locally/) (Jetson: bản dành cho JetPack; đã dùng
2.8.0), rồi:

```bash
pip install -r requirements.txt
```

Mở cửa sổ mới thì gọi lại `. .venv/bin/activate`. Lần `chay` đầu tiên mất thêm khoảng 2 phút để dịch bộ vẽ và dựng bàn tay.

Chỉ chạy model, không train, thì không cần GPU: `pip install numpy opencv-python-headless onnxruntime` là đủ.

## Dùng model trong chương trình

```python
import sys; sys.path.insert(0, "model")
import cv2, onnxruntime as ort
from chay_thu import khoanh

phien = ort.InferenceSession("tac_vu/lap_rap/model/lap_rap.onnx", providers=["CPUExecutionProvider"])
for ten, diem, hop, vien in khoanh(phien, cv2.imread("hinh1.jpg")):
    print(ten, diem, hop)          # vien: các đường viền, toạ độ điểm ảnh của hình gốc
```

| Tên trong ONNX | Kích thước | Nghĩa |
|---|---|---|
| `images` | 1 x 3 x 384 x 640 | RGB từ 0 tới 1. Hình thu về 640 x 360, thêm 12 hàng xám (114) ở trên và dưới |
| `vat` | 1 x 10 x 6 | x1, y1, x2, y2, điểm, lớp. Bỏ dòng dưới ngưỡng. Tối đa 10 vật một hình |
| `mat_na` | 1 x 10 x 96 x 160 | mặt nạ: phóng lên 4 lần, chỗ lớn hơn 0 là vật, cắt theo hộp |

Không cần lọc trùng (NMS). Với engine: `python train/so_engine.py m.onnx m.engine hinh.jpg` để so với ONNX, `python train/do_mang.py
m.engine` để đo thời gian.

## Mạng mini

Hình đi qua thân RepVGG-A1 (học sẵn ImageNet, giấy phép MIT), cổ ghép ba mức 1/32, 1/16, 1/8 bằng phép cộng, rồi mỗi ô 1/8 cho ra điểm
từng vật, bốn cạnh hộp và 32 hệ số; mặt nạ là tổng 32 tấm chung nhân hệ số đó. Lúc chạy chỉ còn lớp 3x3 thường và ReLU, loại lớp hợp
với GPU của Orin nhất. 10,9 triệu tham số, khoảng 3,7 ms một hình bằng TensorRT FP16 khi GPU chạy 918 MHz. Lý do từng lựa chọn ghi ngay
trong [`train/mang.py`](train/mang.py).

Số vật và tên vật lấy từ `vat.txt`, không phải sửa code. Model mới bắt đầu từ [`model/mini.pt`](model): vật trùng tên thì dùng lại phần
đã học, vật mới thì học thêm.

**Model có sẵn** (`model/mini.onnx`, ba vật `camera_mount`, `but`, `hop_tai_nghe`):

| Tập test | Tìm ra | Báo thừa | Điểm viền AP50 | AP50-95 |
|---|---|---|---|---|
| 18 hình thật | 51/52 vật | 1 | 1,000 | 0,950 |
| 200 hình giả lập | 286/313 vật | 33 | 0,940 | 0,809 |

Nó học 2.500 hình giả lập và 202 hình thật, 56 vòng, từ thân ImageNet. Hình thật không có trong kho, nên chạy lại tác vụ `mini` không ra
đúng model này. 18 hình thật cũng quá ít để kết luận chắc.

## Giới hạn cần biết

- **Góc camera** đang theo bàn làm việc gốc: hai camera thấp trái, phải và một camera trên cao, cách vật khoảng 20 tới 50 cm. Camera của
  bạn đặt khác nhiều thì sửa `CAM` ở đầu `sinh_hinh/canh.py` rồi gọi lại `chay`.
- **Vật mới chỉ có màu trơn từng phần**, chưa có chữ hay hoa văn in. Cạnh dài nhất từ 8 tới 400 mm.
- **Vật lõm** (cốc, khay) hiện đúng hình nhưng vật khác không rơi vào lòng nó được.
- Mỗi hình có tối đa ba vật cần nhận. Vật mềm, dây, vải thì chưa làm được.
- Khối sai kích thước thì model có thể vẫn nhận ra vật, nhưng điểm gắp tính trên khối đó sẽ sai.

## Gặp lỗi

| Thấy | Làm |
|---|---|
| `khối phải tính bằng mm` | khối đang ở mét, cm hoặc inch: xuất lại bằng mm |
| `nvcc` không tìm thấy | cài CUDA Toolkit, hoặc thêm thư mục có `nvcc` vào `PATH` |
| `Unsupported gpu architecture` | ghi rõ đời card, ví dụ RTX 3060: `NVCC_ARCH=sm_86 python factory.py chay ...` |
| Sinh hình đứng yên | RAM trống dưới 1 GB thì nó đợi. Tắt bớt chương trình hoặc giảm `--tien_trinh` |
| `NVML ... assert`, `out of memory` | tắt chương trình camera, giảm `--batch` |
| `không dựng được cảnh` | vật quá to so với góc nhìn, hoặc khối bị lỗi: mở khối ra xem lại |

## Trong thư mục

`factory.py` gọi lần lượt: `sinh_hinh/tao.py` và `kiem.py` (sinh và kiểm hình), `train/chia_bo.py`, `train/train.py`, `train/dong_goi.py`
(chấm, xuất). Từng bước đều chạy riêng được, cách dùng ghi ở đầu mỗi tệp.
