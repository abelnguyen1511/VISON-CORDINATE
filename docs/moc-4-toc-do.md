# Cột mốc 4: nhanh và nhẹ trên Jetson

Ngày 24/12/2026, thẻ git `moc-4-toc-do`. Quay lại đúng bản này: `git checkout moc-4-toc-do`.

Máy đo: Jetson Orin Nano Super 8 GB, chế độ 25W, 6 nhân Cortex-A78AE ở 1,34 GHz. Lúc đo, chương trình 2D cũ vẫn đang chạy và chiếm
khoảng 1,4 nhân, nên các số dưới đây là số lúc dùng chung máy chứ không phải lúc máy rảnh.

## Kết quả

**So với chương trình 2D cũ**, cùng máy, cùng camera:

| | Cột mốc 1 (Python) | Bản này (Rust) |
|---|---|---|
| Biết gì về vật | chỗ đứng X, Y | chỗ đứng, hướng, hình 3D, vận tốc, sai số |
| Nhịp | 15 hình/giây | **30 hình/giây** |
| CPU lúc mọi thứ nằm yên | 128 tới 145% một nhân | **khoảng 60% một nhân** |
| CPU lúc luôn có tay đẩy vật | như trên | khoảng 140% một nhân |
| RAM | 386 tới 450 MB | 340 tới 390 MB |
| Khử méo một khung | 4,9 ms | **1,9 ms** (hình to hơn) |
| Tách vật một khung | 41 ms | **11 ms** |
| Tìm lưới từ đầu | 2300 ms | **190 ms** |
| Đo lại lưới cho khớp | 19 ms | **2 ms** |
| Nén một ảnh cho trang web | 11,9 ms | **3,2 ms** |

Hai số CPU của bản này đo bằng phim hình thô 1640 x 1232 còn méo ống kính, 30 khung/giây (52% và 132%), rồi cộng 8% cho khâu đưa
ảnh camera về RAM. Phân nửa số lúc nằm yên là khử méo; hình đã khử méo sẵn, như khi chạy `--xem-ke`, thì chỉ còn 23%.

**So với bản Rust trước đợt tối ưu này.** Trễ từ lúc có khung hình tới lúc có kết quả, giữa / 95% (ms), và số khung kịp xử lý:

| Phim | Trước | Sau | Khung kịp xử lý |
|---|---|---|---|
| Vật nằm yên (`yen`) | 2 / 41 | 2 / 15 | 149/150 |
| Vật tự chạy liên tục (`tu_do`) | 54 / 86 | **23 / 34** | 170 → **208**/210 |
| Vụt nhanh (`nhanh`) | 26 / 61 | **12 / 24** | 178/180 |
| Ngón tay đẩy (`day`) | 33 / 69 | **18 / 30** | 252/255 |
| Đèn tối (`day_toi`) | 35 / 71 | **17 / 27** | 251/255 |
| Tay kẹp nhấc lên (`nhac`) | 46 / 69 | **19 / 27** | 222 → **239**/240 |
| Tay che (`che`) | 34 / 59 | **16 / 25** | 239/240 |
| Đặt, lấy (`dat_lay`) | 24 / 33 | **10 / 18** | 239/240 |
| Tấm gỗ bị dời (`xe_go`) | 2 / 54 | 3 / **23** | 232/240 |
| Hình thô, ngón tay đẩy (`day_tho`) | 38 / 69 | **17 / 28** | 233/255 |

Dựng hình 3D cho một khung hình có 1 tới 3 vật: từ 0,80 xuống **0,24 giây**. Độ chính xác không đổi: mặt nạ, dáng, chỗ đứng chấm
lại trên cả bộ đề đều như cũ (xem cột mốc 2).

Chạy liền 10 phút với tấm gỗ bị xê dịch mỗi 8 giây và một người xem: 17.320 ảnh gửi ra, không ảnh nào hỏng, RAM đứng yên ở 354 MB
từ phút thứ hai, bấm dừng là thoát sạch.

Từng khâu của một khung lúc đang chạy, phim `day`: lọc nhiễu 1,8 ms, tách vật 10,7 ms, theo dõi 5 ms. Khi cần dựng hình thì ở
luồng riêng: đo độ sâu 47 ms, dựng hình 100 tới 300 ms.

## Việc nào chạy ở đâu

| Phần cứng | Việc | Vì sao |
|---|---|---|
| CPU, 6 nhân, NEON | khử méo, tách vật, theo dõi | xong trong vài ms và không phải xếp hàng sau mạng đo độ sâu |
| GPU | chỉ mạng đo độ sâu, vài lần mỗi giây khi có vật cần dựng | việc duy nhất CPU làm không nổi |
| VIC | đổi ảnh camera từ bộ nhớ riêng của nó sang RAM | khối này có sẵn, CPU không phải đọc bộ nhớ kiểu khối |
| NVJPG | nén ảnh cho trang web | đỡ CPU bốn, năm lần; chỉ chạy khi có người xem |

Luồng hình không bao giờ đụng tới ổ đĩa, không chờ GPU, không chờ người đọc. Dựng hình 3D nằm ở luồng riêng, ưu tiên thấp hơn.

## Các cách đã thử

**Khử méo và cắt**, 1640 x 1232 thành 1162 x 700, đều nhịp 30 khung/giây (`thu_nghiem/so_phan_cung.py`):

| Cách | Chờ | Lúc mạng đo độ sâu đang chạy | CPU mỗi khung |
|---|---|---|---|
| OpenCV, 1 luồng | 17,2 ms | | 16,7 ms |
| OpenCV, 6 luồng | 5,7 ms | | 19,5 ms |
| VPI trên CPU | 12,4 ms | | 38,7 ms |
| VPI trên VIC | 14,4 ms | 13,9 ms | 4,1 ms |
| VPI trên GPU (CUDA) | 3,2 ms | **8,1 ms** | 2,9 ms |
| Rust, viết thường | 3,2 ms | | 12,7 ms |
| **Rust, NEON** | **1,9 ms** | **2,0 ms** | 7,6 ms |

GPU đỡ tốn CPU nhất, nhưng khi mạng đo độ sâu đang chạy thì khung hình phải đứng chờ gấp bốn lần. Mà đó đúng là lúc có vật mới,
lúc cần nhanh nhất. Bản NEON nạp bốn hàng, mỗi hàng 16 byte, làm một bảng rồi tra một lệnh cho 8 điểm ảnh; toạ độ nguồn chỉ tính
chính xác ở mỗi 16 điểm, giữa thì nội suy, sai không quá 0,007 điểm ảnh quanh tấm gỗ.

**Nén JPEG** 1162 x 700 cho trang web:

| Cách | Chờ | CPU mỗi ảnh | Cỡ ảnh |
|---|---|---|---|
| OpenCV | 11,7 ms | 14,7 ms | 90 KB |
| libjpeg-turbo, đưa thẳng Y U V | 11,9 ms | 11,5 ms | 89 KB |
| NVJPG qua VIC | 8,9 ms | 4,1 ms | 81 KB |
| **NVJPG, đưa thẳng từ RAM** | **3,2 ms** | **2,3 ms** | 82 KB |

Cả chương trình khi có hai người cùng xem: nén bằng NVJPG thêm 6 % CPU, bằng CPU thêm 26 %. Màu hai cách lệch nhau dưới 0,03 nấc.
Thư viện NVJPG của NVIDIA mang theo một bản libjpeg riêng trùng tên hàm với libjpeg-turbo; nối động cả hai thì chúng gọi lẫn nhau
và cả chương trình tự thoát, nên libjpeg-turbo được nối tĩnh. Máy không có khối NVJPG thì chương trình tự nén bằng CPU.

**Đưa ảnh camera về RAM** (hình giả, không đụng camera thật; số là tuổi của khung hình khi tới tay chương trình):

| Cách | Tuổi khung | CPU mỗi khung |
|---|---|---|
| để ở bộ nhớ NVMM, chưa đọc được | 5,8 ms | mốc so sánh |
| **VIC đổi thẳng sang RAM (đang dùng)** | **10,5 ms** | +2,5 ms |
| VIC đổi sang NVMM hàng thẳng rồi CPU đọc tại chỗ | 12,4 ms | +0,9 ms |
| VIC đổi sang RAM, chỉ cắt phần cần | 11,0 ms | +1,6 ms |

**Mạng đo độ sâu** Depth Anything V2 bản nhỏ, TensorRT, chấm trên 124 cảnh:

| Bản | Mỗi lần | Khối 3D trùng khối thật, trung bình |
|---|---|---|
| 448 x 336, fp16 | 37 ms | 0,772 |
| **518 x 392, fp16** | **40 ms** | **0,784** |
| 518 x 392, fp32 | 61 ms | 0,789 |

**Phần CPU của mỗi khung.** Đo từng khâu trên một luồng, phim `day`:

| Khâu | Trước | Sau | Đổi gì |
|---|---|---|---|
| Kéo đường viền về mép vật | 6,14 ms | 1,99 ms | quy hoạch động viết lại thành vòng lặp không rẽ nhánh |
| Nở, co mặt nạ | 2,15 | 0,44 | mỗi điểm một bit, làm 64 điểm một lúc |
| Dọn mảng vụn, lấp lỗ | 1,88 | 0,40 | làm trên từng đoạn liền, không trên từng điểm |
| Tô nhãn | 1,64 | 0,13 | như trên |
| Tính đặc trưng (màu, sáng, nét) | 1,58 | 0,65 | viết lại để trình dịch dùng NEON |
| Cảnh quanh tấm gỗ | 2,17 | 0,96 | giữ ở nửa độ phân giải |
| Đường kẻ còn hay mất | 1,61 | 1,20 | vòng lặp viết lại như trên |
| Lưới còn đúng chỗ không (phim `tu_do`) | 2,40 | 1,67 | trung vị bằng mạng so sánh bảy số, bỏ qua cạnh bị che |
| Thu nhỏ ảnh, lọc hộp | 2,00 | 0,87 | |
| Tay thò từ ngoài vào | 1,03 | 0,18 | |
| **Cộng mọi khâu, kể cả các khâu nhỏ không ghi ở trên** | **24,6** | **8,9** | |

Bài học: trình dịch chỉ tự dùng NEON khi vòng lặp nằm trong hàm riêng, nhận các lát đã cắt cùng độ dài, hằng số truyền theo giá
trị và không rẽ nhánh. Viết đúng thế thì khỏi phải viết NEON bằng tay, trừ khử méo.

Đã thử mà không dùng: chỉnh bộ cấp phát bộ nhớ để bớt lỗi trang (không nhanh hơn đo được), ảnh vào mạng to hơn (chậm hơn mà kém
hơn, xem cột mốc 2), khử méo bằng PVA (VPI không có phép này trên PVA).

## Muốn nhanh hơn nữa

- **Đổi chế độ điện**: `sudo nvpmodel -m 2` nâng trần CPU từ 1,34 lên 1,73 GHz, tức khoảng 1,3 lần. Chưa đo vì cần quyền quản trị
  và nó ảnh hưởng tới các chương trình khác.
- Tắt chương trình 2D cũ khi đã chuyển hẳn sang bản này: lấy lại khoảng 1,4 nhân CPU.

## Ổ đĩa của máy này có lúc đứng

Từ tối 23 tới sáng 24/12, nhật ký hệ thống có 13 lần báo `nvme0: I/O timeout, completion polled`. Ổ đã đọc ghi xong nhưng tín hiệu
báo xong bị lạc, hệ điều hành chờ hết hạn 30 giây mới tự kiểm lại rồi chạy tiếp. Dữ liệu không mất, nhưng chương trình nào đang
đợi ổ đĩa thì đứng im suốt lúc đó. `tam-go` không bị kéo theo vì luồng hình không đụng tới ổ đĩa.

Không phải ổ hỏng. Đây là lỗi đã biết của dòng Orin, nhiều hãng ổ khác nhau cùng bị; ngày 30/11/2026 NVIDIA nói [vẫn đang theo
dõi, chưa có bản sửa](https://forums.developer.nvidia.com/t/nvme-timeout-completion-polled/380388). Tắt chế độ tiết kiệm điện của
ổ thì người khác đã thử, không khỏi. Có thể hạ hạn chờ để mỗi lần chỉ đứng khoảng 5 giây (chưa thử trên máy này vì cần quyền quản
trị; khởi động lại là phải gõ lại):

```bash
echo 5000 | sudo tee /sys/block/nvme0n1/queue/io_timeout
```

## Làm lại các số này

```bash
python3 thu_nghiem/so_phan_cung.py             # khử méo, nén JPEG: CPU, GPU, VIC, NVJPG
python3 thu_nghiem/tinh_do_sau.py <engine> tam/sau_moi && python3 thu_nghiem/so_sanh.py tam/sau_moi C tu_tach
python3 thu_nghiem/so_luoi_meo.py              # tìm lưới: Rust so với Python
```

Thời gian từng khâu lúc đang chạy có ở mục `khau_ms` của `/api/trang_thai`.
