# Lộ trình

Đích: một AI điều khiển vật lý nhìn được tấm gỗ này như nhìn cảnh trong bộ mô phỏng nó đã học: có những vật nào, ở đâu, hình gì,
đang chạy ra sao, đủ đúng và đủ nhanh để ra lệnh cho robot.

Xem bằng hình: [bao_cao/bao_cao.html](bao_cao/bao_cao.html).

| Cột mốc | Thẻ git | Làm được gì |
|---|---|---|
| [1. Toạ độ 2 chiều](docs/moc-1-toa-do-2d.md) | `moc-1-toa-do-2d` | Chỗ đứng X, Y của vật, 15 hình/giây. Vật cao thì Y lệch tới vài ô |
| [2. Mặt nạ 3D](docs/moc-2-mat-na-3d.md) | `moc-2-mat-na-3d` | Khối đặc của từng vật từ một camera: trùng khối thật 92%, lệch tâm 0,6 mm |
| [3. Input chuẩn cho AI](docs/moc-3-input-cho-ai.md) | `moc-3-input-cho-ai` | Theo vật ở 30 hình/giây, đưa cho AI theo hồ sơ. Vòng kín với bộ điều khiển viết tay: 98/100 đích. **Chưa thử với AI thật** |
| [4. Nhanh và nhẹ](docs/moc-4-toc-do.md) | `moc-4-toc-do` | Phần CPU mỗi khung giảm từ 24,6 xuống 8,9 ms; trễ giữa 2 tới 23 ms |
| 5. Bản hoàn chỉnh | `moc-5-hoan-chinh` | Mọi bài chấm chạy lại trên cùng một bản, xem mục 5 bên dưới |

## Mỗi cột mốc đã thử những gì, chọn gì

### 1. Toạ độ 2 chiều

- **Chọn:** tự tìm lưới 26 x 19 ô, khoanh chỗ khác màu gỗ, chiếu chân vật xuống mặt gỗ.
- **Không dùng:** ảnh chụp trước của mặt gỗ (đổi đèn là phải chụp lại), camera thứ hai (một cái đã đủ).
- **Còn thiếu lúc đó:** không biết chiều cao nên Y lệch; vật cùng màu gỗ thì không thấy. Cả hai đã xử lý ở các cột mốc sau.

### 2. Mặt nạ 3D

Thử 14 cách dựng khối, 8 cấu hình mạng đo độ sâu, 4 cách tách vật, 6 bộ góc nhìn. Bảng đầy đủ:
[docs/moc-2-mat-na-3d.md](docs/moc-2-mat-na-3d.md).

- **Chọn:** khớp vật vào 10 dáng khối cơ bản (hộp, trụ, cầu…) theo bóng, độ cao và nếp gấp; không khớp thì ghép vài khối.
- **Bỏ:** lấy thẳng độ cao của mạng (0,41 so với 0,92), khoét khối từ nhiều góc (tám góc còn thua khớp khối từ một góc), ảnh vào
  mạng to hơn.

### 3. Input chuẩn cho AI

Thử 8 bộ lọc vận tốc, 2 đường truyền, 7 điều kiện ánh sáng và màu vật trong vòng kín. Bảng đầy đủ:
[docs/moc-3-input-cho-ai.md](docs/moc-3-input-cho-ai.md).

- **Chọn:** hồ sơ JSON cho từng loại AI, bộ nhớ chung trong RAM, bộ lọc alpha-beta, bù trễ theo vận tốc, máy tự khai sai số.
- **Bỏ:** Kalman có gia tốc (dự đoán xa thì rung), đường thẳng qua 0,22 giây (vật dừng rồi còn báo lố cả centimet), chỉ dùng HTTP
  (chậm gấp năm lần đọc RAM).

### 4. Tốc độ và phần cứng

Thử 7 cách khử méo, 4 cách nén ảnh, 4 đường lấy ảnh camera, 3 bản mạng đo độ sâu. Bảng đầy đủ:
[docs/moc-4-toc-do.md](docs/moc-4-toc-do.md).

- **Chọn:** vòng lặp từng khung trên CPU bằng Rust và NEON, GPU để riêng cho mạng đo độ sâu, khối NVJPG nén ảnh cho trang web.
- **Bỏ:** khử méo bằng GPU (đứng chờ gấp bốn lần đúng lúc mạng đang chạy), bằng VIC (chậm gấp bảy), mạng nhỏ hơn (nhanh hơn có 3
  ms mà kém hơn).

### 5. Bản hoàn chỉnh

Ngày 24/12/2026, thẻ git `moc-5-hoan-chinh`. Mọi số dưới đây đo bằng cùng một bản, chạy liền một mạch trên Jetson:

| Bài chấm | Kết quả |
|---|---|
| Tách vật, 124 cảnh, hai kiểu đèn | mặt nạ trùng 98%, nhóm xấu nhất 94%; 0 vật ma (cột mốc 1: 690) |
| Vật cùng màu gỗ, 6 mức sáng | mặt nạ trùng 86 tới 94% |
| Dựng hình 3D, 164 vật | khối trùng 92%, lệch tâm 0,6 mm, lệch cao 1 mm; báo thừa 4 vật |
| Riêng các dáng lạ | tai nghe 38%, mạch điện mỏng 29%, cốc 56 tới 66%, khối chữ L 68%; chỗ đứng vẫn chỉ lệch 1 tới 3,5 mm |
| Trên tấm gỗ thật, xem ké camera 2 phút | thấy đủ hai tai nghe sau 0,9 giây, rồi 1.732 khung liền số không đổi một chữ số nào; cùng lúc đó bản 2D bỏ sót một cái, cái kia báo xa hơn thật 3 tới 4 ô |
| Hộp và trụ đặt thẳng hàng, dễ nhầm nhất | đúng dáng 76/80 hộp, 40/40 trụ nằm |
| 40 lần chụp vật thật nằm yên | lần nào cũng đúng 2 vật, đúng dáng |
| 11 phim có vật chạy, bị che, bị nhấc, tấm gỗ bị dời | không mất vật nào, lệch giữa 0,1 tới 5,4 mm; bị che hẳn thì tới 21 mm và máy tự báo |
| Vòng kín trong 8 điều kiện: bù trễ hay không, 5 kiểu bóng đổ, hộp màu gỗ | 98/100 đích; hai đích hỏng đều ở kiểu bóng đậm nhất |
| Chạy liền 10 phút, tấm gỗ bị xê dịch mỗi 8 giây | 17.320 ảnh gửi ra không ảnh nào hỏng, RAM đứng yên ở 354 MB |
| Cảnh xuất sang MuJoCo | nạp được 11 dáng, không vật nào lún hay nảy; sau 2 giây xê dịch dưới 0,11 mm |
| Bài kiểm tra tự động | 56 bài, đạt hết |

## Việc tiếp theo

| Việc | Cần gì từ bạn |
|---|---|
| **Gắn AI thật.** Thay hàm `dieu_khien` trong `thu_nghiem/vong_kin.py` bằng AI, chạy vòng kín trong mô phỏng trước, rồi mới tới robot | AI train ở đâu, nhìn những số nào theo thứ tự nào, chạy bao nhiêu lần mỗi giây |
| **Chuyển hẳn sang bản mới.** Chưa mở thẳng camera CSI bằng bản Rust, vì camera đang do chương trình 2D giữ; mới thử bằng xem ké, phim ghi thô và camera giả | tắt `toa_do.py` rồi chạy `rust/target/release/tam-go` |
| **Đo vật thật.** Sai số ở trên lấy từ vật ảo ghép lên ảnh thật; vật thật chưa có thước chuẩn để chấm | vài vật đã đo cỡ bằng thước kẹp, đặt ở vài ô biết trước |
| **Train mạng đo độ cao riêng cho tấm gỗ** (trên Vast, bằng bộ mô phỏng có sẵn) để dựng đúng hơn lúc chân vật bị che và với dáng lạ | đồng ý thuê máy |
| **Gộp hai vật chồng một chỗ.** Dưới bóng rất đậm, máy có lúc giữ hộp cũ là "đang bị che" và dựng thêm một vật mới ngay tại đó | không cần gì |
| Xoay tấm gỗ 90° một lần sau khi đặt vật: khối trùng khối thật từ 0,85 lên 0,92 trung bình, không cần thêm camera | tay, hoặc một bàn xoay |
