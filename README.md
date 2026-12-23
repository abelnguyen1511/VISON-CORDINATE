# Toạ độ vật trên tấm gỗ có lưới

Đặt vật lên tấm gỗ, máy cho biết toạ độ (X, Y) của vật. Dùng một camera (mặc định cam 1) đặt cố định.

```bash
python3 toa_do.py            # xem ở http://<ip-jetson>:8092, dừng bằng Ctrl+C
python3 toa_do.py --cam 0    # dùng cam 0
```

Mỗi lúc chỉ một chương trình dùng được camera: tắt máy đo khoảng cách (cổng 8090) trước.

## Hệ trục

Gốc (0; 0) ở góc lưới dưới bên trái của hình, X sang phải, Y ra xa camera. 1 ô = 1 cm (lưới 26 x 19 ô). Thước in trên tấm gỗ
có vạch 0 lệch 0,7 ô so với góc lưới nên số trên thước không trùng với toạ độ.

## Dùng

- Không cần chụp trước tấm gỗ lúc trống. Đổi đèn cũng không sao.
- Dời tấm gỗ hay camera thì máy tự tìm lại lưới; muốn làm ngay thì bấm **Tìm lại lưới**.
- Bấm vào hình để đọc toạ độ một điểm bất kỳ trên mặt gỗ.
- Chương trình khác lấy số ở `/api/trang_thai` (JSON, mục `vat`: `so`, `x`, `y`, `rong`, đơn vị ô).

## Giới hạn

Toạ độ là tâm chỗ vật đứng trên mặt gỗ. Camera nhìn xiên nên phần chân khuất phía sau vật phải suy ra từ hình dáng: X lệch dưới
0,3 ô, còn Y thường lệch 0,1 tới 1,1 ô và có lúc lệch vài ô. Số đo đầy đủ ở [docs/moc-1-toa-do-2d.md](docs/moc-1-toa-do-2d.md).

- Vật nhỏ hơn khoảng 5 mm, hoặc cùng màu với gỗ, thì có thể không thấy.
- Hai vật chạm nhau hoặc che nhau thì bị tính là một.
- Vật (hay tay) thò từ ngoài vào mép tấm gỗ thì không tính.

## Các tệp

| Tệp | Việc |
|---|---|
| `toa_do.py`, `trang.html` | chương trình chính, trang web |
| `luoi.py` | tìm lưới, gắn hệ trục |
| `vat.py` | tìm vật, tính chỗ vật đứng |
| `cam.py` | đọc camera, khử méo |
| `gia_lap.py`, `kiem_tra.py` | vật ảo để thử không cần camera |
| `du_lieu/` | thông số camera, ảnh tấm gỗ trống, vị trí lưới |
