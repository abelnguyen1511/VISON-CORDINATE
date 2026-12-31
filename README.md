# Vật 3D trên tấm gỗ có lưới

Một camera nhìn xiên xuống tấm gỗ kẻ ô. Đặt vật lên, máy cho biết vị trí, hướng, hình 3D của từng vật ở 30 hình/giây, và đưa chúng
cho AI điều khiển dưới dạng input đã chuẩn hoá. Chạy trọn trên một con Jetson Orin Nano 8 GB.

| Muốn | Xem |
|---|---|
| Biết đã làm tới đâu, chọn cách nào, vì sao | [LO_TRINH.md](LO_TRINH.md) |
| Nối AI của mình vào | [docs/moc-3-input-cho-ai.md](docs/moc-3-input-cho-ai.md) |
| Định vị vật bằng hai camera, thật hoặc mô phỏng | [he_thong/README.md](he_thong/README.md) |

## Chạy

Dựng một lần (khoảng 2 phút):

```bash
cd rust && cargo build --release && cd ..
```

Chạy, rồi mở `http://<ip-jetson>:8093`. Dừng bằng Ctrl+C:

```bash
rust/target/release/tam-go
```

Camera chỉ một chương trình dùng được mỗi lúc. Đang chạy `toa_do.py` thì tắt nó trước, hoặc để nguyên và xem ké hình của nó:

```bash
rust/target/release/tam-go --xem-ke
```

Đổi cách chuẩn hoá input cho AI, camera khác, cổng khác, phát lại đoạn đã ghi: `rust/target/release/tam-go --tro-giup`.

## Đọc số từ chương trình khác

```python
from quan_sat import QuanSat

qs = QuanSat()              # cùng máy, đọc thẳng từ RAM. Máy khác: QuanSat("http://<ip-jetson>:8093")
o = qs.cho()                # đợi số mới nhất
if o.dung_duoc:             # thấy lưới, tấm gỗ đứng yên
    print(o.vi_tri[o.mat_na > 0], o.van_toc[o.mat_na > 0])
```

`quan_sat.py` chỉ cần numpy, chép sang máy khác là dùng được. Không dùng Python thì đọc JSON ở `/api/quan_sat`.

## Hệ trục

Trên trang web: gốc (0; 0) ở góc lưới dưới bên trái của hình, X sang phải, Y ra xa camera, Z đi lên. 1 ô = 1 cm, lưới 19 x 26 ô.
Thước in trên tấm gỗ có vạch 0 lệch 0,7 ô so với góc lưới nên số trên thước không trùng với toạ độ.

Số đưa cho AI thì theo hồ sơ; hồ sơ mặc định lấy gốc ở giữa tấm gỗ, đơn vị mét.

## Lúc dùng

- Đặt vật lên là máy tự nhận, không phải khai báo trước. Vật nằm yên khoảng nửa giây thì hiện.
- Dời tấm gỗ thì máy tự tìm lại lưới trong chưa tới nửa giây sau khi gỗ nằm yên.
- Đổi đèn không sao, bóng đổ thường không thành vật. Riêng bóng rất đậm và sắc cạnh, như dưới một ngọn đèn trong phòng tối, có lúc
  làm vật bị nhận thành vật mới.
- Mặt gỗ bị bẩn hay xước thêm làm máy báo nhầm: cất hết đồ, bấm **Chụp gỗ trống**.
- Máy chạy ở chế độ 25W thì CPU bị giới hạn ở 1,34 trên 1,73 GHz. Cần nhanh hơn nữa thì đổi sang chế độ mạnh nhất (nóng hơn, ăn
  điện hơn):

```bash
sudo nvpmodel -m 2
```

## Cần có

- JetPack 6 (TensorRT 10.3, CUDA 12.6, GStreamer), Rust, gói `libjpeg-turbo8-dev`.
- `du_lieu/cam.json`: thông số của camera. Đổi camera hay ống kính thì phải đo lại.
- `du_lieu/mang/do_sau.engine`: mạng đo độ sâu. Tệp này chỉ chạy đúng trên máy đã dựng ra nó nên không nằm trong git. Thiếu nó thì
  chương trình vẫn chạy, dựng hình kém chính xác hơn. Dựng lại ở dự án `aiv2` (khoảng 8 phút), từ trọng số
  [Depth-Anything-V2-Metric-Indoor-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf):

```bash
cd ~/PROJECT/aiv2 && python3 -m da2.trt_build --width 518 --height 392 --out ~/PROJECT/Visual-embedding/toa_do_tam_go/du_lieu/mang/do_sau.engine
```

## Các tệp

| Tệp | Việc |
|---|---|
| `rust/src/may.rs`, `main.rs` | chương trình chính: luồng hình, luồng dựng 3D, dòng lệnh |
| `rust/src/cam.rs`, `meo.rs` | lấy hình, khử méo |
| `rust/src/luoi.rs`, `canh.rs`, `quanh_go.rs` | tìm lưới, hệ trục, cảnh quanh tấm gỗ |
| `rust/src/tach.rs`, `mat_na.rs`, `anh.rs` | tách vật khỏi gỗ |
| `rust/src/khop.rs`, `ghep.rs`, `nep.rs`, `do_sau.rs`, `mang.rs`, `hinh_vat.rs` | dựng hình 3D |
| `rust/src/theo.rs` | theo dõi vật từ khung này sang khung kia |
| `rust/src/quan_sat.rs`, `chia_se.rs`, `phat.rs`, `mjcf.rs` | lập input cho AI, đưa ra RAM và mạng, xuất cảnh MuJoCo |
| `quan_sat.py`, `ho_so/` | thư viện đọc input, các hồ sơ chuẩn hoá |
| `thu_nghiem/` | bộ mô phỏng, các bài chấm, các cách đã thử |
| `docs/` | kết quả từng cột mốc |
| `cam.py`, `luoi.py`, `vat.py` | phần Python mà các bài trong `thu_nghiem/` dùng lại |

Kiểm tra sau khi sửa mã:

```bash
cd rust && cargo test --release
```

## Kho này không kèm ảnh

Thiếu `du_lieu/go_trong.png` (ảnh mặt gỗ trống) thì `tam-go` không chạy. Chép tệp đó từ máy Jetson vào `du_lieu/`, đi cùng
`du_lieu/go_trong.json`. Engine TensorRT của mạng đo độ sâu cũng phải dựng riêng trên từng máy.
