# Hệ thống định vị vật bằng hai camera

Một camera nhìn ngang và một camera nhìn từ trên xuống nền lưới có một tường lưới. Hệ thống cho biết vị trí, hướng và điểm gắp của ba vật đã biết khối:
giá camera, bút, hộp tai nghe. Trang xem ở cổng 8091; phần mềm tay máy đọc số ở `/khoi.json`, muốn có số mới là nhận ngay thì nghe `/gap`.

## Chạy

Cần một lần: `cd rust && cargo build --release --bin dinh-vi` (chừng 5 phút; giấy kẻ tay thì thêm `--bin vien`), và tệp mạng `mini_khoanh.engine` chép vào `du_lieu/mang/`
(tệp này chỉ chạy trên máy đã dựng ra nó nên không nằm trong git; để chỗ khác thì đặt `MANG=<thư mục>`).

| Muốn | Lệnh |
|---|---|
| Đọc thẳng hai camera thật | `./chay.sh` |
| Hai camera mô phỏng | `./chay.sh --mo-phong` rồi mở cổng 8090 để dời vật |
| Camera thật, hai tờ lưới kẻ tay đã đo sẵn | `./chay.sh --ke-tay <thư mục>` |
| Tắt | `./dung.sh` |

Lần đầu máy tự cân chỉnh, chừng nửa phút, không cần báo camera đứng ở đâu. Camera bị chạm thì tự cân chỉnh lại.
Chọn camera khác: `--ngang csi:1`, `--tren usb:/dev/video2`. Mỗi camera chỉ một chương trình dùng được, nên tắt chương trình đang giữ camera trước.

## Nền và tường

In `luoi_in/` đúng tỉ lệ 100 % (A1 phủ kín tầm nhìn, A3 và A4 dùng thử được): trang 1 trải bàn, trang 2 dựng làm tường.

- Ô 10 mm, mọi đường kẻ nằm ở bội số của 10 mm. Chân tường nằm đúng trên đường kẻ y = 150.
- Một nét đậm chạy suốt nền lẫn tường là x = 0. Lưới ô nào cũng giống ô nào, nên nhờ nét này và chân tường mà máy biết gốc toạ độ ở đâu.
- x sang phải, y về phía tường, z lên trên. Camera ngang chúc không quá 40°, camera trên chúc từ 50° trở lên.

## Bên trong

`dinh-vi` (Rust, `rust/src/vi_tri/`) làm trọn: đọc hai camera, khoanh vật bằng mạng mini, khớp khối ra vị trí 3D, chọn chỗ gắp, phục vụ trang xem.
`he_thong/chay.py` mở nó, trông chừng, và gọi `can_chinh.py` khi cần cân chỉnh. Phần Python còn lại chỉ dùng cho giấy kẻ tay.

Cảnh đứng yên thì gần như không tốn máy, nhờ cách làm của game:

- Hệ thống so hình thô của từng khung với khung trước. Không có gì đổi thì không giải nén, không chạy mạng, một hai giây mới đo lại một vật cho chắc.
- Cảnh mô phỏng chỉ vẽ lại vùng quanh vật vừa dời, chỉ nén lại phần hình đó. Đang kéo vật thì vẽ nháp, thả ra mới vẽ nét.
- Không ai mở trang xem thì không làm hình cho trang xem.

Đổi khối hay chỗ gắp (`khoi_6.json`, `khoi_nhe.json`) thì chạy `tao_hang_so.py` rồi dựng lại `dinh-vi`.

## Mô phỏng, và vì sao không gian lận được

`mo_phong/` vẽ cảnh rồi gửi ra đúng hai luồng hình như camera thật: NV12 1640 x 1232 và MJPG 1280 x 720, 30 hình mỗi giây.
Camera thật và camera mô phỏng đi chung một đường vào hệ thống, chỉ khác nguồn. Mỗi lần dựng cảnh (`python3 mo_phong/nuong.py`),
hai camera lệch ngẫu nhiên một chút, số thật cất trong `mo_phong/san/` và không báo cho ai.

Khi chạy mô phỏng, hệ thống nằm trong hộp kín (bubblewrap): không có mạng ra ngoài, không thấy tệp của cảnh, chỉ thấy hai sợi dây camera.
`kiem_tra/hop.py --nhin` nhìn quanh trong hộp, `kiem_tra/gian_lan.py` thử lừa hệ thống (tẩy hình, đứng hình, hình trắng), `kiem_tra/cham.py` chấm sai số.

## Đã thử tới đâu

Trên mô phỏng, 30 bố cục ngẫu nhiên, máy đang chạy thêm nhiều chương trình khác:

| Vật | Lệch ngang giữa / lớn nhất | Điểm gắp trúng |
|---|---|---|
| Giá camera | 0,15 / 0,37 mm | 24/24 |
| Bút | 0,15 / 1,1 mm, trừ một lần ngược đầu | 23/23 |
| Hộp tai nghe | 0,25 / 2,5 mm | 29/29 |

- Vật cả hai camera nhìn rõ: 61/66 lần có số. Vừa đặt xuống thì chừng 2 giây là có số, lâu nhất 6,6 giây.
- Vật bị che hay thò ra ngoài hình thì báo rõ lý do và chưa cho gắp.
- Cả hai camera bị xê dịch cùng lúc (3 tới 5 mm, chừng 1 độ): chưa tới 1 giây là ngưng cho gắp, tự định vị lại, chừng 20 giây sau lại gắp được.
- Tốn máy (Jetson Orin Nano, tính theo một nhân CPU, gồm cả cảnh mô phỏng): đứng yên 18 %, dời vật liên tục 72 %; RAM chừng 350 MB.

Còn yếu: bút bị nhận ngược đầu 1 trong 23 lần (điểm gắp ở giữa thân nên vẫn trúng); hộp tai nghe có lúc bị nhận nhầm tư thế, lệch tới 2,5 mm.

Chưa thử: mở camera thật bằng bản này, vật kê cao hay nằm nghiêng. Chế độ giấy kẻ tay mới thử mở lên và tắt đi, chưa đo với tờ giấy thật.
