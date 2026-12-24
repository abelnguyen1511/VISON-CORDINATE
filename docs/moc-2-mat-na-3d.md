# Cột mốc 2: mặt nạ 3D của vật từ tấm gỗ có lưới

Ngày 23/12/2026, thẻ git `moc-2-mat-na-3d`. Quay lại đúng bản này: `git checkout moc-2-mat-na-3d`.

Từ một camera nhìn xiên xuống tấm gỗ, máy dựng ra khối đặc của từng vật: chỗ nào trong không gian phía trên lưới là vật, chỗ nào
trống. Đơn vị vẫn là ô (1 ô = 1 cm): X sang phải, Y ra xa, Z đi lên khỏi mặt gỗ.

![Khung dây máy dựng, vẽ đè lên vật ảo](anh/moc2_vat_ao.jpg)

![Hai tai nghe thật: ảnh gốc và khung dây máy dựng](anh/moc2_vat_that.jpg)

## Kết quả

Trên 124 cảnh vật ảo đặt lên ảnh chụp thật của tấm gỗ (21 loại vật, 164 vật không bị che), từ ảnh vào tới khối ra, không ai chỉ
tay:

| | Giữa | Nhóm 20% xấu nhất |
|---|---|---|
| Khối trùng khối thật (IoU 3D) | 0,92 | dưới 0,62 |
| Chân vật trùng chân thật (IoU đáy) | 0,95 | dưới 0,83 |
| Lệch tâm | 0,6 mm | trên 2,1 mm |
| Lệch chiều cao | 1 mm | trên 1 mm |
| Bề mặt lệch | 0,4 mm | trên 1,0 mm |

Không sót vật nào trong 164 vật này; trên cả bộ đề báo thừa 4 vật. So với cột mốc 1 (kéo mặt nạ 2D lên một chiều cao): IoU 3D từ
0,47 lên 0,92.

Vật thật không có số đo chuẩn để chấm. Trên 5 cảnh thật thử được, cả hai tai nghe lần nào cũng thấy; tai nghe sau dựng thành hộp
cỡ 1,9 x 1,9 x 0,9 cm, tai nghe trước thành trụ nằm dài 1,5 tới 1,8 cm, bán kính 0,7 cm, xê dịch giữa các cảnh dưới 0,3 cm.

## Cách làm

1. **Tách vật khỏi gỗ** (`rust/src/tach.rs`): so ảnh với ảnh tấm gỗ trống đã nắn về đúng góc nhìn. Dùng 4 dấu hiệu: lệch màu, ngả
   đỏ, sáng tối so với chung quanh, mất nét kẻ. Mép vật được kéo về đúng chỗ đổi màu, tới phần lẻ của pixel.
2. **Ước lượng độ cao** (`cpp/mang.cpp`, `do_sau.rs`): mạng Depth Anything V2 bản mét, cỡ 518 x 392, chạy TensorRT. Mạng hay sai
   theo một hệ số chung nên phải chỉnh cho mặt gỗ nằm đúng Z = 0; độ cao chỉ dùng để chọn dáng, không tin từng con số.
3. **Khớp khối** (`khop.rs`): thử 10 dáng (hộp, trụ, cầu, bầu dục, trụ nằm, nón cụt, vòm, cốc, vòng, nêm). Mỗi dáng được chỉnh tới
   khi bóng của nó trùng mặt nạ và mặt nhìn thấy khớp độ cao. Dáng lệch ít nhất thì nhận.
4. **Ghép và tách** (`ghep.rs`): bóng còn lệch nhiều thì ghép 2, 3 khối; nếu đó là nhiều vật che nhau thì tách ra từng vật.

## Các cách đã thử

Bảng 1: 14 cách, chấm với mặt nạ chuẩn để chỉ so khâu dựng khối. Giữa / nhóm xấu 20%:

| Cách | IoU 3D | IoU đáy | Lệch tâm mm | Lệch cao mm | Bề mặt mm | Giây |
|---|---|---|---|---|---|---|
| 1. Kéo mặt nạ 2D lên (cột mốc 1) | 0,47 / 0,21 | 0,70 / 0,38 | 2,7 / 11,2 | 2,0 / 8,0 | 1,8 / 5,4 | 0,02 |
| 2. Hai mặt phẳng song song | 0,25 / 0,09 | 0,57 / 0,30 | 7,9 / 19,6 | 5,0 / 20,0 | 3,7 / 9,1 | 0,53 |
| 3. Khớp khối theo bóng | 0,48 / 0,15 | 0,82 / 0,47 | 2,2 / 9,9 | 1,0 / 5,4 | 1,6 / 5,3 | 1,69 |
| 4. Khớp khối theo bóng và cạnh trong ảnh | 0,35 / 0,07 | 0,55 / 0,34 | 4,2 / 20,8 | 4,0 / 12,4 | 2,6 / 10,1 | 5,17 |
| 5. Lấy thẳng độ cao của mạng | 0,41 / 0,23 | 0,49 / 0,34 | 5,2 / 13,8 | 4,0 / 9,0 | 3,6 / 7,6 | 0,13 |
| 6. Độ cao của mạng cắt theo bóng | 0,35 / 0,14 | 0,51 / 0,24 | 4,8 / 11,7 | 3,0 / 6,0 | 3,2 / 7,9 | 0,09 |
| 7. Khớp khối theo bóng và độ cao | 0,49 / 0,20 | 0,75 / 0,43 | 2,9 / 10,4 | 2,0 / 7,0 | 1,7 / 5,2 | 2,73 |
| 8. Gọt khối theo độ cao | 0,42 / 0,24 | 0,54 / 0,37 | 6,1 / 14,5 | 3,0 / 6,4 | 2,6 / 6,8 | 0,20 |
| 9. Lăng trụ theo bóng và độ cao | 0,43 / 0,27 | 0,62 / 0,39 | 3,4 / 8,8 | 2,0 / 6,0 | 2,0 / 3,9 | 0,42 |
| A. Một khối trong 10 dáng (Rust) | 0,91 / 0,51 | 0,95 / 0,81 | 0,7 / 2,6 | 0,5 / 2,0 | 0,5 / 1,5 | 0,34 |
| B. Ghép vài khối (Rust) | 0,92 / 0,61 | 0,96 / 0,84 | 0,6 / 2,1 | 0,0 / 1,0 | 0,4 / 1,0 | 0,37 |
| **C. Trọn dây chuyền (Rust)** | **0,92 / 0,61** | **0,96 / 0,84** | **0,6 / 2,1** | **0,0 / 1,0** | **0,4 / 1,0** | **0,45** |
| D. Lăng trụ đáy bất kỳ (Rust) | 0,40 / 0,17 | 0,56 / 0,42 | 6,0 / 15,6 | 5,0 / 12,0 | 3,1 / 7,3 | 0,35 |
| E. Trường độ cao (Rust) | 0,46 / 0,30 | 0,55 / 0,39 | 4,2 / 11,3 | 2,0 / 4,0 | 2,6 / 7,2 | 0,35 |

![Bốn cách dựng trên cùng một vật, nhìn từ bên hông](anh/so_cach_3d.jpg)

Xanh là phần trùng khối đúng, đỏ là phần lố ra ngoài, nét đen là viền khối đúng. Vẽ bằng `thu_nghiem/ve_so_cach.py`.

Các cách 3, 4, 7 là bản nháp Python chỉ có vài dáng; A là cùng ý với 7 nhưng đủ 10 dáng, phạt dáng nhiều tham số và cho hệ số độ
cao xê dịch. Phần hơn nằm ở đó chứ không phải ở Rust.

Bảng 2: thêm góc nhìn, 84 cảnh một vật. IoU 3D trung bình / giữa / xấu 20%:

| Góc nhìn | Khớp khối | Khoét khối | Khoét khối có độ cao |
|---|---|---|---|
| Một góc (đang dùng) | 0,85 / 0,93 / 0,75 | 0,09 / 0,10 / 0,04 | 0,35 / 0,36 / 0,23 |
| Thêm camera cách 6,5 cm | 0,87 / 0,96 / 0,80 | 0,17 / 0,18 / 0,09 | 0,40 / 0,41 / 0,28 |
| Xoay tấm gỗ 30° | 0,91 / 0,97 / 0,89 | 0,30 / 0,33 / 0,19 | 0,48 / 0,48 / 0,39 |
| **Xoay tấm gỗ 90°** | **0,92 / 0,98 / 0,95** | 0,56 / 0,61 / 0,34 | 0,66 / 0,73 / 0,51 |
| 4 góc | 0,93 / 0,98 / 0,95 | 0,69 / 0,78 / 0,51 | 0,76 / 0,84 / 0,69 |
| 8 góc | 0,93 / 0,98 / 0,95 | 0,76 / 0,87 / 0,54 | 0,81 / 0,90 / 0,78 |

Khớp khối từ **một** góc còn hơn khoét khối từ **tám** góc. Muốn hơn nữa thì xoay tấm gỗ một lần 90° đáng giá hơn mua thêm camera
đặt sát bên; chương trình tự ghép góc cũ với góc mới khi tấm gỗ được xoay.

Bảng 3: mạng đo độ sâu. Lệch độ cao từng điểm, giữa / 80% / đỉnh vật (mm):

| Mạng | Cỡ ảnh | Lệch | Đỉnh | Thời gian |
|---|---|---|---|---|
| **DA2 mét, bản nhỏ** | **518 x 392** | **2,5 / 6,1** | **2,9** | **38 ms** |
| DA2 mét, bản nhỏ | 700 x 532 | 3,4 | | |
| DA2 mét, bản nhỏ | 924 x 700 | 3,6 | | |
| DA2 thường, bản nhỏ | 518 x 392 | 3,7 | | |
| DA2 thường, bản nhỏ | 700 x 532 | 3,8 | | |
| DA2 thường, bản nhỏ | 924 x 700 | 4,5 | | |
| DA3 bản nhỏ | 518 x 392 | 3,3 | | 290 ms |
| DA3 bản nhỏ | 700 x 532 | 4,8 | | 385 ms |

Ảnh to hơn không tốt hơn. Cắt riêng từng vật cho mạng xem cũng kém hơn.

Bảng 4: tách vật khỏi gỗ (IoU mặt nạ giữa / xấu 20% / xấu 5%):

| Cách | IoU | Mép lệch px | Vật ma |
|---|---|---|---|
| Cột mốc 1: tìm chỗ khác màu gỗ | 0,91 / 0,81 / 0,71 | 2,56 | 331 |
| So ảnh gỗ trống | 0,84 / 0,71 / 0,62 | 4,99 | 212 |
| So ảnh gỗ trống, đặt lại mép | 0,91 / 0,82 / 0,74 | 2,70 | 43 |
| **So ảnh gỗ trống, 4 dấu hiệu, kéo mép (Rust)** | **0,98 / 0,97 / 0,94** | **0,39** | **0** |

Bảng 4 đo trên nửa số cảnh. Ảnh gỗ trống cố ý lệch 0,3 pixel và có nhiễu riêng như ngoài đời. Đổi độ sáng, màu đèn thì cách cuối
giữ nguyên kết quả, còn cách "đặt lại mép" tụt xuống 0,89 / 0,74 / 0,53 và 423 vật ma.

## Làm thêm sau thẻ này

Các phần dưới đây có trong bản hiện tại, không có trong thẻ `moc-2-mat-na-3d`. Chấm lại cả bộ đề bằng bản hiện tại:

| | Lúc gắn thẻ | Bản hiện tại |
|---|---|---|
| Khối trùng khối thật, giữa / nhóm xấu 20% | 0,92 / 0,62 | 0,92 / 0,58 |
| Chân vật trùng chân thật | 0,95 / 0,83 | 0,95 / 0,84 |
| Lệch tâm, mm | 0,6 / 2,1 | 0,6 / 2,0 |
| Mặt nạ trùng vật thật trên ảnh, giữa / xấu 5% | 0,98 / 0,94 | 0,98 / 0,94 |
| Vật cùng màu gỗ, mặt nạ thấy được (gỗ và vật sáng như nhau) | 0,22 | **0,93** |
| Hộp đặt thẳng hàng được nhận đúng là hộp | 71/80 | **76/80** |

Tuỳ loại vật, bản hiện tại, số giữa:

| Loại vật | Khối trùng khối thật | Lệch tâm |
|---|---|---|
| 16 loại dáng đơn giản: hộp, lon, pin, bi, nêm, nón, ốc, bút, chuột, nắp chai… | 0,85 tới 0,99 | 0,1 tới 2,2 mm |
| Khối chữ L | 0,68 | 3,2 mm |
| Cốc, cốc có quai | 0,66 và 0,56 | 1,1 và 2,7 mm |
| Tai nghe | 0,38 | 3,5 mm |
| Mạch điện mỏng | 0,29 | 1,8 mm |

**Vật cùng màu gỗ.** Khối gỗ, bìa carton không khác màu nền nên bốn dấu hiệu trên đều im. Dấu hiệu thứ năm: đường kẻ in trên gỗ
vẫn hiện rõ trong bóng đổ, nhưng mất hẳn khi có vật đè lên. Phần mặt nạ thấy được, vật đúng màu gỗ, ở sáu mức sáng:

| Vật sáng bằng mấy lần gỗ | 0,35 | 0,45 | 0,6 | 0,8 | 1,0 | 1,2 |
|---|---|---|---|---|---|---|
| Trước | 0,83 | 0,47 | 0,00 | 0,02 | 0,22 | 0,33 |
| **Có dấu hiệu đường kẻ** | **0,86** | **0,91** | **0,88** | **0,94** | **0,93** | **0,93** |

Dấu hiệu này đòi ảnh gỗ trống trùng khít với khung hình: lệch 1 pixel còn dùng được, lệch 3 pixel thì hỏng. Vì vậy máy đo lại lưới
mỗi khi tấm gỗ vừa nằm yên trở lại.

**Nếp gấp.** Ranh giới giữa mặt trên và mặt bên của hộp là một nét sáng tối thấy được trên ảnh. Bắt cạnh của hình 3D trùng với nét
đó thì hộp ít bị nhầm sang dáng khác hơn. Chọn mức tin nếp gấp, chấm trên 80 hộp đặt thẳng hàng và 40 trụ nằm:

| Mức tin | Hộp đúng | Trụ nằm đúng | IoU 3D trung bình |
|---|---|---|---|
| 0 (không dùng) | 71/80 | 39/40 | 0,786 |
| **1 (đang dùng)** | **76/80** | **39/40** | **0,785** |
| 2 | 77/80 | 38/40 | 0,776 |
| 3 | 77/80 | 38/40 | 0,775 |
| 4 | 78/80 | 37/40 | |

**Bóng rất đậm**, tối đi 60 tới 70%, không còn thành vật: bóng chỉ làm giảm độ sáng, màu gần như giữ nguyên, và đường kẻ trong
bóng vẫn còn.

**Vật thật, 40 lần chụp** hai tai nghe nằm yên: lần nào cũng thấy đúng 2 vật, đúng dáng. Tai nghe sau là hộp 1,8 x 1,8 x 1,0 cm,
chỗ đứng xê dịch giữa các lần 0,1 mm chiều ngang và 1,2 mm chiều xa gần (lệch chuẩn). Tai nghe trước là trụ nằm dài 1,4 cm, bán
kính 0,7 cm, xê dịch 0,1 và 0,4 mm.

## Yếu ở đâu

- **Vật bị che từ 10% trở lên** (11 vật): sót 4, số còn lại IoU 3D chỉ quanh 0,3. Phần khuất phải đoán.
- **Mạch điện tử dẹt** (0,20) và **tai nghe** (0,46), **vật hình chữ L** (0,68): dáng không nằm trong 10 dáng; chân vật vẫn đúng
  (mạch 0,85) nhưng chiều cao bị đoán dư khoảng 4 mm.
- **Cốc** (0,52 tới 0,62): từ một góc không đo được bề dày thành cốc, máy lấy 3 mm cho mọi cốc.
- Hai vật cùng màu đứng sát nhau có khi bị dựng thành một.

## Làm lại các số này

```bash
cd rust && cargo build --release && cd ..
python3 thu_nghiem/bo_de.py                    # dựng bộ đề vào tam/bo_de
python3 thu_nghiem/tinh_do_sau.py              # độ sâu của mọi cảnh
python3 thu_nghiem/so_sanh.py tam/do_sau AC tu_tach
python3 thu_nghiem/tach_vat.py                 # bảng 4
python3 thu_nghiem/nhieu_goc.py                # bảng 2
```

Bộ đề là ảnh thật của tấm gỗ nên không đưa vào git (có thể lọt khung cảnh phòng).

## Đọc thêm

- Khoét khối từ nhiều góc: [Space Carving](https://www.cs.toronto.edu/%7Ekyros/pubs/00.ijcv.carve.pdf)
- Hộp 3D từ một ảnh nhờ mặt phẳng: [CubeSLAM](https://arxiv.org/pdf/1806.00557)
- Khớp dáng theo bóng và độ sâu: [SDFit](https://arxiv.org/pdf/2409.16178)
- Mạng độ sâu trên Jetson: [Depth Anything 3 ROS2 cho
  Jetson](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364)
