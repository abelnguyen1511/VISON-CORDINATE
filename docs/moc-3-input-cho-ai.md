# Cột mốc 3: input chuẩn cho AI điều khiển

Ngày 24/12/2026, thẻ git `moc-3-input-cho-ai`. Quay lại đúng bản này: `git checkout moc-3-input-cho-ai`.

Chương trình `tam-go` theo từng vật trên tấm gỗ ở 30 hình/giây, rồi đưa cho AI vị trí, hướng, cỡ, vận tốc và mặt nạ 3D của chúng,
đúng hệ trục, đơn vị và thứ tự mà AI đã quen lúc train. Đổi sang AI khác thì đổi một tệp hồ sơ, không phải sửa mã.

![Bộ điều khiển đẩy hộp tới đích, chỉ nhìn qua tam-go](anh/moc3_vong_kin.jpg)

## Nối AI của bạn vào

**1. Chọn hồ sơ** gần nhất với chỗ AI được train, trong thư mục `ho_so/`:

| AI được train ở | Hồ sơ | Khác nhau ở chỗ |
|---|---|---|
| Isaac Lab 3 | `isaac_lab_3.json` | quaternion x y z w, xếp theo từng mục như ObservationManager |
| Isaac Lab 2 trở về trước | `isaac_lab_3.json`, sửa `quat` thành `wxyz` | |
| MuJoCo, dm_control, MuJoCo Playground | `mujoco.json` | giống `qpos` và `qvel` của khớp free |
| Unity ML-Agents | `unity.json` | y hướng lên, hệ bàn tay trái |
| 3D Diffusion Policy, AI ăn đám mây điểm | `diem_dp3.json` | 1024 điểm x y z trên mặt vật |
| Transporter, mạng gắp thả nhìn từ trên | `ban_do_tu_tren.json` | bản đồ độ cao, camera ảo nhìn thẳng xuống |
| Chưa rõ | `mac_dinh.json` | có đủ mọi mảng để chọn |

**2. Sửa chỗ đặt tấm gỗ.** Nếu AI tính theo chân robot thì `dich` là tâm tấm gỗ nhìn từ chân robot (mét), `xoay_do` là tấm gỗ xoay
bao nhiêu độ so với robot. Chỗ này chỉ người lắp robot mới đo được.

**3. Chạy, rồi đọc trong vòng lặp của AI:**

```bash
rust/target/release/tam-go --ho-so ho_so/isaac_lab_3.json
```

```python
from quan_sat import QuanSat, ChuanHoa, LichSu

qs = QuanSat()                                    # máy khác: QuanSat("http://<ip-jetson>:8093")
chuan = ChuanHoa.tu_lerobot("meta/stats.json")    # chỉ khi lúc train có chuẩn hoá theo thống kê
nho = LichSu(2)                                   # chỉ khi AI ăn vài lần nhìn liên tiếp
while True:
    o = qs.cho()                                  # quá 1 giây không có số mới thì ném lỗi MatNguon
    if not o.dung_duoc:                           # mất lưới, hay tấm gỗ đang bị dời
        robot.dung()
        continue
    robot.lam(ai(nho.them(chuan(o.vec))))
```

**4. Soát lại trước khi cho robot chạy thật:**

```bash
python3 quan_sat.py --mo-ta                       # số thứ mấy của vec là gì
```

```bash
python3 quan_sat.py --ghi tap.npz --giay 30       # ghi lại 30 giây, kèm thống kê để so với dữ liệu lúc train
```

Hai thứ hay làm hỏng việc nhất là **thứ tự quaternion** (w đứng đầu hay đứng cuối) và **thứ tự các mục trong vector**. Cả hai đều
không báo lỗi, AI chỉ lặng lẽ làm bậy.

## AI nhận được gì

Mỗi lần công bố (mặc định 100 lần/giây) có một bộ mảng nhỏ. K là số chỗ dành cho vật (`so_vat`); vật giữ nguyên chỗ của nó tới khi
bị lấy đi.

| Mảng | Cỡ | Nghĩa |
|---|---|---|
| `vec` | n | vector phẳng, ghép từ các mảng dưới đây theo hồ sơ, đã trừ, chia, chặn |
| `hop_le` | 1 | 1: thấy lưới và tấm gỗ đứng yên. 0: **đừng ra lệnh cho robot theo các số này** |
| `co_tay` | 1 | 1: có tay hay vật gì thò từ ngoài vào |
| `mat_na` | K | 1: chỗ này có vật |
| `so`, `tinh_trang` | K | số của vật; 0 nằm yên, 1 đang dời, 2 đã nhấc lên, 3 bị che |
| `vi_tri` | K x 3 | tâm hộp bao của vật |
| `quat`, `goc`, `goc_sc`, `xoay6` | | hướng của vật, bốn cách viết |
| `kich_thuoc`, `hop8` | | ba cạnh hộp bao, và 8 góc của nó |
| `van_toc`, `van_toc_goc` | K x 3 | vận tốc dài và vận tốc quay |
| `sai_so` | K x 4 | máy tự ước lượng mình sai bao nhiêu: ba trục của `vi_tri`, rồi góc |
| `tuoi`, `khop` | K | bao lâu rồi chưa đo được; hình 3D khớp ảnh bao nhiêu phần |
| `dang`, `doi_xung`, `khoi`, `the_tich`, `mau` | | dáng, bậc đối xứng, các khối ghép thành vật, thể tích, màu |
| `go_tu_the`, `camera_tu_the`, `camera_k` | | tấm gỗ và camera nằm ở đâu trong hệ của AI |
| `luc`, `luc_tri` | 1 | lúc camera chụp; lúc mà các số này đúng (đã bù trễ) |

Hồ sơ xin thêm thì có bộ mảng lớn, đọc bằng `qs.doc_day()`, chỉ tính lại khi có gì đổi:

| Mảng | Cỡ | Nghĩa |
|---|---|---|
| `khoi_3d` | 40 x 96 x 96 | **mặt nạ 3D**: ô nhỏ 3 mm này thuộc vật nào |
| `ban_do_cao`, `ban_do_so` | 96 x 96 | độ cao và số vật, nhìn từ trên xuống; chỗ bị tay che là 255 |
| `diem`, `diem_phap`, `diem_so` | 1024 | đám mây điểm, hướng mặt, thuộc vật nào |
| `sau_*`, `so_*`, `mau_*` | tuỳ hồ sơ | ảnh độ sâu, ảnh vật, ảnh màu của camera ảo đặt ở đâu cũng được |

`/api/canh.xml` là cả cảnh dưới dạng tệp MuJoCo: nạp vào là mô phỏng tiếp được từ đúng lúc đó.

`goc_sc` là sin và cos của góc nhân với bậc đối xứng. Hộp vuông xoay 90° trông y như cũ nên cho cùng một cặp số, AI không bị giật
khi máy đổi cách gọi góc. Nếu AI học bằng `quat` thì nhớ là hộp vuông có 4 quaternion cùng đúng.

### Mảng `khoi`

Mỗi vật gồm tối đa 3 khối, mỗi khối 8 số: dáng, tâm đáy (3 số, tính từ tâm hộp bao, theo trục riêng của vật), góc quay, ba cỡ.

| Số của dáng | Dáng | Ba cỡ |
|---|---|---|
| 0, 3, 6, 9 | hộp, bầu dục, vòm, nêm | dài, rộng, cao |
| 1, 7 | trụ đứng, cốc | bán kính, cao |
| 2 | cầu | bán kính |
| 4 | trụ nằm | dài, bán kính |
| 5 | nón cụt | bán kính đáy, bán kính đỉnh, cao |
| 8 | vòng | bán kính ngoài, cao, bán kính lỗ |

## Viết hồ sơ riêng

Gõ sai tên mục là chương trình báo ngay, không lặng lẽ bỏ qua.

| Mục | Ý nghĩa |
|---|---|
| `he_truc.goc` | gốc toạ độ ở `giua` tấm gỗ hay ở `goc_luoi` |
| `he_truc.dich`, `xoay_do` | dời, xoay tấm gỗ sang chỗ của nó trong hệ của AI |
| `he_truc.truc` | trục 1, 2, 3 của AI là trục nào của tấm gỗ, ví dụ `["x", "z", "y"]` cho Unity |
| `he_truc.don_vi_m` | một đơn vị của AI bằng mấy mét (1: mét, 0.001: mm) |
| `he_truc.quat` | `wxyz` hay `xyzw` |
| `so_vat`, `thu_tu`, `moc` | mấy chỗ cho vật; `giu_cho`, `gan` (gần `moc` trước), hay `to` (to trước) |
| `tan_so`, `du_doan`, `du_doan_them_ms` | công bố mấy lần/giây; có bù trễ không; đoán xa thêm mấy ms để bù cả độ trễ của robot |
| `vec.xep` | `theo_vat`: hết mọi số của vật này mới tới vật kia. `theo_muc`: hết vị trí của mọi vật mới tới hướng |
| `vec.muc[]` | `lay` mảng nào, `chan` khoảng, rồi `tru`, `chia` (hoặc `nhan`), rồi `chan_sau`; chỗ trống điền `trong` |
| `ban_do`, `diem`, `camera_ao` | xin bản đồ độ cao và khối 3D, đám mây điểm, camera ảo |

## Kết quả

Đo bằng phim có đáp án: vật ảo vẽ lên ảnh chụp thật của tấm gỗ, thêm nhiễu đo từ camera thật, phát vào chương trình đúng 30
khung/giây như từ camera. Mọi số lấy từ chương trình chạy thật trên Jetson, trong lúc chương trình 2D cũ vẫn chạy bên cạnh.

**Theo dõi.** Lệch là khoảng cách từ chỗ máy báo tới chỗ đứng thật, số giữa của từng vật:

![Sáu khoảnh khắc trong các phim, kèm khung máy báo ra ở đúng khung đó](anh/theo_doi.jpg)

| Phim | Nhanh nhất | Lệch lúc nằm yên | Lệch lúc đang chạy | Trễ, giữa (95%) |
|---|---|---|---|---|
| Ba vật nằm yên | | 0,2 tới 1,4 mm | | 2 (15) ms |
| Hai vật tự chạy, vừa chạy vừa xoay | 35 cm/s | 0,3 tới 1,3 mm | lon 1,1 mm, hộp cao 5,4 mm | 23 (34) ms |
| Vụt đi rồi dừng | 80 cm/s | 0,3 tới 0,5 mm | 0,4 mm | 12 (24) ms |
| Ngón tay đẩy hộp | 19 cm/s | 1,3 tới 2,5 mm | 1,9 tới 2,3 mm | 18 (30) ms |
| Ngón tay đẩy hộp, đèn tối, nhiễu gấp 1,7 lần | 19 cm/s | 1,6 tới 2,3 mm | 1,3 mm | 17 (27) ms |
| Ngón tay đẩy hộp, hình thô còn méo ống kính | 19 cm/s | 1,6 tới 3,1 mm | 2,5 tới 2,9 mm | 17 (28) ms |
| Tay kẹp nhấc hộp lên 6 cm, đưa đi, đặt xuống | 15 cm/s | 0,9 tới 1,2 mm | 1,9 mm; bị tay kẹp che: 15 mm | 19 (27) ms |
| Tay đưa qua đưa lại trước ba vật | | 0,1 tới 1,2 mm; nắp chai khuất chân: 21 mm | | 16 (25) ms |
| Đặt vật mới xuống, lấy vật cũ đi | | 0,3 tới 1,2 mm | | 10 (18) ms |
| Tấm gỗ bị đẩy lệch và xoay 6° | | 0,4 tới 1,3 mm | | 3 (23) ms |
| Tấm gỗ bị đẩy lệch, hình thô còn méo ống kính | | 0,5 tới 1,4 mm | | 4 (22) ms |

- Trễ tính từ lúc có khung hình tới lúc có kết quả, chưa gồm thời gian camera phơi sáng và đọc ảnh ra.
- Vật mới đặt xuống thì 0,2 tới 1 giây sau là có mặt. Sau đó không lần nào bị mất hay bị đổi số.
- Không phim nào có vật thừa, trừ 10 khung (0,3 giây) ở phim thứ hai: hộp cao chạy ra sau lon, máy còn giữ chỗ cũ nên lệch quá 3
  cm.
- Vật nằm yên thì số báo ra đứng im hẳn, không rung.

**Vòng kín.** Một bộ điều khiển viết bằng tay (không phải AI đã train) lái que đẩy một hộp 4 x 4 x 3 cm tới 10 đích liên tiếp, chỉ
được nhìn qua `tam-go`. MuJoCo tính vật lý theo thời gian thực. Tới đích nghĩa là máy *báo* cách đích dưới 3 mm:

| Bộ điều khiển nhìn bằng | Tới đích | Lệch lúc dừng, giữa / lớn nhất | Số đọc được lệch, giữa / 95% | Mỗi đích |
|---|---|---|---|---|
| Đọc thẳng đáp án của MuJoCo (mốc so sánh) | 10/10 | 2,9 / 3,0 mm | 0 | 6,9 giây |
| **`tam-go`** | 20/20 | 2,7 / 3,2 mm | 0,3 / 1,3 mm | 5,9 giây |
| `tam-go`, không bù trễ | 20/20 | 2,3 / 3,1 mm | 0,4 / 4,6 mm | 6,0 giây |
| Bóng sắc cạnh, tối đi 45% | 10/10 | 2,4 / 3,0 mm | 0,5 / 1,7 mm | 5,7 giây |
| Bóng sắc cạnh, tối đi 60% | 10/10 | 2,3 / 3,1 mm | 0,5 / 2,0 mm | 5,6 giây |
| Bóng sắc cạnh, tối đi 70% | 8/10 | 2,4 / 74,7 mm | 0,5 / 1,9 mm | 7,8 giây |
| Bóng mềm, tối đi 60% | 10/10 | 2,7 / 3,8 mm | 0,7 / 2,3 mm | 5,2 giây |
| Hộp đúng màu gỗ | 10/10 | 1,7 / 2,9 mm | 0,7 / 2,5 mm | 5,3 giây |
| Hộp đúng màu gỗ, bóng sắc cạnh tối đi 50% | 10/10 | 4,5 / 12,6 mm | 3,5 / 9,1 mm | 6,7 giây |

- Que chỉ đẩy tối đa 5 cm/s nên không bù trễ vẫn tới đích đủ, nhưng số đọc được lệch gấp ba rưỡi (4,6 so với 1,3 mm). Vật chạy
  nhanh hơn thì phần lệch đó lớn theo.
- Hai đích hỏng ở bóng tối đi 70%: máy tưởng hộp bị che nên giữ chỗ cũ, rồi dựng ngay tại đó một vật mới to gần gấp đôi, chắc vì
  dính cả bóng. Bộ điều khiển đứng chờ hộp cũ tới hết 20 giây.
- Trong bài này Jetson vừa vẽ hình giả vừa nhìn nên chỉ có 20 tới 26 khung/giây.

**Đường đọc**, AI viết bằng Python, cùng máy:

| | Một lần đọc | Từ lúc công bố tới lúc AI cầm số, giữa (95%) |
|---|---|---|
| **RAM** (`QuanSat()`) | 0,05 ms | **0,5 (2,5) ms** |
| HTTP (`QuanSat("http://…")`) | 0,45 ms | 2,6 (5,6) ms |

**Sai số tự khai** (`sai_so`) có đáng tin không. Cột cuối là sai số thật chia cho số máy khai, theo chiều xa gần; khai đúng thì
phải ra 1 và 2:

| Tình trạng | Ngang, 68% / 95% số lần | Xa gần, 68% / 95% | Góc, 68% / 95% | Thật chia khai |
|---|---|---|---|---|
| Nằm yên | 0,2 / 0,4 mm | 1,3 / 2,6 mm | 0,1 / 0,6° | 1,1 / 2,2 |
| Đang chạy | 0,3 / 0,7 mm | 1,3 / 5,2 mm | 0,5 / 4,0° | 0,7 / 1,8 |
| Đã nhấc lên | 0,5 / 0,9 mm | 2,4 / 8,6 mm | 0,9 / 2,3° | 0,7 / 1,7 |
| Đang bị che | 0,2 / 20 mm | 1,4 / 25 mm | 0,1 / 8° | 0,2 / 1,2 |
| Nằm yên, chân khuất từ đầu | 0,4 / 0,7 mm | 20 / 24 mm | | 1,0 / 1,2 |

### Nếu train lại AI, làm nhiễu input theo các số này

| Thứ | Nên làm nhiễu thế nào |
|---|---|
| Chỗ đứng | mỗi lần đặt vật lấy **một** độ lệch rồi giữ nguyên, vì số không rung giữa các khung: ngang 0,3 mm, xa gần 1,5 mm (lệch chuẩn) |
| Chỗ đứng lúc đang chạy, lúc đang nhấc | xa gần 3 tới 4 mm |
| Góc | nằm yên 0,3°, đang chạy 2° |
| Cỡ vật | cao lệch 1 mm, ngang dọc 0,5 mm |
| Vận tốc | 2 cm/s; lúc vừa đổi hướng gắt thì tới 8 cm/s |
| Độ trễ | 15 tới 35 ms. Hồ sơ có `du_doan` thì phần này đã được bù, chỉ còn phần camera phơi sáng |
| Bị che | giữ nguyên chỗ cũ tới 1 giây, `tinh_trang` = 3 |

## Cách làm

1. **Theo dõi** (`theo.rs`): dáng 3D của vật giữ cố định, mỗi khung chỉ chỉnh lại chỗ đứng và góc cho bóng của nó trùng ảnh. Vật
   rời mặt gỗ thì chỉnh thêm độ cao. Tay che gần hết thì giữ chỗ cũ, báo là đang bị che và nới dần sai số.
2. **Vận tốc**: bộ lọc alpha-beta; vật đang ở trên không thì chiều xa gần được lọc nặng hơn, vì chiều đó chỉ suy ra được từ bóng
   to hay nhỏ.
3. **Bù trễ** (`quan_sat.rs`): lúc công bố, vật đang chạy được dời tới đúng chỗ của nó ở *lúc này* theo vận tốc, nhiều nhất 0,15
   giây.
4. **Tự khai sai số**: một camera thì chiều xa gần luôn sai gấp vài lần chiều ngang. Máy đổi điều đó ra ba trục của AI, ở mỗi chỗ
   trên tấm gỗ một khác.
5. **Bộ nhớ chung** (`chia_se.rs`): AI cùng máy đọc thẳng từ RAM ở `/dev/shm/tam_go`, chương trình không bao giờ phải chờ AI. Cách
   bố trí từng byte ghi ở đầu tệp đó, viết bằng ngôn ngữ nào cũng đọc được. AI ở máy khác thì đọc qua HTTP, cùng các mảng.

## Các cách đã thử

**Vận tốc và đoán trước.** AI đọc số muộn hơn lúc chụp vài chục mili giây nên cái cần đúng là chỗ đứng *lúc đọc*. So 8 kiểu lọc
với 70 bộ thông số (`thu_nghiem/so_loc.py`): chỉnh trên hai phim, chấm trên ba phim khác. Sai số chỗ đứng khi vật đang chạy (mm):

| Cách | Đoán trước 0 | 35 ms | 70 ms | 120 ms | Vận tốc, cm/s | Vừa dừng |
|---|---|---|---|---|---|---|
| Không đoán, lấy số đo cuối | 1,4 | 4,3 | 8,0 | 13,2 | 10,7 | 0,8 |
| Hiệu hai lần đo | 1,4 | 2,3 | 3,7 | 6,3 | 4,0 | 0,8 |
| Đường thẳng qua 0,07 giây | 1,4 | 2,1 | 3,2 | 5,6 | 2,6 | 0,8 |
| Parabol | 1,4 | 2,5 | 4,8 | 9,7 | 3,8 | 2,0 |
| **Alpha-beta** | **1,4** | **2,1** | **3,2** | **5,6** | **2,8** | **0,8** |
| Kalman, vận tốc đều | 1,4 | 2,1 | 3,2 | 5,6 | 3,0 | 0,9 |
| Kalman, có gia tốc | 1,4 | 2,2 | 3,5 | 6,3 | 3,0 | 1,3 |
| One-Euro | 2,8 | 3,0 | 3,7 | 5,7 | 2,6 | 0,8 |

Ba cách đầu bảng ngang nhau; chọn alpha-beta vì chỉ có hai hằng số và không phải nhớ các lần đo cũ. Bản trước nữa dùng đường thẳng
qua 0,22 giây: ở phim vụt rồi dừng, vật dừng rồi mà máy còn báo lố 19 mm, nay còn 2 mm.

**Theo dõi.** Những cách làm đầu tiên nghe hợp lý mà chạy phim thì hỏng:

- *Chỉ dựng lại hình khi vật đã nằm yên*: lần dựng đầu mà sai dáng thì máy theo sai suốt lúc vật chạy. Nay bóng lệch quá 12% ở 5
  khung liền là biết sai dáng (dáng đúng không bao giờ lệch lâu như vậy, kể cả lúc hình nhoè) và dựng lại ngay, nhưng chỉ khi vật
  chậm hơn 5 cm/s vì khung nhoè cho ra cỡ sai.
- *So màu trung bình để nhận lại vật cũ*: vật nhiều màu xoay sang mặt khác là bị coi là vật mới. Nay so cả bảng màu, theo cả hai
  chiều.
- *Cho vật bay tự do khi không khớp mặt gỗ*: ở trên không thì gần như bóng nào cũng tìm được chỗ khớp, nắp chai "bay" loạn. Nay
  đòi khớp chặt hơn và không cho nhanh quá 60 cm/s.
- *Quên hết khi lưới xê dịch*: đẩy nhẹ tấm gỗ vài pixel là phải dựng lại mọi vật. Nay lưới lệch dưới 3 pixel thì giữ nguyên việc
  đang làm.
- *Bỏ qua cảnh bên ngoài tấm gỗ*: dây điện, bàn phím nằm sát mép bị nối vào vật. Nay máy nhớ cảnh quanh tấm gỗ và chỉ coi là vật
  những gì mới đến.

## Yếu ở đâu

- **Chưa thử với AI thật.** Bộ điều khiển trong bài thử vòng kín viết bằng tay; nó chỉ cho thấy input đủ đúng và đủ nhanh để điều
  khiển.
- **Vật nằm trong tay kẹp** bị che gần hết: máy giữ chỗ cũ, lệch tới khoảng 15 mm, và báo `tinh_trang` = 3. AI phải nhìn cờ này.
- **Chân vật bị che ngay từ lần nhìn đầu** thì chỗ đứng có thể lệch 1 tới 2 cm. `sai_so` của vật đó lớn hẳn lên.
- Hộp nhìn thẳng mặt trông y như trụ nằm nên có khi bị dựng nhầm; vật xoay hay dời đi là máy nhận ra và dựng lại.
- Vật cao hơn khoảng 13 cm đặt ở mép xa thì đầu vật ra khỏi khung hình.
- **Bóng rất đậm và sắc cạnh**, tối đi 70% như dưới một ngọn đèn trong phòng tối: có lúc vật bị nhận thành vật mới, mang số khác.
- Các số trên đo bằng phim ghép vật ảo lên ảnh thật, có nhiễu đo từ camera thật. Vật thật chưa có thước đo chuẩn để chấm.

## Làm lại các số này

```bash
python3 thu_nghiem/phim.py                     # dựng các phim vào tam/phim
python3 thu_nghiem/phim.py --tho day xe_go     # hai phim hình thô, còn méo ống kính
python3 thu_nghiem/dung_phim.py                # chấm dựng hình từ phim
python3 thu_nghiem/cham_phim.py                # chấm theo dõi
python3 thu_nghiem/cham_sai_so.py              # sai số tự khai có thật không
python3 thu_nghiem/so_loc.py                   # so các bộ lọc vận tốc
python3 thu_nghiem/vong_kin.py                 # vòng kín, cần gói mujoco
python3 thu_nghiem/thu_mujoco.py               # cảnh xuất sang MuJoCo có đúng không
python3 quan_sat.py --do                       # độ trễ khi đọc
```

Phim dựng từ ảnh thật của tấm gỗ nên không đưa vào git (có thể lọt khung cảnh phòng).

## Đọc thêm

- Quaternion đổi thứ tự từ Isaac Lab 3: [ghi chú của Isaac Lab
  3.0](https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/newton-physics-integration/isaaclab_3-0.html),
  [hướng dẫn chuyển đổi](https://isaac-sim.github.io/IsaacLab/develop/source/isaaclab/migrating.html)
- Đám mây điểm làm input: [3D Diffusion Policy](https://arxiv.org/pdf/2403.03954)
- Bản đồ độ cao nhìn từ trên: [Transporter Networks](https://arxiv.org/pdf/2010.14406)
- Chuẩn hoá theo thống kê của tập train: [LeRobot v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)
- Train trong mô phỏng rồi chạy thật: [MuJoCo Playground](https://arxiv.org/pdf/2502.08844),
  [SimToolReal](https://arxiv.org/pdf/2602.16863)
- Theo dõi vật và tay từ camera theo thời gian thực: [TwinTrack](https://arxiv.org/pdf/2505.22882v2)
