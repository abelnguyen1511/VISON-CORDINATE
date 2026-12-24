# Bàn giao: hai camera + giấy kẻ ô + AI khoanh vật (24/12/2026)

Mục tiêu: ảnh hai camera → vật 3D cho robot, mọi số theo **ô** lưới. AI nhẹ (EfficientViT-SAM) chỉ khoanh vật; toạ độ và kích thước tính từ giấy và hai góc nhìn.

## Bản chỉ có viền (hướng đang theo từ chiều 24/12/2026)
Người dùng quyết định bỏ dựng khối 3D, chỉ lấy viền vật. Chương trình riêng: `rust/src/vien.rs`, trang `rust/web/vien.html`, chạy `rust/target/release/vien`, cổng 8093 (không chạy cùng lúc với `tam-go`).
- AI nhìn trọn khung hình cả hai camera; chỉ giữ vật có chân đứng trên lưới. Vật yên thì khoá viền, sau đó chỉ xem lại chỗ vừa đổi.
- Ba tầng cho nhanh:
  1. Bộ bám `bam.rs` (CPU, không AI, từng khung hình): nhớ độ sáng khoảng 180 điểm trong và sát mép vật, dời và xoay cả đám tới chỗ khớp nhất.
  2. AI hỏi nhanh vật đã biết (`hoi_biet`): mỗi vật một câu gồm hộp bao và một điểm. Trong lúc AI chạy vật đi tiếp thì dời viền mới theo bộ bám (`Bam::duoi_kip`). Viền mới nhỏ hẳn đi là tay đang che: giữ hình cũ.
  3. Tìm vật mới hay vật bị tuột (`khoanh_het`, nhanh) chỉ ở chỗ đã yên 0,2 giây; yên cả bàn thì khoanh kỹ. Còn thứ đang động thì 0,3 giây mới tìm một lần, và chỉ so giấy quanh chỗ cần tìm.
- Màu trung bình của vật (`Vat::mau`) dùng để: bỏ viền AI trả về khi ngón tay che mất vật, nhận lại số, và hoãn vật mới có màu da tới khi yên hẳn. Hai vật giống cả cỡ lẫn màu thì vẫn có thể tráo số.
- Giữ số (`nhan_lai.rs`): nhớ dài, rộng, màu của vật ở từng camera lúc yên, trong 5 phút. Cứ yên cả hai camera thì đối chiếu lại tất cả cùng lúc; số cấp lúc động chỉ là tạm. Thử thật 7 lần yên: bút, ống tiêm, nút và một tai nghe không đổi số; tai nghe thứ hai (gần giống hệt cái kia) đổi một lần vì số tạm được ưu tiên, đã sửa nhưng chưa thử lại lúc kéo.
- Mẩu bị tách khỏi vật (`nhap_mau`): camera kia thấy liền một khối, hoặc không nhìn tới chỗ đó, thì nhập vào vật; mẩu mờ như giấy thì bỏ. Vật nhỏ lạ đứng sát vật lớn ở chỗ chỉ một camera thấy có thể bị nhập nhầm.
- Lúc còn động: mẩu dính sát một vật đã biết, hay mảng lớn mờ mờ (bóng tay trên giấy) thì chưa nhận là vật mới; chỗ rõ là có vật mà chưa kịp hỏi thì để lượt sau.
- Tờ giấy đang lệch 40 tới 49 pixel so với lúc đo camera (`hai_cam.json`), sát mức `CamGiay::tim` chịu được, nên có lúc mở máy không thấy giấy. `tim_giay` tìm từ vị trí tốt gần nhất, ghi ở `du_lieu/rieng/vien_giay_cam*.json`. Yên thì tự chỉnh nếu giấy xô hơn 1 pixel. Đã vẽ lưới chồng lên ảnh: không lệch ô nào; ở mép gần camera 0 lệch chừng 0,2 ô, chưa rõ vì sao.
- Đo trên camera thật khi kéo ống tiêm: bộ bám trễ giữa 33 ms (90% dưới 54), AI giữa 184 ms (90% dưới 281).
- `/anh0.jpg`, `/anh1.jpg` kèm viền của đúng khung hình đó ở đầu đề `X-Vien`; so ảnh với `/vien.json` thì lệch nhau vài khung.
- Mảnh nhỏ chỉ một camera thấy mà camera kia nhìn rõ chỗ đó thì bỏ (bóng đổ, ô lưới).
- Vẫn dùng ảnh giấy trống để chọn điểm hỏi và để loại ô lưới.
- Chưa có: chiều cao vật, đầu ra cho robot (mới có `/vien.json`), so với thước. Dài và rộng là tạm tính từ vết chiếu xuống giấy.
- `theo.rs`, `may.rs` có thêm phần khoá vật (`SoVat::khoa`) cho bản dựng khối: viết xong nhưng chưa thử.

## Chạy
`rust/target/release/tam-go` (đã dựng lại chiều 24/12/2026), xem ở cổng 8093. Cách dùng: `docs/hai-cam-giay.md`.
Dựng lại: `cd rust && cargo build --release` (khoảng 3 phút).
Engine AI: `du_lieu/mang/khoanh_nhin.engine`, `khoanh_hoi.engine` (không vào git), tự dùng khi có. Tắt: `--khong-khoanh`. Ở chế độ giấy không nạp mạng đo độ sâu nữa, trừ khi có `--mang`.

## Đã có
- Số đo hai camera: `du_lieu/hai_cam.json`. Hồ sơ ra theo ô: `ho_so/o_luoi.json`.
- `hoi.rs`, `khoanh.rs`, `cpp/khoanh.cpp`: hỏi AI, chọn đáp án, gộp vào điểm so giấy, tách vật dính nhau; nối vào `may.rs` cho cả hai camera.
- Trang web hiện cả hai camera.
- Chạy trực tiếp hai camera với bản chính, 3 vật thật cùng lúc (ống tiêm trong suốt, bút, nút bấm): đủ 3, đều dựng bằng hai camera, khoảng 3 giây từ khung hình đầu tiên, trong đó một mẻ dựng 3 vật mất 2 giây. Lúc không có việc: 29 khung/giây, trễ khoảng 15 ms.
- Phép thử lõi: 70 đạt, 1 bỏ qua (đo tốc độ). Phim ảo một vật: 16/16 vật nằm trọn hình đều thấy, độ khớp giữa 0,97, không báo thừa. Phim ảo 3 tới 5 vật chen nhau: mới thấy 22/43.

## Sửa trong ngày, tìm ra trên cảnh thật
- AI khoanh gộp mấy vật nằm rời nhau: chỉ giữ mảnh dính vào mảng đang hỏi (`TraLoi::bo_vat_khac`).
- Bóng đổ, hay phần khác màu của một vật, bị tách thành vật riêng: chỉ chia khi AI nhận ra từ hai vật trở lên và chúng chiếm gần hết mảng (`Nhin::chia`).
- Phần nhỏ thò ra (vòi ống tiêm) bị bỏ rồi thành vật riêng: xét riêng mảnh đặc bị sót (`ghep::dac_sot`).
- Vật dài hụt một đầu: chỉnh riêng từng đầu (`Cham::day_dau`).
- Hình dựng xong bị vứt vì ánh sáng nhấp nháy: xét theo mép vật có xê dịch không (`Vong::dung_yen`).
- Sập vì xin vùng nhớ khổng lồ khi vật cao được thử nhấc gần tới camera: giới hạn khung mặt nạ trong hình (`Khung::mat_na`).

## Chưa làm / chưa kiểm
- Chưa so với số đo thước của vật thật nào.
- Còn chậm: 2 giây cho 3 vật cùng lúc, khoảng một nửa là AI.
- Chế độ tấm gỗ chưa thử lại sau các sửa hôm nay.
- `du_lieu/cam.json`: thông số ống kính đang tráo so với cổng. Chế độ giấy không dính, chế độ gỗ và `toa_do.py` thì sai.
- Chưa biết định dạng đầu vào của AI/robot (thứ tự số, tần số).
- `hieu_chuan_giay.py`: theo sổ tay đạt 4 bài nghiệm thu; chưa được soi lại.
- `ban_giao/toc_rust`: tăng tốc chấm điểm giấy, dở dang. Sổ tay: `ban_giao/so_tay_*.md`.

## Lưu ý
Nhánh `ban-vien` chứa bản chỉ có viền. Bản dựng khối hai camera (`may.rs`, `theo.rs`, `phu.rs`, `hieu_chuan_giay.py`, `docs/hai-cam-giay.md`...) chưa commit. `may.rs`, `theo.rs`, `thu_nghiem/cham_phim.py`, `vong_kin.py` có sửa đổi từ trước, phải giữ. Ảnh camera là riêng tư, `du_lieu/rieng` không vào git.
