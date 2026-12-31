"""Viết DOC_TRUOC.md của bộ dữ liệu từ số liệu đã kiểm (kiem.py gọi)."""


def viet(tk):
    s = tk["so_hinh"]
    b = {t: s[t]["but_nhin_tu_ban"] for t in s}
    tong = lambda k: sum(s[t][k] for t in s)
    dc = tk.get("doi_chieu_open3d")
    vat = "\n".join(f"| {t} | {s[t]['hinh']} | {s[t]['vat']['camera_mount']} | {s[t]['vat']['but']} | {s[t]['vat']['hop_tai_nghe']} | {s[t]['hinh_khong_nhan']} | {s[t]['goc'].get('phai', 0)} / {s[t]['goc'].get('trai', 0)} / {s[t]['goc'].get('tren', 0)} |" for t in s)
    return f"""# Bộ dữ liệu giả lập

Lưới 3D thật của ba vật được đặt vào cảnh 3D bằng mô phỏng vật lý rồi chụp bằng camera ảo.

| Tập | Hình | camera_mount | but | hop_tai_nghe | Hình không có nhãn | Góc phải / trái / trên |
|---|---|---|---|---|---|---|
{vat}

## Dùng

- Lớp: 0 camera_mount, 1 but, 2 hop_tai_nghe. Hình 640 x 360, không đệm viền.
- `data.yaml`, `images/`, `labels/`: YOLO-seg, mỗi vật một dòng. Vật bị che đứt khúc thì các khúc nối bằng đường mảnh, giống gói train hình thật.
- `coco_train.json`, `coco_val.json`, `coco_test.json`: mỗi vật có thể nhiều đa giác; `area` là số điểm ảnh thật sự thấy.
- `id/`: ảnh số hiệu vật, là nguồn của mọi nhãn. `meta/`: camera, đèn, hạt giống, thế đặt từng vật. `thong_ke.json`: số đếm và kết quả kiểm.
- `xem_truoc_1..4.jpg`: train (bàn 1-4), train (bàn 5-8), val, test, có viền nhãn.

## Cách làm

- Vật: `factory/khoi/*/khoi.obj`. Bút tách thành kim, côn đen, ống trong có ruột khía, thân đen có chữ, nút trong rỗng (nhựa trong khúc xạ thật).
- Camera: trái và trên theo thế đo trên máy thật sáng 29/12; phải đo từ tờ giấy kẻ ô lúc 17:08 ngày 29/12 (chúi 12,3 độ). Mỗi hình lệch ngẫu nhiên khoảng 1 độ và 4 mm. Vùng cắt của hai camera bàn: (188, 257, 1458, 971).
- Môi trường 1-8 có trong cả ba tập; 9 (thảm cắt) chỉ ở val, 10 (mặt đá) chỉ ở test. Vân bàn, đồ lạ, đèn đều sinh bằng công thức: không có hình chụp thật, hình trên mạng hay nhãn YOLO nào trong bộ này.
- Vật nằm, chạm, chồng, tựa: do MuJoCo thả rơi. Vật cầm trên tay thì đặt tự do trong không gian, có tay người hoặc tay kẹp (khoảng một phần mười không vẽ tay).
- Nhãn chỉ gồm phần nhìn thấy. Thấy dưới 60 điểm ảnh hoặc dưới 10 % thì bỏ nhãn, vật vẫn còn trên hình (ghi ở `meta/*/bo`). Vật nhìn qua đồ trong suốt vẫn được tính là thấy; vật dưới túi bạc thì không.
- Bút nhìn từ camera bàn: {tong('but_nhin_tu_ban')} lần, {100 * tong('but_dau_doi_3d_25') / max(sum(b.values()), 1):.0f} % nằm trong 25 độ so với hướng nhìn thẳng dọc bút (góc trong không gian), {100 * tong('but_dau_doi_ngang_25') / max(sum(b.values()), 1):.0f} % nếu chỉ đo trên mặt bàn.

## Kiểm

- Lỗi khớp tệp, đa giác: {tk['so_loi']}. Hình trùng: {tk['hinh_trung_byte']}. Hạt giống dùng chung giữa các tập: {tk['hat_dung_chung_giua_cac_tap']}.
- IoU của đa giác YOLO với ảnh số hiệu, trung bình: {', '.join(f"{k} {v.get('trung_binh')}" for k, v in tk['iou_yolo_voi_anh_so_hieu'].items())}.
""" + (f"- Dựng lại {dc['so_hinh']} hình và dò tia bằng Open3D: {dc['dung_lai_trung_khit_tep_da_luu']} ảnh số hiệu trùng khít tệp đã lưu; IoU thấp nhất {min(v['thap_nhat'] for v in dc['iou'].values() if v)}.\n" if dc else "") + """
## Chỗ còn khác thật

- Bàn tay trơn như người mẫu nhựa: không có nếp da, gân, lông.
- Đồ lạ là khối đơn giản; phông xa là các mảng màu mờ.
- Chữ trên bút và vân hộp tai nghe chỉ gần đúng. Màu ba vật so với hình thật ở vài thế đứng, dưới một loại đèn văn phòng.
- Không có nhoè riêng cho vật đang di chuyển, chỉ có nhoè cả hình.

## Sinh lại

`factory/sinh_hinh/tao.sh` (chạy lại thì làm tiếp phần còn thiếu; xoá thư mục này trước nếu muốn làm lại từ đầu).

Mã cần GPU NVIDIA và nvcc; cách cài ở `factory/README.md`.
"""
