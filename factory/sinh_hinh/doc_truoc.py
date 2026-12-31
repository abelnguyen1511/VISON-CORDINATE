"""Viết DOC_TRUOC.md của bộ hình từ số liệu đã kiểm (kiem.py gọi)."""


def viet(tk):
    s = tk["so_hinh"]
    ten = list(next(iter(s.values()))["vat"])
    dc = tk.get("doi_chieu_open3d")
    hang = "\n".join(f"| {t} | {q['hinh']} | {' | '.join(str(q['vat'][n]) for n in ten)} | {q['hinh_khong_nhan']} | {q['goc'].get('phai', 0)} / {q['goc'].get('trai', 0)} / {q['goc'].get('tren', 0)} |" for t, q in s.items())
    thuon = sum(q["but_nhin_tu_ban"] for q in s.values())
    return f"""# Bộ hình giả lập: {', '.join(ten)}

Khối 3D của từng vật được thả vào cảnh 3D bằng mô phỏng vật lý rồi chụp bằng camera ảo. Mở `xem_truoc_1..4.jpg` để nhìn nhanh.

| Tập | Hình | {' | '.join(ten)} | Hình không có nhãn | Góc phải / trái / trên |
|---|---|{'---|' * len(ten)}---|---|
{hang}

- Lớp: {', '.join(f'{i} {n}' for i, n in enumerate(ten))}. Hình 640 x 360.
- `images/`, `labels/`, `data.yaml`: YOLO-seg. `coco_*.json`: cùng nhãn kiểu COCO. `id/`: ảnh số hiệu, nguồn của mọi nhãn. `meta/`: camera, đèn, thế đặt từng vật.
- Nhãn chỉ gồm phần nhìn thấy. Thấy dưới 60 điểm ảnh hoặc dưới 10 % thì bỏ nhãn.
- Mặt bàn, đồ lạ, đèn đều sinh bằng công thức, không có hình chụp thật. Mặt bàn số 9 chỉ có ở val, số 10 chỉ có ở test.
""" + (f"- Vật thuôn dài nhìn từ hai camera thấp: {thuon} lần, {100 * sum(q['but_dau_doi_3d_25'] for q in s.values()) / thuon:.0f} % gần như chĩa thẳng vào camera (thế khó nhất).\n" if thuon else "") + f"""
## Kiểm

- Lỗi khớp tệp, đa giác: {tk['so_loi']}. Hình trùng: {tk['hinh_trung_byte']}. Hạt giống dùng chung giữa các tập: {tk['hat_dung_chung_giua_cac_tap']}.
- Đa giác YOLO so với ảnh số hiệu (IoU trung bình): {', '.join(f"{k} {v.get('trung_binh')}" for k, v in tk['iou_yolo_voi_anh_so_hieu'].items())}.
""" + (f"- Dựng lại {dc['so_hinh']} hình và dò tia bằng Open3D: {dc['dung_lai_trung_khit_tep_da_luu']} hình trùng khít.\n" if dc else "")
