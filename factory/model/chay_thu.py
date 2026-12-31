#!/usr/bin/env python3
"""Chạy model mini trên hình của bạn, vẽ viền từng vật.   chay_thu.py hình.jpg ... [--ra thư_mục] [--nguong 0.5] [--model mini.onnx]

Chỉ cần numpy, opencv, onnxruntime. Hàm `khoanh` dùng lại được trong chương trình khác.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

TEN = ("camera_mount", "but", "hop_tai_nghe")                     # dùng khi trong ONNX không ghi tên vật (như mini.onnx)
MAU = ((0, 140, 255), (255, 200, 0), (60, 220, 80), (200, 80, 255), (0, 220, 255), (255, 90, 90))
RONG, CAO, DEM = 640, 360, 12                                     # mạng nhận 640 x 384: hình 640 x 360, đệm xám 12 hàng trên và dưới


def khoanh(phien, hinh, nguong=None):
    """hinh: BGR uint8, tỉ lệ 16:9. Trả về [(tên, điểm, hộp x1 y1 x2 y2, [đường viền])], toạ độ điểm ảnh của hình đưa vào."""
    H, W = hinh.shape[:2]
    a = hinh if (H, W) == (CAO, RONG) else cv2.resize(hinh, (RONG, CAO), interpolation=cv2.INTER_AREA)
    a = cv2.copyMakeBorder(a, DEM, DEM, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3)
    x = (a[..., ::-1].transpose(2, 0, 1)[None] / 255).astype(np.float32)
    vat, mat_na = (q[0] for q in phien.run(["vat", "mat_na"], {"images": x}))
    ghi = phien.get_modelmeta().custom_metadata_map
    ten, nguong = ghi.get("ten", "").splitlines() or TEN, float(ghi.get("nguong", .46)) if nguong is None else nguong
    ti, ra = np.array([W / RONG, H / CAO]), []
    for v, m in zip(vat, mat_na):
        if v[4] < nguong:
            continue
        x1, y1, x2, y2 = np.clip(v[:4].round().astype(int), 0, [RONG, CAO + 2 * DEM] * 2)
        to = cv2.resize(m, (RONG, CAO + 2 * DEM), interpolation=cv2.INTER_LINEAR) > 0
        b = np.zeros(to.shape, np.uint8)
        b[y1:y2, x1:x2] = to[y1:y2, x1:x2]
        vien = cv2.findContours(b[DEM:-DEM], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if vien:
            hop = np.clip(v[:4].reshape(2, 2) - [0, DEM], 0, [RONG, CAO]) * ti
            ra.append((ten[int(v[5])], float(v[4]), hop.ravel().round(1).tolist(), [(c.reshape(-1, 2) * ti).round().astype(np.int32) for c in vien]))
    return ra


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("hinh", nargs="+")
    p.add_argument("--ra", type=Path, default=Path("ket_qua_thu"))
    p.add_argument("--nguong", type=float, help="không ghi thì lấy ngưỡng đi kèm model")
    p.add_argument("--model", default=str(Path(__file__).resolve().parent / "mini.onnx"))
    o = p.parse_args()
    import onnxruntime as ort
    phien = ort.InferenceSession(o.model, providers=[q for q in ("CUDAExecutionProvider", "CPUExecutionProvider") if q in ort.get_available_providers()])
    o.ra.mkdir(parents=True, exist_ok=True)
    mau = {}
    for f in o.hinh:
        a = cv2.imread(f)
        if a is None:
            print(f"{f}: không đọc được")
            continue
        if abs(a.shape[1] / a.shape[0] - 16 / 9) > .02:
            print(f"{f}: hình không phải 16:9, sẽ bị bóp méo; nên cắt trước")
        r = khoanh(phien, a, o.nguong)
        for ten, diem, hop, vien in r:
            c = mau.setdefault(ten, MAU[len(mau) % len(MAU)])
            cv2.polylines(a, vien, True, c, max(1, a.shape[1] // 400), cv2.LINE_AA)
            cv2.putText(a, f"{ten} {diem:.2f}", (int(hop[0]), max(int(hop[1]) - 4, 12)), 0, a.shape[1] / 1400, c, max(1, a.shape[1] // 640), cv2.LINE_AA)
        cv2.imwrite(str(o.ra / f"{Path(f).stem}_vien.jpg"), a)
        print(f"{f}: " + (", ".join(f"{t} {d:.2f}" for t, d, _, _ in r) or "không thấy vật nào"))
