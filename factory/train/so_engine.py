#!/usr/bin/env python3
"""So engine TensorRT với ONNX gốc trên cùng ảnh, từng vật một.  so_engine.py m.onnx m.engine ảnh..."""
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

from do_mang import May


def chay(ts):
    o, e = ort.InferenceSession(ts[0], providers=["CPUExecutionProvider"]), May(ts[1])
    nhat, dem, thieu = dict(hop=0., diem=0., iou=1.), 0, 0
    for f in ts[2:]:
        a = cv2.imread(f)
        a = a if a.shape[:2] == (360, 640) else cv2.resize(a, (640, 360), interpolation=cv2.INTER_AREA)
        a = cv2.copyMakeBorder(a, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3)
        x = (a[..., ::-1].transpose(2, 0, 1)[None] / 255).astype(np.float32)
        d, m = (q[0] for q in o.run(None, {"images": x}))
        e.t["images"].copy_(torch.from_numpy(x))
        e()
        D, M = (e.t[k][0].float().cpu().numpy() for k in ("vat", "mat_na"))
        for i in np.nonzero(d[:, 4] > .3)[0]:                                 # ghép theo lớp và hộp gần nhất, không theo thứ tự
            g = [(np.abs(D[j, :4] - d[i, :4]).max(), j) for j in range(len(D)) if D[j, 5] == d[i, 5] and D[j, 4] > .2]
            if not g or min(g)[0] > 8:
                thieu += 1
                continue
            h, j = min(g)
            p, q = m[i] > 0, M[j] > 0
            dem += 1
            nhat = dict(hop=max(nhat["hop"], float(h)), diem=max(nhat["diem"], abs(float(D[j, 4] - d[i, 4]))), iou=min(nhat["iou"], float((p & q).sum() / max((p | q).sum(), 1))))
    print(f"{len(ts) - 2} ảnh, {dem} vật khớp, {thieu} vật thiếu | lệch lớn nhất: hộp {nhat['hop']:.3f} px, điểm {nhat['diem']:.4f} | IoU mặt nạ thấp nhất {nhat['iou']:.4f}")
    return dem, thieu, nhat


if __name__ == "__main__":
    chay(sys.argv[1:])
