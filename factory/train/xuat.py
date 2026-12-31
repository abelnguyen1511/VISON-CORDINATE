#!/usr/bin/env python3
"""tot.pt -> ONNX đã gộp nhánh.  xuat.py tot.pt ra.onnx"""
import sys

import cv2
import torch

from du_lieu import doc, hinh
from mang import mo


def bien_do(m, tep):
    """Số lớn nhất đi ra từ từng lớp trên vài hình thật. Engine chạy FP16: quá 65504 là hỏng, nên quá 20000 đã phải xem lại."""
    L = {}
    hs = [l.register_forward_hook(lambda l, i, o, t=t: L.__setitem__(t, max(L.get(t, 0), float(o.abs().max())))) for t, l in m.named_modules() if isinstance(l, torch.nn.Conv2d)]
    with torch.no_grad():
        for f in tep:
            a = cv2.copyMakeBorder(doc(f)[0], 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3)
            d, z = m(torch.from_numpy(a[..., ::-1].transpose(2, 0, 1).copy())[None].float() / 255)
            L["mặt nạ"], L["hộp"] = max(L.get("mặt nạ", 0), float(z.abs().max())), max(L.get("hộp", 0), float(d[..., :4].abs().max()))
    [h.remove() for h in hs]
    t = max(L, key=L.get)
    print(f"biên độ lớn nhất {L[t]:.0f} ở {t}; mặt nạ {L['mặt nạ']:.0f}, hộp {L['hộp']:.0f}" + (" | GẦN TRÀN FP16, xem lại" if L[t] > 2e4 else " (FP16 chịu tới 65504)"))


def xuat(m, tep, nguong=None):
    torch.onnx.export(m.gop(), torch.rand(1, 3, 384, 640), tep, input_names=["images"], output_names=["vat", "mat_na"], opset_version=17, dynamo=False)
    if m.ten_lop:                                                             # ghi tên vật vào ONNX để chay_thu.py đọc
        import onnx
        o = onnx.load(tep)
        onnx.helper.set_model_props(o, {"ten": "\n".join(m.ten_lop)} | ({"nguong": str(nguong)} if nguong else {}))
        onnx.save(o, tep)


if __name__ == "__main__":
    m = mo(sys.argv[1])
    t = hinh("that_val")[::2] + hinh("gia_val")[::20]
    bien_do(m, t) if t else print("chưa có hình val, bỏ qua phần kiểm tràn số FP16")
    xuat(m, sys.argv[2])
