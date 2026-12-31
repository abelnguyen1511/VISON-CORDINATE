#!/usr/bin/env python3
"""tot.pt -> <ra>/<tên>.onnx (ghi sẵn tên vật và ngưỡng), <tên>.pt, DIEM.md.   dong_goi.py tot.pt thư_mục_ra tên

Ngưỡng lấy từ hai tập val, không nhìn vào hai tập test."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from cham_ky import cham
from du_lieu import TEN, hinh
from mang import mo
from xuat import bien_do, xuat

tep, ra, ten = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ra.mkdir(parents=True, exist_ok=True)
m = mo(tep).cuda()
val = hinh("that_val") + hinh("gia_val")
nguong = round(float(np.mean([v[0] for v in cham(m, val, .45)["nguong_tot_f1"].values()] or [.45])), 2)
chu = [f"# Điểm của {ten}", "", f"Ngưỡng {nguong}, đã ghi trong tệp ONNX. Điểm viền: AP50 / AP50-95, càng gần 1 càng tốt.", ""]
kq = {}
for t, nghia in (("that_test", "Hình thật, model chưa thấy"), ("that_val", "Hình thật dùng để chọn bản"), ("gia_test", "Hình giả lập, model chưa thấy"), ("gia_val", "Hình giả lập dùng để chọn bản")):
    h = hinh(t)
    if not h:
        continue
    k = kq[t] = cham(m, h, nguong)
    chu += [f"## {nghia}: {len(h)} hình", "", "| Vật | Tìm ra | Điểm viền |", "|---|---|---|"]
    chu += [f"| {n} | {k['tim'][n].split()[0]} | {k['ap50_ap5095'][n][0]:.3f} / {k['ap50_ap5095'][n][1]:.3f} |" for n in TEN if n in k["tim"]]
    chu += ["", "Báo thừa: " + (", ".join(f"{a} {b}" for a, b in k["nham"].items()) or "không") + ".", ""]
if "that_test" not in kq:
    chu += ["**Chưa có hình thật để chấm** (that_test). Điểm trên hình giả lập không nói được model chạy thật tốt tới đâu: thử trên camera thật trước khi dùng.", ""]
(ra / "DIEM.md").write_text("\n".join(chu))
(ra / "diem.json").write_text(json.dumps(dict(nguong=nguong, **kq), ensure_ascii=False, indent=1))
shutil.copy(tep, ra / f"{ten}.pt")
m = m.cpu()
bien_do(m, val[:: max(1, len(val) // 15)])
torch.cuda.empty_cache()
m.ten_lop = m.ten_lop or TEN
xuat(m, str(ra / f"{ten}.onnx"), nguong)
print("\n".join(chu))
