#!/usr/bin/env python3
"""Cảnh xuất cho MuJoCo có dùng được thật không: nạp, chạy 2 giây vật lý, rồi để MuJoCo vẽ từ đúng chỗ camera và so với bóng tính bằng Rust.

Cần gói mujoco (pip install mujoco). Chạy `cargo test --release mjcf` trước để có cảnh mẫu đủ mọi dáng.

    python3 thu_nghiem/thu_mujoco.py                          # cảnh mẫu
    python3 thu_nghiem/thu_mujoco.py http://localhost:8093    # cảnh thật đang thấy
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

GOC = Path(__file__).resolve().parent.parent
TEN = ["hộp", "trụ đứng", "cầu", "bầu dục", "trụ nằm", "nón cụt", "vòm", "cốc", "vòng", "nêm", "ghép"]


def nguon():
    if len(sys.argv) > 1:
        def lay(d):
            return urllib.request.urlopen(sys.argv[1].rstrip("/") + d, timeout=5).read()
        while True:
            a, xml, b = json.loads(lay("/api/trang_thai")), lay("/api/canh.xml").decode(), json.loads(lay("/api/trang_thai"))
            if a["stt"] == b["stt"]:
                return xml, a["anh"], [(v["so"], v["dang"], [v["vien"]]) for v in a["vat"]]
    d = GOC / "rust" / "target"
    j = json.loads((d / "thu_mjcf.json").read_text())
    return (d / "thu_mjcf.xml").read_text(), j["anh"], [(i + 1, TEN[i], b) for i, b in enumerate(j["bong"])]


xml, (w, h), bong = nguon()
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print(f"MuJoCo {mujoco.__version__}: {m.nbody - 1} vật, {m.ngeom} khối, lún sâu nhất lúc đầu {-min([c.dist for c in d.contact] or [0]) * 1e3:.3f} mm")
m.vis.global_.offwidth, m.vis.global_.offheight = w, h
may = mujoco.Renderer(m, h, w)
may.enable_segmentation_rendering()


def ve(b):
    """Chỗ vật b hiện lên trong ảnh MuJoCo vẽ, khi các thứ khác được giấu đi (kẻo che nhau)."""
    rieng = m.geom_bodyid == b
    m.geom_rgba[:, 3] = rieng
    may.update_scene(d, camera="cam")
    anh = may.render()
    return np.isin(anh[..., 0], np.flatnonzero(rieng)) & (anh[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)


cap = [(so, ten, da_giac, ve(m.body(f"vat_{so}").id)) for so, ten, da_giac in bong]
cho, huong = d.xpos.copy(), d.xquat.copy()
for _ in range(round(2 / m.opt.timestep)):
    mujoco.mj_step(m, d)
print("dáng       bóng trùng  tâm bóng lệch (px)   nặng (g)   sau 2 giây: dời (mm)  xoay (độ)")
for so, ten, da_giac, mj in cap:
    b = m.body(f"vat_{so}").id
    ta = np.zeros((h, w), np.uint8)
    for p in da_giac:
        cv2.fillConvexPoly(ta, np.round(np.array(p) * 16).astype(np.int32), 1, shift=4)
    ta = ta > 0
    a, c = (np.array(np.nonzero(x)[::-1]).mean(1) for x in (mj, ta))
    xoay = 2 * np.degrees(np.arccos(min(1, abs(huong[b] @ d.xquat[b]))))
    print(f"{ten:9s} {(mj & ta).sum() / (mj | ta).sum():9.3f}   {a[0] - c[0]:+6.2f} {a[1] - c[1]:+6.2f}   {m.body_mass[b] * 1e3:12.1f}   {np.linalg.norm(d.xpos[b] - cho[b]) * 1e3:16.3f} {xoay:12.2f}")
