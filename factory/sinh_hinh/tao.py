#!/usr/bin/env python3
"""Sinh hình giả lập. Chạy lại thì làm tiếp phần còn thiếu. factory.py gọi tệp này rồi gọi kiem.py.

    VAT="ten1 ten2" tao.py --ra <thư mục> --so 1000 100 100 --tien_trinh 4 [--gioi_han N]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["MUJOCO_GL"] = "disable"
import cv2  # noqa: E402

RA = Path(__file__).resolve().parents[1] / "du_lieu/gia_lap"
TAP = ("train", "val", "test")
G = {}


def ram_con():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1024
    return 0


def mo(ra):
    import canh
    G.update(canh=canh, X=canh.Xuong(), ra=Path(ra))


def ghi(p, b):
    t = p.with_name(p.name + ".tam")
    t.write_bytes(b)
    os.replace(t, p)


def mot(viec):
    tap, k = viec
    ra, ten, W, H = G["ra"], f"{tap}_{k:05d}", G["canh"].W, G["canh"].H
    while ram_con() < 1000:                                      # giữ khoảng 1 GB RAM trống
        time.sleep(2)
    try:
        anh, idm, tin, q = G["canh"].dung(G["X"], tap, k)
    except Exception:
        return ten, traceback.format_exc()
    ghi(ra / "images" / tap / f"{ten}.jpg", cv2.imencode(".jpg", anh, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())
    ghi(ra / "id" / tap / f"{ten}.png", cv2.imencode(".png", idm)[1].tobytes())
    s = "".join(f"{v['lop']} " + " ".join(f"{min(max(x / W, 0), 1):.5f} {min(max(y / H, 0), 1):.5f}" for x, y in v["yolo"]) + "\n" for v in tin["vat"])
    ghi(ra / "labels" / tap / f"{ten}.txt", s.encode())
    tin.update(ten=ten)
    ghi(ra / "meta" / tap / f"{ten}.json", json.dumps(tin).encode())      # ghi sau cùng: có tệp này là xong
    return ten, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ra", default=str(RA))
    p.add_argument("--so", type=int, nargs=3, default=[2500, 200, 200])
    p.add_argument("--tien_trinh", type=int, default=4)
    p.add_argument("--gioi_han", type=int, default=0, help="chỉ làm N hình đầu còn thiếu (để thử)")
    o = p.parse_args()
    ra = Path(o.ra).resolve()
    ra.mkdir(parents=True, exist_ok=True)
    from vat_dich import TEN
    ds = ra / "vat.txt"
    if ds.exists() and ds.read_text().split() != list(TEN):
        sys.exit(f"{ra} đang chứa hình của: {', '.join(ds.read_text().split())}. Đổi vật thì ghi ra thư mục khác.")
    ds.write_text("\n".join(TEN) + "\n")
    for tap in TAP:
        for d in ("images", "labels", "id", "meta"):
            (ra / d / tap).mkdir(parents=True, exist_ok=True)
    viec = [(t, k) for t, n in zip(TAP, o.so) for k in range(n) if not (ra / "meta" / t / f"{t}_{k:05d}.json").exists()]
    if o.gioi_han:
        viec = viec[:o.gioi_han]
    print(f"còn {len(viec)} hình, {o.tien_trinh} tiến trình", flush=True)
    if viec:
        import tay
        import vat_dich
        import ve
        vat_dich.chuan_bi(); tay.chuan_bi(); ve.KHO.mkdir(exist_ok=True)    # dựng kho một lần trước khi tách tiến trình
    t0, thap, hong = None, 1e9, []
    with mp.get_context("spawn").Pool(o.tien_trinh, mo, (str(ra),), maxtasksperchild=500) as bo:
        for i, (ten, loi) in enumerate(bo.imap_unordered(mot, viec, chunksize=1), 1):
            t0, thap = t0 or time.time(), min(thap, ram_con())
            if loi:
                hong.append(ten)
                print(f"HỎNG {ten}\n{loi}", flush=True)
            if i % 100 == 0 or i == len(viec):
                print(f"{time.strftime('%H:%M:%S')} {i}/{len(viec)}  {(i - 1) / max(time.time() - t0, 1e-3):.2f} hình/giây  RAM trống {ram_con():.0f} MB (thấp nhất {thap:.0f})", flush=True)
    sys.exit(f"{len(hong)} hình hỏng: {hong[:10]}" if hong else 0)
