#!/usr/bin/env python3
"""Vật đặt thẳng hàng với lưới (cách người ta hay đặt nhất): camera chỉ thấy một mặt đứng và mặt trên, dễ nhầm hộp với trụ nằm.

    python3 thu_nghiem/dat_thang.py sinh    # dựng ảnh và chạy mạng đo độ sâu một lần, ghi vào tam/dat_thang
    python3 thu_nghiem/dat_thang.py         # chấm bằng lõi Rust hiện tại
"""
import pickle
import sys

import numpy as np

import loi
import mo_phong as mp
import tach_vat as tv

RA = mp.GOC / "tam" / "dat_thang"


def sinh(n=120):
    from do_sau import Mang
    RA.mkdir(parents=True, exist_ok=True)
    nen, H, K, cot, hang = mp.nen_that()
    rng, mang = np.random.default_rng(77), Mang()
    for i in range(n):
        # một phần ba là trụ nằm để bộ đề không thiên về hộp
        hop, mau = i % 3 < 2, mp.MAU[str(rng.choice(list(mp.MAU)))]
        goc = float(rng.choice([0, 90]) + rng.uniform(-4, 4))
        if hop:
            a = np.array([rng.uniform(1, 7), rng.uniform(1, 5), rng.uniform(.8, 7)])
            ks, bk = [mp.khoi(mp.HOP, a / 2, (0, 0, a[2] / 2), mau=mau, bo=.06, van=int(rng.choice([0, 0, 2, 4])))], np.hypot(*a[:2]) / 2
        else:
            r = rng.uniform(.4, 2.8)
            a = np.array([max(rng.uniform(1, 5) * r, 2), r])
            ks, bk = [mp.khoi(mp.TRU, (r, a[0] / 2), (0, 0, r), mp.NAM, mau=mau, bo=.05, van=int(rng.choice([0, 0, 2])))], np.hypot(a[0] / 2, r)
        x, y, R = rng.uniform(bk + .3, cot - bk - .3), rng.uniform(bk + .3, hang - bk - .3), mp.xoay(goc)
        ds = [dict(k, tam=R @ k["tam"] + [x, y, 0], R=R @ k["R"], vat=1) for k in ks]
        anh = mp.ve(nen, H, K, ds, mp.den_ngau_nhien(rng), mau_phu=2, rng=rng, thua=4)[0]
        q = mang(anh[:692, 150:1074])
        (RA / f"{i:03d}.pkl").write_bytes(pickle.dumps((hop, a, x, y, goc, anh, q)))
    print("xong", n)


def cham(in_ra=True, **cd):
    nen, H, K, cot, hang = mp.nen_that()
    may = tv.RustSau(tv.nv12(tv.yuv(nen)), H, K, cot, hang)
    kq = []
    for t in sorted(RA.glob("*.pkl")):
        hop, a, x, y, goc, anh, q = pickle.loads(t.read_bytes())
        v = tv.nv12(tv.yuv(anh))
        m, cao = may.chay(v, q, None)
        _, h = loi.dung(may.tach(v), H, K, m, cao, **cd)
        if not h:
            kq.append((hop, t.stem, "mất", 99, a, goc))
            continue
        k = min(h, key=lambda k: np.hypot(k["cac"][0][1][0] - x, k["cac"][0][1][1] - y))["cac"]
        kq.append((hop, t.stem, k[0][0] if len(k) == 1 else "ghép", np.hypot(k[0][1][0] - x, k[0][1][1] - y) * 10, a, goc))
    for hop in (True, False):
        r = [k for k in kq if k[0] == hop]
        dung = [k for k in r if k[2] == ("hộp" if hop else "trụ nằm")]
        e = [k[3] for k in r]
        ten = {}
        for k in r:
            ten[k[2]] = ten.get(k[2], 0) + 1
        print(f"{'hộp' if hop else 'trụ nằm'}: đúng dáng {len(dung)}/{len(r)}, lệch tâm giữa {np.median(e):.1f} mm, xấu 20% {np.percentile(e, 80):.1f} mm, {ten}")
    if in_ra:
        for k in kq:
            if k[2] != ("hộp" if k[0] else "trụ nằm"):
                print("  ", k[1], "hộp" if k[0] else "trụ nằm", "->", k[2], f"lệch {k[3]:.0f} mm", np.round(k[4], 1).tolist(), round(k[5]))


if __name__ == "__main__":
    sinh() if sys.argv[1:] == ["sinh"] else cham(**{k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])})
