#!/usr/bin/env python3
"""BÊN CHẤM: đặt vật ngẫu nhiên vào cảnh mô phỏng, chờ hệ thống báo số, rồi so với chỗ vật thật nằm.

    python kiem_tra/cham.py [--lan 12] [--hat 1] [--canh http://127.0.0.1:8090] [--he http://127.0.0.1:8091] [--ghi tep.json]

Bên chấm đứng ngoài cả hai: chỉ nó biết cả số thật (/that của cảnh) lẫn số hệ thống báo (/gap của hệ thống). Nó không gửi gì cho hệ thống.
"""
import argparse
import json
import math
import os
import random
import time
import urllib.request as u

import numpy as np

BAO = {"camera_mount": (100, 46), "but": (122, 10), "hop_tai_nghe": (61, 48)}
NHAN = {"camera_mount": "giá camera", "but": "bút", "hop_tai_nghe": "hộp tai nghe"}


def lay(d):
    return json.load(u.urlopen(d, timeout=5))


def gui(d, **v):
    return json.load(u.urlopen(u.Request(d, json.dumps(v).encode()), timeout=5))


def goc(A, B, ten):
    A, B = np.reshape(A, (3, 3)), np.reshape(B, (3, 3))
    c = A[:, 0] @ B[:, 0] if ten == "but" else (np.trace(A.T @ B) - 1) / 2      # bút tròn xoay: chỉ so hướng trục
    return math.degrees(math.acos(min(1, max(-1, c))))


def _bao_loi(m):
    from scipy.spatial import ConvexHull
    return m[ConvexHull(m).vertices]


class Thay:
    """Mỗi camera nhìn thấy bao nhiêu phần của từng vật, tính từ số thật: phần trong khung hình và không bị vật khác đứng trước che."""

    def __init__(s, tep=None):
        tep = tep or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "he_thong", "khoi_6.json")
        s.khoi = {k: [np.array(m, float) for m in v] for k, v in json.load(open(tep)).items()}

    def __call__(s, that):
        import cv2
        ra = {t: [] for t in BAO}
        for c in that["cam"]:
            (w, h), k, R, C = c["co"], 4, np.array(c["R"], float), np.array(c["C"], float)
            K = np.array([[c["K"][0], 0, c["K"][2]], [0, c["K"][1], c["K"][3]], [0, 0, 1.]])
            M, xa, tron = {}, {}, {}
            for t, v in that["vat"].items():
                Rv, le = np.reshape(v["R"], (3, 3)), 400
                a = np.zeros(((h + 2 * le) // k, (w + 2 * le) // k), np.uint8)
                for m in s.khoi[t]:
                    q = (m @ Rv.T + v["t"] - C) @ R.T @ K.T
                    if (q[:, 2] > 20).all():
                        cv2.fillConvexPoly(a, cv2.convexHull(((q[:, :2] / q[:, 2:] + le) / k).astype(np.float32)).round().astype(np.int32), 1)
                tron[t], b = a.sum(), np.zeros_like(a)
                b[le // k:(le + h) // k, le // k:(le + w) // k] = 1
                M[t], xa[t] = a & b, np.linalg.norm(np.array(v["t"]) - C)
            for t in BAO:
                a = M[t].copy()
                for o in BAO:
                    if o != t and xa[o] < xa[t]:
                        a[M[o] > 0] = 0
                ra[t].append(round(float(a.sum()) / max(1, tron[t]), 2))
        return ra


def cham_gap(g, that, ten):
    """Điểm gắp này có trúng vật thật không: hai ngón mở ra có ôm được chỗ kẹp, có nằm trên thân vật, có khép đúng hướng. Trả về (trúng không, lệch theo hướng khép mm)."""
    R, t = np.reshape(that["R"], (3, 3)), np.array(that["t"], float)
    p, d = R.T @ (np.array([g["x"], g["y"], g["z"]], float) - t), R.T @ [math.cos(math.radians(g["goc"])), math.sin(math.radians(g["goc"])), 0]
    khe = (g["mo"] - RONG[ten]) / 2
    lech = min((float((p[1] - y) * np.sign(d[1])) for y in GIUA[ten]), key=abs)      # chỗ kẹp nào cũng khép theo bề ngang (trục y) của vật
    return bool(abs(lech) < khe and abs(p[0]) < DOC[ten] and abs(d[1]) > math.cos(math.radians(8)) and -KICH_CAO[ten] < p[2] < KICH_CAO[ten]), round(lech, 2)


# chỗ kẹp trên vật thật (mm, toạ độ của vật): bề dày, tâm bề ngang, được lệch dọc thân bao nhiêu, nửa bề cao
RONG, DOC, KICH_CAO = {"camera_mount": 3., "but": 10., "hop_tai_nghe": 47.7}, {"camera_mount": 20, "but": 45, "hop_tai_nghe": 18}, {"camera_mount": 12, "but": 5, "hop_tai_nghe": 12.1}
GIUA = {"camera_mount": (10.24,), "but": (0,), "hop_tai_nghe": (0,)}


class Gap:
    """Đọc luồng /gap của hệ thống."""

    def __init__(s, he):
        s.r = u.urlopen(he + "/gap", timeout=10)

    def moi(s):
        while True:
            l = s.r.readline()
            if not l:
                raise OSError("hệ thống đóng luồng /gap")
            if l.startswith(b"data: "):
                return json.loads(l[6:])


def bay(g, canh, ngua=0):
    """Một cách bày ba vật, không đè nhau. Trả về [(tên, x, y, xoay)]."""
    ra = []
    for t in BAO:
        for _ in range(500):
            q = g.uniform(-70, 70), g.uniform(-95, 100), g.uniform(-180, 180)
            if gui(canh + "/dat", ten=t, x=q[0], y=q[1], xoay=q[2], ngay=True)["loi"] is None:
                time.sleep(.08)
                ra.append((t, *q))
                break
    return ra


def mot_lan(g, canh, he, cho=9., n=5):
    for t in BAO:
        gui(canh + "/bo", ten=t)
    time.sleep(.3)
    bay(g, canh)
    t0, S, xong = time.time(), {}, {}
    G = Gap(he)
    while time.time() - t0 < cho and len(xong) < len(BAO):
        j = G.moi()
        b = j.get("ba_chieu") or {}
        if time.time() - t0 < .7:
            continue
        gap = {v["ten"]: v for v in j["vat"]}
        for v in b.get("vat", []):
            q = S.setdefault(v["ten"], [])
            if v.get("chac") and v.get("yen") and v.get("R"):
                q.append((v["t"], v["R"], gap.get(v["ten"])))
                if len(q) >= n and v["ten"] not in xong and (gap.get(v["ten"]) or {}).get("gap_duoc"):
                    xong[v["ten"]] = time.time() - t0
            else:
                q.clear()
                S.setdefault("ly_" + v["ten"], v.get("ly_do") or "chưa yên")
    T0 = lay(canh + "/that")
    that, ra, nhin = T0["vat"], [], THAY(T0)
    for t in BAO:
        q, d = S.get(t), that[t]
        r = dict(ten=t, that=[d["x"], d["y"], d["xoay"]], nhin=nhin[t], thay=bool(q), xong=xong.get(t), ly_do=S.get("ly_" + t))
        if q:
            T, R, gp = np.median([a[0] for a in q[-n:]], 0), q[-1][1], q[-1][2]
            R, e = np.reshape(R, (3, 3)), 0
            e = goc(R, d["R"], t)
            nguoc = e > 90                      # nhận ngược đầu đuôi. Hộp tai nghe quay nửa vòng vẫn y như cũ nên không tính là sai
            r.update(lech=(T - d["t"]).round(2).tolist(), goc=round(180 - e if nguoc else e, 2), nguoc=nguoc)
        gp = gap.get(t)
        if gp and gp.get("mo") is not None:
            tr, le = cham_gap(gp, d, t)
            r["gap"] = dict(duoc=gp["gap_duoc"], ly_do=gp.get("ly_do"), trung=tr, lech=le, mo=gp["mo"], bao_sai=gp.get("sai_ngang"))
        ra.append(r)
    return ra


RO = .85                                        # vật nào cả hai camera nhìn thấy từ chừng này phần trở lên thì coi là nhìn rõ


def cau(v):
    k = "%s [nhìn thấy %.0f%% %.0f%%] " % (NHAN[v["ten"]], *(100 * x for x in v["nhin"]))
    k += "lệch %.1f %.1f %.1f mm, %.1f độ%s" % (*v["lech"], v["goc"], " NGƯỢC ĐẦU" if v["nguoc"] and v["ten"] != "hop_tai_nghe" else "") if v["thay"] else "chưa đo được: %s" % (v["ly_do"] or "không thấy")
    g = v.get("gap")
    return k + ("; gắp: %s" % (("%s, lệch %.1f mm" % ("TRÚNG" if g["trung"] else "TRƯỢT", g["lech"])) if g["duoc"] else "chưa (%s)" % g["ly_do"]) if g else "; không có điểm gắp")


def tong_ket(L):
    p = lambda a: "%.2f / %.2f / %.2f" % (np.median(a), np.percentile(a, 90), max(a)) if a else "-"
    print("\n%-13s %10s %10s %8s %26s %18s %14s %12s %8s" % ("vật", "nhìn rõ,đo", "bị che,đo", "ngược", "lệch ngang mm giữa/90%/max", "lệch cao mm", "lệch hướng độ", "gắp trúng", "chờ giây"))
    for t in BAO:
        q = [r for r in L if r["ten"] == t]
        d, ro = [r for r in q if r["thay"]], [min(r["nhin"]) >= RO for r in q]
        g, w = [r["gap"] for r in q if (r.get("gap") or {}).get("duoc")], [r["xong"] for r in d if r["xong"]]
        dem = lambda a: "%d/%d" % (sum(r["thay"] for r, o in zip(q, ro) if o == a), sum(o == a for o in ro))
        print("%-13s %10s %10s %8s %26s %18s %14s %12s %8s" % (NHAN[t], dem(True), dem(False), "-" if t == "hop_tai_nghe" else sum(r["nguoc"] for r in d), p([math.hypot(*r["lech"][:2]) for r in d]), "%.2f / %.2f" % (np.median([abs(r["lech"][2]) for r in d]), max(abs(r["lech"][2]) for r in d)) if d else "-",
                                                               "%.1f / %.1f" % (np.median([r["goc"] for r in d]), max(r["goc"] for r in d)) if d else "-", "%d/%d" % (sum(x["trung"] for x in g), len(g)), "%.1f" % np.median(w) if w else "-"))


THAY = Thay()


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--lan", type=int, default=12)
    q.add_argument("--hat", type=int, default=1)
    q.add_argument("--canh", default="http://127.0.0.1:8090")
    q.add_argument("--he", default="http://127.0.0.1:8091")
    q.add_argument("--ghi")
    q.add_argument("--cho", type=float, default=9)
    a = q.parse_args()
    g, L, t0 = random.Random(a.hat), [], time.time()
    for i in range(a.lan):
        r = mot_lan(g, a.canh, a.he, a.cho)
        L += [dict(v, lan=i) for v in r]
        print("lần %2d\n   " % (i + 1) + "\n   ".join(map(cau, r)), flush=True)
    tong_ket(L)
    print("%.0f giây" % (time.time() - t0))
    if a.ghi:
        json.dump(L, open(a.ghi, "w"), ensure_ascii=False)
