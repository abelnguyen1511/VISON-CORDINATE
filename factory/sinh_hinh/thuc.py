"""So hình giả lập với HÌNH THẬT của tập train (chỉ n <= 2761, không dùng hình test, không dùng làm vân).   thuc.py <thư mục bộ giả lập>

Cùng một phép đo cho hai bên, ở cỡ 640 x 360: cỡ vật, màu và độ sáng trong viền, độ sáng nền quanh vật, độ nét của mép, hạt.
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

THAT = Path(__file__).resolve().parents[1] / "du_lieu/that_train"          # hình thật của bạn (không nằm trong kho). Không có thì kiem.py bỏ qua phần so này
TEN = ("camera_mount", "but", "hop_tai_nghe")
CUOI = 2761                                                       # hình sau số này thuộc tập test thật
COT_HINH = ("sang_tb", "p1", "p50", "p95", "hat", "do_mau")
COT_VAT = ("dien_tich", "canh_dai", "canh_ngan", "L", "a", "b", "L_p10", "L_p90", "L_nen_quanh", "L_so_nen", "mep_px")


def do_hinh(b):
    """b: hình BGR 640 x 360."""
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(float)
    L = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(float)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    act = cv2.blur(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.CV_64F)), (9, 9))
    s = np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g, -1, k)[act < np.percentile(act, 30)]).mean() / 6
    return [g.mean(), *np.percentile(g, [1, 50, 95]), s, np.hypot(L[..., 1] - 128, L[..., 2] - 128).mean()]


def _mep(g, p):
    """Bề rộng 10-90 % (điểm ảnh) của các mép thẳng dài, tương phản rõ, hai bên phẳng."""
    ra = []
    q = np.roll(p, -1, 0)
    d = np.linalg.norm(q - p, axis=1)
    r = np.arange(-7, 7.01, .25)
    for i in np.nonzero(d > 26)[0]:
        u = (q[i] - p[i]) / d[i]
        n = np.array([u[1], -u[0]])
        t = np.arange(6, d[i] - 6, 1.0)
        X = p[i] + t[:, None, None] * u + r[None, :, None] * n
        if X.min() < 1 or X[..., 0].max() > 638 or X[..., 1].max() > 358:
            continue
        for e in cv2.remap(g, X[..., 0].astype(np.float32), X[..., 1].astype(np.float32), cv2.INTER_LINEAR):
            lo, hi = e[:12].mean(), e[-12:].mean()
            if lo > hi:
                e, lo, hi = e[::-1], hi, lo
            if hi - lo < 45 or e[:12].std() > 5 or e[-12:].std() > 5:
                continue
            z = np.maximum.accumulate((e - lo) / (hi - lo))
            ra.append(np.interp(.9, z, r) - np.interp(.1, z, r))
    return float(np.median(ra)) if len(ra) >= 8 else np.nan


def do_vat(b, p):
    """p: đa giác (n, 2) điểm ảnh trên hình 640 x 360."""
    L = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(float)
    m = np.zeros((360, 640), np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    if m.sum() < 20:
        return None
    q = cv2.erode(m, np.ones((3, 3), np.uint8))
    q = q if q.sum() > 50 else m
    r = cv2.dilate(m, np.ones((17, 17), np.uint8)) - cv2.dilate(m, np.ones((5, 5), np.uint8))
    (_, (w, h), _) = cv2.minAreaRect(p.astype(np.float32))
    v, o = L[q > 0], L[r > 0]
    nen = np.percentile(o[:, 0], 70) if len(o) else np.nan
    return [m.sum(), max(w, h), min(w, h), *(v.mean(0) - [0, 128, 128]), *np.percentile(v[:, 0], [10, 90]), nen, v[:, 0].mean() / max(nen, 1), _mep(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32), p)]


def that():
    """({camera: [số đo hình]}, {(lớp, camera): [số đo vật]})"""
    A, B = {}, {}
    for f in sorted(glob.glob(str(THAT / "labels/*.txt"))):
        ten = Path(f).stem
        if int(ten.split("_")[-2]) > CUOI:
            continue
        a = cv2.resize(cv2.imread(str(THAT / "images" / (ten + ".jpg"))), (640, 360), interpolation=cv2.INTER_AREA)
        c = "tren" if ten.endswith("_1") else "trai"
        A.setdefault(c, []).append(do_hinh(a))
        for l in open(f):
            k, *p = l.split()
            r = do_vat(a, np.array(p, float).reshape(-1, 2) * [640, 360])
            if r:
                B.setdefault((int(k), c), []).append(r)
    return A, B


def gia(ra, metas, loc=None):
    A, B = {}, {}
    for t in metas:
        a = cv2.imread(str(Path(ra) / "images" / t["tap"] / f"{t['ten']}.jpg"))
        A.setdefault(t["goc"], []).append(do_hinh(a))
        for v in t["vat"]:
            if loc and not loc(t, v):
                continue
            r = do_vat(a, np.array(v["da_giac"][0], float).reshape(-1, 2)) if len(v["da_giac"]) == 1 else None
            if r:
                B.setdefault((v["lop"], t["goc"]), []).append(r)
    return A, B


def tom(L, cot):
    v = np.array(L, float)
    return dict(so=len(v), **{c: [round(float(x), 2) for x in np.nanpercentile(v[:, i], [10, 50, 90])] if np.isfinite(v[:, i]).any() else None for i, c in enumerate(cot)})


def so_sanh(ra, metas):
    """Bảng p10 / p50 / p90 của hai bên. Phía giả lập chỉ lấy vật nằm trên bàn và thấy gần đủ."""
    A, B = that()
    C, D = gia(ra, metas, lambda t, v: v["ti_le_thay"] > .9 and v["cach"] != "cam" and t["den"] not in ("toi", "xien"))
    k = {}
    for c in ("trai", "phai", "tren"):
        k[f"hinh / {c}"] = {n: tom(x[c], COT_HINH) for n, x in (("that_train", A), ("gia_lap", C)) if c in x}
    for l in range(3):
        for c in ("trai", "phai", "tren"):
            k[f"{TEN[l]} / {c}"] = {n: tom(x[l, c], COT_VAT) for n, x in (("that_train", B), ("gia_lap", D)) if (l, c) in x}
    return k


if __name__ == "__main__":
    ra = Path(sys.argv[1])
    T = [json.loads(f.read_text()) for f in sorted((ra / "meta").glob("*/*.json"))]
    for ten, d in so_sanh(ra, T).items():
        print("==", ten)
        for n, x in d.items():
            print(f"  {n:10s} n={x.pop('so')}", "  ".join(f"{c} {'/'.join(f'{q:g}' for q in v) if v else '-'}" for c, v in x.items()))
