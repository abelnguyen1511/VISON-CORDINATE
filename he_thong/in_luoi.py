#!/usr/bin/env python3
"""Vẽ nền lưới và tường lưới chuẩn ra tệp PDF để in: trang 1 trải bàn, trang 2 dựng làm tường.

    python he_thong/in_luoi.py            các khổ A4, A3, A1 vào thư mục luoi_in/
Khổ A1 thì phủ kín tầm nhìn của cả hai camera như cảnh mô phỏng; khổ nhỏ hơn vẫn dùng được, chỉ là quanh lưới còn thấy mặt bàn.
In đúng tỉ lệ 100 % (đừng chọn "vừa trang"), đo lại 10 ô phải đúng 100 mm. Tường dựng sát mép TRÊN của tờ nền, hai nét đậm nối liền nhau.
Kích thước lấy từ luoi_chuan.py, cũng là chỗ hệ thống dùng để đọc lưới."""
import os

import duong
import luoi_chuan as lc

MM = 72 / 25.4


KHO = {"A4": (210, 297), "A3": (297, 420), "A1": (594, 841)}
LE = 5                                          # máy in thường không in được sát mép giấy chừng này mm


def trang(rong, cao, dung):
    """Một trang: các nét dọc x, nét ngang cách mép tường 10, 20... mm. dung: tờ tường (mép dưới là chân tường); không thì là tờ nền (mép trên là chân tường)."""
    o, t = lc.OC, lambda v: v if dung else cao - v      # cách chân tường v mm thì nằm ở đâu trên trang
    n = int((rong / 2 - LE - 1) // o)
    xs, ds = [k * o for k in range(-n, n + 1)], [k * o for k in range(1, int((cao - LE - 1) // o) + 1)]
    net = lambda b, a: "%.4f w %.4f %.4f m %.4f %.4f l S" % tuple(v * MM for v in (b, *a))
    L = ["0 G 0 J"] + [net(lc.NET_DAM if not x else lc.NET, (rong / 2 + x, t(LE), rong / 2 + x, t(ds[-1]))) for x in xs] + [net(lc.NET, (rong / 2 + xs[0], t(d), rong / 2 + xs[-1], t(d))) for d in ds]
    return rong * MM, cao * MM, "\n".join(L).encode()


def pdf(T):
    O = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count %d/Kids[%s]>>" % (len(T), b" ".join(b"%d 0 R" % (3 + 2 * i) for i in range(len(T))))]
    for i, (w, h, n) in enumerate(T):
        O += [b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %.4f %.4f]/Contents %d 0 R/Resources<<>>>>" % (w, h, 4 + 2 * i), b"<</Length %d>>stream\n%s\nendstream" % (len(n), n)]
    b, cho = b"%PDF-1.4\n", []
    for i, o in enumerate(O):
        cho.append(len(b))
        b += b"%d 0 obj%s endobj\n" % (i + 1, o)
    x = len(b)
    return b + b"xref\n0 %d\n0000000000 65535 f \n" % (len(O) + 1) + b"".join(b"%010d 00000 n \n" % c for c in cho) + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(O) + 1, x)


if __name__ == "__main__":
    ra = os.path.join(duong.GOC, "luoi_in")
    os.makedirs(ra, exist_ok=True)
    for ten, (a, b) in KHO.items():
        with open(os.path.join(ra, ten + ".pdf"), "wb") as f:
            f.write(pdf([trang(a, b, False), trang(b, a, True)]))
