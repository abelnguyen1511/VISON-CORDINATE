"""Bảng xem nhanh: hình kèm viền nhãn.   xem.py <thư mục bộ> <tệp ra> <tập> <số thứ tự>..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MAU = [(0, 255, 0), (0, 0, 255), (255, 0, 255), (255, 200, 0), (0, 200, 255), (255, 80, 80)]


def bang(ra, tens, tep, cot=4, rong=400, vien=True):
    ra = Path(ra)
    o = []
    for tap, ten in tens:
        a = cv2.imread(str(ra / "images" / tap / f"{ten}.jpg"))
        t = json.loads((ra / "meta" / tap / f"{ten}.json").read_text())
        if vien:
            for v in t["vat"]:
                cv2.polylines(a, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32) for p in v["da_giac"]], True, MAU[v["lop"] % len(MAU)], 1, cv2.LINE_AA)
        a = cv2.resize(a, (rong, rong * 9 // 16), interpolation=cv2.INTER_AREA)
        cv2.putText(a, f"{tap[:2]}{t['k']} {t['goc']} mt{t['moi_truong']} {t['den']}", (4, 13), 0, .42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(a, f"{tap[:2]}{t['k']} {t['goc']} mt{t['moi_truong']} {t['den']}", (4, 13), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        o.append(a)
    while len(o) % cot:
        o.append(np.zeros_like(o[0]))
    cv2.imwrite(str(tep), np.vstack([np.hstack(o[i:i + cot]) for i in range(0, len(o), cot)]), [cv2.IMWRITE_JPEG_QUALITY, 86])


if __name__ == "__main__":
    ra, tep, tap = sys.argv[1:4]
    bang(ra, [(tap, f"{tap}_{int(k):05d}") for k in sys.argv[4:]], tep)
