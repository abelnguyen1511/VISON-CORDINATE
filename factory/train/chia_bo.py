#!/usr/bin/env python3
"""Nối bộ hình do sinh_hinh/tao.sh làm ra vào chỗ train.py đọc.   chia_bo.py [thư mục bộ giả lập] [thư mục hình train]

Tạo <hình train>/gia_train, gia_val, gia_test (liên kết, không chép hình) và gia_test_doi_dau.json để chấm riêng bút chĩa vào camera.
"""
import json
import sys
from pathlib import Path

from du_lieu import G

gia = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "du_lieu/gia_lap").resolve()
ra = Path(sys.argv[2] if len(sys.argv) > 2 else G)
doi = {}
for t in ("train", "val", "test"):
    (ra / f"gia_{t}").mkdir(parents=True, exist_ok=True)
    for d in ("images", "labels"):
        k = ra / f"gia_{t}" / d
        if k.is_symlink():
            k.unlink()
        elif k.exists():
            sys.exit(f"{k} là thư mục có sẵn, không đụng vào. Dời nó đi rồi chạy lại.")
        k.symlink_to(gia / d / t)
    print(f"gia_{t}: {len(list((gia / 'images' / t).glob('*.jpg')))} hình")
for f in sorted((gia / "meta/test").glob("*.json")):
    j = json.loads(f.read_text())
    doi[f.stem] = [j["goc"] != "tren" and v["lop"] == 1 and v["doi_3d"] <= 25 for v in j["vat"]]
(ra / "gia_test_doi_dau.json").write_text(json.dumps(doi))
