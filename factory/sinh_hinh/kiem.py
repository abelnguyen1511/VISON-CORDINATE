#!/usr/bin/env python3
"""Gộp COCO, data.yaml, thống kê, kiểm tra và 4 bảng xem trước.   kiem.py [--ra <thư mục>] [--doi_chieu 60]"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from canh import CAM, IT_NHAT, MOI_TRUONG, RIENG, TI_IT_NHAT
from tao import RA, TAP, ghi
from thuc import THAT, so_sanh
from vat_dich import LA_BA, TEN
from xem import bang

W, H = 640, 360


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def mot(viec):
    """Kiểm một hình. Trả về (tin, md5, hình thu nhỏ, lỗi, [(lớp, IoU YOLO, IoU COCO)], số đo độ mịn)."""
    ra, tap, ten = viec
    ra, loi, kq = Path(ra), [], []
    t = json.loads((ra / "meta" / tap / f"{ten}.json").read_text())
    b = (ra / "images" / tap / f"{ten}.jpg").read_bytes()
    a = cv2.imdecode(np.frombuffer(b, np.uint8), 1)
    idm = cv2.imread(str(ra / "id" / tap / f"{ten}.png"), 0)
    if a is None or a.shape != (H, W, 3) or idm is None or idm.shape != (H, W):
        return t, "", None, [f"{ten}: hỏng hình"], [], None
    dong = (ra / "labels" / tap / f"{ten}.txt").read_text().split("\n")[:-1]
    if len(dong) != len(t["vat"]):
        loi.append(f"{ten}: số dòng nhãn lệch")
    if set(np.unique(idm)) - {0} != {v["ma"] for v in t["vat"]}:
        loi.append(f"{ten}: ảnh số hiệu và danh sách vật không khớp")
    for l, v in zip(dong, t["vat"]):
        c, *p = l.split()
        p = np.array(p, float).reshape(-1, 2)
        if int(c) != v["lop"] or len(p) < 3 or p.min() < 0 or p.max() > 1:
            loi.append(f"{ten}: đa giác YOLO sai")
        that = idm == v["ma"]
        if that.sum() < IT_NHAT * .98 or v["ti_le_thay"] < TI_IT_NHAT:
            loi.append(f"{ten}: vật quá nhỏ vẫn có nhãn")
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(p * [W, H]).astype(np.int32)], 1)
        i1 = iou(m > 0, that)
        m[:] = 0
        for q in v["da_giac"]:
            q = np.array(q).reshape(-1, 2)
            if len(q) < 3 or q.min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H or cv2.contourArea(q.astype(np.float32)) <= 0:
                loi.append(f"{ten}: đa giác COCO sai")
            cv2.fillPoly(m, [q.astype(np.int32)], 1)
        kq.append((v["lop"], i1, iou(m > 0, that), int(that.sum())))
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    return t, hashlib.md5(b).hexdigest(), cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel(), loi, kq, (float(g.mean()), float(g.std()))


def gan_trung(X, nguong=2.0):
    """Số cặp hình có hình thu nhỏ 32 x 18 lệch nhau dưới `nguong` mức (trung bình bình phương), và khoảng cách nhỏ nhất."""
    X = np.asarray(X, np.float32)
    n2, dem, nho = (X * X).sum(1), 0, 1e9
    for i in range(0, len(X), 500):
        d = n2[i:i + 500, None] + n2[None] - 2 * X[i:i + 500] @ X.T
        d[np.arange(len(d)), np.arange(i, i + len(d))] = 1e12
        d = np.sqrt(np.maximum(d, 0) / X.shape[1])
        dem += int((d < nguong).sum())
        nho = min(nho, float(d.min()))
    return dem // 2, round(nho, 2)


def pc(L):
    v = np.array(L)
    return dict(so=len(v), trung_binh=round(float(v.mean()), 4), p1=round(float(np.percentile(v, 1)), 4), thap_nhat=round(float(v.min()), 4)) if len(L) else {}


def dem(L):
    return dict(sorted(Counter(map(str, L)).items(), key=lambda q: (len(q[0]) if q[0].isdigit() else 0, q[0])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ra", default=str(RA))
    p.add_argument("--doi_chieu", type=int, default=90, help="số hình dựng lại để so với Open3D")
    o = p.parse_args()
    ra = Path(o.ra).resolve()
    viec, loi = [], []
    for tap in TAP:
        bo = {d: {f.stem for f in (ra / d / tap).glob("*." + e)} for d, e in (("images", "jpg"), ("labels", "txt"), ("meta", "json"), ("id", "png"))}
        if len(set(map(frozenset, bo.values()))) != 1:
            loi.append(f"{tap}: hình / nhãn / meta / id không khớp một-một: " + str({k: len(v) for k, v in bo.items()}))
        viec += [(str(ra), tap, t) for t in sorted(bo["meta"] & bo["images"] & bo["labels"] & bo["id"])]
    with mp.get_context("spawn").Pool(5) as pool:
        R = pool.map(mot, viec, chunksize=20)
    T = [r[0] for r in R]
    loi += [x for r in R for x in r[3]]
    trung = sum(n - 1 for n in Counter(r[1] for r in R).values())
    gan, gan_nhat = gan_trung([r[2] for r in R if r[2] is not None])

    for tap in TAP:
        img, ann = [], []
        for i, t in enumerate(x for x in T if x["tap"] == tap):
            img.append(dict(id=i + 1, file_name=f"images/{tap}/{t['ten']}.jpg", width=W, height=H, view=t["goc"], environment=t["moi_truong"]))
            for v in t["vat"]:
                ann.append(dict(id=len(ann) + 1, image_id=i + 1, category_id=v["lop"], segmentation=v["da_giac"], area=v["thay_px"], bbox=v["hop"], iscrowd=0, visible_fraction=v["ti_le_thay"]))
        ghi(ra / f"coco_{tap}.json", json.dumps(dict(images=img, annotations=ann, categories=[dict(id=i, name=n) for i, n in enumerate(TEN)])).encode())
    ghi(ra / "data.yaml", f"path: {ra}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n".encode() + "".join(f"  {i}: {n}\n" for i, n in enumerate(TEN)).encode())

    tk = dict(so_loi=len(loi), loi=loi[:50], hinh_trung_byte=trung, cap_hinh_gan_nhu_trung=gan, hai_hinh_giong_nhau_nhat_lech_muc_xam=gan_nhat, so_hinh={})
    for tap in TAP:
        S = [t for t in T if t["tap"] == tap]
        V = [(t, v) for t in S for v in t["vat"]]
        but = [v for t, v in V if "doi_3d" in v and t["goc"] != "tren"]      # bút và các vật thuôn dài khác
        n = max(len(but), 1)
        tk["so_hinh"][tap] = dict(
            hinh=len(S), vat={TEN[c]: sum(v["lop"] == c for _, v in V) for c in range(len(TEN))}, goc=dem(t["goc"] for t in S),
            vat_theo_goc={g: {TEN[c]: sum(v["lop"] == c and t["goc"] == g for t, v in V) for c in range(len(TEN))} for g in CAM},
            moi_truong={f"{k} {MOI_TRUONG[k]}": c for k, c in sorted(Counter(t["moi_truong"] for t in S).items())}, den=dem(t["den"] for t in S),
            so_vat_dat_moi_hinh=dem(t["so_dat"] for t in S), hinh_khong_dat_vat=sum(t["so_dat"] == 0 for t in S), hinh_khong_nhan=sum(not t["vat"] for t in S),
            hinh_co_tay_nguoi=sum(any(":tay" in x or ":gang" in x for x in t["tay"]) for t in S), hinh_co_tay_kep=sum(any("robot" in x for x in t["tay"]) for t in S), hinh_co_tam_phu=sum("phu" in t["tay"] for t in S),
            vat_bi_che_hoac_cat_tren_5pt=sum(v["ti_le_thay"] < .95 for _, v in V), vat_thay_duoi_nua=sum(v["ti_le_thay"] < .5 for _, v in V),
            vat_nam_tren_vat_khac_hoac_do=sum(v["cach"] != "cam" and v["day"] > 1.5 for _, v in V), vat_cham_vat_dich_khac=sum(bool(v["cham_voi"]) for _, v in V), vat_nghieng=sum(v["cach"] != "cam" and v["mat"] == "nghieng" for _, v in V), vat_cam_treo=sum(v["cach"] == "cam" for _, v in V),
            vat_bo_nhan={TEN[c]: dict(bi_che_het=sum(v["lop"] == c and v["thay_px"] == 0 for t in S for v in t["bo"]), qua_nho=sum(v["lop"] == c and v["thay_px"] > 0 for t in S for v in t["bo"])) for c in range(len(TEN))},
            mat_dat={TEN[c]: dem(v["mat"] if v["cach"] != "cam" else "cam" for _, v in V if v["lop"] == c) for c in range(len(TEN))},
            but_nhin_tu_ban=len(but), but_dau_doi_3d_25=sum(v["doi_3d"] <= 25 for v in but), ti_le_but_dau_doi_3d_25=round(sum(v["doi_3d"] <= 25 for v in but) / n, 3),
            but_dau_doi_ngang_25=sum(v["doi_ngang"] <= 25 for v in but), ti_le_but_dau_doi_ngang_25=round(sum(v["doi_ngang"] <= 25 for v in but) / n, 3), but_dau_doi_huong_ngoi_ve_camera=sum(v["doi_3d"] <= 25 and v.get("dau_toi", False) for v in but))
    dat = [v for t in T for v in t["vat"] + t["bo"] if v["cach"] != "cam"]
    cam_ = [v for t in T for v in t["vat"] + t["bo"] if v["cach"] == "cam"]
    tk["vat_ly"] = dict(lun_vao_nhau_mm=dict(trung_vi=float(np.median([v["lun"] for v in dat])), p99=round(float(np.percentile([v["lun"] for v in dat], 99)), 3), lon_nhat=max(v["lun"] for v in dat)), thap_hon_ban_mm=round(-min(v["day"] for v in dat), 2),
                        vat_cam_treo_lun_vao_vat_khac_mm=max([v["lun"] for v in cam_] or [0]))
    hv, hd = ({t: {x[k] for x in T if x["tap"] == t} for t in TAP} for k in ("hat_van", "hat_den"))
    tk["hat_dung_chung_giua_cac_tap"] = sum(len(s[a] & s[b]) for s in (hv, hd) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))) + len(set().union(*hv.values()) & set().union(*hd.values()))
    tk["moi_truong_rieng"] = {t: sorted({x["moi_truong"] for x in T if x["tap"] == t} - {x["moi_truong"] for x in T if x["tap"] == "train"}) for t in ("val", "test")}
    tk["moi_truong_rieng_dung_cho"] = all(all(x["tap"] == t for x in T if x["moi_truong"] == m) for t, m in RIENG.items())
    for ten, i in (("iou_yolo_voi_anh_so_hieu", 1), ("iou_coco_voi_anh_so_hieu", 2)):
        tk[ten] = {TEN[c]: pc([v[i] for r in R for v in r[4] if v[0] == c]) for c in range(len(TEN))}
    tk["nhan_iou_yolo_duoi_0.9"] = dict(so=sum(v[1] < .9 for r in R for v in r[4]), co_trung_vi_px=int(np.median([v[3] for r in R for v in r[4] if v[1] < .9] or [0])))
    S = [r[5] for r in R if r[5]]
    tk["hinh_gan_den_kit_hoac_chay_trang"] = sum(m < 12 or m > 243 or s < 4 for m, s in S)
    tk["so_voi_hinh_that_train"] = so_sanh(ra, T) if LA_BA and (THAT / "labels").exists() else "không có hình thật để so"
    ghi(ra / "thong_ke.json", json.dumps(tk, ensure_ascii=False, indent=1).encode())

    g = np.random.default_rng(5)
    for i, (tap, loc) in enumerate((("train", lambda t: t["moi_truong"] <= 4), ("train", lambda t: t["moi_truong"] > 4), ("val", lambda t: True), ("test", lambda t: True))):
        S = [t for t in T if t["tap"] == tap and loc(t)]
        if S:
            bang(ra, [(tap, S[j]["ten"]) for j in g.choice(len(S), min(16, len(S)), replace=False)], ra / f"xem_truoc_{i + 1}.jpg")

    if o.doi_chieu:                                              # dựng lại một ít hình, so nhãn với Open3D
        import doi_chieu
        c = [T[j] for j in g.choice(len(T), min(o.doi_chieu, len(T)), replace=False)]
        r = doi_chieu.chay(ra, [(t["tap"], t["k"]) for t in c])
        tk["doi_chieu_open3d"] = dict(so_hinh=len(r), dung_lai_trung_khit_tep_da_luu=sum(x[1] for x in r), iou={TEN[c]: pc([v for x in r for l, v in x[2] if l == c]) for c in range(len(TEN))})
        ghi(ra / "thong_ke.json", json.dumps(tk, ensure_ascii=False, indent=1).encode())
    so = {t: v["hinh"] for t, v in tk["so_hinh"].items()}
    import doc_truoc
    ghi(ra / "DOC_TRUOC.md", doc_truoc.viet(tk).encode())
    ngan = {k: v for k, v in tk.items() if k not in ("so_voi_hinh_that_train", "so_hinh")}
    print(json.dumps(ngan, ensure_ascii=False, indent=1))
    print(f"số hình: {so}", "-", "KHÔNG LỖI" if not loi and not trung and not tk["hat_dung_chung_giua_cac_tap"] else f"CÓ LỖI: {len(loi)}")
    sys.exit(bool(loi))
