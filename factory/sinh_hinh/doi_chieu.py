"""Đối chiếu nhãn với một phần mềm dò tia khác (Open3D, chạy trên CPU): dựng lại đúng cảnh từ hạt giống, bắn một tia qua tâm mỗi điểm ảnh.

Kiểm được hai việc: ảnh số hiệu do GPU vẽ có đúng hình học không, và dựng lại từ hạt giống có ra đúng tệp đã lưu không.
"""
import cv2
import numpy as np

import canh
import ve
from vat_dich import _o3d


def chay(ra, viec):
    """viec: [(tập, k)]. Trả về [(tên, trùng khít tệp đã lưu, [(lớp, IoU với Open3D)])]."""
    o3d, X, giu, goc = _o3d(), canh.Xuong(), {}, ve.May.canh
    W, H = canh.W, canh.H

    def canh_(s, m):
        giu["m"] = m
        return goc(s, m)
    ve.May.canh = canh_
    kq = []
    try:
        for tap, k in viec:
            ten = f"{tap}_{k:05d}"
            may = {}
            C0 = canh.Cam.__init__

            def nho(s, *a):
                C0(s, *a)
                may["c"] = s
            canh.Cam.__init__ = nho
            try:
                _, idm, tin, _ = canh.dung(X, tap, k, chup=False)
            finally:
                canh.Cam.__init__ = C0
            luu = cv2.imread(str(ra / "id" / tap / f"{ten}.png"), 0)
            c, L = may["c"], [m for m in giu["m"] if not (m.vl["cho"] if m.vl["cho"] is not None else m.ma == 0 and (m.vl["loai"] == ve.TRONG or m.vl["duc"] < .5))]
            s = o3d.t.geometry.RaycastingScene()
            for m in L:
                s.add_triangles(o3d.core.Tensor(m.V.reshape(-1, 3).astype(np.float32)), o3d.core.Tensor(np.arange(len(m.V) * 3).reshape(-1, 3).astype(np.uint32)))
            u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
            d = np.stack([(u - c.Kn[0, 2]) / c.Kn[0, 0], (v - c.Kn[1, 2]) / c.Kn[1, 1], np.ones_like(u)], -1) @ c.R
            r = s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c.C, d.shape), d], -1).astype(np.float32)))["geometry_ids"].numpy()
            ma = np.array([m.ma for m in L] + [0])
            z = ma[np.where(r == s.INVALID_ID, len(L), r).astype(np.int64)]
            kq.append((ten, bool(luu is not None and (luu == idm).all()), [(q["lop"], float(((z == q["ma"]) & (idm == q["ma"])).sum() / max(((z == q["ma"]) | (idm == q["ma"])).sum(), 1))) for q in tin["vat"]]))
    finally:
        ve.May.canh = goc
    return kq
