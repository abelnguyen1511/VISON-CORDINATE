#!/usr/bin/env python3
"""Train mạng tách viền mini. Có hình thật (that_train, that_val) thì học lẫn, không có thì học riêng hình giả lập. Đứt giữa chừng thì chạy lại lệnh cũ là học tiếp.

    python train.py --ra THU_MUC --than repvgg_a1.safetensors [--hoc_tiep_tu ../model/mini.pt] [--co repvgg_a1] [--epochs 56] [--batch 8]
    --thuoc 48   chỉ học thuộc 48 hình rồi chấm trên chính chúng, để thử mạng
    --it 40      chạy thử cả vòng (train, chấm, ghi, học tiếp) với 40 hình
"""
import argparse
import copy
import gc
import math
import shutil
import time
from pathlib import Path

import cv2
import torch
import torch.nn as nn

from cham_ky import cham
from du_lieu import TEN, Bo, gom, hinh
from mang import MangVien, lay_lai, mat_mat, nap_than


def gom_ong(b):
    """/dev/shm nhỏ (máy thuê hay chỉ có 64 MB): gửi hình về bằng ống dưới dạng numpy thay vì bộ nhớ chung."""
    x, n = gom(b)
    return x.numpy(), {k: v.numpy() for k, v in n.items()}


def diem(m, tep):
    """Chấm để chọn bản tốt: trung bình AP50 và AP50-95 của viền. Bản 1 chọn theo IoU ở ngưỡng 0,3 nên sót hay thấy một vật của 13 hình thật đã lấn át cả 200 hình giả."""
    m.eval()
    k = cham(m, tep, .45)
    return " | ".join([f"AP {k['tb'][0]:.3f}/{k['tb'][1]:.3f}"] + [f"{t} {k['tim'][t]} AP {a[0]:.3f}/{a[1]:.3f}" for t, a in k["ap50_ap5095"].items()] + [f"nhầm {sum(k['nham'].values())}"]), sum(k["tb"]) / 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ra", type=Path, required=True)
    p.add_argument("--than", help="thân ImageNet; không cần nếu có --hoc_tiep_tu")
    p.add_argument("--hoc_tiep_tu", type=Path, help="lấy trọng số của một bản đã train (như ../model/mini.pt) làm điểm xuất phát")
    p.add_argument("--epochs", type=int, default=56)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--co", default="repvgg_a1")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--thuoc", type=int, default=0)
    p.add_argument("--it", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tho", type=int, default=2, help="số tiến trình nạp hình")
    a = p.parse_args()
    a.ra.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.manual_seed(a.seed)
    if Path("/etc/nv_tegra_release").exists():
        torch.cuda.set_per_process_memory_fraction(2.7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)      # RAM dùng chung với chương trình camera: chạm trần thì PyTorch tự trả phần đang giữ
    if a.thuoc:
        t = hinh("that_train")
        tep = t[::max(1, len(t) * 2 // a.thuoc)][:a.thuoc // 2]
        tep += hinh("gia_train")[:a.thuoc - len(tep)]
        kiem = {"đã học": (1., tep)}
    else:
        tep = hinh("that_train") * 4 + hinh("gia_train")
        kiem = {t: q for t, q in {"thật": (.25, hinh("that_val")), "giả": (.75, hinh("gia_val"))}.items() if q[1]}      # 39 vật thật và 335 vật giả: tập nhỏ nhiễu hơn nên nhẹ hơn
    if not tep or not all(f for _, f in kiem.values()) or not kiem:
        raise SystemExit("Chưa có hình: đặt hình vào that_train và that_val của tác vụ, hoặc sinh hình bằng factory.py chay")
    print(f"{len(TEN)} vật: {', '.join(TEN)} | {len(tep)} lượt hình một vòng | chấm trên: {', '.join(kiem)}", flush=True)
    la = {int(l.split()[0]) for f in dict.fromkeys(tep + [f for _, q in kiem.values() for f in q]) for l in (f.parents[1] / "labels" / f"{f.stem}.txt").read_text().splitlines()} - set(range(len(TEN)))
    if la:
        raise SystemExit(f"nhãn có lớp {sorted(la)} nhưng chỉ khai {len(TEN)} vật: sửa vat.txt")
    if a.it:
        tep, kiem = tep[::max(1, len(tep) // a.it)], {t: (h, f[::max(1, len(f) // a.it)]) for t, (h, f) in kiem.items()}
    m = MangVien(lop=len(TEN), than=a.co)
    if a.than:
        nap_than(m, a.than)
    elif not a.hoc_tiep_tu:
        raise SystemExit("cần --than hoặc --hoc_tiep_tu")
    if a.hoc_tiep_tu:
        print("học tiếp từ", a.hoc_tiep_tu, "| vật mới:", ", ".join(lay_lai(m, a.hoc_tiep_tu, TEN)) or "không có")
    m = m.cuda().to(memory_format=torch.channels_last)
    than = {id(q) for q in m.than.parameters()}
    nhom = {}
    for q in m.parameters():                                                  # thân đã học sẵn: bước học bằng 1/5; bias và chuẩn hoá: không phạt trọng số
        nhom.setdefault((.2 if id(q) in than else 1., .01 if q.ndim > 1 else 0.), []).append(q)
    o = torch.optim.AdamW([dict(params=q, he=h, weight_decay=w) for (h, w), q in nhom.items()], lr=a.lr)
    e = copy.deepcopy(m)
    nap = torch.utils.data.DataLoader(Bo(tep, not a.thuoc), a.batch, shuffle=True, num_workers=a.tho, collate_fn=gom if shutil.disk_usage("/dev/shm").free > 2**30 else gom_ong, drop_last=True, persistent_workers=True)
    T, b, dau, nhat = a.epochs * len(nap), 0, 0, -1.
    if (a.ra / "cuoi.pt").exists():
        s = torch.load(a.ra / "cuoi.pt", weights_only=False)
        m.load_state_dict(s["m"]), e.load_state_dict(s["e"]), o.load_state_dict(s["o"])
        dau, b, nhat = s["ep"], s["b"], s["nhat"]
    SE, SM = ([v for v in q.state_dict().values() if v.is_floating_point()] for q in (e, m))      # trỏ thẳng vào hai mạng: bản trung bình cập nhật một lệnh cho cả loạt thay vì từng tensor
    torch.manual_seed(a.seed * 1000 + dau)                                                    # chạy lại thì xáo hình khác, không lặp thứ tự cũ

    def buoc(x, n):
        o.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            ra = m(x)
        l, d = mat_mat(ra, n)
        l.backward()
        return float(l.detach()), d

    for ep in range(dau, a.epochs):
        m.train()
        m.than.eval()                                                         # batch nhỏ: giữ nguyên thống kê chuẩn hoá của thân
        t0, S = time.time(), {}
        for x, n in nap:
            if not torch.is_tensor(x):
                x, n = torch.from_numpy(x), {k: torch.from_numpy(v) for k, v in n.items()}
            f = min(1, (b + 1) / min(200, T / 10)) * (.02 + .98 * (1 + math.cos(math.pi * b / T)) / 2)
            for g in o.param_groups:
                g["lr"] = a.lr * g["he"] * f
            x, n = x.cuda(non_blocking=True).to(memory_format=torch.channels_last).float() / 255, {k: v.cuda(non_blocking=True) for k, v in n.items()}
            for lan in range(4):
                try:
                    l, d = buoc(x, n)
                    break
                except RuntimeError as loi:                                   # trên Jetson hết bộ nhớ GPU hiện ra thành lỗi NVML
                    if lan == 3 or not ("NVML" in str(loi) or "out of memory" in str(loi)):
                        raise
                    chu = str(loi)[:60]
                print(f"thiếu bộ nhớ GPU ở bước {b}, dọn rồi thử lại lần {lan + 1}: {chu}", flush=True)
                o.zero_grad(set_to_none=True)
                gc.collect(), torch.cuda.empty_cache(), time.sleep(2)
            nn.utils.clip_grad_norm_(m.parameters(), 10.)
            if not math.isfinite(l):
                raise SystemExit(f"loss hỏng ở bước {b}: {d}")
            o.step()
            b += 1
            r = min(.998, (1 + b) / (10 + b))
            with torch.no_grad():
                torch._foreach_lerp_(SE, SM, 1 - r)
            for k, v in d.items():
                S[k] = S.get(k, 0) + v / len(nap)
        dong = f"{ep + 1}/{a.epochs} {time.time() - t0:.0f}s " + " ".join(f"{k} {v:.3f}" for k, v in S.items()) + f" | GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} giữ {torch.cuda.max_memory_reserved() / 2**30:.2f} GB"
        if (ep + 1) % (a.epochs if a.thuoc else 5) == 0 or ep + 1 == a.epochs:
            k = {t: diem(e, f) for t, (_, f) in kiem.items()}
            torch.cuda.empty_cache()
            dong += "".join(f"\n    {t}: {v[0]}" for t, v in k.items())
            tb = sum(kiem[t][0] * v[1] for t, v in k.items())
            dong += f"\n    điểm chọn {tb:.4f}"
            if tb > nhat:
                nhat = tb
                torch.save(dict(e=e.state_dict(), than=a.co, ten=TEN, ep=ep + 1), a.ra / "tot.pt")
        print(dong, flush=True)
        with open(a.ra / "nhat_ky.txt", "a") as g:
            g.write(dong + "\n")
        if not a.thuoc:
            torch.save(dict(m=m.state_dict(), e=e.state_dict(), o=o.state_dict(), ep=ep + 1, b=b, nhat=nhat), a.ra / "tam.pt")
            (a.ra / "tam.pt").replace(a.ra / "cuoi.pt")
