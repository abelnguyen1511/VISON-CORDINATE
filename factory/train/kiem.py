#!/usr/bin/env python3
"""Kiểm mạng bằng số, không cần train.  kiem.py repvgg_a1.safetensors [repvgg_a1]"""
import sys

import timm
import torch
from safetensors.torch import load_file

from du_lieu import RONG, CAO, TEN, Bo, gom, hinh
from mang import BUOC, DL, K, TB, MangVien, mat_mat, nap_than

ten = sys.argv[2] if len(sys.argv) > 2 else "repvgg_a1"
torch.manual_seed(0)
goc = timm.create_model(ten, pretrained=False, features_only=True, out_indices=(1, 2, 3)).eval()
goc.load_state_dict({k.replace("stages.", "stages_"): v for k, v in load_file(sys.argv[1]).items() if "stages.3" not in k and "head" not in k}, strict=False)
m = MangVien(lop=len(TEN), than=ten)
nap_than(m, sys.argv[1])
bo = Bo(hinh("gia_train") or hinh("that_train"), dan=1.)
if not len(bo):
    sys.exit("Chưa có hình: chạy factory.py chay trước, và đặt BO_HINH là thư mục tác vụ")
lo = gom([bo[i % len(bo)] for i in (0, 7, 30)])            # loss và đạo hàm trên hình thật sự, có dán che; và một lô không có vật nào
rong = {k: v[:0] if k != "phu" else v * 0 for k, v in lo[1].items()}
m.train(), m.than.eval()
for t, n in (("có vật", lo[1]), ("không vật", rong)):
    m.zero_grad()
    l, d = mat_mat(m(lo[0].float() / 255), n)
    l.backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    print(f"loss {t}: {float(l.detach()):.2f}, {len(n['lop'])} vật, hữu hạn: {bool(torch.isfinite(l)) and all(bool(torch.isfinite(q).all()) for q in g)}, {len(g)}/{len(list(m.parameters()))} tham số có đạo hàm")
m.zero_grad(set_to_none=True)
m.eval()
x = torch.rand(2, 3, 384, 640)
with torch.no_grad():                                                         # chấm viền theo điểm phải bằng hệt mặt nạ lúc chạy phóng lên 4 lần
    nen, q, py, px = torch.randn(1, K, CAO // 4, RONG // 4), torch.randn(1, 5, K), torch.randint(CAO, (500,)), torch.randint(RONG, (500,))
    to = torch.nn.functional.interpolate((q @ nen.flatten(2)).view(1, 5, CAO // 4, RONG // 4), scale_factor=4, mode="bilinear")[0, :, py, px]
    luoi = torch.stack([(px + .5) * 2 / RONG - 1, (py + .5) * 2 / CAO - 1], -1)[None, None]
    nho = (q @ torch.nn.functional.grid_sample(nen, luoi, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0])[0]
    print(f"điểm chấm viền lúc train so với mặt nạ lúc chạy, lệch lớn nhất: {float((to - nho).abs().max()):.1e} / {float(to.abs().max()):.1f}")
    m.so.bias[:4] += 60                                                       # hộp cực lớn: cạnh phải là số hữu hạn, đúng bằng softplus
    print("hộp khi đầu ra thô > 60:", float(m(x)[0][..., :4].abs().max()), "hữu hạn")
    m.so.bias[:4] -= 60
v = lambda a: a[..., 2:-2, 2:-2]                                              # bỏ viền: gộp trừ trung bình làm màu đệm mép khác đi, chỉ ảnh hưởng mép hình
with torch.no_grad():
    a = goc((x - torch.tensor(TB)[:, None, None]) / torch.tensor(DL)[:, None, None])
    b = m.than(x)
    print("thân so với bản gốc của tác giả, lệch lớn nhất trong lòng hình:", [f"{float((v(p)[..., 6:-6, 6:-6] - v(q)[..., 6:-6, 6:-6]).abs().max()):.1e} / {float(p.abs().max()):.1f}" for p, q in zip(a[:2], b[:2])])
    for n in m.modules():                                                     # cho thống kê BN của phần mới khác 0 và 1 rồi mới thử gộp
        if isinstance(n, torch.nn.BatchNorm2d) and float(n.running_mean.abs().max()) == 0:
            n.running_mean.normal_(0, .3), n.running_var.uniform_(.5, 2)
    truoc = m.tho(x)
    n0 = sum(p.numel() for p in m.parameters())
    m.gop()
    sau = m.tho(x)
    print("trước và sau khi gộp nhánh, lệch lớn nhất:", [f"{float((p - q).abs().max()):.1e} / {float(p.abs().max()):.1f}" for p, q in zip(truoc, sau)])
print(f"tham số lúc train {n0 / 1e6:.2f} triệu, lúc chạy {sum(p.numel() for p in m.parameters()) / 1e6:.2f} triệu")
mac = {}


def h(l, i, o):
    k = f"{l.kernel_size[0]}x{l.kernel_size[1]}"
    mac[k] = mac.get(k, 0) + o.numel() * l.weight[0].numel()
    mac["số lớp"] = mac.get("số lớp", 0) + 1


for l in m.modules():
    if isinstance(l, torch.nn.Conv2d):
        l.register_forward_hook(h)
with torch.no_grad():
    m(x[:1])
print({k: v if k == "số lớp" else f"{v / 1e9:.2f} GMAC" for k, v in mac.items()})
