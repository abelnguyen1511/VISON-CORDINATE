"""Mạng tách viền mini cho Jetson Orin Nano: hình -> từng vật kèm lớp, hộp, mặt nạ. Không cần lọc trùng (NMS) trên CPU.

Lúc chạy cả mạng chỉ có lớp 3x3 thường + ReLU (vài lớp 1x1 ở đầu ra), vì đó là loại lớp duy nhất dùng được gần hết tensor core
của con chip này. Độ rộng gấp đôi mỗi khi lưới giảm nửa nên lớp nào cũng nặng bằng nhau, và luôn là bội
của 16: một lệnh nhân ma trận FP16 lấy trọn 16 kênh vào thanh ghi, không có chỗ trống.

    thân   RepVGG tới tầng 1/16, trọng số ImageNet của tác giả (giấy phép MIT). Bỏ tầng 1/32 vì chỉ có vài lớp vật
    cổ     1/32 -> 1/16 -> 1/8, CỘNG thay vì nối kênh
    nền    K tấm mặt nạ chung ở tầng 1/4
    đầu    mỗi ô 1/8: điểm từng lớp (đỉnh nằm trên phần nhìn thấy của vật), bốn cạnh hộp, K hệ số. Mặt nạ của vật = tổng các tấm nhân hệ số

Lúc chạy bản 2 giống hệt bản 1 từng lớp một. Khác biệt chỉ nằm ở cách dạy: mat_mat và du_lieu.py.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.utils.model import reparameterize_model

BUOC, TOI_DA, K = 8, 10, 32
TB, DL = (.485, .456, .406), (.229, .224, .225)


class Rep(nn.Module):
    """Lúc train: 3x3 + 1x1 + đường tắt. Lúc chạy: gộp thành đúng một lớp 3x3 (RepVGG, arXiv 2101.03697)."""

    def __init__(s, a, b, buoc=1):
        super().__init__()
        s.buoc, s.gon = buoc, None
        s.ba = nn.Sequential(nn.Conv2d(a, b, 3, buoc, 1, bias=False), nn.BatchNorm2d(b))
        s.mot = nn.Sequential(nn.Conv2d(a, b, 1, buoc, bias=False), nn.BatchNorm2d(b))
        s.tat = nn.BatchNorm2d(b) if a == b and buoc == 1 else None

    def forward(s, x):
        if s.gon is not None:
            return F.relu(s.gon(x), True)
        y = s.ba(x) + s.mot(x)
        return F.relu(y + s.tat(x) if s.tat is not None else y, True)

    @torch.no_grad()
    def gop(s):
        k = s.ba[0].weight
        w, b = torch.zeros_like(k), torch.zeros_like(k[:, 0, 0, 0])
        nhanh = [(k, s.ba[1]), (F.pad(s.mot[0].weight, (1,) * 4), s.mot[1])]
        if s.tat is not None:
            i = torch.zeros_like(k)
            i[range(len(k)), range(len(k)), 1, 1] = 1
            nhanh.append((i, s.tat))
        for q, n in nhanh:
            t = n.weight / (n.running_var + n.eps).sqrt()
            w += q * t[:, None, None, None]
            b += n.bias - n.running_mean * t
        s.gon = nn.Conv2d(k.shape[1], k.shape[0], 3, s.buoc, 1).to(k.device)
        s.gon.weight.copy_(w), s.gon.bias.copy_(b)
        del s.ba, s.mot, s.tat
        s.ba = s.mot = s.tat = None


class MangVien(nn.Module):
    def __init__(s, lop=3, than="repvgg_a1"):
        super().__init__()
        s.ten = than
        s.than = timm.create_model(than, pretrained=False, features_only=True, out_indices=(1, 2, 3))
        a, b, c = s.than.feature_info.channels()                              # 64, 128, 256 với repvgg_a1
        s.x32 = nn.Sequential(Rep(c, c, 2), Rep(c, c))
        s.k16 = Rep(c, c)
        s.g8, s.k8 = nn.Conv2d(c, b, 1), Rep(b, b)
        s.g4, s.k4, s.nen = nn.Conv2d(b, a, 1), Rep(a, a), nn.Conv2d(a, K, 1)
        s.d_tam, s.d_so = Rep(b, b), Rep(b, b)
        s.tam, s.so = nn.Conv2d(b, lop, 1), nn.Conv2d(b, 4 + K, 1)
        s.phu = nn.Conv2d(b, lop, 1)                                          # chỉ dùng lúc train: mọi ô nằm trên vật đều được dạy lớp (YOLACT, arXiv 1904.02689)
        nn.init.constant_(s.tam.bias, -4.6), nn.init.constant_(s.phu.bias, -4.6)      # điểm ban đầu 0,01: phần lớn ô là nền
        nn.init.constant_(s.so.bias[:4], 5.)                                  # hộp ban đầu cỡ vật thật, 5 ô mỗi phía

    def tho(s, x):
        f4, f8, f16 = s.than(x)
        len_ = lambda a: F.interpolate(a, scale_factor=2.0, mode="nearest")
        p16 = s.k16(f16 + len_(s.x32(f16)))
        p8 = s.k8(f8 + len_(s.g8(p16)))
        ra = s.tam(s.d_tam(p8)), s.so(s.d_so(p8)), s.nen(s.k4(f4 + len_(s.g4(p8))))
        return (*ra, s.phu(p8)) if s.training else ra

    def forward(s, x):
        """x: RGB 0..1, 384x640 (trừ trung bình ImageNet đã gộp vào lớp đầu). Trả về (B,10,6) x1 y1 x2 y2 điểm lớp và (B,10,96,160) mặt nạ chưa qua sigmoid (> 0 là vật)."""
        if s.training:
            return s.tho(x)
        t, so, nen = s.tho(x)
        B, C, H, W = t.shape
        d = t.sigmoid()
        dinh = d * (F.max_pool2d(d, 5, 1, 2) == d).to(d.dtype)                # lọc riêng từng lớp: bút nằm đè lên mount thì cả hai còn nguyên
        v, j = dinh.flatten(1).topk(TOI_DA, 1)
        c, i = torch.div(j, H * W, rounding_mode="floor"), j % (H * W)
        q = so.flatten(2).gather(2, i[:, None].expand(-1, 4 + K, -1)).transpose(1, 2)
        p = (torch.stack([(i % W).to(q.dtype), torch.div(i, W, rounding_mode="floor").to(q.dtype)], -1) + .5) * BUOC
        z = q[..., :4]
        h = (F.relu(z) + torch.log(1 + torch.exp(-z.abs()))) * BUOC           # softplus viết lại: TensorRT FP16 tính log(1+exp(z)), tràn số khi z > 11,09 (cạnh hộp xa hơn 88 điểm ảnh)
        m = (q[..., 4:] @ nen.flatten(2)).view(B, TOI_DA, H * 2, W * 2)
        return torch.cat([p - h[..., :2], p + h[..., 2:], v[..., None], c[..., None].to(q.dtype)], -1), m

    def gop(s):
        """Gộp mọi nhánh lúc train thành lớp 3x3 đơn. Gọi trước khi xuất."""
        s.eval()
        s.than = reparameterize_model(s.than)
        for m in s.modules():
            if isinstance(m, Rep) and m.gon is None:
                m.gop()
        return s


@torch.no_grad()
def nap_than(m, tep):
    """Chép RepVGG ImageNet vào thân, đồng thời gộp phép trừ trung bình / chia độ lệch vào lớp đầu để đầu vào chỉ còn RGB 0..1."""
    from safetensors.torch import load_file
    g, d = {k.replace("stages.", "stages_"): v for k, v in load_file(tep).items()}, m.than.state_dict()
    thieu = [k for k in d if k not in g and not k.endswith("num_batches_tracked")]
    if thieu or any(d[k].shape != g[k].shape for k in d if k in g):
        raise ValueError(f"không khớp: thiếu {thieu[:4]}")
    m.than.load_state_dict({k: g.get(k, v) for k, v in d.items()})
    tb, dl = torch.tensor(TB), torch.tensor(DL)
    for n in m.than.stem.modules():
        if hasattr(n, "conv") and hasattr(n, "bn"):
            n.bn.running_mean += (n.conv.weight / dl[None, :, None, None]).sum((2, 3)) @ tb
            n.conv.weight /= dl[None, :, None, None]
    return sum(v.numel() for v in m.than.state_dict().values())


def mo(tep):
    """Mở tot.pt. Bản 1 không có nhánh phụ (chỉ dùng lúc train) nên thiếu nó thì vẫn nhận, thiếu thứ khác thì báo lỗi."""
    s = torch.load(tep, map_location="cpu", weights_only=True)
    m = MangVien(lop=len(s["e"]["tam.bias"]), than=s["than"])
    m.ten_lop = s.get("ten")                                                  # tên vật ghi lúc train; bản cũ không có
    k = m.load_state_dict(s["e"], strict=False)
    if k.unexpected_keys or any(not q.startswith("phu.") for q in k.missing_keys):
        raise ValueError(f"không khớp: {k}")
    return m.eval()


def lay_lai(m, tep, ten):
    """Chép trọng số của một bản đã train sang m. Lớp ra điểm từng vật chép theo tên: vật cũ dùng lại, vật mới học từ đầu. Trả về tên các vật mới."""
    g, d = mo(tep), m.state_dict()
    if g.ten != m.ten:
        raise SystemExit(f"{tep} dùng thân {g.ten}, đang train {m.ten}")
    cu, k = g.ten_lop or ["camera_mount", "but", "hop_tai_nghe"], g.state_dict()
    for t in ("tam.weight", "tam.bias", "phu.weight", "phu.bias"):
        q = torch.randn_like(d[t]) * .01 if t.endswith("weight") else torch.full_like(d[t], -4.6)
        for i, n in enumerate(ten):
            if n in cu:
                q[i] = k[t][cu.index(n)]
        k[t] = q
    m.load_state_dict(k)
    return [n for n in ten if n not in cu]


def mat_mat(ra, n):
    """n, M vật trong cả lô: hinh, lop (M); o (M,25,2) ô hàng, cột nằm trên vật; u (M,25) mức ưu tiên theo khoảng cách tới trọng tâm, 0 = chỗ trống; hop (M,4) x1 y1 x2 y2 (ô);
    diem (M,P,2) điểm chấm viền, toạ độ -1..1 của cả hình, D_MEP điểm đầu nằm sát mép; nh (M,P) điểm đó có thuộc vật không; nang (M,P) diện tích nó đại diện; phu (B,C,H,W) phần diện tích từng lớp."""
    from du_lieu import D_MEP
    t, so, nen, phu = (a.float() for a in ra)
    C, H, W = t.shape[1:]
    l_phu = F.binary_cross_entropy_with_logits(phu, n["phu"], reduction="none").sum(1).mean()
    b, c, M = n["hinh"], n["lop"], len(n["lop"])
    p, dg = t.sigmoid().clamp(1e-5, 1 - 1e-5), torch.zeros(t.shape, device=t.device)
    if M:
        y, x = n["o"].unbind(-1)
        q = so[b[:, None], :, y, x]                                           # (M,25,4+K)
        h, g = F.softplus(q[..., :4]), n["hop"][:, None]
        g = torch.stack([x + .5 - g[..., 0], y + .5 - g[..., 1], g[..., 2] - x - .5, g[..., 3] - y - .5], -1).clamp(min=.01)
        giao = (torch.min(h[..., 0], g[..., 0]) + torch.min(h[..., 2], g[..., 2])) * (torch.min(h[..., 1], g[..., 1]) + torch.min(h[..., 3], g[..., 3]))
        dt = lambda k: (k[..., 0] + k[..., 2]) * (k[..., 1] + k[..., 3])
        iou = giao / (dt(h) + dt(g) - giao).clamp(min=1e-3)
        with torch.no_grad():                                                 # mạng tự chọn ô làm đỉnh trong các ô trên vật: điểm^0,2 x IoU^0,8 (DeFCN, arXiv 2012.03544), nhân mức ưu tiên
            hang = n["u"] * p[b[:, None], c[:, None], y, x] ** .2 * iou.clamp(min=.01) ** .8
            i = torch.arange(M, device=t.device)
            cy, cx = y[i, hang.argmax(1)], x[i, hang.argmax(1)]
            nang, k = hang.topk(9, 1)                                         # hộp và mặt nạ học ở 9 ô tốt nhất
            nang = nang / nang.sum(1, keepdim=True) / M
            Y, X = torch.arange(H, device=t.device)[None, :, None], torch.arange(W, device=t.device)[None, None]
            r = (.09 * dt(g[:, 0]).sqrt()).clamp(min=.8)[:, None, None]
            G = torch.exp(-((X - cx[:, None, None]) ** 2 + (Y - cy[:, None, None]) ** 2) / (2 * r * r))
            dg.view(-1, H, W).index_reduce_(0, b * C + c, G, "amax")
            dg[b, c, cy, cx] = 1
    l_tam = -torch.where(dg.eq(1), (1 - p) ** 2 * p.log(), (1 - dg) ** 4 * p ** 2 * (1 - p).log()).sum() / max(M, 1)
    if not M:
        return l_tam + l_phu + (so.sum() + nen.sum()) * 0, dict(tam=float(l_tam.detach()), phu=float(l_phu.detach()))
    l_hop = ((1 - iou.gather(1, k)) * nang).sum()
    # chấm viền đúng chỗ lúc chạy sẽ cắt: nội suy các tấm nền tới từng điểm ảnh rồi mới nhân hệ số (bằng hệt phóng mặt nạ lên 4 lần), nhãn lấy ở độ phân giải gốc
    tam = F.grid_sample(nen[b], n["diem"][:, None], mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]
    z = q[..., 4:].gather(1, k[..., None].expand(-1, -1, K)) @ tam            # (M,9,P)
    N, w = n["nh"][:, None].expand_as(z), n["nang"][:, None]
    e = F.binary_cross_entropy_with_logits(z, N, reduction="none")
    l_bce = ((e * w).sum(-1) / w.sum(-1) * nang).sum()
    l_mep = (e[..., :D_MEP].mean(-1) * nang).sum()
    s = z.sigmoid() * w
    l_dice = ((1 - (2 * (s * N).sum(-1) + 1) / (s.sum(-1) + (w * N).sum(-1) + 1)) * nang).sum()
    d = dict(tam=l_tam, phu=l_phu, hop=2 * l_hop, bce=1.5 * l_bce, mep=1.5 * l_mep, dice=2 * l_dice)
    return sum(d.values()), {k: float(v.detach()) for k, v in d.items()}
