#!/usr/bin/env python3
"""Đổi EdgeTAM (mạng theo dõi vật) sang ba tệp ONNX cỡ cố định, để dựng engine TensorRT cho chương trình `vien` (rust/src/edgetam.rs).

    python3 thu_nghiem/xuat_edgetam.py <thư mục ra> [rộng cao]

    /usr/src/tensorrt/bin/trtexec --onnx=<tên>.onnx --saveEngine=<tên>.engine --fp16 --memPoolSize=workspace:1024

Cần torch, transformers, timm, onnx. Trọng số lấy từ yonigozlan/EdgeTAM-hf, hay từ thư mục ghi trong biến EDGETAM. Dựng engine trên chính máy sẽ chạy,
mỗi lần một tệp (mỗi tệp 5 tới 8 phút, có lúc hết 2,8 GB RAM), rồi chép cả ba vào du_lieu/mang. Dựng xong phải so kết quả của engine với tệp ONNX: TensorRT có
thể tính sai mà không báo gì. Thử nhanh một mạng nhỏ: polygraphy run <tên>.onnx --onnxrt --trt --fp16

- edgetam_nhin: xem ảnh, ra ba bản đặc trưng thô, vừa, mịn.
- edgetam_dat: ghi nhớ một vật từ mặt nạ cho trước.
- edgetam_tim: tìm lại một vật từ 7 lần nhớ và 16 dấu gọn, kèm phần nhớ mới.

Mạng gốc chỉ nhận ảnh vuông 1024 x 1024. Ở đây rộng, cao tuỳ ý miễn chia hết cho 256: camera ở chế độ 60 hình/giây chỉ đưa 1280 x 720 giữa khung hình, thu
về 768 x 512 là vừa khít và chỉ còn 37% số điểm.
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import EdgeTamVideoModel
from transformers.models.edgetam_video import modeling_edgetam_video as goc

LAN, DAU = 7, 16  # mỗi vật mấy lần nhớ, mấy dấu gọn
C = 256


def gon_hai_chieu(s, h):
    """Bản gốc của bước này chỉ chạy được từng vật một, trên ảnh vuông."""
    b, c, cao, rong = h.shape
    n = int(s.num_latents_2d**0.5)
    o = s.latents_2d.unsqueeze(0).repeat(b, 1, 1).reshape(-1, 1, c)
    x = h.permute(0, 2, 3, 1).reshape(b, n, cao // n, n, rong // n, c).permute(0, 1, 3, 2, 4, 5).reshape(b * n * n, -1, c)
    for lop in s.layers:
        o = lop(o, x, positional_encoding=None)
    o = s.layer_norm(o.reshape(b, n * n, c))
    return o, torch.zeros_like(o)


def mang_con(s, x):
    """Mấy lớp nhân ma trận nối nhau, viết bằng tích chập 1 x 1. TensorRT 10.3 (JetPack 6) tính sai mà không báo khi hai phép nhân ma trận chỉ có một hàng đi liền
    nhau, đúng cảnh ở đây vì mỗi lượt một vật. NVIDIA sửa lỗi này ở bản 10.4."""
    dau, c = x.shape[:-1], x.shape[-1]
    x = x.reshape(1, -1, c).transpose(1, 2).unsqueeze(-1)
    lop = [s.proj_in, *s.layers, s.proj_out]
    for i, l in enumerate(lop):
        x = F.conv2d(x, l.weight[:, :, None, None], l.bias)
        x = s.activation(x) if i + 1 < len(lop) else x
    x = x.squeeze(-1).transpose(1, 2).reshape(*dau, -1)
    return torch.sigmoid(x) if s.sigmoid_output else x


def toa_do(cao, rong):
    y, x = torch.meshgrid(torch.arange(cao), torch.arange(rong), indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], -1).float()


def dat_co(m, rong, cao):
    """Chỉnh những chỗ của mạng phụ thuộc cỡ ảnh. Trả về mã vị trí của các ô trên ảnh, và của 512 mẩu trong một lần nhớ."""
    h, w = cao // 16, rong // 16
    m.prompt_encoder.image_embedding_size, m.prompt_encoder.mask_input_size = (h, w), (4 * h, 4 * w)
    a, o = m.memory_attention, toa_do(h, w)
    # lúc hỏi trí nhớ thì vị trí vẫn phải trải từ 0 tới 63 như lúc mạng được huấn luyện
    hoi = (o + 0.5) * 64 / torch.tensor([w, h]) - 0.5
    a.xoay, a.xoay_hoi, a.xoay_nho = (a.rotary_emb(v, v) for v in (o, hoi, toa_do(16, 16)))
    vt = m.vision_encoder(torch.zeros(1, 3, cao, rong), return_dict=True).fpn_position_encoding[-1].flatten(2).permute(2, 0, 1).clone()
    hai = m.spatial_perceiver.positional_encoding(torch.Size((1, 64, 16, 16)), "cpu", torch.float32).permute(0, 2, 3, 1).flatten(1, 2)[0]
    return vt, torch.cat([torch.zeros(256, 64), hai])


def hoi_tri_nho(a, q, vt, nho, vn, so_dau):
    o, nho, vn = ((v.transpose(0, 1).unsqueeze(1)) for v in (q + 0.1 * vt, nho, vn))
    for lop in a.layers:
        x = lop.layer_norm1(o)
        o = o + lop.self_attn(query=x, key=x, value=x, position_embeddings=a.xoay)[0]
        x = lop.layer_norm2(o)
        o = o + lop.cross_attn_image(query=x, key=nho + vn, value=nho, position_embeddings=a.xoay_hoi, position_embeddings_k=a.xoay_nho, num_k_exclude_rope=so_dau, rope_k_repeat=LAN)[0]
        o = o + lop.mlp(lop.layer_norm3(o))
    return a.layer_norm(o.squeeze(1)).transpose(0, 1)


def ve_mat_na(m, f4, f8, o, goi_y):
    """Mặt nạ mạng tự tin nhất, tin bao nhiêu, có thấy vật không, và dấu gọn của vật."""
    thua, day = m.prompt_encoder(input_points=torch.zeros(1, 1, 1, 2), input_labels=-torch.ones(1, 1, 1, dtype=torch.int32), input_boxes=None, input_masks=goi_y)
    vt = m.get_image_wide_positional_embeddings()
    mat, tin, dau, co = m.mask_decoder(image_embeddings=o, image_positional_embeddings=vt, sparse_prompt_embeddings=thua, dense_prompt_embeddings=day, multimask_output=True, high_resolution_features=[f4, f8])
    mat, tin, dau, co = mat[:, 0], tin[:, 0], dau[:, 0], co.reshape(1, 1)
    chon = F.one_hot(tin.argmax(-1), tin.shape[-1]).to(mat.dtype)
    dau = (dau * chon[:, :, None]).sum(1) if dau.shape[1] > 1 else dau[:, 0]
    thay = (co > 0).to(mat.dtype)
    return (mat * chon[:, :, None, None]).sum(1), (tin * chon).sum(1), co[:, 0], thay * m.object_pointer_proj(dau) + (1 - thay) * m.no_object_pointer


def ghi_nho(m, f16, mat):
    a, vt = m.memory_encoder(f16, mat * 20 - 10)
    return m.spatial_perceiver(a, vt)[0]


class Nhin(nn.Module):
    def __init__(s, m):
        super().__init__()
        s.m = m
        s.register_buffer("tb", torch.tensor([0.406, 0.456, 0.485]) * 255)
        s.register_buffer("lech", 1 / (torch.tensor([0.225, 0.224, 0.229]) * 255))
        s.register_buffer("dao", torch.tensor([2, 1, 0]))

    def forward(s, anh):
        x = ((anh.float() - s.tb) * s.lech).index_select(3, s.dao).permute(0, 3, 1, 2)
        f = s.m.vision_encoder(x, return_dict=True).fpn_hidden_states
        return f[2], s.m.mask_decoder.conv_s1(f[1]), s.m.mask_decoder.conv_s0(f[0])


class Dat(nn.Module):
    def __init__(s, m):
        super().__init__()
        s.m = m

    def forward(s, f16, f8, f4, khoanh):
        mat = (khoanh.float() > 0).float().unsqueeze(1)
        return ghi_nho(s.m, f16, mat), ve_mat_na(s.m, f4, f8, f16, s.m.mask_downsample(mat))[3]


class Tim(nn.Module):
    def __init__(s, m, vt, vn):
        super().__init__()
        s.m = m
        s.register_buffer("vt", vt)
        s.register_buffer("vn", vn)
        s.register_buffer("luc", m.memory_temporal_positional_encoding.detach().reshape(-1, 64).clone())

    def forward(s, f16, f8, f4, nho, luc, tro):
        h, w = f16.shape[2:]
        vn = (s.vn[None] + s.luc.index_select(0, luc.reshape(-1)).reshape(LAN, 1, 64)).reshape(1, -1, 64)
        nho = torch.cat([nho.reshape(1, LAN * 512, 64), tro.reshape(1, DAU * 4, 64)], 1).permute(1, 0, 2)
        vn = torch.cat([vn, vn.new_zeros(1, DAU * 4, 64)], 1).permute(1, 0, 2)
        o = hoi_tri_nho(s.m.memory_attention, f16.flatten(2).permute(2, 0, 1), s.vt, nho, vn, DAU * 4)
        mat, tin, co, dau = ve_mat_na(s.m, f4, f8, o.permute(1, 2, 0).reshape(1, C, h, w), None)
        mat = torch.where((co > 0)[:, None, None], mat, torch.full_like(mat, -1024.0))
        to = torch.sigmoid(F.interpolate(mat[:, None], size=(16 * h, 16 * w), mode="bilinear", align_corners=False))
        return mat, tin, co, ghi_nho(s.m, f16, to), dau


@torch.no_grad()
def main():
    ra = Path(sys.argv[1])
    w, h = map(int, sys.argv[2:4] or (768, 512))
    assert w % 256 == 0 and h % 256 == 0, "rộng, cao phải chia hết cho 256"
    goc.EdgeTamVideoPerceiverResampler._forward_2d = gon_hai_chieu
    goc.EdgeTamVideoFeedForward.forward = mang_con
    m = EdgeTamVideoModel.from_pretrained(os.environ.get("EDGETAM", "yonigozlan/EdgeTAM-hf")).eval().float()
    m.set_attn_implementation("eager")
    vt, vn = dat_co(m, w, h)
    f = torch.zeros(1, C, h // 16, w // 16), torch.zeros(1, 64, h // 8, w // 8), torch.zeros(1, 32, h // 4, w // 4)
    nho = torch.zeros(1, LAN, 512, 64), torch.zeros(1, LAN, dtype=torch.int32), torch.zeros(1, DAU, C)
    ten_f = ["f16", "f8", "f4"]
    for ten, mang, vao, ten_vao, ten_ra in [
        ("nhin", Nhin(m), (torch.zeros(1, h, w, 3, dtype=torch.uint8),), ["anh"], ten_f),
        ("dat", Dat(m), (*f, torch.ones(1, h, w, dtype=torch.uint8)), [*ten_f, "khoanh"], ["nho", "tro"]),
        ("tim", Tim(m, vt, vn), (*f, *nho), [*ten_f, "nho", "luc", "tro"], ["mat_na", "tin", "co", "nho_moi", "tro_moi"]),
    ]:
        tep = ra / f"edgetam_{ten}_{w}x{h}.onnx"
        torch.onnx.export(mang, vao, tep, input_names=ten_vao, output_names=ten_ra, opset_version=17, dynamo=False, do_constant_folding=True)
        print(tep, f"{tep.stat().st_size / 1e6:.0f} MB", flush=True)


main()
