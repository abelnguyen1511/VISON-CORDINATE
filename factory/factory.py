#!/usr/bin/env python3
"""Làm một model cho một tác vụ, từ khối 3D tới tệp chạy được.

    factory.py moi  <tác vụ> <vật> [<vật> ...]     tạo tác vụ: chỉ là danh sách vật cần nhận
    factory.py chay <tác vụ>                       sinh hình -> train -> chấm -> xuất. Đứt thì gọi lại, làm tiếp chỗ dở
    factory.py thu  <tác vụ> hình.jpg ...          chạy model của tác vụ trên hình của bạn
    factory.py xem                                 liệt kê vật và tác vụ đang có
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

O = Path(__file__).resolve().parent
VAT, TV = O / "vat", O / "tac_vu"
THAN = "https://huggingface.co/timm/repvgg_a1.rvgg_in1k/resolve/main/model.safetensors", "1d258c9ce6b22185686104c93887ae44909eaa8aaced0e44abc8256f2976bfb8"


def ds_vat(d):
    if not (d / "vat.txt").exists():
        sys.exit(f"chưa có tác vụ '{d.name}'. Tạo bằng: factory.py moi {d.name} <vật> ...")
    return (d / "vat.txt").read_text().split()


def dem(d):
    return len(list(d.glob("*.jpg"))) if d.exists() else 0


def cat(d):
    """Dời thư mục cũ sang bên cạnh, không xoá."""
    m = d.with_name(f"{d.name}_cu_{time.strftime('%Y%m%d_%H%M%S')}")
    d.rename(m)
    print(f"  bản cũ dời sang {m.relative_to(O)} (không cần nữa thì tự xoá)")


def chay(lenh, lan=1, **bien):
    for i in range(lan):
        k = subprocess.run([sys.executable, *map(str, lenh)], env={**os.environ, "PYTHONUNBUFFERED": "1", **bien}).returncode
        if k == 0:
            return
        if k in (-2, 130):
            sys.exit("đã dừng. Gọi lại đúng lệnh này để làm tiếp.")
        if i + 1 < lan:
            print(f"  dừng sớm (mã {k}), làm tiếp lần {i + 2}", flush=True)
            time.sleep(5)
    sys.exit(f"hỏng ở bước này: {Path(lenh[0]).name}, xem lỗi ngay phía trên")


def dau_van(vat):
    """Đổi khối, màu của vật hay sửa canh.py (góc camera, bố cục) thì dấu này đổi, hình cũ không dùng nữa."""
    h = hashlib.sha256((O / "sinh_hinh/canh.py").read_bytes())
    for t in vat:
        for f in sorted((VAT / t).glob("*")):
            if f.suffix in (".obj", ".stl", ".ply") or f.name == "vat.json":
                h.update(f"{t}/{f.name}".encode() + f.read_bytes())
    return h.hexdigest()[:16]


def moi(a):
    if not re.fullmatch(r"[\w-]+", a.ten) or len(set(a.vat)) != len(a.vat):
        sys.exit("tên tác vụ chỉ gồm chữ, số, _ và -; mỗi vật ghi một lần")
    d = TV / a.ten
    if d.exists():
        sys.exit(f"tác vụ '{a.ten}' đã có: {', '.join(ds_vat(d))}")
    thieu = [t for t in a.vat if not (VAT / t).is_dir()]
    if thieu:
        print(f"Chưa có khối 3D của: {', '.join(thieu)}. Thêm vào vat/<tên>/ trước khi chạy.")
    d.mkdir(parents=True)
    (d / "vat.txt").write_text("\n".join(a.vat) + "\n")
    print(f"Đã tạo tac_vu/{a.ten}. Chạy tiếp: python factory.py chay {a.ten}")


def lam(a):
    d = TV / a.ten
    vat, gia, tr, t0 = ds_vat(d), d / "gia_lap", d / "train", time.time()
    muc = lambda i, t: print(f"\n[{i}/4] {t}  ({(time.time() - t0) / 60:.0f} phút)", flush=True)
    that = {t: dem(d / f"that_{t}/images") for t in ("train", "val", "test")}
    if a.so[0] and not a.so[1]:
        sys.exit("--so: tập val phải có hình")
    if not a.so[0] and not (that["train"] and that["val"]):
        sys.exit("không sinh hình (--so 0 0 0) thì phải có hình thật trong that_train và that_val")
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable") and int(l.split()[1]) < 3e6:
            print(f"RAM trống chỉ {int(l.split()[1]) / 1e6:.1f} GB: nên tắt chương trình camera, không thì chậm hoặc hết bộ nhớ giữa chừng.")

    muc(1, f"Sinh hình: {', '.join(vat)}")
    dv = dau_van(vat)
    if a.so[0]:
        cu = json.loads((gia / "dau_van.json").read_text()) if (gia / "dau_van.json").exists() else None
        if gia.exists() and cu != [vat, dv]:
            print("  vật hoặc canh.py đã đổi từ lần sinh trước, sinh lại")
            cat(gia)
        gia.mkdir(exist_ok=True)
        (gia / "dau_van.json").write_text(json.dumps([vat, dv]))
        if any(not (gia / f"meta/{t}/{t}_{k:05d}.json").exists() for t, n in zip(("train", "val", "test"), a.so) for k in range(n)) or not (gia / "thong_ke.json").exists():
            chay([O / "sinh_hinh/tao.py", "--ra", gia, "--so", *a.so, "--tien_trinh", a.tien_trinh], 3, VAT=" ".join(vat))
            with open(gia / "kiem.log", "w") as f:
                if subprocess.run([sys.executable, O / "sinh_hinh/kiem.py", "--ra", gia, "--doi_chieu", "10"], env={**os.environ, "VAT": " ".join(vat)}, stdout=f, stderr=f).returncode:
                    sys.exit(f"bộ hình có lỗi, xem {gia / 'kiem.log'}")
        print(f"  xong. Nhìn thử: tac_vu/{a.ten}/gia_lap/xem_truoc_1.jpg")
        chay([O / "train/chia_bo.py", gia, d])
    else:
        for t in ("train", "val", "test"):                       # bỏ liên kết của lần trước để không học lẫn hình giả lập
            for k in ("images", "labels"):
                (d / f"gia_{t}" / k).unlink(missing_ok=True)

    muc(2, "Train")
    so = {t: dem(d / f"gia_{t}/images") for t in ("train", "val")}
    ch = dict(vat=vat, khoi=dv if a.so[0] else "", gia=so, that=that, vong=a.vong, tu_dau=a.tu_dau)
    if tr.exists() and (json.loads((tr / "cau_hinh.json").read_text()) if (tr / "cau_hinh.json").exists() else None) != ch:
        print("  hình hoặc cách train đã đổi, train lại từ đầu")
        cat(tr)
    tr.mkdir(exist_ok=True)
    (tr / "cau_hinh.json").write_text(json.dumps(ch, ensure_ascii=False))
    print(f"  {so['train']} hình giả lập, {that['train']} hình thật, {a.vong} vòng. Nhật ký: tac_vu/{a.ten}/train/nhat_ky.txt")
    lenh = [O / "train/train.py", "--ra", tr, "--epochs", a.vong, "--batch", a.batch]
    if a.tu_dau:
        f = O / "model/repvgg_a1.safetensors"
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != THAN[1]:
            print("  tải phần thân học sẵn trên ImageNet (57 MB)", flush=True)
            urllib.request.urlretrieve(THAN[0], f)
            if hashlib.sha256(f.read_bytes()).hexdigest() != THAN[1]:
                sys.exit("tệp tải về không đúng, thử lại")
        lenh += ["--than", f, "--lr", 1e-3]
    else:
        lenh += ["--hoc_tiep_tu", O / "model/mini.pt", "--lr", 3e-4]
    if (tr / "XONG").exists():
        print("  đã train xong từ trước với đúng cấu hình này")
    else:
        chay(lenh, 3, BO_HINH=str(d))
        (tr / "XONG").touch()
        (tr / "cuoi.pt").unlink(missing_ok=True)                 # chỉ để học tiếp khi đứt giữa chừng, nặng gần 200 MB

    muc(3, "Chấm và xuất ONNX")
    chay([O / "train/dong_goi.py", tr / "tot.pt", d / "model", a.ten], BO_HINH=str(d))
    muc(4, "Engine cho Jetson")
    trt = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if Path(trt).exists():
        e = d / "model" / f"{a.ten}.engine"
        with open(d / "model/engine.log", "w") as f:
            k = subprocess.run([trt, f"--onnx={e.with_suffix('.onnx')}", "--fp16", f"--saveEngine={e}", "--skipInference"], stdout=f, stderr=f).returncode
        print("  xong" if k == 0 else "  không làm được engine, xem model/engine.log (tệp ONNX vẫn dùng được)")
    else:
        print("  máy này không có TensorRT, bỏ qua")
    print(f"\nXONG sau {(time.time() - t0) / 60:.0f} phút. Model ở tac_vu/{a.ten}/model, điểm ở DIEM.md")


def xem(a):
    print("Vật:", ", ".join(sorted(p.name for p in VAT.iterdir() if p.is_dir())))
    for d in sorted(p for p in TV.glob("*") if (p / "vat.txt").exists()):
        nk = d / "train/nhat_ky.txt"
        vong = [l.split()[0] for l in nk.read_text().splitlines() if re.match(r"\d+/\d+ ", l)] if nk.exists() else []
        xong = (d / f"model/{d.name}.onnx").exists()
        print(f"Tác vụ {d.name}: {', '.join(ds_vat(d))} | {dem(d / 'gia_lap/images/train')} hình giả lập, {dem(d / 'that_train/images')} hình thật | " + ("có model" if xong else f"train tới vòng {vong[-1]}" if vong else "chưa train"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="lenh", required=True)
    q = s.add_parser("moi"); q.add_argument("ten"); q.add_argument("vat", nargs="+"); q.set_defaults(f=moi)
    q = s.add_parser("chay"); q.add_argument("ten"); q.set_defaults(f=lam)
    q.add_argument("--so", type=int, nargs=3, default=[1000, 100, 100], metavar=("TRAIN", "VAL", "TEST"), help="số hình giả lập; 0 0 0: chỉ học hình thật")
    q.add_argument("--vong", type=int, default=30, help="số vòng train")
    q.add_argument("--tu_dau", action="store_true", help="không dùng lại model mini, học từ thân ImageNet")
    q.add_argument("--batch", type=int, default=8)
    q.add_argument("--tien_trinh", type=int, default=4, help="số tiến trình sinh hình")
    q = s.add_parser("thu"); q.add_argument("ten"); q.add_argument("hinh", nargs="+"); q.add_argument("--ra", default=None); q.add_argument("--nguong", default=None)
    q.set_defaults(f=lambda a: chay([O / "model/chay_thu.py", *a.hinh, "--model", TV / a.ten / f"model/{a.ten}.onnx", "--ra", a.ra or TV / a.ten / "thu", *(["--nguong", a.nguong] if a.nguong else [])]))
    q = s.add_parser("xem"); q.set_defaults(f=xem)
    a = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    a.f(a)
