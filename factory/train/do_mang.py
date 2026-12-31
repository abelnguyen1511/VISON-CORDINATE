#!/usr/bin/env python3
"""Đo cả mạng, xen kẽ nhiều engine cho công bằng, kèm xung GPU thật lúc đo.

    do_mang.py a.engine b.engine ...
    liền tay   chạy nối đuôi nhau: xung lên hết mức, đây là số mà ai cũng hay khoe
    30 hình/s  mỗi 33 ms chạy một lần như lúc nối camera: xung do máy tự chỉnh, đây mới là số thật nếu không khoá xung
"""
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

XUNG = Path("/sys/class/devfreq/17000000.gpu/cur_freq")
xung = lambda: int(XUNG.read_text()) // 10**6


class May:
    def __init__(s, f):
        s.ten = Path(f).stem
        s.e = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(f).read_bytes())
        s.c, s.t = s.e.create_execution_context(), {}
        for i in range(s.e.num_io_tensors):
            n = s.e.get_tensor_name(i)
            k = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT32: torch.int32, trt.DataType.UINT8: torch.uint8}[s.e.get_tensor_dtype(n)]
            s.t[n] = (torch.rand(tuple(s.e.get_tensor_shape(n))) * (255 if k == torch.uint8 else 1)).to(k).cuda()
            s.c.set_tensor_address(n, s.t[n].data_ptr())

    def __call__(s):
        """Trả về (tổng, phần CPU phát lệnh) theo ms."""
        d = torch.cuda.current_stream()
        d.synchronize()
        a = time.perf_counter()
        s.c.execute_async_v3(d.cuda_stream)
        b = time.perf_counter()
        d.synchronize()
        return (time.perf_counter() - a) * 1e3, (b - a) * 1e3


def bao(ten, kieu, r):
    t, p, f = np.array(r).T
    print(f"{ten:10s} {kieu:10s} trung vị {np.median(t):6.2f} ms | nhanh nhất {t.min():6.2f} | 95% dưới {np.percentile(t, 95):6.2f} | CPU phát lệnh {np.median(p):5.2f} ms | xung giữa {np.median(f):4.0f} MHz (thấp nhất {f.min():.0f})", flush=True)


if __name__ == "__main__":
    M = [May(f) for f in sys.argv[1:]]
    a = time.time()
    while time.time() - a < 2:
        for m in M:
            m()
    R = {m.ten: [] for m in M}
    for i in range(300):
        for m in M if i % 2 else M[::-1]:
            R[m.ten].append((*m(), xung()))
    for m in M:
        bao(m.ten, "liền tay", R[m.ten])
    for m in M:
        time.sleep(.5)
        r = []
        for i in range(150):
            a = time.perf_counter()
            q = m()
            r.append((*q, xung()))
            time.sleep(max(0, .0333 - (time.perf_counter() - a)))
        bao(m.ten, "30 hình/s", r[30:])
