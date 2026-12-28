//! Mạng đo độ sâu chạy bằng TensorRT trên GPU, và phần chuẩn bị ảnh cho nó.
use std::ffi::{c_char, c_int, CString};
use tam_go::tach::AnhYuv;

#[repr(C)]
struct Tho([u8; 0]);

extern "C" {
    fn mang_mo(tep: *const c_char, loi: *mut c_char, n: c_int) -> *mut Tho;
    fn mang_co(m: *const Tho, w: *mut c_int, h: *mut c_int);
    fn mang_vao(m: *mut Tho) -> *mut u8;
    fn mang_chay(m: *mut Tho) -> *const f32;
    fn mang_dong(m: *mut Tho);
}

pub struct Mang {
    m: *mut Tho,
    pub w: usize,
    pub h: usize,
}

// chỉ một luồng giữ và dùng nó
unsafe impl Send for Mang {}

impl Drop for Mang {
    fn drop(&mut self) {
        unsafe { mang_dong(self.m) }
    }
}

/// Bảng thu nhỏ một chiều: pixel đích thứ i lấy `so` pixel nguồn liền nhau kể từ `dau[i]`, nhân với `nang[i * so..]`. Pixel nào cần ít hơn thì phần thừa là 0.
struct Bang {
    dau: Vec<usize>,
    nang: Vec<f32>,
    so: usize,
}

impl Bang {
    fn moi(n: usize, x0: f64, rong: f64, toi_da: usize) -> Bang {
        let b = rong / n as f64;
        let so = (b.max(1.0).ceil() as usize + 1).min(toi_da);
        let (mut dau, mut nang) = (Vec::with_capacity(n), vec![0f32; n * so]);
        for (i, o) in nang.chunks_exact_mut(so).enumerate() {
            let (a, c) = (x0 + i as f64 * b, x0 + (i + 1) as f64 * b);
            // phóng to thì nội suy thẳng, thu nhỏ thì lấy trung bình theo diện tích
            let (a, c) = if b < 1.0 { let t = 0.5 * (a + c); (t - 0.5, t + 0.5) } else { (a, c) };
            let (a, c) = (a.clamp(0.0, toi_da as f64 - 1e-3), c.clamp(1e-3, toi_da as f64));
            let i0 = a.floor() as usize;
            let i1 = (c.ceil() as usize).min(toi_da).max(i0 + 1);
            // sát mép cuối thì lùi lại cho đủ `so` pixel nguồn
            let d = i0.min(toi_da - so);
            let o = &mut o[i0 - d..i1 - d];
            o.iter_mut().zip(i0..).for_each(|(o, k)| *o = (c.min(k as f64 + 1.0) - a.max(k as f64)).max(0.0) as f32);
            let s = o.iter().sum::<f32>().max(1e-6);
            o.iter_mut().for_each(|o| *o /= s);
            dau.push(d);
        }
        Bang { dau, nang, so }
    }

    /// Đoạn nguồn mà cả bảng dùng tới.
    fn doan(&self) -> (usize, usize) {
        (*self.dau.first().unwrap_or(&0), self.dau.last().map_or(0, |d| d + self.so))
    }

    /// Gộp các hàng nguồn thành hàng đích thứ j, chỉ những cột từ `x` cho hết `ra`.
    fn hang(&self, j: usize, s: &[u8], rong: usize, x: usize, ra: &mut [f32]) {
        let (p, n) = (&self.nang[j * self.so..][..self.so], ra.len());
        let h = |k: usize| &s[(self.dau[j] + k) * rong + x..][..n];
        match p {
            [p0, p1] => ra.iter_mut().zip(h(0)).zip(h(1)).for_each(|((r, a), b)| *r = p0 * *a as f32 + p1 * *b as f32),
            [p0, p1, p2] => ra.iter_mut().zip(h(0)).zip(h(1)).zip(h(2)).for_each(|(((r, a), b), c)| *r = p0 * *a as f32 + p1 * *b as f32 + p2 * *c as f32),
            _ => {
                ra.fill(0.0);
                p.iter().enumerate().for_each(|(k, p)| ra.iter_mut().zip(h(k)).for_each(|(r, s)| *r += p * *s as f32));
            }
        }
    }

    /// Gộp theo chiều ngang, bốn hàng một lúc: mọi hàng nhân cùng một bộ số nên CPU tính một lần được cả bốn. s: từng cột nguồn kể từ cột `x`.
    fn ngang(&self, s: &[Bon], x: usize, ra: &mut [Bon]) {
        #[inline(always)]
        fn lam<const K: usize>(b: &Bang, s: &[Bon], x: usize, ra: &mut [Bon]) {
            for ((r, d), p) in ra.iter_mut().zip(&b.dau).zip(b.nang.chunks_exact(b.so)) {
                let (s, p) = (&s[d - x..][..b.so], &p[..b.so]);
                let mut t = [0f32; 4];
                (0..4).for_each(|i| t[i] = s[0][i] * p[0]);
                for k in 1..if K > 0 { K } else { b.so } {
                    (0..4).for_each(|i| t[i] += s[k][i] * p[k]);
                }
                *r = t;
            }
        }
        // biết trước lúc dịch là mấy pixel thì vòng trong được trải phẳng
        match self.so {
            2 => lam::<2>(self, s, x, ra),
            3 => lam::<3>(self, s, x, ra),
            4 => lam::<4>(self, s, x, ra),
            _ => lam::<0>(self, s, x, ra),
        }
    }
}

/// Cùng một cột của bốn hàng liền nhau
type Bon = [f32; 4];

/// Bốn hàng thành từng cột bốn số (buoc = 1), hay chỉ lấy một lớp trong hai lớp xen kẽ (buoc = 2).
fn dung_cot(h: &[Vec<f32>; 4], l: usize, buoc: usize, ra: &mut [Bon]) {
    let n = ra.len();
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| &h[i][..n * buoc]);
    if buoc == 1 {
        ra.iter_mut().zip(a).zip(b).zip(c).zip(d).for_each(|((((r, a), b), c), d)| *r = [*a, *b, *c, *d]);
    } else {
        for (i, r) in ra.iter_mut().enumerate() {
            *r = [a[2 * i + l], b[2 * i + l], c[2 * i + l], d[2 * i + l]];
        }
    }
}

/// Một điểm Y, U, V đổi sang B, G, R.
fn mau(y: f32, u: f32, v: f32) -> [u8; 3] {
    let (y, u, v) = ((y - 16.0) * 1.164, u - 128.0, v - 128.0);
    [y + 2.018 * u + 0.5, y - 0.391 * u - 0.813 * v + 0.5, y + 1.596 * v + 0.5].map(|m| m.clamp(0.0, 255.0) as u8)
}

/// Bốn hàng Y, U, V dựng theo cột đổi sang B, G, R. o: các hàng đích nối nhau, ít hơn bốn hàng cũng được.
fn mau_bon_hang(y: &[Bon], u: &[Bon], v: &[Bon], o: &mut [u8]) {
    let w = y.len();
    let mut x0 = 0;
    // cùng phép tính với `mau`, tám điểm một lúc
    #[cfg(target_arch = "aarch64")]
    {
        assert!(u.len() == w && v.len() == w && o.len() % (3 * w) == 0);
        let hang = (o.len() / (3 * w)).min(4);
        while x0 + 8 <= w {
            // SAFETY: x0 + 8 <= w nên đọc và ghi đều nằm trong bốn mảng, cỡ của chúng vừa kiểm ở trên
            unsafe { neon::tam_cot(y.as_ptr().add(x0), u.as_ptr().add(x0), v.as_ptr().add(x0), o.as_mut_ptr().add(3 * x0), 3 * w, hang) };
            x0 += 8;
        }
    }
    for (i, o) in o.chunks_exact_mut(3 * w).enumerate().take(4) {
        for x in x0..w {
            o[3 * x..][..3].copy_from_slice(&mau(y[x][i], u[x][i], v[x][i]));
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Bon;
    use std::arch::aarch64::*;

    /// Bốn cột bốn hàng thành bốn hàng bốn cột.
    #[inline(always)]
    unsafe fn xoay(p: *const Bon) -> float32x4x4_t {
        let p = p as *const f32;
        let (a, b, c, d) = (vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12)));
        let (e, f, g, h) = (vzip1q_f32(a, c), vzip2q_f32(a, c), vzip1q_f32(b, d), vzip2q_f32(b, d));
        float32x4x4_t(vzip1q_f32(e, g), vzip2q_f32(e, g), vzip1q_f32(f, h), vzip2q_f32(f, h))
    }

    #[inline(always)]
    unsafe fn gon(a: float32x4_t, b: float32x4_t) -> uint8x8_t {
        let (khong, het) = (vdupq_n_f32(0.0), vdupq_n_f32(255.0));
        let a = vcvtq_u32_f32(vminq_f32(vmaxq_f32(a, khong), het));
        let b = vcvtq_u32_f32(vminq_f32(vmaxq_f32(b, khong), het));
        vmovn_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b)))
    }

    /// Tám điểm của một hàng.
    #[inline(always)]
    unsafe fn tam_diem(y0: float32x4_t, y1: float32x4_t, u0: float32x4_t, u1: float32x4_t, v0: float32x4_t, v1: float32x4_t, o: *mut u8) {
        let (nua, giua, den) = (vdupq_n_f32(0.5), vdupq_n_f32(128.0), vdupq_n_f32(16.0));
        let (y0, y1) = (vmulq_n_f32(vsubq_f32(y0, den), 1.164), vmulq_n_f32(vsubq_f32(y1, den), 1.164));
        let (u0, u1, v0, v1) = (vsubq_f32(u0, giua), vsubq_f32(u1, giua), vsubq_f32(v0, giua), vsubq_f32(v1, giua));
        let b = gon(vaddq_f32(vaddq_f32(y0, vmulq_n_f32(u0, 2.018)), nua), vaddq_f32(vaddq_f32(y1, vmulq_n_f32(u1, 2.018)), nua));
        let g = gon(
            vaddq_f32(vsubq_f32(vsubq_f32(y0, vmulq_n_f32(u0, 0.391)), vmulq_n_f32(v0, 0.813)), nua),
            vaddq_f32(vsubq_f32(vsubq_f32(y1, vmulq_n_f32(u1, 0.391)), vmulq_n_f32(v1, 0.813)), nua),
        );
        let r = gon(vaddq_f32(vaddq_f32(y0, vmulq_n_f32(v0, 1.596)), nua), vaddq_f32(vaddq_f32(y1, vmulq_n_f32(v1, 1.596)), nua));
        vst3_u8(o, uint8x8x3_t(b, g, r));
    }

    /// Tám cột, `hang` hàng (nhiều nhất 4), hàng đích cách nhau `buoc` byte.
    #[inline(always)]
    pub unsafe fn tam_cot(y: *const Bon, u: *const Bon, v: *const Bon, o: *mut u8, buoc: usize, hang: usize) {
        let (y0, y1, u0, u1, v0, v1) = (xoay(y), xoay(y.add(4)), xoay(u), xoay(u.add(4)), xoay(v), xoay(v.add(4)));
        if hang > 0 { tam_diem(y0.0, y1.0, u0.0, u1.0, v0.0, v1.0, o); }
        if hang > 1 { tam_diem(y0.1, y1.1, u0.1, u1.1, v0.1, v1.1, o.add(buoc)); }
        if hang > 2 { tam_diem(y0.2, y1.2, u0.2, u1.2, v0.2, v1.2, o.add(2 * buoc)); }
        if hang > 3 { tam_diem(y0.3, y1.3, u0.3, u1.3, v0.3, v1.3, o.add(3 * buoc)); }
    }
}

/// Một phần ảnh NV12 đổi sang B, G, R cỡ w x h. khung: x0, y0, rộng, cao trên ảnh Y.
///
/// Làm hết trên luồng đang gọi: ảnh cỡ này chỉ mất vài ms, chia cho nhiều luồng không nhanh hơn, mà lúc máy bận còn phải chờ tới lượt cả trăm ms.
pub fn sang_bgr(a: &AnhYuv, khung: [f64; 4], w: usize, h: usize, ra: &mut [u8]) {
    let [x0, y0, kw, kh] = khung;
    let (gx, gy) = (Bang::moi(w, x0, kw, a.w), Bang::moi(h, y0, kh, a.h));
    let (cx, cy) = (Bang::moi(w, x0 / 2.0, kw / 2.0, a.w / 2), Bang::moi(h, y0 / 2.0, kh / 2.0, a.h / 2));
    let ((ya, yb), (ca, cb)) = (gx.doan(), cx.doan());
    let (ny, nc) = (yb - ya, cb - ca);
    let (mut hy, mut hc): ([Vec<f32>; 4], [Vec<f32>; 4]) = (std::array::from_fn(|_| vec![0.0; ny]), std::array::from_fn(|_| vec![0.0; 2 * nc]));
    let (mut sy, mut sc) = (vec![[0f32; 4]; ny], vec![[0f32; 4]; nc]);
    let [mut y, mut u, mut v] = [0; 3].map(|_| vec![[0f32; 4]; w]);
    for (b, o) in ra[..w * h * 3].chunks_mut(w * 3 * 4).enumerate() {
        // gộp các hàng nguồn trước, rồi gộp theo chiều ngang
        for i in 0..4 {
            let j = (b * 4 + i).min(h - 1);
            gy.hang(j, &a.y, a.w, ya, &mut hy[i]);
            cy.hang(j, &a.uv, a.w, 2 * ca, &mut hc[i]);
        }
        dung_cot(&hy, 0, 1, &mut sy);
        gx.ngang(&sy, ya, &mut y);
        for (l, r) in [&mut u, &mut v].into_iter().enumerate() {
            dung_cot(&hc, l, 2, &mut sc);
            cx.ngang(&sc, ca, r);
        }
        mau_bon_hang(&y, &u, &v, o);
    }
}

impl Mang {
    pub fn mo(tep: &std::path::Path) -> Result<Mang, String> {
        let t = CString::new(tep.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut loi = vec![0u8; 400];
        let m = unsafe { mang_mo(t.as_ptr(), loi.as_mut_ptr() as *mut c_char, loi.len() as c_int) };
        if m.is_null() {
            let n = loi.iter().position(|&c| c == 0).unwrap_or(0);
            return Err(String::from_utf8_lossy(&loi[..n]).into_owned());
        }
        let (mut w, mut h) = (0, 0);
        unsafe { mang_co(m, &mut w, &mut h) };
        Ok(Mang { m, w: w as usize, h: h as usize })
    }

    /// Nghịch đảo độ sâu (1/mét) của phần ảnh `khung`.
    pub fn chay(&mut self, a: &AnhYuv, khung: [f64; 4]) -> Result<Vec<f32>, String> {
        let n = self.w * self.h;
        unsafe {
            sang_bgr(a, khung, self.w, self.h, std::slice::from_raw_parts_mut(mang_vao(self.m), 3 * n));
            let r = mang_chay(self.m);
            if r.is_null() {
                return Err("GPU không chạy được mạng đo độ sâu".into());
            }
            Ok(std::slice::from_raw_parts(r, n).iter().map(|z| 1.0 / z.max(1e-3)).collect())
        }
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use rayon::prelude::*;

    /// Bản cũ, để so. Các pixel nguồn góp vào một pixel đích khi thu nhỏ, kèm phần góp.
    fn phan_gop(n: usize, x0: f64, rong: f64, toi_da: usize) -> Vec<(usize, Vec<f32>)> {
        let b = rong / n as f64;
        (0..n).map(|i| {
            let (a, c) = (x0 + i as f64 * b, x0 + (i + 1) as f64 * b);
            // phóng to thì nội suy thẳng, thu nhỏ thì lấy trung bình theo diện tích
            let (a, c) = if b < 1.0 { let t = 0.5 * (a + c); (t - 0.5, t + 0.5) } else { (a, c) };
            let (a, c) = (a.clamp(0.0, toi_da as f64 - 1e-3), c.clamp(1e-3, toi_da as f64));
            let (i0, i1) = (a.floor() as usize, (c.ceil() as usize).min(toi_da));
            let v: Vec<f32> = (i0..i1.max(i0 + 1)).map(|k| ((c.min(k as f64 + 1.0) - a.max(k as f64)).max(0.0)) as f32).collect();
            let s: f32 = v.iter().sum::<f32>().max(1e-6);
            (i0, v.into_iter().map(|t| t / s).collect())
        }).collect()
    }

    /// Một phần ảnh NV12 đổi sang B, G, R cỡ w x h. khung: x0, y0, rộng, cao trên ảnh Y.
    fn sang_bgr_cu(a: &AnhYuv, khung: [f64; 4], w: usize, h: usize, ra: &mut [u8]) {
        let [x0, y0, kw, kh] = khung;
        let (gx, gy) = (phan_gop(w, x0, kw, a.w), phan_gop(h, y0, kh, a.h));
        let (cx, cy) = (phan_gop(w, x0 / 2.0, kw / 2.0, a.w / 2), phan_gop(h, y0 / 2.0, kh / 2.0, a.h / 2));
        ra[..w * h * 3].par_chunks_mut(w * 3).enumerate().for_each(|(j, o)| {
            // gộp các hàng nguồn trước, rồi gộp theo chiều ngang
            let mut y = vec![0f32; a.w];
            for (k, p) in gy[j].1.iter().enumerate() {
                let s = &a.y[(gy[j].0 + k) * a.w..][..a.w];
                y.iter_mut().zip(s).for_each(|(y, s)| *y += p * *s as f32);
            }
            let mut c = vec![0f32; a.w];
            for (k, p) in cy[j].1.iter().enumerate() {
                let s = &a.uv[(cy[j].0 + k) * a.w..][..a.w];
                c.iter_mut().zip(s).for_each(|(y, s)| *y += p * *s as f32);
            }
            for (i, o) in o.chunks_exact_mut(3).enumerate() {
                let yy: f32 = gx[i].1.iter().zip(&y[gx[i].0..]).map(|(p, v)| p * v).sum();
                let (mut u, mut v) = (0.0, 0.0);
                for (k, p) in cx[i].1.iter().enumerate() {
                    u += p * c[2 * (cx[i].0 + k)];
                    v += p * c[2 * (cx[i].0 + k) + 1];
                }
                let (yy, u, v) = ((yy - 16.0) * 1.164, u - 128.0, v - 128.0);
                o[0] = (yy + 2.018 * u + 0.5).clamp(0.0, 255.0) as u8;
                o[1] = (yy - 0.391 * u - 0.813 * v + 0.5).clamp(0.0, 255.0) as u8;
                o[2] = (yy + 1.596 * v + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    }

    /// Ảnh nhiễu hoàn toàn: lấy nhầm một điểm bên cạnh là lộ ngay.
    fn nhieu(w: usize, h: usize) -> AnhYuv {
        let mut t = 7u32;
        let mut so = |n: usize| (0..n).map(|_| { t ^= t << 13; t ^= t >> 17; t ^= t << 5; (t >> 11) as u8 }).collect::<Vec<_>>();
        AnhYuv { w, h, y: so(w * h), uv: so(w * h / 2) }
    }

    #[test]
    fn dung_tung_byte_nhu_ban_cu() {
        let a = nhieu(1640, 1232);
        // trọn khung; phần giữa; ô lòi ra ngoài ảnh ở mọi phía; ô nhỏ phải phóng to; thu thật nhỏ
        for (k, w, h) in [([0.0, 0.0, 1640.0, 1232.0], 1024, 1024), ([180.0, 256.0, 1280.0, 720.0], 768, 512), ([0.0, -204.0, 1640.0, 1640.0], 512, 512), ([-60.5, 900.25, 448.0, 448.0], 512, 512),
            ([1400.0, 1100.0, 300.0, 300.0], 512, 512), ([700.3, 500.7, 192.0, 192.0], 512, 512), ([0.0, 0.0, 1640.0, 1232.0], 100, 60)] {
            let (mut moi, mut cu) = (vec![0u8; 3 * w * h], vec![1u8; 3 * w * h]);
            sang_bgr(&a, k, w, h, &mut moi);
            sang_bgr_cu(&a, k, w, h, &mut cu);
            assert!(moi == cu, "{k:?} {w} x {h}: {} byte khác", moi.iter().zip(&cu).filter(|t| t.0 != t.1).count());
        }
    }

    /// Đo tốc độ: cargo test --release --bin vien toc_do_sang_bgr -- --ignored --nocapture
    #[test]
    #[ignore]
    fn toc_do_sang_bgr() {
        let a = nhieu(1640, 1232);
        let giua = |f: &mut dyn FnMut()| {
            let mut t: Vec<f64> = (0..60).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).collect();
            t.sort_by(|a, b| a.total_cmp(b));
            (t[30], t[54])
        };
        for (ten, k, w, h) in [("phần có hình", [180.0, 256.0, 1280.0, 720.0], 768, 512), ("ô khoanh vật", [0.0, -204.0, 1640.0, 1640.0], 512, 512)] {
            let mut r = vec![0u8; 3 * w * h];
            let (c, m) = (giua(&mut || sang_bgr_cu(&a, k, w, h, &mut r)), giua(&mut || sang_bgr(&a, k, w, h, &mut r)));
            println!("{ten} {w} x {h}: cũ, chia nhiều luồng {:.1} (90% {:.1}) ms, mới, một luồng {:.1} (90% {:.1}) ms", c.0, c.1, m.0, m.1);
        }
    }
}
