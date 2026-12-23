//! Mạng đo độ sâu chạy bằng TensorRT trên GPU, và phần chuẩn bị ảnh cho nó.
use rayon::prelude::*;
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

/// Các pixel nguồn góp vào một pixel đích khi thu nhỏ, kèm phần góp.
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
pub fn sang_bgr(a: &AnhYuv, khung: [f64; 4], w: usize, h: usize, ra: &mut [u8]) {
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
