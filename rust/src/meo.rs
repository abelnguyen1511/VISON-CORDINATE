//! Khử méo ống kính trên phần ảnh quanh tấm gỗ, làm thẳng từ ảnh NV12 của camera.
//!
//! Độ méo thay đổi rất chậm, nên chỉ tính chính xác toạ độ nguồn ở mỗi 16 pixel rồi nội suy thẳng ở giữa: sai dưới 0,01 pixel mà không phải
//! đọc cả một bảng tra to bằng ảnh.
use crate::hinh_hoc::M3;
use crate::tach::AnhYuv;
use rayon::prelude::*;

/// Hệ số méo k1, k2, p1, p2, k3 (như OpenCV).
pub type Meo = [f64; 5];

const O: usize = 16;

/// Một lớp ảnh (Y, hoặc UV xen kẽ) của camera, còn méo.
#[derive(Clone, Copy)]
pub struct Lop<'a> {
    pub d: &'a [u8],
    pub w: usize,
    pub h: usize,
    /// Số byte mỗi hàng
    pub buoc: usize,
}

struct Bang {
    w: usize,
    h: usize,
    nx: usize,
    /// Toạ độ nguồn tại các nút lưới 16 x 16, dấu phẩy cố định 16 bit
    nut: Vec<(i32, i32)>,
}

/// Pixel (u, v) của ảnh không méo nằm ở đâu trên ảnh gốc.
pub fn lam_meo(k: &M3, d: &Meo, u: f64, v: f64) -> (f64, f64) {
    let (x, y) = ((u - k[2]) / k[0], (v - k[5]) / k[4]);
    let r = x * x + y * y;
    let t = 1.0 + r * (d[0] + r * (d[1] + r * d[4]));
    let a = x * t + 2.0 * d[2] * x * y + d[3] * (r + 2.0 * x * x);
    let b = y * t + d[2] * (r + 2.0 * y * y) + 2.0 * d[3] * x * y;
    (a * k[0] + k[2], b * k[4] + k[5])
}

impl Bang {
    /// f: pixel của ảnh ra -> toạ độ trên lớp nguồn
    fn moi(w: usize, h: usize, f: impl Fn(f64, f64) -> (f64, f64)) -> Bang {
        let (nx, ny) = (w.div_ceil(O) + 1, h.div_ceil(O) + 1);
        let nut = (0..nx * ny).map(|k| {
            let (x, y) = f(((k % nx) * O) as f64, ((k / nx) * O) as f64);
            ((x * 65536.0).round() as i32, (y * 65536.0).round() as i32)
        }).collect();
        Bang { w, h, nx, nut }
    }

    /// Lấy mẫu nội suy. C: số lớp màu xen kẽ của nguồn (1: Y; 2: UV).
    fn lay<const C: usize>(&self, a: Lop, ra: &mut [u8], nen: u8) {
        ra.par_chunks_mut(self.w * C * 32).enumerate().for_each(|(k, ra)| {
            for (j, o) in ra.chunks_mut(self.w * C).enumerate() {
                self.hang::<C>(a, k * 32 + j, o, nen);
            }
        });
        debug_assert_eq!(ra.len(), self.w * self.h * C);
    }

    #[inline]
    fn hang<const C: usize>(&self, a: Lop, y: usize, o: &mut [u8], nen: u8) {
        let (jy, ty) = (y / O, (y % O) as i32);
        let (t, d) = (&self.nut[jy * self.nx..], &self.nut[(jy + 1) * self.nx..]);
        let giua = |i: usize| (t[i].0 + (d[i].0 - t[i].0) / O as i32 * ty, t[i].1 + (d[i].1 - t[i].1) / O as i32 * ty);
        // chỗ nào chắc chắn nằm trong ảnh thì khỏi kiểm tra từng pixel
        let trong = |p: (i32, i32)| p.0 >= 0 && p.1 >= 0 && (p.0 >> 16) < a.w as i32 - 2 && (p.1 >> 16) < a.h as i32 - 2;
        let mut p = giua(0);
        for (i, o) in o.chunks_mut(O * C).enumerate() {
            let q = giua(i + 1);
            let (dx, dy) = ((q.0 - p.0) / O as i32, (q.1 - p.1) / O as i32);
            let chac = trong(p) && trong(q);
            let (mut x, mut y) = p;
            for o in o.chunks_mut(C) {
                if chac || trong((x, y)) {
                    let (i, j) = ((x >> 16) as usize, (y >> 16) as usize);
                    let (fx, fy) = (((x >> 9) & 127) as u32, ((y >> 9) & 127) as u32);
                    let s = j * a.buoc + i * C;
                    // chac: đã kiểm tra i + 1 < w, j + 1 < h
                    let (g, h) = (&a.d[s..s + 2 * C], &a.d[s + a.buoc..s + a.buoc + 2 * C]);
                    for c in 0..C {
                        let u = g[c] as u32 * (128 - fx) + g[c + C] as u32 * fx;
                        let v = h[c] as u32 * (128 - fx) + h[c + C] as u32 * fx;
                        o[c] = ((u * (128 - fy) + v * fy + 8192) >> 14) as u8;
                    }
                } else {
                    o.fill(nen);
                }
                x += dx;
                y += dy;
            }
            p = q;
        }
    }
}

/// Khử méo trong khung (x0, y0, w, h) của ảnh đã thẳng.
pub struct KhuMeo {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
    y: Bang,
    uv: Bang,
}

impl KhuMeo {
    /// k, d: của camera ở độ phân giải gốc. Khung phải chẵn vì lớp màu chỉ có một nửa độ phân giải.
    pub fn moi(k: &M3, d: &Meo, x0: usize, y0: usize, w: usize, h: usize) -> KhuMeo {
        assert!(x0 % 2 == 0 && y0 % 2 == 0 && w % 2 == 0 && h % 2 == 0, "khung phải chẵn");
        let (a, b) = (x0 as f64, y0 as f64);
        KhuMeo {
            x0, y0, w, h,
            y: Bang::moi(w, h, |u, v| lam_meo(k, d, u + a, v + b)),
            // pixel màu (i, j) nằm giữa bốn pixel sáng, ở (2i + 0,5; 2j + 0,5)
            uv: Bang::moi(w / 2, h / 2, |u, v| {
                let (x, y) = lam_meo(k, d, 2.0 * u + 0.5 + a, 2.0 * v + 0.5 + b);
                ((x - 0.5) / 2.0, (y - 0.5) / 2.0)
            }),
        }
    }

    pub fn y(&self, y: Lop, ra: &mut Vec<u8>) {
        ra.resize(self.w * self.h, 0);
        self.y.lay::<1>(y, ra, 16);
    }

    pub fn ca(&self, y: Lop, uv: Lop, ra: &mut AnhYuv) {
        (ra.w, ra.h) = (self.w, self.h);
        self.y(y, &mut ra.y);
        ra.uv.resize(self.w * self.h / 2, 0);
        self.uv.lay::<2>(uv, &mut ra.uv, 128);
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn dung_cho_va_dung_gia_tri() {
        let k = [1212.3715, 0.0, 853.8516, 0.0, 1212.3715, 648.2117, 0.0, 0.0, 1.0];
        let d = [0.0638389, -0.1044429, 0.00010018, 0.0011573, 0.0];
        let (w, h) = (1640, 1232);
        // ảnh dốc đều: giá trị sau khi khử méo phải bằng đúng toạ độ nguồn
        let dem = |f: &dyn Fn(usize, usize) -> f64| -> Vec<u8> { (0..w * h).map(|i| f(i % w, i / w).round() as u8).collect() };
        let (ax, ay) = (dem(&|x, _| 20.0 + (x % 200) as f64), dem(&|_, y| 20.0 + (y % 200) as f64));
        let m = KhuMeo::moi(&k, &d, 300, 240, 1200, 900);
        let (mut rx, mut ry) = (vec![], vec![]);
        m.y(Lop { d: &ax, w, h, buoc: w }, &mut rx);
        m.y(Lop { d: &ay, w, h, buoc: w }, &mut ry);
        for (j, i) in [(5, 7), (333, 801), (871, 1190), (450, 33)] {
            let (x, y) = lam_meo(&k, &d, (i + 300) as f64, (j + 240) as f64);
            for (r, v) in [(&rx, x), (&ry, y)] {
                if (v % 200.0) > 1.0 && (v % 200.0) < 198.0 {
                    assert!((r[j * 1200 + i] as f64 - 20.0 - v % 200.0).abs() < 0.8, "{} {v}", r[j * 1200 + i]);
                }
            }
        }
        // ngoài ảnh gốc thì tô nền
        let m = KhuMeo::moi(&k, &d, 0, 0, 1640, 1232);
        let uv = vec![90u8; w * h / 2];
        let mut a = AnhYuv::default();
        m.ca(Lop { d: &ax, w, h, buoc: w }, Lop { d: &uv, w: w / 2, h: h / 2, buoc: w }, &mut a);
        assert!(a.uv[300 * w + 800] == 90 && a.y.len() == w * h);
    }
}
