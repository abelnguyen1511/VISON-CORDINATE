//! Khử méo ống kính trên phần ảnh quanh tấm gỗ, làm thẳng từ ảnh NV12 của camera.
//!
//! Độ méo thay đổi rất chậm, nên chỉ tính chính xác toạ độ nguồn ở mỗi 16 pixel rồi nội suy thẳng ở giữa, khỏi phải đọc cả một bảng tra to bằng
//! ảnh. Quanh tấm gỗ sai nhiều nhất 0,007 pixel (lớp màu 0,012); sát góc khung hình của camera thì tới 0,03 (lớp màu 0,06).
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

/// Lấy mẫu cả đoạn 16 pixel bằng NEON, mỗi lần 8 byte. Khử méo chỉ xê dịch chứ không phóng to thu nhỏ, nên 8 byte đó luôn nằm gọn trong bốn hàng liền
/// nhau, mỗi hàng 16 byte: nạp cả bốn hàng làm một bảng rồi tra một lệnh. Sát mép ảnh không đủ chỗ nạp thì trả về false.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tam_mot<const C: usize>(a: Lop, p: (i32, i32), (dx, dy): (i32, i32), o: &mut [u8]) -> bool {
    use std::arch::aarch64::*;
    // số pixel mỗi lần; pixel thứ mấy và byte thứ mấy của từng làn
    let n = 8 / C as i32;
    let (thu, le): ([u16; 8], [u8; 8]) = if C == 1 { ([0, 1, 2, 3, 4, 5, 6, 7], [0; 8]) } else { ([0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 0, 1, 0, 1]) };
    // dx quanh 1 pixel, dy quanh 0: khác hẳn thì không phải ảnh này
    if o.len() != O * C || !(0..=78_000).contains(&dx) || dy.abs() > 8_000 {
        return false;
    }
    let (hang, cot) = (a.d.len() / a.buoc, a.buoc as i32);
    let trong = |p: (i32, i32)| {
        let j = (p.1.min(p.1 + O as i32 * dy) - 64) >> 16;
        j >= 0 && (p.1.max(p.1 + O as i32 * dy) >> 16) + 4 < hang as i32 && ((p.0 + O as i32 * dx) >> 16) * (C as i32) + 16 <= cot && p.0 >= 0
    };
    if !trong(p) {
        return false;
    }
    // SAFETY: `trong` bảo đảm bốn hàng, mỗi hàng 16 byte, nằm trong a.d; o có đúng 16 * C byte
    unsafe {
        let (thu, le) = (vld1q_u16(thu.as_ptr()), vld1_u8(le.as_ptr()));
        let bay = vdupq_n_u16(127);
        for (k, o) in o.chunks_exact_mut(8).enumerate() {
            let (x, y) = (p.0 + k as i32 * n * dx, p.1 + k as i32 * n * dy);
            // bớt đi một chút để làm tròn dy không bao giờ tụt lên hàng phía trên bảng
            let (i, j) = (x >> 16, (y.min(y + (n - 1) * dy) - 64) >> 16);
            let g = a.d.as_ptr().add(j as usize * a.buoc + i as usize * C);
            let bang = uint8x16x4_t(vld1q_u8(g), vld1q_u8(g.add(a.buoc)), vld1q_u8(g.add(2 * a.buoc)), vld1q_u8(g.add(3 * a.buoc)));
            // chỗ của từng làn so với góc bảng, dấu phẩy cố định 12 bit
            let rx = vmlaq_n_u16(vdupq_n_u16(((x - (i << 16)) >> 4) as u16), thu, ((dx + 8) >> 4) as u16);
            let ry = vmlaq_n_u16(vdupq_n_u16(((y - (j << 16)) >> 4) as u16), thu, ((dy + 8) >> 4) as u16);
            let o00 = vadd_u8(vmovn_u16(vmlaq_n_u16(vshlq_n_u16::<4>(vshrq_n_u16::<12>(ry)), vshrq_n_u16::<12>(rx), C as u16)), le);
            let o10 = vadd_u8(o00, vdup_n_u8(16));
            let ben = vdup_n_u8(C as u8);
            let (t, d) = (vqtbl4q_u8(bang, vcombine_u8(o00, vadd_u8(o00, ben))), vqtbl4q_u8(bang, vcombine_u8(o10, vadd_u8(o10, ben))));
            let fx = vmovn_u16(vandq_u16(vshrq_n_u16::<5>(rx), bay));
            let kx = vsub_u8(vdup_n_u8(128), fx);
            let t = vmlal_u8(vmull_u8(vget_low_u8(t), kx), vget_high_u8(t), fx);
            let d = vmlal_u8(vmull_u8(vget_low_u8(d), kx), vget_high_u8(d), fx);
            // t + (d - t) * fy; fy đưa về 15 bit cho lệnh nhân chỉ lấy nửa cao
            let fy = vreinterpretq_s16_u16(vshlq_n_u16::<8>(vandq_u16(vshrq_n_u16::<5>(ry), bay)));
            let (t, d) = (vreinterpretq_s16_u16(t), vreinterpretq_s16_u16(d));
            vst1_u8(o.as_mut_ptr(), vqrshrun_n_s16::<7>(vaddq_s16(t, vqrdmulhq_s16(vsubq_s16(d, t), fy))));
        }
    }
    true
}

#[cfg(not(target_arch = "aarch64"))]
fn tam_mot<const C: usize>(_: Lop, _: (i32, i32), _: (i32, i32), _: &mut [u8]) -> bool {
    false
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

    /// Lấy mẫu nội suy. C: số lớp màu xen kẽ của nguồn (1: Y; 2: UV). nen: số điền vào chỗ ngoài ảnh gốc, None là lặp lại pixel sát mép.
    fn lay<const C: usize>(&self, a: Lop, ra: &mut [u8], nen: Option<u8>, chi: [usize; 4]) {
        ra.par_chunks_mut(self.w * C * 32).enumerate().for_each(|(k, ra)| {
            for (j, o) in ra.chunks_mut(self.w * C).enumerate() {
                let y = k * 32 + j;
                if (chi[1]..chi[3]).contains(&y) {
                    self.hang::<C>(a, y, o, nen, chi[0] / O..chi[2].div_ceil(O));
                }
            }
        });
        debug_assert_eq!(ra.len(), self.w * self.h * C);
    }

    #[inline]
    fn hang<const C: usize>(&self, a: Lop, y: usize, o: &mut [u8], nen: Option<u8>, cot: std::ops::Range<usize>) {
        let (jy, ty) = (y / O, (y % O) as i32);
        let (t, d) = (&self.nut[jy * self.nx..], &self.nut[(jy + 1) * self.nx..]);
        let giua = |i: usize| (t[i].0 + (d[i].0 - t[i].0) / O as i32 * ty, t[i].1 + (d[i].1 - t[i].1) / O as i32 * ty);
        // chỗ nào chắc chắn nằm trong ảnh thì khỏi kiểm tra từng pixel
        let trong = |p: (i32, i32)| p.0 >= 0 && p.1 >= 0 && (p.0 >> 16) < a.w as i32 - 1 && (p.1 >> 16) < a.h as i32 - 1;
        let mut p = giua(cot.start);
        for (i, o) in o.chunks_mut(O * C).enumerate().take(cot.end).skip(cot.start) {
            let q = giua(i + 1);
            let (dx, dy) = ((q.0 - p.0) / O as i32, (q.1 - p.1) / O as i32);
            let chac = trong(p) && trong(q);
            if chac && tam_mot::<C>(a, p, (dx, dy), o) {
                p = q;
                continue;
            }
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
                } else if let Some(n) = nen {
                    o.fill(n);
                } else {
                    let (i, j) = ((x.saturating_add(32768) >> 16).clamp(0, a.w as i32 - 1) as usize, (y.saturating_add(32768) >> 16).clamp(0, a.h as i32 - 1) as usize);
                    o.copy_from_slice(&a.d[j * a.buoc + i * C..][..C]);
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
    lap: bool,
    /// Camera chỉ đưa phần này của ảnh (x0, y0, x1, y1): ngoài đó là màu xám đều, ảnh dùng lại thì khỏi tô lại
    chi: Option<[usize; 4]>,
}

impl KhuMeo {
    /// k, d: của camera ở độ phân giải gốc. Khung phải chẵn vì lớp màu chỉ có một nửa độ phân giải.
    pub fn moi(k: &M3, d: &Meo, x0: usize, y0: usize, w: usize, h: usize) -> KhuMeo {
        assert!(x0 % 2 == 0 && y0 % 2 == 0 && w % 2 == 0 && h % 2 == 0, "khung phải chẵn");
        let (a, b) = (x0 as f64, y0 as f64);
        KhuMeo {
            x0, y0, w, h, lap: false, chi: None,
            y: Bang::moi(w, h, |u, v| lam_meo(k, d, u + a, v + b)),
            // pixel màu (i, j) nằm giữa bốn pixel sáng, ở (2i + 0,5; 2j + 0,5)
            uv: Bang::moi(w / 2, h / 2, |u, v| {
                let (x, y) = lam_meo(k, d, 2.0 * u + 0.5 + a, 2.0 * v + 0.5 + b);
                ((x - 0.5) / 2.0, (y - 0.5) / 2.0)
            }),
        }
    }

    /// Chỗ ngoài ảnh gốc thì lặp lại pixel sát mép thay vì để đen: so với ảnh nền khỏi thấy một vệt tối giả.
    pub fn lap_mep(self) -> KhuMeo {
        KhuMeo { lap: true, ..self }
    }

    /// Camera chỉ đưa phần ảnh gốc bắt đầu từ (x, y), cỡ w x h, đều chẵn.
    pub fn cat(mut self, [x, y, w, h]: [usize; 4]) -> KhuMeo {
        // khử méo xê dịch mép vài pixel
        self.chi = Some([x.saturating_sub(32) / 32 * 32, y.saturating_sub(32) / 32 * 32, (x + w + 32).min(self.w), (y + h + 32).min(self.h)]);
        for (b, k) in [(&mut self.y, 65536), (&mut self.uv, 32768)] {
            b.nut.iter_mut().for_each(|n| *n = (n.0 - x as i32 * k, n.1 - y as i32 * k));
        }
        self
    }

    pub fn y(&self, y: Lop, ra: &mut Vec<u8>) {
        let het = [0, 0, self.w, self.h];
        let chi = self.chi.filter(|_| ra.len() == self.w * self.h).unwrap_or(het);
        ra.resize(self.w * self.h, 0);
        self.y.lay::<1>(y, ra, (!self.lap).then_some(if self.chi.is_some() { 110 } else { 16 }), chi);
    }

    pub fn ca(&self, y: Lop, uv: Lop, ra: &mut AnhYuv) {
        (ra.w, ra.h) = (self.w, self.h);
        self.y(y, &mut ra.y);
        let chi = self.chi.filter(|_| ra.uv.len() == self.w * self.h / 2).unwrap_or([0, 0, self.w, self.h]).map(|v| v / 2);
        ra.uv.resize(self.w * self.h / 2, 0);
        self.uv.lay::<2>(uv, &mut ra.uv, (!self.lap).then_some(128), chi);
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
        // ảnh nguồn không chỗ nào dưới 20: thấy 16 tức là chỗ tô nền
        assert!(a.y.contains(&16));
        KhuMeo::moi(&k, &d, 0, 0, 1640, 1232).lap_mep().ca(Lop { d: &ax, w, h, buoc: w }, Lop { d: &uv, w: w / 2, h: h / 2, buoc: w }, &mut a);
        assert!(a.y.iter().all(|v| *v >= 20) && a.uv.iter().all(|v| *v == 90));
    }

    /// Toạ độ nguồn đúng như thiết kế: tính ở mỗi nút 16 pixel, giữa các nút thì nội suy thẳng.
    fn theo_nut(f: &dyn Fn(f64, f64) -> (f64, f64), i: usize, j: usize) -> (f64, f64) {
        let (x, y) = ((i / O * O) as f64, (j / O * O) as f64);
        let (a, b, o) = ((i % O) as f64 / O as f64, (j % O) as f64 / O as f64, O as f64);
        let tron = |p: (f64, f64), q: (f64, f64), t: f64| (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t);
        tron(tron(f(x, y), f(x + o, y), a), tron(f(x, y + o), f(x + o, y + o), a), b)
    }

    #[test]
    fn anh_nhieu_khong_lay_nham_diem_nao() {
        let k = [1212.3715, 0.0, 853.8516, 0.0, 1212.3715, 648.2117, 0.0, 0.0, 1.0];
        let d = [0.0638389, -0.1044429, 0.00010018, 0.0011573, 0.0];
        let (w, h) = (1640usize, 1232usize);
        // ảnh nhiễu hoàn toàn: lấy nhầm một điểm bên cạnh là lộ ngay
        let mut t = 7u32;
        let nhieu: Vec<u8> = (0..w * h).map(|_| { t ^= t << 13; t ^= t >> 17; t ^= t << 5; (t >> 11) as u8 }).collect();
        // mỗi khung cho những chỗ gãy đoạn khác nhau; hai khung đầu và cuối chạm mép ảnh, nơi không đủ chỗ cho NEON
        for (x0, y0, rw, rh) in [(0, 0, 1640, 1232), (238, 356, 1162, 700), (10, 6, 330, 214), (1300, 900, 338, 330)] {
            let m = KhuMeo::moi(&k, &d, x0, y0, rw, rh);
            let mut a = AnhYuv::default();
            m.ca(Lop { d: &nhieu, w, h, buoc: w }, Lop { d: &nhieu[..w * h / 2], w: w / 2, h: h / 2, buoc: w }, &mut a);
            // c: số lớp màu xen kẽ, (tw, th): cỡ lớp nguồn
            let so = |ra: &[u8], f: &dyn Fn(f64, f64) -> (f64, f64), c: usize, rw: usize, rh: usize, tw: usize, th: usize| {
                let mut dem = 0;
                for j in 0..rh {
                    for i in 0..rw {
                        let (x, y) = theo_nut(f, i, j);
                        if x < 0.01 || y < 0.01 || x > tw as f64 - 1.01 || y > th as f64 - 1.01 {
                            continue;
                        }
                        let (u, v) = (x as usize, y as usize);
                        let (p, q) = (x - u as f64, y - v as f64);
                        for le in 0..c {
                            let g = |i: usize, j: usize| nhieu[j * tw * c + i * c + le] as f64;
                            let dung = (g(u, v) * (1.0 - p) + g(u + 1, v) * p) * (1.0 - q) + (g(u, v + 1) * (1.0 - p) + g(u + 1, v + 1) * p) * q;
                            let r = ra[(j * rw + i) * c + le];
                            // toạ độ lẻ chỉ giữ 1/128 pixel mỗi chiều, mỗi chiều đổi nhiều nhất 255
                            assert!((r as f64 - dung).abs() < 5.0, "lớp {c} khung {x0},{y0} điểm {i},{j}: {r} thay vì {dung:.1}");
                            dem += 1;
                        }
                    }
                }
                assert!(dem * 10 > rw * rh * c * 9);
            };
            let fy = |u: f64, v: f64| lam_meo(&k, &d, u + x0 as f64, v + y0 as f64);
            let fuv = |u: f64, v: f64| {
                let (x, y) = lam_meo(&k, &d, 2.0 * u + 0.5 + x0 as f64, 2.0 * v + 0.5 + y0 as f64);
                ((x - 0.5) / 2.0, (y - 0.5) / 2.0)
            };
            so(&a.y, &fy, 1, rw, rh, w, h);
            so(&a.uv, &fuv, 2, rw / 2, rh / 2, w / 2, h / 2);
            // và cách tính theo nút không được xa phép khử méo thật
            let xa = |f: &dyn Fn(f64, f64) -> (f64, f64), rw: usize, rh: usize| (0..rw * rh).map(|k| {
                let (a, b) = (theo_nut(f, k % rw, k / rw), f((k % rw) as f64, (k / rw) as f64));
                (a.0 - b.0).hypot(a.1 - b.1)
            }).fold(0.0, f64::max);
            if (x0, y0) == (238, 356) {
                assert!(xa(&fy, rw, rh) < 0.008 && xa(&fuv, rw / 2, rh / 2) < 0.013);
            }
        }
    }
}
