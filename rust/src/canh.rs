//! Cảnh đang nhìn: lưới nằm đâu trên ảnh, ảnh mặt gỗ trống đưa về đúng góc nhìn này, và bộ lọc nhiễu theo thời gian.
use crate::anh::to_da_giac;
use crate::hinh_hoc::{chieu, nghich_dao, nhan, TuThe, M3};
use crate::luoi::{Luoi, Xam};
use crate::tach::{AnhYuv, Chuan, Manh};
use rayon::prelude::*;
use std::path::Path;

/// Vùng tìm vật rộng ra ngoài lưới chừng này ô.
pub const LE: f64 = 0.35;

/// Ảnh mặt gỗ lúc trống và lưới trên chính ảnh đó.
pub struct GoTrong {
    pub anh: AnhYuv,
    pub h: M3,
}

/// Bộ lọc Catmull-Rom.
#[inline]
fn cr(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t + t2 - 0.5 * t3, 1.0 - 2.5 * t2 + 1.5 * t3, 0.5 * t + 2.0 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3]
}

impl GoTrong {
    /// Tệp PNG ba lớp Y, U, V (đủ nét). h: lưới trên ảnh; chưa biết thì tìm bằng ma trận camera k.
    pub fn doc(tep: &Path, h: Option<M3>, k: &M3) -> Result<GoTrong, String> {
        let d = png::Decoder::new(std::fs::File::open(tep).map_err(|e| format!("{}: {e}", tep.display()))?);
        let mut r = d.read_info().map_err(|e| e.to_string())?;
        let mut b = vec![0; r.output_buffer_size()];
        let i = r.next_frame(&mut b).map_err(|e| e.to_string())?;
        if i.color_type != png::ColorType::Rgb || i.bit_depth != png::BitDepth::Eight {
            return Err("ảnh mặt gỗ phải có 3 lớp 8 bit".into());
        }
        let (w, hh) = (i.width as usize & !1, i.height as usize & !1);
        // OpenCV ghi lớp theo thứ tự ngược: V, U, Y
        let lay = |x: usize, y: usize, c: usize| b[(y * i.width as usize + x) * 3 + 2 - c];
        let y: Vec<u8> = (0..w * hh).map(|k| lay(k % w, k / w, 0)).collect();
        let uv: Vec<u8> = (0..w * hh / 2).map(|k| {
            let (x, y, c) = ((k % w) / 2 * 2, k / w * 2, 1 + (k % w) % 2);
            ((lay(x, y, c) as u16 + lay(x + 1, y, c) as u16 + lay(x, y + 1, c) as u16 + lay(x + 1, y + 1, c) as u16 + 2) / 4) as u8
        }).collect();
        let anh = AnhYuv { w, h: hh, y, uv };
        let h = match h {
            Some(h) => h,
            None => crate::luoi::tim(&xam(&anh), k).ok_or("không thấy lưới trên ảnh mặt gỗ trống")?.h,
        };
        Ok(GoTrong { anh, h })
    }

    pub fn ghi(&self, tep: &Path) -> Result<(), String> {
        let a = &self.anh;
        let f = std::fs::File::create(tep).map_err(|e| e.to_string())?;
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), a.w as u32, a.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        let d: Vec<u8> = (0..a.w * a.h).flat_map(|k| {
            let q = (k / a.w / 2) * a.w + (k % a.w) / 2 * 2;
            [a.uv[q + 1], a.uv[q], a.y[k]]
        }).collect();
        e.write_header().and_then(|mut w| w.write_image_data(&d)).map_err(|e| e.to_string())
    }

    /// Mặt gỗ trống nhìn từ thế mới: lưới nằm ở h, ảnh cỡ w x hh.
    pub fn nhin(&self, h: &M3, w: usize, hh: usize) -> AnhYuv {
        let g = nhan(&self.h, &nghich_dao(h));
        let a = &self.anh;
        let mut y = vec![0u8; w * hh];
        y.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
            for (i, o) in o.iter_mut().enumerate() {
                let (u, v) = chieu(&g, i as f64, j as f64);
                let (u, v) = (u.clamp(1.0, a.w as f64 - 3.0) as f32, v.clamp(1.0, a.h as f64 - 3.0) as f32);
                let (x, z) = (u as usize, v as usize);
                let (p, q) = (cr(u - x as f32), cr(v - z as f32));
                let mut s = 0.0;
                for (r, q) in q.iter().enumerate() {
                    let d = &a.y[(z + r - 1) * a.w + x - 1..][..4];
                    s += q * (p[0] * d[0] as f32 + p[1] * d[1] as f32 + p[2] * d[2] as f32 + p[3] * d[3] as f32);
                }
                *o = (s + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
        let mut uv = vec![0u8; w * hh / 2];
        let (cw, ch) = (a.w / 2, a.h / 2);
        uv.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
            for (i, o) in o.chunks_exact_mut(2).enumerate() {
                let (u, v) = chieu(&g, 2.0 * i as f64 + 0.5, 2.0 * j as f64 + 0.5);
                let (u, v) = (((u - 0.5) / 2.0).clamp(0.0, cw as f64 - 1.001) as f32, ((v - 0.5) / 2.0).clamp(0.0, ch as f64 - 1.001) as f32);
                let (x, z) = (u as usize, v as usize);
                let (p, q) = (u - x as f32, v - z as f32);
                for (c, o) in o.iter_mut().enumerate() {
                    let f = |x: usize, z: usize| a.uv[z * a.w + 2 * x + c] as f32;
                    *o = ((f(x, z) * (1.0 - p) + f(x + 1, z) * p) * (1.0 - q) + (f(x, z + 1) * (1.0 - p) + f(x + 1, z + 1) * p) * q + 0.5) as u8;
                }
            }
        });
        AnhYuv { w, h: hh, y, uv }
    }
}

/// Ảnh xám 0..255 cho phần tìm lưới (camera gửi dải hẹp 16..235).
pub fn xam(a: &AnhYuv) -> Xam {
    Xam { w: a.w, h: a.h, d: a.y.iter().map(|y| (*y as f32 - 16.0) * (255.0 / 219.0)).collect() }
}

/// Khung cắt quanh tấm gỗ trên ảnh trọn khung (chừa chỗ phía sau cho vật cao): x0, y0, rộng, cao.
pub fn khung_cat(l: &Luoi, w: usize, h: usize) -> [usize; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for x in [-2.5, l.cot as f64 + 2.5] {
        for y in [-1.5, l.hang as f64 + 1.0] {
            let (u, v) = chieu(&l.h, x, y);
            b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
        }
    }
    let f = |v: f64, d: f64, tran: usize| ((v + d).trunc().clamp(0.0, tran as f64) as usize) & !1;
    let (x0, y0, x1, y1) = (f(b[0], -60.0, w), f(b[1], -240.0, h), f(b[2], 60.0, w), f(b[3], 30.0, h));
    [x0, y0, x1 - x0, y1 - y0]
}

/// Mọi thứ cố định khi tấm gỗ và camera nằm yên.
pub struct Canh {
    pub luoi: Luoi,
    pub tt: TuThe,
    pub w: usize,
    pub h: usize,
    pub chuan: Chuan,
    /// Phần ảnh đưa vào mạng đo độ sâu: x0, y0, rộng, cao
    pub khung_sau: [f64; 4],
    hi: M3,
}

impl Canh {
    /// luoi, k: của phần ảnh đã cắt cỡ w x h.
    pub fn moi(luoi: Luoi, k: &M3, w: usize, h: usize, go: &GoTrong) -> Canh {
        let (c, r) = (luoi.cot as f64, luoi.hang as f64);
        let goc: Vec<(f64, f64)> = [(-LE, -LE), (c + LE, -LE), (c + LE, r + LE), (-LE, r + LE)].iter().map(|&(x, y)| {
            let (u, v) = chieu(&luoi.h, x, y);
            ((u - 0.5) / 2.0, (v - 0.5) / 2.0)
        }).collect();
        let (hw, hh) = (w / 2, h / 2);
        let mut vung = vec![0u8; hw * hh];
        to_da_giac(&[goc], hw, hh, 0, 0, |j, a, b| vung[j * hw + a..j * hw + b].fill(1));
        // mạng chạy với khung 4:3 có trọn tấm gỗ và chỗ phía sau
        let kw = (h as f64 * 4.0 / 3.0).min(w as f64);
        let giua = 0.5 * (chieu(&luoi.h, 0.0, 0.0).0 + chieu(&luoi.h, c, 0.0).0);
        Canh {
            tt: TuThe::tu_h(&luoi.h, k),
            chuan: Chuan::moi(go.nhin(&luoi.h, w, h), vung),
            khung_sau: [(giua - 0.5 * kw).clamp(0.0, w as f64 - kw), 0.0, kw, h as f64],
            hi: nghich_dao(&luoi.h),
            luoi, w, h,
        }
    }

    /// Mảng này là tay, hoặc vật thò từ ngoài tấm gỗ vào. Chỉ chạm mép xa thì là vật cao, trừ khi có màu da.
    pub fn la_ngoai(&self, m: &Manh) -> bool {
        let (c, r) = (self.luoi.cot as f64, self.luoi.hang as f64);
        let (mut gan, mut xa) = (0, 0);
        let v = &m.vien[0];
        for p in v {
            let (x, y) = chieu(&self.hi, p.0, p.1);
            if y > r + LE - 0.2 {
                xa += 1;
            } else if x < -LE + 0.2 || x > c + LE - 0.2 || y < -LE + 0.2 {
                gan += 1;
            }
        }
        gan > 4.max(v.len() / 25) || xa > 3 && m.da > 0.4
    }
}

/// Cạnh khối vuông dùng để xét chuyển động (pixel).
pub const O: usize = 8;
/// Cộng dồn tối đa chừng này khung.
const DON: u16 = 8;

/// Lọc nhiễu theo thời gian: chỗ nào nằm yên thì lấy trung bình vài khung gần nhất, chỗ nào đang động thì lấy khung mới nhất.
#[derive(Default)]
pub struct Loc {
    w: usize,
    h: usize,
    pub bw: usize,
    pub bh: usize,
    y: Vec<u16>,
    uv: Vec<u16>,
    truoc: Vec<i32>,
    /// Khối này đã yên bao nhiêu khung
    pub yen: Vec<u16>,
}

/// Trung bình của khối đổi quá chừng này (đơn vị 1/64 nấc sáng) là có chuyển động.
const NGUONG_DONG: i32 = 64 * 3;

impl Loc {
    /// Thêm một khung. Trả về ảnh đã lọc.
    pub fn them(&mut self, a: &AnhYuv, ra: &mut AnhYuv) {
        if (self.w, self.h) != (a.w, a.h) {
            let (bw, bh) = (a.w.div_ceil(O), a.h.div_ceil(O));
            *self = Loc { w: a.w, h: a.h, bw, bh, y: vec![0; a.w * a.h], uv: vec![0; a.w * a.h / 2], truoc: vec![-1 << 20; bw * bh], yen: vec![0; bw * bh] };
        }
        (ra.w, ra.h) = (a.w, a.h);
        ra.y.resize(a.y.len(), 0);
        ra.uv.resize(a.uv.len(), 0);
        let (w, bw) = (self.w, self.bw);
        self.y.par_chunks_mut(w * O).zip(self.uv.par_chunks_mut(w * O / 2)).zip(ra.y.par_chunks_mut(w * O)).zip(ra.uv.par_chunks_mut(w * O / 2))
            .zip(self.truoc.par_chunks_mut(bw)).zip(self.yen.par_chunks_mut(bw)).enumerate().for_each(|(j, (((((ty, tuv), ry), ruv), truoc), yen))| {
                let (sy, suv) = (&a.y[j * O * w..][..ty.len()], &a.uv[j * O * w / 2..][..tuv.len()]);
                let hang = ty.len() / w;
                for i in 0..bw {
                    let (x0, x1) = (i * O, ((i + 1) * O).min(w));
                    let s: u32 = (0..hang).map(|r| sy[r * w + x0..r * w + x1].iter().map(|v| *v as u32).sum::<u32>()).sum();
                    let tb = (s * 64 / (hang * (x1 - x0)) as u32) as i32;
                    yen[i] = if (tb - truoc[i]).abs() > NGUONG_DONG { 0 } else { yen[i].saturating_add(1) };
                    // so với mức đã nhớ chứ không so khung liền trước: đổi từ từ vẫn nhận ra
                    if yen[i] == 0 {
                        truoc[i] = tb;
                    } else {
                        truoc[i] += (tb - truoc[i]) / 16;
                    }
                }
                let chay = |t: &mut [u16], s: &[u8], r: &mut [u8], n: u16| {
                    // t: trung bình x 64
                    let n = (n + 1).min(DON) as i32;
                    if n == 1 {
                        for ((t, s), r) in t.iter_mut().zip(s).zip(r) {
                            *t = (*s as u16) << 6;
                            *r = *s;
                        }
                    } else {
                        let k = 65536 / n;
                        for ((t, s), r) in t.iter_mut().zip(s).zip(r) {
                            let v = *t as i32 + ((((*s as i32) << 6) - *t as i32) * k >> 16);
                            *t = v as u16;
                            *r = ((v + 32) >> 6).min(255) as u8;
                        }
                    }
                };
                for r in 0..hang {
                    for i in 0..bw {
                        let (x0, x1) = (i * O, ((i + 1) * O).min(w));
                        chay(&mut ty[r * w + x0..r * w + x1], &sy[r * w + x0..r * w + x1], &mut ry[r * w + x0..r * w + x1], yen[i]);
                    }
                }
                for r in 0..hang / 2 {
                    for i in 0..bw {
                        let (x0, x1) = (i * O, ((i + 1) * O).min(w));
                        chay(&mut tuv[r * w + x0..r * w + x1], &suv[r * w + x0..r * w + x1], &mut ruv[r * w + x0..r * w + x1], yen[i]);
                    }
                }
            });
    }

    /// Mọi khối trong khung pixel này đã yên ít nhất mấy khung.
    pub fn yen_trong(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> u16 {
        (y0 / O..(y1.div_ceil(O)).min(self.bh)).flat_map(|j| (x0 / O..(x1.div_ceil(O)).min(self.bw)).map(move |i| j * self.bw + i)).map(|k| self.yen[k]).min().unwrap_or(0)
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn loc_nhieu_va_nhan_chuyen_dong() {
        let (w, h) = (160, 96);
        let mut n = 7u32;
        let mut ngau = || {
            n ^= n << 13;
            n ^= n >> 17;
            n ^= n << 5;
            (n % 9) as i32 - 4
        };
        let mut l = Loc::default();
        let mut ra = AnhYuv::default();
        for _ in 0..12 {
            let a = AnhYuv { w, h, y: (0..w * h).map(|_| (120 + ngau()) as u8).collect(), uv: vec![130; w * h / 2] };
            l.them(&a, &mut ra);
        }
        let s = ra.y.iter().map(|v| (*v as f64 - 120.0).powi(2)).sum::<f64>() / ra.y.len() as f64;
        assert!(s.sqrt() < 1.3, "còn nhiễu {}", s.sqrt());
        assert!(l.yen_trong(0, 0, w, h) >= 10);
        let mut a = AnhYuv { w, h, y: vec![120; w * h], uv: vec![130; w * h / 2] };
        (40..56).for_each(|j| a.y[j * w + 64..j * w + 80].fill(180));
        l.them(&a, &mut ra);
        assert_eq!((l.yen_trong(64, 40, 80, 56), ra.y[45 * w + 70]), (0, 180));
        assert!(l.yen_trong(0, 0, 60, 96) >= 11);
    }

    #[test]
    fn anh_go_trong_dua_ve_goc_nhin_moi() {
        let tt = crate::khop::camera_thu();
        let h = tt.h_tai(0.0);
        let sang = |x: f64, y: f64| 120.0 + 40.0 * (x * 1.3).sin() * (y * 0.9).cos();
        let ve = |h: &M3| {
            let hi = nghich_dao(h);
            let (w, c) = (1200, 800);
            AnhYuv { w, h: c, y: (0..w * c).map(|k| { let (x, y) = chieu(&hi, (k % w) as f64, (k / w) as f64); sang(x, y).round() as u8 }).collect(), uv: vec![128; w * c / 2] }
        };
        let (s, c) = 0.1f64.sin_cos();
        let h2 = nhan(&h, &[c, -s, 0.4, s, c, -0.3, 0.0, 0.0, 1.0]);
        let (a, b) = (GoTrong { anh: ve(&h), h }, ve(&h2));
        let r = a.nhin(&h2, 1200, 800);
        let hi = nghich_dao(&h2);
        let (mut e, mut n) = (0.0, 0);
        for k in (0..1200 * 800).step_by(37) {
            let (x, y) = chieu(&hi, (k % 1200) as f64, (k / 1200) as f64);
            if (1.0..18.0).contains(&x) && (1.0..20.0).contains(&y) {
                e += (r.y[k] as f64 - b.y[k] as f64).abs();
                n += 1;
            }
        }
        assert!(e / (n as f64) < 0.8, "{}", e / n as f64);
    }
}
