//! Đổi bản đồ độ sâu của mạng ra độ cao thật so với mặt gỗ, lấy chính mặt gỗ làm thước.
//!
//! Mạng cho nghịch đảo độ sâu đúng tới một hệ số và một số cộng. Độ sâu của mặt gỗ thì biết chắc nhờ lưới, nên khớp hai số đó ở những chỗ
//! gỗ trống. Quanh từng vật còn lệch chút ít thì bù tiếp bằng một mặt phẳng khớp ở gỗ sát vật.
use crate::anh::no;
use crate::hinh_hoc::TuThe;

/// Bản đồ độ sâu đã chỉnh theo mặt gỗ. Điểm (i, j) của mạng ứng với pixel (x0 + (i + 0,5)·rộng/w - 0,5; ...) của ảnh.
pub struct Sau {
    pub w: usize,
    pub h: usize,
    /// Phần ảnh đã đưa vào mạng: x0, y0, rộng, cao
    pub khung: [f64; 4],
    pub tt: TuThe,
    /// Nghịch đảo độ sâu đã chỉnh
    qz: Vec<f32>,
    /// 1: gỗ trống
    go: Vec<u8>,
    /// Nghịch đảo độ sâu của mặt gỗ tại pixel (u, v): a·u + b·v + c
    qg: [f64; 3],
    /// Độ cao camera
    cz: f64,
    cot: f64,
    hang: f64,
}

fn giua(a: &mut [f32]) -> f32 {
    let k = a.len() / 2;
    *a.select_nth_unstable_by(k, f32::total_cmp).1
}

/// Giải hệ 3x3 đối xứng.
fn giai3(a: [f64; 6], b: [f64; 3]) -> [f64; 3] {
    let m = [a[0], a[1], a[2], a[1], a[3], a[4], a[2], a[4], a[5]];
    let d = crate::hinh_hoc::dinh_thuc(&m);
    if d.abs() < 1e-12 {
        return [0.0; 3];
    }
    crate::hinh_hoc::nhan_v(&crate::hinh_hoc::nghich_dao(&m), &b)
}

impl Sau {
    /// q: nghịch đảo độ sâu mạng trả ra; vat(u, v): pixel đó có vật hay không. None nếu gỗ trống quá ít.
    pub fn moi(q: &[f32], w: usize, h: usize, khung: [f64; 4], tt: TuThe, cot: f64, hang: f64, vat: impl Fn(f64, f64) -> bool) -> Option<Sau> {
        let o = tt.tam();
        // mặt gỗ z = 0: o_z + d_z / q = 0, mà d_z tuyến tính theo (u, v)
        let (d0, du, dv) = (tt.tia(0.0, 0.0), tt.tia(1.0, 0.0), tt.tia(0.0, 1.0));
        let qg = [-(du[2] - d0[2]) / o[2], -(dv[2] - d0[2]) / o[2], -d0[2] / o[2]];
        let mut s = Sau { w, h, khung, tt, qz: vec![], go: vec![0; w * h], qg, cz: o[2], cot, hang };
        const LE: f64 = 0.6;
        let mut che = vec![0u8; w * h];
        for j in 0..h {
            for i in 0..w {
                let (u, v) = s.diem(i, j);
                let g = s.q_go(u, v);
                if g <= 1e-6 {
                    continue;
                }
                let d = s.tt.tia(u, v);
                let (x, y) = (o[0] + d[0] / g, o[1] + d[1] / g);
                if x > -LE && y > -LE && x < cot + LE && y < hang + LE {
                    s.go[j * w + i] = 1;
                    che[j * w + i] = vat(u, v) as u8;
                }
            }
        }
        for (g, c) in s.go.iter_mut().zip(no(&che, w, h, 3, 3)) {
            *g &= 1 - c;
        }
        let ds: Vec<usize> = (0..w * h).filter(|&k| s.go[k] > 0).collect();
        if ds.len() < 200 {
            return None;
        }
        let buoc = (ds.len() / 12000).max(1);
        let mau: Vec<(f64, f64)> = ds.iter().step_by(buoc).map(|&k| {
            let (u, v) = s.diem(k % w, k / w);
            (q[k] as f64, s.q_go(u, v))
        }).collect();
        let mut t = vec![1.0f64; mau.len()];
        let (mut a, mut b) = (1.0, 0.0);
        let mut du = vec![0f32; mau.len()];
        for _ in 0..10 {
            let (mut n, mut x, mut y, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for ((p, r), t) in mau.iter().zip(&t) {
                let t = t * t;
                n += t;
                x += t * p;
                y += t * r;
                xx += t * p * p;
                xy += t * p * r;
            }
            a = (n * xy - x * y) / (n * xx - x * x).max(1e-12);
            b = (y - a * x) / n;
            for (d, (p, r)) in du.iter_mut().zip(&mau) {
                *d = (r - a * p - b).abs() as f32;
            }
            let k = 2.0 * 1.4826 * giua(&mut du.clone()) as f64 + 1e-9;
            for (t, d) in t.iter_mut().zip(&du) {
                *t = 1.0 / (1.0 + (*d as f64 / k).powi(2));
            }
        }
        s.qz = q.iter().map(|q| (a * *q as f64 + b) as f32).collect();
        Some(s)
    }

    #[inline]
    fn diem(&self, i: usize, j: usize) -> (f64, f64) {
        let k = &self.khung;
        ((i as f64 + 0.5) * k[2] / self.w as f64 - 0.5 + k[0], (j as f64 + 0.5) * k[3] / self.h as f64 - 0.5 + k[1])
    }

    #[inline]
    fn q_go(&self, u: f64, v: f64) -> f64 {
        self.qg[0] * u + self.qg[1] * v + self.qg[2]
    }

    /// Nghịch đảo độ sâu tại pixel (u, v), nội suy.
    #[inline]
    fn q_tai(&self, u: f64, v: f64) -> f64 {
        let k = &self.khung;
        let x = ((u + 0.5 - k[0]) * self.w as f64 / k[2] - 0.5).clamp(0.0, self.w as f64 - 1.001);
        let y = ((v + 0.5 - k[1]) * self.h as f64 / k[3] - 0.5).clamp(0.0, self.h as f64 - 1.001);
        let (i, j) = (x as usize, y as usize);
        let (p, q) = (x - i as f64, y - j as f64);
        let f = |i: usize, j: usize| self.qz[j * self.w + i] as f64;
        (f(i, j) * (1.0 - p) + f(i + 1, j) * p) * (1.0 - q) + (f(i, j + 1) * (1.0 - p) + f(i + 1, j + 1) * p) * q
    }

    #[inline]
    fn bu(&self, p: &[f64; 3], u: f64, v: f64) -> f64 {
        let k = &self.khung;
        p[0] * ((u - k[0]) / k[2] - 0.5) + p[1] * ((v - k[1]) / k[3] - 0.5) + p[2]
    }

    /// Phần bù riêng cho một vật: mặt phẳng khớp với chỗ còn lệch ở gỗ quanh vật, gần vật thì nặng hơn.
    pub fn rieng(&self, la: impl Fn(f64, f64) -> bool) -> [f64; 3] {
        let (w, h) = (self.w, self.h);
        let mut xa = vec![f32::MAX; w * h];
        let mut n = 0;
        for j in 0..h {
            for i in 0..w {
                let (u, v) = self.diem(i, j);
                if la(u, v) {
                    xa[j * w + i] = 0.0;
                    n += 1;
                }
            }
        }
        if n == 0 {
            return [0.0; 3];
        }
        // khoảng cách tới vật, hai lượt quét
        const C: f32 = 1.4142;
        let lay = |xa: &[f32], i: isize, j: isize| if i < 0 || j < 0 || i >= w as isize || j >= h as isize { f32::MAX } else { xa[j as usize * w + i as usize] };
        for j in 0..h as isize {
            for i in 0..w as isize {
                let m = (lay(&xa, i - 1, j) + 1.0).min(lay(&xa, i, j - 1) + 1.0).min(lay(&xa, i - 1, j - 1) + C).min(lay(&xa, i + 1, j - 1) + C);
                let o = &mut xa[j as usize * w + i as usize];
                *o = o.min(m);
            }
        }
        for j in (0..h as isize).rev() {
            for i in (0..w as isize).rev() {
                let m = (lay(&xa, i + 1, j) + 1.0).min(lay(&xa, i, j + 1) + 1.0).min(lay(&xa, i + 1, j + 1) + C).min(lay(&xa, i - 1, j + 1) + C);
                let o = &mut xa[j as usize * w + i as usize];
                *o = o.min(m);
            }
        }
        let s = (0.5 * (n as f32).sqrt()).max(12.0);
        let ds: Vec<usize> = (0..w * h).filter(|&k| self.go[k] > 0 && xa[k] < 5.0 * s).collect();
        if ds.len() < 60 {
            return [0.0; 3];
        }
        let kh = &self.khung;
        let mau: Vec<([f64; 2], f64, f64)> = ds.iter().step_by((ds.len() / 6000).max(1)).map(|&k| {
            let (u, v) = self.diem(k % w, k / w);
            ([(u - kh[0]) / kh[2] - 0.5, (v - kh[1]) / kh[3] - 0.5], self.q_go(u, v) - self.qz[k] as f64, (-xa[k] / s).exp() as f64)
        }).collect();
        let mut t: Vec<f64> = mau.iter().map(|m| m.2).collect();
        let mut p = [0.0; 3];
        let mut du = vec![0f32; mau.len()];
        for _ in 0..6 {
            let (mut a, mut b) = ([0.0; 6], [0.0; 3]);
            for ((x, e, _), t) in mau.iter().zip(&t) {
                let t = t * t;
                a[0] += t * x[0] * x[0];
                a[1] += t * x[0] * x[1];
                a[2] += t * x[0];
                a[3] += t * x[1] * x[1];
                a[4] += t * x[1];
                a[5] += t;
                b[0] += t * x[0] * e;
                b[1] += t * x[1] * e;
                b[2] += t * e;
            }
            p = giai3(a, b);
            for (d, (x, e, _)) in du.iter_mut().zip(&mau) {
                *d = (e - p[0] * x[0] - p[1] * x[1] - p[2]).abs() as f32;
            }
            let k = 2.0 * 1.4826 * giua(&mut du.clone()) as f64 + 1e-9;
            for ((t, d), m) in t.iter_mut().zip(&du).zip(&mau) {
                *t = m.2 / (1.0 + (*d as f64 / k).powi(2));
            }
        }
        p
    }

    /// Độ cao (ô) so với mặt gỗ của thứ nhìn thấy tại pixel (u, v).
    #[inline]
    pub fn cao(&self, u: f64, v: f64, bu: &[f64; 3]) -> f64 {
        self.cz * (1.0 - self.q_go(u, v) / (self.q_tai(u, v) + self.bu(bu, u, v)).max(1e-4))
    }

    /// Thứ nhìn thấy tại pixel (u, v) có đứng trên tấm gỗ không, và cao bao nhiêu. Âm nếu nó ở ngoài tấm gỗ (đồ đạc, căn phòng phía sau).
    pub fn tren_go(&self, u: f64, v: f64, le: f64) -> f64 {
        let q = self.q_tai(u, v).max(1e-4);
        let (o, d) = (self.tt.tam(), self.tt.tia(u, v));
        let (x, y) = (o[0] + d[0] / q, o[1] + d[1] / q);
        // phía gần thì nới rộng: tia nhìn tới chỗ cao gần như nằm ngang, độ cao sai 1 ô đã đẩy điểm lùi về phía camera 4 ô
        if x < -le || y < -8.0 || x > self.cot + le || y > self.hang + le {
            return -1.0;
        }
        o[2] + d[2] / q
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::{Dang, Khoi};

    #[test]
    fn dua_ve_do_cao_that() {
        let tt = crate::khop::camera_thu();
        let hop = Khoi { dang: Dang::Hop, p: [9.0, 14.0, 0.3, 5.0, 3.0, 4.0], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
        let (w, h, khung) = (518, 392, [150.0, 0.0, 924.0, 692.0]);
        let o = tt.tam();
        let mut q = vec![0f32; w * h];
        let diem = |i: usize, j: usize| ((i as f64 + 0.5) * 924.0 / 518.0 - 0.5 + 150.0, (j as f64 + 0.5) * 692.0 / 392.0 - 0.5);
        for j in 0..h {
            for i in 0..w {
                let (u, v) = diem(i, j);
                let d = tt.tia(u, v);
                let z = hop.gap(&o, &d).unwrap_or(0.0);
                let g = d[2] / (z - o[2]);
                // mạng trả ra số đúng tới một hệ số và một số cộng, thêm một độ nghiêng nhẹ
                q[j * w + i] = (g * 3.7 + 0.02 + 0.004 * u / 924.0) as f32;
            }
        }
        let la = |u: f64, v: f64| hop.gap(&o, &tt.tia(u, v)).is_some();
        let s = Sau::moi(&q, w, h, khung, tt, 19.0, 26.0, la).unwrap();
        let p = s.rieng(la);
        let mut e = vec![];
        for j in (0..692).step_by(5) {
            for i in (150..1074).step_by(5) {
                let (u, v) = (i as f64, j as f64);
                if (-2..=2).all(|a| la(u + 2.0 * a as f64, v) && la(u, v + 2.0 * a as f64)) {
                    e.push((s.cao(u, v, &p) - hop.gap(&o, &tt.tia(u, v)).unwrap()).abs());
                }
            }
        }
        e.sort_by(f64::total_cmp);
        assert!(e.len() > 200 && e[e.len() * 9 / 10] < 0.06, "{} {:?}", e.len(), e.last());
        let (u, v, _) = tt.chieu3(&[9.0, 14.0, 4.0]);
        assert!((s.tren_go(u, v, 0.7) - 4.0).abs() < 0.3);
        assert!(s.tren_go(u, 4.0, 0.7) < 0.0);
    }
}
