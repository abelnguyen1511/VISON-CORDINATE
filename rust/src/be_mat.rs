//! Bề mặt của vật dưới dạng các tam giác. Hình 3D trên web, điểm lấy trên mặt vật, ảnh nhìn từ camera ảo và tệp cho bộ mô phỏng đều lấy từ
//! đây, nên luôn khớp nhau.
use crate::hinh_hoc::{cham, dai, nhan_v, tich_co_huong, M3, V3};
use crate::hinh_vat::HinhVat;
use crate::khop::{Dang, Khoi, THANH};
use crate::theo::ViTri;
use rayon::prelude::*;
use std::f64::consts::TAU;

/// Đỉnh, pháp tuyến của từng đỉnh, và các tam giác (ngược chiều kim đồng hồ khi nhìn từ ngoài vào).
#[derive(Clone, Debug, Default)]
pub struct BeMat {
    pub dinh: Vec<V3>,
    pub phap: Vec<V3>,
    pub mat: Vec<[u32; 3]>,
}

fn don_vi(a: V3) -> V3 {
    let l = dai(&a).max(1e-12);
    a.map(|v| v / l)
}

impl BeMat {
    fn da_giac(&mut self, d: &[V3]) {
        let n = don_vi(tich_co_huong(&[0, 1, 2].map(|i| d[1][i] - d[0][i]), &[0, 1, 2].map(|i| d[2][i] - d[0][i])));
        let k = self.dinh.len() as u32;
        self.dinh.extend_from_slice(d);
        self.phap.extend(d.iter().map(|_| n));
        self.mat.extend((1..d.len() as u32 - 1).map(|i| [k, k + i, k + i + 1]));
    }

    /// Mặt tròn xoay quanh trục z. Mỗi đoạn là (r, z, pháp tuyến r, pháp tuyến z) ở hai đầu; đi sao cho phía ngoài luôn ở bên phải.
    fn tron_xoay(&mut self, doan: &[[[f64; 4]; 2]], n: usize) {
        for d in doan {
            let k = self.dinh.len() as u32;
            for i in 0..=n {
                let (s, c) = (TAU * (i % n) as f64 / n as f64).sin_cos();
                for [r, z, a, b] in d {
                    self.dinh.push([r * c, r * s, *z]);
                    self.phap.push([a * c, a * s, *b]);
                }
            }
            for i in 0..n as u32 {
                let (a, b, c, e) = (k + 2 * i, k + 2 * i + 2, k + 2 * i + 3, k + 2 * i + 1);
                if d[0][0] > 1e-9 {
                    self.mat.push([a, b, c]);
                }
                if d[1][0] > 1e-9 {
                    self.mat.push([a, c, e]);
                }
            }
        }
    }

    /// Mặt tròn xoay có đường sinh là các điểm (r, z) nối thẳng.
    fn gap_khuc(&mut self, p: &[(f64, f64)], n: usize) {
        let d: Vec<_> = p.windows(2).filter(|w| w[0] != w[1]).map(|w| {
            let (a, b) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let l = a.hypot(b);
            [w[0], w[1]].map(|q| [q.0, q.1, b / l, -a / l])
        }).collect();
        self.tron_xoay(&d, n);
    }

    fn bien(&mut self, f: impl Fn(&V3) -> V3, g: impl Fn(&V3) -> V3) {
        self.dinh.iter_mut().for_each(|p| *p = f(p));
        self.phap.iter_mut().for_each(|p| *p = don_vi(g(p)));
    }

    pub fn gop(&mut self, b: &BeMat) {
        let k = self.dinh.len() as u32;
        self.dinh.extend_from_slice(&b.dinh);
        self.phap.extend_from_slice(&b.phap);
        self.mat.extend(b.mat.iter().map(|m| m.map(|i| i + k)));
    }

    /// Khung hộp bao: (góc nhỏ nhất, góc lớn nhất).
    pub fn bao(&self) -> (V3, V3) {
        self.dinh.iter().fold(([f64::MAX; 3], [f64::MIN; 3]), |(a, b), p| ([0, 1, 2].map(|i| a[i].min(p[i])), [0, 1, 2].map(|i| b[i].max(p[i]))))
    }

    /// Thể tích bên trong mặt kín.
    pub fn the_tich(&self) -> f64 {
        self.mat.iter().map(|m| {
            let [a, b, c] = m.map(|i| self.dinh[i as usize]);
            cham(&a, &tich_co_huong(&b, &c)) / 6.0
        }).sum()
    }

    /// Lấy `n` điểm (và pháp tuyến) trên mặt, rải đều. Điểm sau luôn là điểm xa các điểm trước nhất, nên lấy `m` điểm đầu cũng vẫn là rải đều.
    /// bo: điểm cần bỏ (phần mặt nằm lút trong khối khác).
    pub fn rai_diem(&self, n: usize, bo: impl Fn(&V3) -> bool) -> Vec<(V3, V3)> {
        let dt: Vec<f64> = self.mat.iter().map(|m| {
            let [a, b, c] = m.map(|i| self.dinh[i as usize]);
            0.5 * dai(&tich_co_huong(&[0, 1, 2].map(|i| b[i] - a[i]), &[0, 1, 2].map(|i| c[i] - a[i])))
        }).collect();
        let tong: f64 = dt.iter().sum();
        if tong <= 0.0 || n == 0 {
            return vec![];
        }
        // rải dày gấp 5 theo diện tích, vị trí trong tam giác theo dãy số giả ngẫu nhiên phủ đều
        let day = 5 * n;
        let (mut ds, mut k, mut tich) = (Vec::with_capacity(day), 0, dt[0]);
        for i in 0..day {
            let t = (i as f64 + 0.5) / day as f64 * tong;
            while tich < t && k + 1 < dt.len() {
                k += 1;
                tich += dt[k];
            }
            let (mut a, mut b) = ((0.5 + 0.7548776662466927 * i as f64).fract(), (0.5 + 0.5698402909980532 * i as f64).fract());
            if a + b > 1.0 {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            let m = self.mat[k];
            let tron = |v: &[V3]| [0, 1, 2].map(|j| v[m[0] as usize][j] * (1.0 - a - b) + v[m[1] as usize][j] * a + v[m[2] as usize][j] * b);
            let p = tron(&self.dinh);
            if !bo(&p) {
                ds.push((p, don_vi(tron(&self.phap))));
            }
        }
        if ds.is_empty() {
            return vec![];
        }
        let mut xa = vec![f64::MAX; ds.len()];
        let (mut kq, mut i) = (Vec::with_capacity(n), 0);
        while kq.len() < n.min(ds.len()) {
            let p = ds[i].0;
            kq.push(ds[i]);
            let mut lon = -1.0;
            for (j, (x, q)) in xa.iter_mut().zip(&ds).enumerate() {
                let d = (q.0[0] - p[0]).powi(2) + (q.0[1] - p[1]).powi(2) + (q.0[2] - p[2]).powi(2);
                *x = x.min(d);
                if *x > lon {
                    (lon, i) = (*x, j);
                }
            }
        }
        kq
    }
}

impl Khoi {
    /// Mặt của khối, vòng tròn chia thành n đoạn.
    pub fn be_mat(&self, n: usize) -> BeMat {
        let (p, mut m) = (&self.p, BeMat::default());
        let goc = if self.co_goc() { p[2] } else { 0.0 };
        match self.dang {
            Dang::Hop | Dang::Nem => {
                let (a, b, h) = (p[3] / 2.0, p[4] / 2.0, p[5]);
                let h0 = if self.dang == Dang::Hop { h } else { 0.0 };
                let d = [[-a, -b, 0.0], [a, -b, 0.0], [a, b, 0.0], [-a, b, 0.0], [-a, -b, h0], [a, -b, h], [a, b, h], [-a, b, h0]];
                for f in [[3, 2, 1, 0], [4, 5, 6, 7], [1, 2, 6, 5]] {
                    m.da_giac(&f.map(|i| d[i]));
                }
                if self.dang == Dang::Hop {
                    for f in [[0, 1, 5, 4], [2, 3, 7, 6], [3, 0, 4, 7]] {
                        m.da_giac(&f.map(|i| d[i]));
                    }
                } else {
                    m.da_giac(&[d[0], d[1], d[5]]);
                    m.da_giac(&[d[2], d[3], d[6]]);
                }
            }
            Dang::Tru => m.gap_khuc(&[(0.0, 0.0), (p[2], 0.0), (p[2], p[3]), (0.0, p[3])], n),
            Dang::Non => m.gap_khuc(&[(0.0, 0.0), (p[2], 0.0), (p[3], p[4]), (0.0, p[4])], n),
            Dang::Coc => {
                let (r, q, h) = (p[2], self.lo(), p[3]);
                let day = THANH.min(0.3 * h);
                m.gap_khuc(&[(0.0, 0.0), (r, 0.0), (r, h), (q, h), (q, day), (0.0, day)], n);
            }
            Dang::Vong => m.gap_khuc(&[(p[4], 0.0), (p[2], 0.0), (p[2], p[3]), (p[4], p[3]), (p[4], 0.0)], n),
            Dang::Nam => {
                let (l, r) = (p[3] / 2.0, p[4]);
                m.gap_khuc(&[(0.0, -l), (r, -l), (r, l), (0.0, l)], n);
                m.bien(|v| [v[2], v[1], r - v[0]], |v| [v[2], v[1], -v[0]]);
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                let (a, b, h, zt) = match self.dang {
                    Dang::Cau => (p[2], p[2], p[2], p[2]),
                    Dang::BauDuc => (p[3] / 2.0, p[4] / 2.0, p[5] / 2.0, p[5] / 2.0),
                    _ => (p[3] / 2.0, p[4] / 2.0, p[5], 0.0),
                };
                let vom = self.dang == Dang::Vom;
                let k = if vom { n / 4 } else { n / 2 };
                let t0 = if vom { 0.0 } else { -TAU / 4.0 };
                let q: Vec<[f64; 4]> = (0..=k).map(|i| {
                    let (s, c) = (t0 + (TAU / 4.0 - t0) * i as f64 / k as f64).sin_cos();
                    let c = if c < 1e-9 { 0.0 } else { c };
                    [c, s, c, s]
                }).collect();
                m.tron_xoay(&q.windows(2).map(|w| [w[0], w[1]]).collect::<Vec<_>>(), n);
                if vom {
                    m.gap_khuc(&[(0.0, 0.0), (1.0, 0.0)], n);
                }
                m.bien(|v| [v[0] * a, v[1] * b, v[2] * h + zt], |v| [v[0] / a, v[1] / b, v[2] / h]);
            }
        }
        let (s, c) = goc.sin_cos();
        let quay = |v: &V3| [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
        m.bien(|v| { let q = quay(v); [q[0] + p[0], q[1] + p[1], q[2]] }, quay);
        m
    }
}

impl HinhVat {
    pub fn be_mat(&self, n: usize) -> BeMat {
        let mut m = BeMat::default();
        self.cac.iter().for_each(|k| m.gop(&k.be_mat(n)));
        m
    }

    /// `n` điểm rải đều trên phần mặt lộ ra ngoài.
    pub fn rai_diem(&self, n: usize) -> Vec<(V3, V3)> {
        let mut m = BeMat::default();
        // phần của khối này lút trong khối kia không phải mặt ngoài: gộp các mặt rồi bỏ điểm nằm trong khối khác
        let moc: Vec<usize> = self.cac.iter().map(|k| { m.gop(&k.be_mat(32)); m.dinh.len() }).collect();
        if moc.len() == 1 {
            return m.rai_diem(n, |_| false);
        }
        m.rai_diem(n, |p| self.cac.iter().any(|k| k.cot(p[0], p[1]).is_some_and(|(a, b)| p[2] > a + 0.01 && p[2] < b - 0.01 && !k.sat_mat(p, 0.01))))
    }
}

impl Khoi {
    /// Các đường gấp khúc đủ để nhìn ra khối khi vẽ khung dây.
    pub fn khung_day(&self) -> Vec<Vec<V3>> {
        const N: usize = 40;
        let p = &self.p;
        let (s, c) = if self.co_goc() { p[2].sin_cos() } else { (0.0, 1.0) };
        let dat = |x: f64, y: f64, z: f64| [p[0] + x * c - y * s, p[1] + x * s + y * c, z];
        let vong = |a: f64, b: f64, z: f64| -> Vec<V3> { (0..=N).map(|i| { let (s, c) = (TAU * i as f64 / N as f64).sin_cos(); dat(a * c, b * s, z) }).collect() };
        match self.dang {
            Dang::Hop | Dang::Nem => {
                let (a, b, h) = (p[3] / 2.0, p[4] / 2.0, p[5]);
                let h0 = if self.dang == Dang::Hop { h } else { 0.0 };
                let g = [(-a, -b, h0), (a, -b, h), (a, b, h), (-a, b, h0), (-a, -b, h0)];
                let mut d = vec![g.iter().map(|q| dat(q.0, q.1, 0.0)).collect(), g.iter().map(|q| dat(q.0, q.1, q.2)).collect()];
                d.extend(g[..4].iter().filter(|q| q.2 > 0.0).map(|q| vec![dat(q.0, q.1, 0.0), dat(q.0, q.1, q.2)]));
                d
            }
            Dang::Tru | Dang::Non | Dang::Coc | Dang::Vong => {
                let (r1, r2, h) = if self.dang == Dang::Non { (p[2], p[3], p[4]) } else { (p[2], p[2], p[3]) };
                let mut d = vec![vong(r1, r1, 0.0), vong(r2, r2, h)];
                d.extend((0..8).map(|i| { let (s, c) = (TAU * i as f64 / 8.0).sin_cos(); vec![dat(r1 * c, r1 * s, 0.0), dat(r2 * c, r2 * s, h)] }));
                let q = self.lo();
                if q > 0.0 {
                    d.push(vong(q, q, h));
                    if self.dang == Dang::Vong {
                        d.push(vong(q, q, 0.0));
                    }
                }
                d
            }
            Dang::Nam => {
                let (l, r) = (p[3] / 2.0, p[4]);
                let dau = |x: f64| (0..=N).map(|i| { let (s, c) = (TAU * i as f64 / N as f64).sin_cos(); dat(x, r * c, r + r * s) }).collect::<Vec<_>>();
                let mut d = vec![dau(-l), dau(l)];
                d.extend((0..6).map(|i| { let (s, c) = (TAU * i as f64 / 6.0).sin_cos(); vec![dat(-l, r * c, r + r * s), dat(l, r * c, r + r * s)] }));
                d
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                let (a, b, h, zt, tu) = match self.dang {
                    Dang::Cau => (p[2], p[2], p[2], p[2], -3),
                    Dang::BauDuc => (p[3] / 2.0, p[4] / 2.0, p[5] / 2.0, p[5] / 2.0, -3),
                    _ => (p[3] / 2.0, p[4] / 2.0, p[5], 0.0, 0),
                };
                (tu..=3).map(|i| { let f = i as f64 / 3.25; let r = (1.0 - f * f).sqrt(); vong(a * r, b * r, zt + h * f) }).collect()
            }
        }
    }

    /// Điểm p nằm sát mặt bên của khối (trong khoảng e ô) hay không.
    fn sat_mat(&self, p: &V3, e: f64) -> bool {
        let trong = |x: f64, y: f64| self.cot(x, y).is_some_and(|(a, b)| (a..=b).contains(&p[2]));
        [(e, 0.0), (-e, 0.0), (0.0, e), (0.0, -e)].iter().any(|d| !trong(p[0] + d.0, p[1] + d.1))
    }
}

/// Camera ảo đặt ở bất cứ đâu trong hệ trục tấm gỗ: X_cam = R·X + t, trục z của camera hướng về phía trước.
#[derive(Clone, Copy, Debug)]
pub struct MayAo {
    pub rong: usize,
    pub cao: usize,
    /// fx, fy, cx, cy
    pub k: [f64; 4],
    pub r: M3,
    pub t: V3,
}

/// Ảnh của camera ảo: độ sâu theo trục nhìn (ô, 0 là không có gì), số của vật (255 là không có gì), và độ sáng của mặt (0..1).
#[derive(Clone, Debug, Default)]
pub struct AnhAo {
    pub sau: Vec<f32>,
    pub so: Vec<u8>,
    pub sang: Vec<f32>,
}

impl MayAo {
    /// Camera đứng ở `tu` nhìn về `nhin`, góc nhìn dọc `goc` (radian).
    pub fn nhin(rong: usize, cao: usize, goc: f64, tu: V3, nhin: V3) -> MayAo {
        let f = 0.5 * cao as f64 / (0.5 * goc).tan();
        let z = don_vi([0, 1, 2].map(|i| nhin[i] - tu[i]));
        // nhìn thẳng đứng thì mép trên của ảnh là phía Y
        let len = if z[2].abs() > 0.999 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let x = don_vi(tich_co_huong(&z, &len));
        let y = tich_co_huong(&z, &x);
        let r = [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]];
        MayAo { rong, cao, k: [f, f, 0.5 * (rong as f64 - 1.0), 0.5 * (cao as f64 - 1.0)], r, t: nhan_v(&r, &tu).map(|v| -v) }
    }

    /// Vẽ các vật (số, mặt trong hệ riêng, chỗ đứng). den: hướng tới đèn, để tính độ sáng.
    pub fn ve(&self, ds: &[(u8, &BeMat, ViTri)], den: V3) -> AnhAo {
        const GAN: f64 = 0.05;
        struct Tg {
            p: [[f64; 2]; 3],
            /// 1 / độ sâu tại ba đỉnh, và độ sáng nhân với nó
            w: [f64; 3],
            s: [f64; 3],
            so: u8,
        }
        let den = don_vi(den);
        let tg: Vec<Tg> = ds.iter().flat_map(|(so, m, v)| {
            let (s, c) = v.goc.sin_cos();
            let dinh: Vec<V3> = m.dinh.iter().map(|p| {
                let q = [v.x + p[0] * c - p[1] * s, v.y + p[0] * s + p[1] * c, v.z + p[2]];
                let q = nhan_v(&self.r, &q);
                [q[0] + self.t[0], q[1] + self.t[1], q[2] + self.t[2]]
            }).collect();
            let sang: Vec<f64> = m.phap.iter().map(|p| (cham(&[p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]], &den)).max(0.0)).collect();
            m.mat.iter().filter_map(|t| {
                let q = t.map(|i| dinh[i as usize]);
                // tam giác cắt ngang mặt camera thì bỏ
                if q.iter().any(|p| p[2] < GAN) {
                    return None;
                }
                let p = q.map(|p| [self.k[0] * p[0] / p[2] + self.k[2], self.k[1] * p[1] / p[2] + self.k[3]]);
                let w = q.map(|p| 1.0 / p[2]);
                Some(Tg { p, w, s: [0, 1, 2].map(|i| sang[t[i] as usize] * w[i]), so: *so })
            }).collect::<Vec<_>>()
        }).collect();
        let n = self.rong * self.cao;
        let mut a = AnhAo { sau: vec![0.0; n], so: vec![255; n], sang: vec![0.0; n] };
        let w = self.rong;
        // chia ảnh thành dải ngang cho các nhân làm song song
        const DAI: usize = 16;
        a.sau.par_chunks_mut(DAI * w).zip(a.so.par_chunks_mut(DAI * w)).zip(a.sang.par_chunks_mut(DAI * w)).enumerate().for_each(|(b, ((sau, so), sang))| {
            let (d0, hang) = (b * DAI, so.len() / w);
            let mut gan = vec![0f64; so.len()];
            for t in &tg {
                let [a, b, c] = t.p;
                let s = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                // trục y của ảnh hướng xuống nên mặt trước có diện tích âm; mặt quay lưng thì bỏ
                if s > -1e-12 {
                    continue;
                }
                let y0 = a[1].min(b[1]).min(c[1]).ceil().max(d0 as f64) as usize;
                let y1 = (a[1].max(b[1]).max(c[1]).floor() + 1.0).clamp(0.0, (d0 + hang) as f64) as usize;
                let x0 = a[0].min(b[0]).min(c[0]).ceil().max(0.0) as usize;
                let x1 = (a[0].max(b[0]).max(c[0]).floor() + 1.0).clamp(0.0, w as f64) as usize;
                let k = 1.0 / s;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let q = [x as f64, y as f64];
                        let u = ((b[0] - q[0]) * (c[1] - q[1]) - (b[1] - q[1]) * (c[0] - q[0])) * k;
                        let v = ((c[0] - q[0]) * (a[1] - q[1]) - (c[1] - q[1]) * (a[0] - q[0])) * k;
                        let r = 1.0 - u - v;
                        if u < -1e-9 || v < -1e-9 || r < -1e-9 {
                            continue;
                        }
                        let i = (y - d0) * w + x;
                        let z = u * t.w[0] + v * t.w[1] + r * t.w[2];
                        if z > gan[i] {
                            gan[i] = z;
                            sau[i] = (1.0 / z) as f32;
                            so[i] = t.so;
                            sang[i] = ((u * t.s[0] + v * t.s[1] + r * t.s[2]) / z) as f32;
                        }
                    }
                }
            }
        });
        a
    }
}

/// Mặt gỗ: một hình chữ nhật ở z = 0, nới ra `le` ô.
pub fn mat_go(cot: f64, hang: f64, le: f64) -> BeMat {
    let mut m = BeMat::default();
    m.da_giac(&[[-le, -le, 0.0], [cot + le, -le, 0.0], [cot + le, hang + le, 0.0], [-le, hang + le, 0.0]]);
    m
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::CAC_DANG;

    fn mau(d: Dang) -> Khoi {
        let p = match d {
            Dang::Hop | Dang::BauDuc | Dang::Vom | Dang::Nem => [3.0, 4.0, 0.7, 4.0, 2.5, 3.0],
            Dang::Tru | Dang::Coc => [3.0, 4.0, 2.0, 5.0, 0.0, 0.0],
            Dang::Cau => [3.0, 4.0, 1.5, 0.0, 0.0, 0.0],
            Dang::Nam => [3.0, 4.0, 0.7, 5.0, 0.8, 0.0],
            Dang::Non => [3.0, 4.0, 2.0, 0.7, 3.0, 0.0],
            Dang::Vong => [3.0, 4.0, 2.0, 1.5, 1.2, 0.0],
        };
        Khoi { dang: d, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }
    }

    #[test]
    fn mat_kin_dung_the_tich_va_quay_ra_ngoai() {
        for d in CAC_DANG {
            let (k, m) = (mau(d), mau(d).be_mat(96));
            assert!((m.the_tich() / k.the_tich() - 1.0).abs() < 0.01, "{d:?} {} {}", m.the_tich(), k.the_tich());
            let (a, b) = m.bao();
            assert!(a[2].abs() < 1e-9 && (b[2] - k.cao()).abs() < 1e-3, "{d:?} {a:?} {b:?}");
            // pháp tuyến của đỉnh cùng phía với mặt tam giác
            for t in &m.mat {
                let [a, b, c] = t.map(|i| m.dinh[i as usize]);
                let n = tich_co_huong(&[0, 1, 2].map(|i| b[i] - a[i]), &[0, 1, 2].map(|i| c[i] - a[i]));
                assert!(dai(&n) < 1e-12 || t.iter().all(|&i| cham(&n, &m.phap[i as usize]) > 0.0), "{d:?}");
            }
        }
    }

    #[test]
    fn camera_ao_thay_dung_do_sau_nhu_tia_nhin() {
        let tt = crate::khop::camera_thu();
        let may = MayAo { rong: 160, cao: 120, k: [tt.k[0] / 8.0, tt.k[4] / 8.0, (tt.k[2] + 0.5) / 8.0 - 0.5, (tt.k[5] + 0.5) / 8.0 - 0.5], r: tt.r, t: tt.t };
        let o = tt.tam();
        for d in CAC_DANG {
            let k = Khoi { p: { let mut p = mau(d).p; (p[0], p[1]) = (9.0, 12.0); p }, ..mau(d) };
            let m = k.be_mat(96);
            let a = may.ve(&[(1, &m, ViTri::default())], [0.0, 0.0, 1.0]);
            let (mut n, mut khac, mut lech) = (0, 0, 0.0f64);
            for y in 0..120 {
                for x in 0..160 {
                    let t = tt.tia((x as f64 + 0.5) * 8.0 - 0.5, (y as f64 + 0.5) * 8.0 - 0.5);
                    let z = k.gap(&o, &t);
                    let co = a.so[y * 160 + x] == 1;
                    n += co as usize;
                    khac += (co != z.is_some()) as usize;
                    if let (true, Some(z)) = (co, z) {
                        // tia chuẩn hoá theo trục camera nên tham số chính là độ sâu
                        lech = lech.max((((z - o[2]) / t[2]) - a.sau[y * 160 + x] as f64).abs());
                    }
                }
            }
            assert!(n > 60 && khac <= 2 + n / 40 && lech < 0.35, "{d:?}: {n} điểm, {khac} khác, lệch {lech}");
        }
    }

    #[test]
    fn diem_rai_deu_tren_mat() {
        let h = HinhVat { cac: vec![mau(Dang::Hop)], lech: 0.0, lech_bong: 0.0, he: 1.0 };
        let d = h.rai_diem(256);
        assert_eq!(d.len(), 256);
        let gan = |n: usize| (0..n).map(|i| (0..n).filter(|&j| j != i).map(|j| dai(&[0, 1, 2].map(|k| d[i].0[k] - d[j].0[k]))).fold(f64::MAX, f64::min)).fold(f64::MAX, f64::min);
        // diện tích 59 ô vuông: 256 điểm cách nhau cỡ 0,48; 64 điểm đầu cách nhau gấp đôi
        assert!(gan(256) > 0.28 && gan(64) > 0.6, "{} {}", gan(256), gan(64));
    }
}
