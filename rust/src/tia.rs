//! Cả loạt tia nhìn đi qua một khối: hằng số của khối tính một lần, phần còn lại là vòng lặp thẳng không rẽ nhánh để CPU tính hai tia một lúc.
//! Cho cùng kết quả với `Khoi::gap` gọi từng tia, nhanh hơn 4 tới 8 lần.
use crate::hinh_hoc::V3;
use crate::khop::{Dang, Khoi};

/// Tối đa chừng này tia mỗi góc nhìn.
pub const TOI_DA: usize = 512;

/// Hướng của các tia, và độ cao mạng đo ở đó. Số tia chia hết cho 4.
#[derive(Clone, Debug, Default)]
pub struct Loat {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub cao: Vec<f64>,
}

impl Loat {
    pub fn moi(t: &[(V3, f64)]) -> Loat {
        Loat { x: t.iter().map(|t| t.0[0]).collect(), y: t.iter().map(|t| t.0[1]).collect(), z: t.iter().map(|t| t.0[2]).collect(), cao: t.iter().map(|t| t.1).collect() }
    }

    /// Chạy f(hướng tia) cho n tia đầu.
    #[inline(always)]
    fn chay(&self, ra: &mut [f64], f: impl Fn(f64, f64, f64) -> f64) {
        let n = ra.len();
        let (x, y, z) = (&self.x[..n], &self.y[..n], &self.z[..n]);
        for i in 0..n {
            ra[i] = f(x[i], y[i], z[i]);
        }
    }

    /// Độ cao chỗ gặp khối đầu tiên của các tia đi từ o, NaN nếu trượt. ra.len() là số tia cần tính.
    pub fn gap(&self, k: &Khoi, o: &V3, ra: &mut [f64]) {
        const TRUOT: f64 = f64::NAN;
        let p = &k.p;
        let (ox, oy, oz) = (o[0] - p[0], o[1] - p[1], o[2]);
        match k.dang {
            Dang::Hop => {
                let (s, c) = p[2].sin_cos();
                let (h0, h1, h2) = (p[3] / 2.0, p[4] / 2.0, p[5] / 2.0);
                let (f0, f1, f2) = (ox * c + oy * s, oy * c - ox * s, oz - h2);
                self.chay(ra, |x, y, z| {
                    let (k0, k1, k2) = (1.0 / (x * c + y * s), 1.0 / (y * c - x * s), 1.0 / z);
                    let (a0, b0) = ((-h0 - f0) * k0, (h0 - f0) * k0);
                    let (a1, b1) = ((-h1 - f1) * k1, (h1 - f1) * k1);
                    let (a2, b2) = ((-h2 - f2) * k2, (h2 - f2) * k2);
                    let a = a0.min(b0).max(a1.min(b1)).max(a2.min(b2));
                    let b = a0.max(b0).min(a1.max(b1)).min(a2.max(b2));
                    if a < b { oz + a * z } else { TRUOT }
                });
            }
            Dang::Nem => {
                let (s, c) = p[2].sin_cos();
                let (l, w, k) = (p[3] / 2.0, p[4] / 2.0, p[5] / p[3]);
                let (f0, f1) = (ox * c + oy * s, oy * c - ox * s);
                let a = [f0 - l, -f0 - l, f1 - w, -f1 - w, -oz, oz - k * (f0 + l)];
                self.chay(ra, |x, y, z| {
                    let (e0, e1) = (x * c + y * s, y * c - x * s);
                    let b = [e0, -e0, e1, -e1, -z, z - k * e0];
                    let (mut v, mut r) = (f64::MIN, f64::MAX);
                    for i in 0..6 {
                        let t = -a[i] / b[i];
                        v = if b[i] < 0.0 { v.max(t) } else { v };
                        r = if b[i] > 0.0 { r.min(t) } else { r };
                    }
                    if v < r { oz + v * z } else { TRUOT }
                });
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                let (a, b, h, g, zt) = k.truc();
                let (s, c) = g.sin_cos();
                let (a, b, h) = (1.0 / a, 1.0 / b, 1.0 / h);
                let (f0, f1, f2) = ((ox * c + oy * s) * a, (oy * c - ox * s) * b, (oz - zt) * h);
                let cc = f0 * f0 + f1 * f1 + f2 * f2 - 1.0;
                self.chay(ra, |x, y, z| {
                    let (e0, e1, e2) = ((x * c + y * s) * a, (y * c - x * s) * b, z * h);
                    let (aa, bb) = (e0 * e0 + e1 * e1 + e2 * e2, e0 * f0 + e1 * f1 + e2 * f2);
                    let q = bb * bb - aa * cc;
                    let v = oz + (-bb - q.max(0.0).sqrt()) / aa * z;
                    if (q > 0.0) & (v >= -1e-6) { v.max(0.0) } else { TRUOT }
                });
            }
            Dang::Tru | Dang::Non => {
                let (r1, r2, h) = if k.dang == Dang::Non { (p[2], p[3], p[4]) } else { (p[2], p[2], p[3]) };
                let g = (r2 - r1) / h;
                let m = r1 + g * oz;
                let cc = ox * ox + oy * oy - m * m;
                self.chay(ra, |x, y, z| {
                    let t = (h - oz) / z;
                    let (a, b) = (ox + t * x, oy + t * y);
                    let nap = (t > 0.0) & (a * a + b * b <= r2 * r2);
                    let n = g * z;
                    let (aa, bb) = (x * x + y * y - n * n, ox * x + oy * y - m * n);
                    let q = bb * bb - aa * cc;
                    let v = oz + (-bb - q.max(0.0).sqrt()) / aa * z;
                    let ben = if (q > 0.0) & (v >= -1e-6) & (v <= h + 1e-6) { v.max(0.0) } else { TRUOT };
                    if nap { h } else { ben }
                });
            }
            Dang::Nam => {
                let (s, c) = p[2].sin_cos();
                let (l, r) = (p[3] / 2.0, p[4]);
                let (f0, f1, f2) = (ox * c + oy * s, oy * c - ox * s, oz - r);
                let cc = f1 * f1 + f2 * f2 - r * r;
                self.chay(ra, |x, y, z| {
                    let (e0, e1) = (x * c + y * s, y * c - x * s);
                    let (aa, bb) = (e1 * e1 + z * z, f1 * e1 + f2 * z);
                    let q = bb * bb - aa * cc;
                    let t = (-bb - q.max(0.0).sqrt()) / aa;
                    let than = if (q > 0.0) & ((f0 + t * e0).abs() <= l) { t } else { f64::MAX };
                    let t = (-l * e0.signum() - f0) / e0;
                    let (a, b) = (f1 + t * e1, f2 + t * z);
                    let dau = if (t > 0.0) & (a * a + b * b <= r * r) { t } else { f64::MAX };
                    let gan = than.min(dau);
                    if gan < f64::MAX { oz + gan * z } else { TRUOT }
                });
            }
            // rỗng lòng: ít khi phải thử nên cứ tính từng tia
            Dang::Coc | Dang::Vong => self.chay(ra, |x, y, z| k.gap(o, &[x, y, z]).unwrap_or(TRUOT)),
        }
    }

    /// Lệch giữa độ cao z của khối và độ cao mạng đo, sau khi nhân số đo với một hệ số chung: (lệch trung bình, hệ số). cao: chiều cao khối;
    /// truot: tia trượt khối tính nặng bao nhiêu.
    pub fn lech(&self, z: &[f64], cao: f64, sai_cao: f64, truot: f64) -> (f64, f64) {
        let n = z.len();
        let d = &self.cao[..n];
        let (mut a, mut b, mut t) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        for (z, d) in z.chunks_exact(4).zip(d.chunks_exact(4)) {
            for i in 0..4 {
                let co = !z[i].is_nan();
                a[i] += if co { z[i] } else { 0.0 };
                b[i] += if co { d[i] } else { 0.0 };
                t[i] += if co { 0.0 } else { 1.0 };
            }
        }
        let tong = |a: [f64; 4]| a[0] + a[1] + a[2] + a[3];
        let (a, b, t) = (tong(a), tong(b), tong(t));
        let he = if b > 1e-6 { (a / b).clamp(0.4, 2.5) } else { 1.0 };
        // sai số tính theo độ cao mạng đo được, rồi mới nhân hệ số chung: nếu không thì cứ ép khối dẹt xuống là sai số nhỏ đi
        let s = 1.0 / (0.06 * he + sai_cao * cao);
        let mut r = [0.0; 4];
        for (z, d) in z.chunks_exact(4).zip(d.chunks_exact(4)) {
            for i in 0..4 {
                // tia trượt là NaN, min trả về số còn lại nên phải trừ ra sau
                r[i] += ((z[i] - he * d[i]).abs() * s).min(3.0);
            }
        }
        ((tong(r) - 3.0 * t + 3.0 * truot * t) / n as f64, he)
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::camera_thu;

    #[test]
    fn ca_loat_nhu_tung_tia() {
        let tt = camera_thu();
        let o = tt.tam();
        for (dang, p) in [
            (Dang::Hop, [6.0, 9.0, 0.5, 4.0, 2.5, 3.0]),
            (Dang::Tru, [12.0, 15.0, 1.8, 4.0, 0.0, 0.0]),
            (Dang::Cau, [9.0, 20.0, 1.4, 0.0, 0.0, 0.0]),
            (Dang::Nam, [5.0, 14.0, 0.7, 5.0, 0.7, 0.0]),
            (Dang::Non, [13.0, 8.0, 2.0, 0.6, 3.5, 0.0]),
            (Dang::BauDuc, [10.0, 11.0, 0.4, 4.0, 2.8, 1.8]),
            (Dang::Vom, [9.0, 12.0, 0.5, 7.0, 5.0, 2.6]),
            (Dang::Coc, [9.0, 12.0, 3.0, 7.0, 0.0, 0.0]),
            (Dang::Vong, [11.0, 9.0, 4.0, 1.5, 2.6, 0.0]),
            (Dang::Nem, [10.0, 12.0, 2.0, 5.0, 3.0, 2.5]),
        ] {
            let k = Khoi { dang, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
            let (u, v, _) = tt.chieu3(&[p[0], p[1], 0.5 * k.cao()]);
            let t: Vec<(V3, f64)> = (0..484).map(|i| (tt.tia(u + ((i % 22) as f64 - 10.6) * 17.0, v + ((i / 22) as f64 - 10.4) * 15.0), 0.0)).collect();
            let mut z = vec![0.0; t.len()];
            Loat::moi(&t).gap(&k, &o, &mut z);
            let mut trung = 0;
            for ((d, _), z) in t.iter().zip(&z) {
                match k.gap(&o, d) {
                    Some(v) => {
                        trung += 1;
                        assert!((v - z).abs() < 1e-7, "{dang:?} {v} {z}");
                    }
                    None => assert!(z.is_nan(), "{dang:?} {z}"),
                }
            }
            assert!(trung > 8 && trung < 484, "{dang:?} {trung}");
        }
    }
}
