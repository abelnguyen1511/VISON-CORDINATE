//! Dựng ảnh vật ảo trên ảnh thật của tấm gỗ trống, biết trước từng điểm 3D của vật.
//!
//! Vật là các khối cơ bản ghép lại, mỗi khối cho bằng hàm khoảng cách có dấu (SDF). Từ một hàm đó ra được cả ảnh (dò tia),
//! bóng đổ, lẫn đáp án 3D (điểm nào nằm trong vật), nên không có chuyện ảnh một đằng đáp án một nẻo.
use crate::hinh_hoc::{TuThe, M3};
use rayon::prelude::*;

type F3 = [f32; 3];

/// Một khối cơ bản. `loai`: 0 hộp (nửa cạnh p0 p1 p2), 1 trụ đứng (bán kính p0, nửa cao p1), 2 cầu (p0), 3 nón cụt (bán kính đáy p0,
/// bán kính đỉnh p1, nửa cao p2), 4 vành xuyến (p0, p1), 5 con nhộng dọc trục z (nửa dài p0, bán kính p1), 6 bầu dục (p0 p1 p2).
/// `phep`: 0 ghép thêm, 1 khoét đi, 2 ghép mượt với bán kính `bo`. `van`: kiểu hoa văn trên mặt.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Khoi {
    pub loai: i32,
    pub phep: i32,
    pub vat: i32,
    pub van: i32,
    pub p: [f32; 4],
    pub bo: f32,
    pub tam: F3,
    /// Hàng i là trục i của khối trong hệ trục tấm gỗ.
    pub r: [f32; 9],
    pub mau: F3,
    pub bong: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Den {
    /// Hướng tới đèn chính, đã chuẩn hoá.
    pub huong: F3,
    /// Phần sáng đều từ mọi phía, 0..1; phần còn lại từ đèn chính.
    pub deu: f32,
    /// Độ rộng của đèn: lớn thì bóng nhoè.
    pub rong: f32,
    /// Hệ số sáng chung cho vật.
    pub manh: f32,
}

fn cong(a: F3, b: F3, s: f32) -> F3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}
fn tru(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cham(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn chuan(a: F3) -> F3 {
    let s = 1.0 / cham(a, a).sqrt().max(1e-12);
    [a[0] * s, a[1] * s, a[2] * s]
}

impl Khoi {
    fn trong(&self, x: F3) -> F3 {
        let (d, r) = (tru(x, self.tam), &self.r);
        [
            r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
            r[3] * d[0] + r[4] * d[1] + r[5] * d[2],
            r[6] * d[0] + r[7] * d[1] + r[8] * d[2],
        ]
    }

    fn cach(&self, x: F3) -> f32 {
        let q = self.trong(x);
        let p = &self.p;
        match self.loai {
            0 => {
                let b = if self.phep == 2 { 0.0 } else { self.bo };
                let d = [q[0].abs() - p[0] + b, q[1].abs() - p[1] + b, q[2].abs() - p[2] + b];
                let n = [d[0].max(0.0), d[1].max(0.0), d[2].max(0.0)];
                cham(n, n).sqrt() + d[0].max(d[1]).max(d[2]).min(0.0) - b
            }
            1 => {
                let b = if self.phep == 2 { 0.0 } else { self.bo };
                let (a, c) = (q[0].hypot(q[1]) - p[0] + b, q[2].abs() - p[1] + b);
                a.max(c).min(0.0) + a.max(0.0).hypot(c.max(0.0)) - b
            }
            2 => cham(q, q).sqrt() - p[0],
            3 => {
                // nón cụt (công thức của Inigo Quilez), trục z
                let (r1, r2, h) = (p[0], p[1], p[2]);
                let (x, y) = (q[0].hypot(q[1]), q[2]);
                let (k2x, k2y) = (r2 - r1, 2.0 * h);
                let cax = x - x.min(if y < 0.0 { r1 } else { r2 });
                let cay = y.abs() - h;
                let t = (((r2 - x) * k2x + (h - y) * k2y) / (k2x * k2x + k2y * k2y)).clamp(0.0, 1.0);
                let (cbx, cby) = (x - r2 + k2x * t, y - h + k2y * t);
                let s = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                s * (cax * cax + cay * cay).min(cbx * cbx + cby * cby).sqrt()
            }
            4 => (q[0].hypot(q[1]) - p[0]).hypot(q[2]) - p[1],
            5 => {
                let z = q[2] - q[2].clamp(-p[0], p[0]);
                (q[0] * q[0] + q[1] * q[1] + z * z).sqrt() - p[1]
            }
            _ => {
                let a = [q[0] / p[0], q[1] / p[1], q[2] / p[2]];
                let b = [a[0] / p[0], a[1] / p[1], a[2] / p[2]];
                let (k0, k1) = (cham(a, a).sqrt(), cham(b, b).sqrt());
                if k1 < 1e-9 { -p[0].min(p[1]).min(p[2]) } else { k0 * (k0 - 1.0) / k1 }
            }
        }
    }

    fn bao(&self) -> f32 {
        let p = &self.p;
        match self.loai {
            0 => cham([p[0], p[1], p[2]], [p[0], p[1], p[2]]).sqrt(),
            1 => p[0].hypot(p[1]),
            2 => p[0],
            3 => p[0].max(p[1]).hypot(p[2]),
            4 | 5 => p[0] + p[1],
            _ => p[0].max(p[1]).max(p[2]),
        }
    }
}

struct Vat {
    id: u8,
    khoi: Vec<Khoi>,
    tam: F3,
    bk: f32,
}

/// Cảnh đã gom khối theo vật, mỗi vật có quả cầu bao để bỏ qua nhanh.
pub struct Canh {
    vat: Vec<Vat>,
}

impl Canh {
    pub fn moi(khoi: &[Khoi]) -> Canh {
        let mut vat: Vec<Vat> = vec![];
        for k in khoi {
            match vat.iter_mut().find(|v| v.id == k.vat as u8) {
                Some(v) => v.khoi.push(*k),
                None => vat.push(Vat { id: k.vat as u8, khoi: vec![*k], tam: [0.0; 3], bk: 0.0 }),
            }
        }
        for v in &mut vat {
            let them: Vec<_> = v.khoi.iter().filter(|k| k.phep != 1).collect();
            let n = 1.0 / them.len() as f32;
            v.tam = them.iter().fold([0.0; 3], |a, k| cong(a, k.tam, n));
            v.bk = them.iter().map(|k| cham(tru(k.tam, v.tam), tru(k.tam, v.tam)).sqrt() + k.bao() + 0.05 + if k.phep == 2 { k.bo } else { 0.0 }).fold(0.0, f32::max);
        }
        Canh { vat }
    }

    /// Khoảng cách tới cả cảnh và số của vật gần nhất.
    fn cach(&self, x: F3) -> (f32, u8) {
        self.vat.iter().map(|v| (v.cach(x), v.id)).fold((f32::MAX, 0), |a, b| if b.0 < a.0 { b } else { a })
    }

    /// Vật chứa điểm x (0 là không có).
    pub fn chua(&self, x: F3) -> u8 {
        for v in &self.vat {
            let d = tru(x, v.tam);
            if cham(d, d) <= v.bk * v.bk && v.cach(x) <= 0.0 {
                return v.id;
            }
        }
        0
    }

    /// Phần ánh sáng đèn chính còn tới được x (0 tối hẳn, 1 không bị che). `rong` là độ rộng của đèn.
    fn bong(&self, x: F3, l: F3, rong: f32) -> f32 {
        let mut kq = 1.0f32;
        for v in &self.vat {
            let (t0, t1) = match v.doan(x, l, v.bk * (1.0 + rong) + 0.3) {
                Some(d) => d,
                None => continue,
            };
            let mut t = t0.max(0.02);
            for _ in 0..64 {
                if t > t1 || kq < 0.01 {
                    break;
                }
                let h = v.cach(cong(x, l, t));
                kq = kq.min(0.5 + 0.5 * h / (rong * t));
                t += h.abs().clamp(0.02, 0.6);
            }
        }
        let k = kq.clamp(0.0, 1.0);
        k * k * (3.0 - 2.0 * k)
    }

    /// Phần ánh sáng đều còn tới được x theo pháp tuyến n.
    fn khuat(&self, x: F3, n: F3) -> f32 {
        let (mut o, mut s) = (0.0, 1.0);
        for i in 1..=5 {
            let h = 0.02 + 0.28 * i as f32;
            let q = cong(x, n, h);
            let d = self.cach(q).0.min(q[2].max(0.0));
            o += (h - d).max(0.0) * s;
            s *= 0.72;
        }
        (1.0 - 0.32 * o).clamp(0.0, 1.0)
    }
}

impl Vat {
    fn cach(&self, x: F3) -> f32 {
        let mut d = f32::MAX;
        for k in &self.khoi {
            let e = k.cach(x);
            d = match k.phep {
                0 => d.min(e),
                1 => d.max(-e),
                _ => {
                    let h = (k.bo - (d - e).abs()).max(0.0) / k.bo.max(1e-6);
                    d.min(e) - h * h * k.bo * 0.25
                }
            };
        }
        d
    }

    /// Đoạn tia nằm trong quả cầu bao.
    fn doan(&self, o: F3, d: F3, bk: f32) -> Option<(f32, f32)> {
        let q = tru(self.tam, o);
        let (a, b) = (cham(d, d), cham(d, q));
        let s = b * b - a * (cham(q, q) - bk * bk);
        if s <= 0.0 {
            return None;
        }
        let s = s.sqrt();
        ((b + s) > 0.0).then(|| ((b - s) / a, (b + s) / a))
    }

    fn cat(&self, o: F3, d: F3, het: f32) -> Option<f32> {
        let (t0, t1) = self.doan(o, d, self.bk)?;
        let (mut t, t1) = (t0.max(0.0), t1.min(het));
        for _ in 0..200 {
            if t > t1 {
                return None;
            }
            let h = self.cach(cong(o, d, t));
            if h < 8e-4 {
                return Some(t);
            }
            t += h * 0.92;
        }
        None
    }

    fn phap_tuyen(&self, x: F3) -> F3 {
        let e = 2e-3;
        let f = |i: usize| {
            let (mut a, mut b) = (x, x);
            a[i] += e;
            b[i] -= e;
            self.cach(a) - self.cach(b)
        };
        chuan([f(0), f(1), f(2)])
    }

    /// Khối gần x nhất, để lấy màu.
    fn khoi_gan(&self, x: F3) -> &Khoi {
        self.khoi.iter().filter(|k| k.phep != 1).min_by(|a, b| a.cach(x).total_cmp(&b.cach(x))).unwrap()
    }
}

fn bam(a: i32, b: i32, c: i32) -> f32 {
    let mut h = (a.wrapping_mul(374761393) ^ b.wrapping_mul(668265263) ^ c.wrapping_mul(1274126177)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}

fn nhieu_mem(x: f32, y: f32, hat: i32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let m = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (m(x - i), m(y - j));
    let (i, j) = (i as i32, j as i32);
    let a = bam(i, j, hat) * (1.0 - u) + bam(i + 1, j, hat) * u;
    let b = bam(i, j + 1, hat) * (1.0 - u) + bam(i + 1, j + 1, hat) * u;
    a * (1.0 - v) + b * v
}

/// Màu mặt khối tại x: 0 trơn, 1 sọc, 2 loang, 3 kiểu mạch điện, 4 nhãn dán ở giữa, 5 ô bàn cờ.
fn hoa_van(k: &Khoi, x: F3, n: F3) -> F3 {
    let q = k.trong(x);
    // chọn hai toạ độ nằm trong mặt đang nhìn
    let nl = [
        k.r[0] * n[0] + k.r[1] * n[1] + k.r[2] * n[2],
        k.r[3] * n[0] + k.r[4] * n[1] + k.r[5] * n[2],
        k.r[6] * n[0] + k.r[7] * n[1] + k.r[8] * n[2],
    ];
    let (u, v, tren) = if nl[2].abs() > 0.6 { (q[0], q[1], true) } else if nl[0].abs() > nl[1].abs() { (q[1], q[2], false) } else { (q[0], q[2], false) };
    let s = match k.van {
        1 => return if (u * 1.7).rem_euclid(1.0) < 0.5 { k.mau } else { k.mau.map(|c| c * 0.45 + 0.05) },
        2 => 0.65 + 0.7 * (0.6 * nhieu_mem(u * 1.5, v * 1.5, k.vat) + 0.4 * nhieu_mem(u * 5.0, v * 5.0, k.vat + 9)),
        3 if tren => {
            let c = bam((u * 3.1).floor() as i32, (v * 3.1).floor() as i32, k.vat);
            let d = bam((u * 7.0).floor() as i32, (v * 7.0).floor() as i32, k.vat + 5);
            if c > 0.86 {
                return [0.05, 0.05, 0.05];
            }
            if d > 0.9 {
                return [0.75, 0.78, 0.8];
            }
            0.85 + 0.3 * nhieu_mem(u * 9.0, v * 9.0, k.vat)
        }
        4 if u.abs() < k.p[0] * 0.6 && v.abs() < 0.6 * if tren { k.p[1] } else { k.p[2].max(k.p[1]) } => {
            let c = if bam((u * 6.0).floor() as i32, (v * 3.0).floor() as i32, 3) > 0.55 { 0.15 } else { 0.85 };
            return [c, c, c];
        }
        5 => {
            if ((u * 1.4).floor() + (v * 1.4).floor()).rem_euclid(2.0) < 1.0 { 1.0 } else { 0.35 }
        }
        _ => 1.0,
    };
    k.mau.map(|c| (c * s).min(1.0))
}

/// Kết quả dựng hình, mỗi mảng theo hàng.
pub struct Anh<'a> {
    /// B, G, R
    pub mau: &'a mut [u8],
    /// Độ cao so với mặt gỗ của điểm nhìn thấy (ô); 0 là mặt gỗ.
    pub cao: &'a mut [f32],
    /// Số của vật nhìn thấy; 0 là mặt gỗ.
    pub id: &'a mut [u8],
}

/// Dựng cảnh lên ảnh nền `nen` (B, G, R, rộng w). `mau_phu` x `mau_phu` tia mỗi điểm ảnh. `thua` > 1: bóng đổ trên gỗ chỉ tính ở một
/// phần `thua` số điểm ảnh mỗi chiều rồi nội suy, nhanh hơn nhiều khi có vật to như cánh tay.
#[allow(clippy::too_many_arguments)]
pub fn ve(h: &M3, k: &M3, nen: &[u8], w: usize, canh: &Canh, den: &Den, mau_phu: usize, thua: usize, ra: Anh) {
    let tt = TuThe::tu_h(h, k);
    let o = tt.tam().map(|v| v as f32);
    let n = mau_phu.max(1);
    let l = chuan(den.huong);
    // độ sáng còn lại của mặt gỗ tại điểm p
    let sang = |p: F3| {
        let gan_vat = canh.vat.iter().any(|v| {
            let e = tru(p, v.tam);
            e[0].hypot(e[1]) < v.bk + 2.5 * (v.tam[2] + v.bk) + 1.5
        });
        if !gan_vat {
            return 1.0;
        }
        let e = den.deu * canh.khuat(p, [0.0, 0.0, 1.0]) + (1.0 - den.deu) * canh.bong(p, l, den.rong);
        // khe sát chân vật vẫn sáng một ít nhờ ánh sáng dội qua lại
        (0.2 + 0.8 * e.max(0.0)).powf(1.0 / 2.2)
    };
    let nt = w / thua.max(1) + 2;
    let luoi: Vec<f32> = if thua > 1 {
        let ht = nen.len() / 3 / w / thua + 2;
        (0..nt * ht).into_par_iter().map(|k| {
            let d = chuan(tt.tia(((k % nt) * thua) as f64, ((k / nt) * thua) as f64).map(|v| v as f32));
            if d[2] < -1e-6 { sang(cong(o, d, -o[2] / d[2])) } else { 1.0 }
        }).collect()
    } else {
        vec![]
    };
    let noi_suy = |x: f32, y: f32| {
        let (x, y) = (x.max(0.0) / thua as f32, y.max(0.0) / thua as f32);
        let (i, j) = (x as usize, y as usize);
        let (u, v, k) = (x - i as f32, y - j as f32, j * nt + i);
        (luoi[k] * (1.0 - u) + luoi[k + 1] * u) * (1.0 - v) + (luoi[k + nt] * (1.0 - u) + luoi[k + nt + 1] * u) * v
    };
    ra.mau.par_chunks_mut(w * 3).zip(ra.cao.par_chunks_mut(w)).zip(ra.id.par_chunks_mut(w)).enumerate().for_each(|(y, ((dong, cao), id))| {
        for x in 0..w {
            let nen = &nen[(y * w + x) * 3..][..3];
            let mut tong = [0.0f32; 3];
            for s in 0..n * n {
                let (du, dv) = (((s % n) as f64 + 0.5) / n as f64 - 0.5, ((s / n) as f64 + 0.5) / n as f64 - 0.5);
                let d = chuan(tt.tia(x as f64 + du, y as f64 + dv).map(|v| v as f32));
                let het = if d[2] < -1e-6 { -o[2] / d[2] } else { 1e6 };
                let mut gan: Option<(f32, &Vat)> = None;
                for v in &canh.vat {
                    if let Some(t) = v.cat(o, d, gan.map_or(het, |g| g.0)) {
                        gan = Some((t, v));
                    }
                }
                let giua = s == (n * n) / 2;
                if let Some((t, v)) = gan {
                    let p = cong(o, d, t);
                    let nt = v.phap_tuyen(p);
                    let kh = v.khoi_gan(p);
                    let m = hoa_van(kh, p, nt);
                    let p2 = cong(p, nt, 0.01);
                    let kt = cham(nt, l).max(0.0) * canh.bong(p2, l, den.rong);
                    let deu = canh.khuat(p2, nt) * (0.72 + 0.28 * nt[2]);
                    let s = den.manh * (den.deu * deu + (1.0 - den.deu) * kt * 1.25);
                    let nua = chuan(tru(l, d));
                    let g = kh.bong * cham(nt, nua).max(0.0).powi(60) * if kt > 0.0 { 1.0 } else { 0.0 };
                    for c in 0..3 {
                        tong[c] += ((m[c] * s + g).clamp(0.0, 1.0)).powf(1.0 / 2.2) * 255.0;
                    }
                    if giua {
                        cao[x] = p[2].max(0.0);
                        id[x] = v.id;
                    }
                } else {
                    let s = if het >= 1e5 { 1.0 } else if thua > 1 { noi_suy(x as f32 + du as f32, y as f32 + dv as f32) } else { sang(cong(o, d, het)) };
                    // đo trên ảnh thật: trong bóng camera chỉ giảm độ sáng, còn U, V của gỗ gần như giữ nguyên
                    let toi = (s - 1.0) * (0.114 * nen[0] as f32 + 0.587 * nen[1] as f32 + 0.299 * nen[2] as f32);
                    for c in 0..3 {
                        tong[c] += (nen[c] as f32 + toi).max(0.0);
                    }
                    if giua {
                        cao[x] = 0.0;
                        id[x] = 0;
                    }
                }
            }
            for c in 0..3 {
                dong[x * 3 + c] = (tong[c] / (n * n) as f32 + 0.5) as u8;
            }
        }
    });
}

/// Đáp án 3D: khối ô nhỏ cạnh `buoc`, giá trị là số của vật chứa tâm ô nhỏ đó. Thứ tự z, y, x.
pub fn the_tich(canh: &Canh, goc: F3, buoc: f32, nx: usize, ny: usize, ra: &mut [u8]) {
    ra.par_chunks_mut(nx * ny).enumerate().for_each(|(k, lop)| {
        for (i, v) in lop.iter_mut().enumerate() {
            let p = [(i % nx) as f32, (i / nx) as f32, k as f32];
            *v = canh.chua([goc[0] + (p[0] + 0.5) * buoc, goc[1] + (p[1] + 0.5) * buoc, goc[2] + (p[2] + 0.5) * buoc]);
        }
    });
}

#[cfg(test)]
mod thu {
    use super::*;

    fn khoi(loai: i32, p: [f32; 4]) -> Khoi {
        Khoi { loai, phep: 0, vat: 1, van: 0, p, bo: 0.0, tam: [0.0; 3], r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], mau: [0.5; 3], bong: 0.0 }
    }

    #[test]
    fn khoang_cach_dung() {
        let g = |k: Khoi, x: F3, d: f32| assert!((k.cach(x) - d).abs() < 1e-5, "{:?} {:?} {}", k, x, k.cach(x));
        g(khoi(0, [1.0, 2.0, 3.0, 0.0]), [2.0, 0.0, 0.0], 1.0);
        g(khoi(0, [1.0, 2.0, 3.0, 0.0]), [0.5, 0.0, 0.0], -0.5);
        g(khoi(1, [1.0, 2.0, 0.0, 0.0]), [0.0, 0.0, 3.0], 1.0);
        g(khoi(3, [2.0, 2.0, 1.0, 0.0]), [3.0, 0.0, 0.0], 1.0);
        g(khoi(4, [2.0, 0.5, 0.0, 0.0]), [2.0, 0.0, 1.0], 0.5);
        g(khoi(5, [2.0, 0.5, 0.0, 0.0]), [0.0, 0.0, 3.0], 0.5);
    }

    #[test]
    fn the_tich_hinh_cau() {
        let c = Canh::moi(&[Khoi { tam: [2.0, 2.0, 1.5], ..khoi(2, [1.5, 0.0, 0.0, 0.0]) }]);
        let mut v = vec![0u8; 80 * 80 * 80];
        the_tich(&c, [0.0; 3], 0.05, 80, 80, &mut v);
        let tt = v.iter().filter(|&&a| a == 1).count() as f32 * 0.05f32.powi(3);
        assert!((tt - 14.137).abs() < 0.05, "{tt}");
    }
}
