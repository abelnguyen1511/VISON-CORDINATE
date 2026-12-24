//! Bám viền của vật theo từng khung hình, không cần AI: nhớ độ sáng ở những điểm trong và sát mép vật, khung sau thì tìm xem cả đám điểm đó dời và xoay đi đâu.
use crate::anh::to_da_giac;

/// Ảnh thu nhỏ bốn lần, chỉ lấy độ sáng
pub const Q: usize = 4;
pub const W: usize = 1640 / Q;
pub const H: usize = 1232 / Q;
/// Mỗi vật nhớ chừng này điểm
const SO_DIEM: usize = 180;
/// Lệch trung bình dưới chừng này là vật đứng yên: nhiễu của camera
const YEN: f32 = 2.5;
/// Một điểm lệch hơn chừng này thì cũng chỉ tính chừng này: chỗ bị tay che không được kéo cả vật đi
const CHAN: f32 = 40.0;

pub fn thu_nho(y: &[u8], w: usize) -> Vec<u8> {
    let mut r = vec![0u8; W * H];
    for (j, o) in r.chunks_exact_mut(W).enumerate() {
        let h: [&[u8]; 2] = [0, 2].map(|d| &y[(j * Q + d) * w..][..W * Q]);
        for (i, o) in o.iter_mut().enumerate() {
            *o = ((h[0][i * Q] as u16 + h[0][i * Q + 2] as u16 + h[1][i * Q] as u16 + h[1][i * Q + 2] as u16 + 2) / 4) as u8;
        }
    }
    r
}

/// Dời (pixel của ảnh đủ nét) và xoay (radian) quanh tâm vật.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct The {
    pub x: f64,
    pub y: f64,
    pub g: f64,
}

#[derive(Clone, Default)]
pub struct Bam {
    pub tam: (f64, f64),
    /// Các điểm so với tâm, tính theo pixel ảnh nhỏ, và độ sáng ở đó
    mau: Vec<(f32, f32, f32)>,
    pub the: The,
    /// Khung trước dời đi bao nhiêu: đoán khung sau dời tiếp chừng đó
    da: (f64, f64),
}

#[inline]
fn lay(q: &[u8], x: f32, y: f32) -> Option<f32> {
    if !(x >= 0.0 && y >= 0.0 && x < (W - 1) as f32 && y < (H - 1) as f32) {
        return None;
    }
    let (i, j) = (x as usize, y as usize);
    let (p, r, k) = (x - i as f32, y - j as f32, j * W + i);
    let v = |k: usize| q[k] as f32;
    Some((1.0 - r) * (v(k) * (1.0 - p) + v(k + 1) * p) + r * (v(k + W) * (1.0 - p) + v(k + W + 1) * p))
}

impl Bam {
    /// v: viền trên ảnh đủ nét; q: ảnh nhỏ của đúng khung hình đó.
    pub fn moi(v: &[(f64, f64)], q: &[u8]) -> Bam {
        let n = v.len().max(1) as f64;
        let tam = v.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
        let mut mau = vec![];
        // hai phần trong vật, một phần dải sát ngoài mép: vật trơn một màu thì chỉ mép mới cho biết nó ở đâu
        for (rong, so) in [(1.0, SO_DIEM * 2 / 3), (1.12, SO_DIEM / 3)] {
            let d: Vec<(f64, f64)> = v.iter().map(|p| ((tam.0 + (p.0 - tam.0) * rong) / Q as f64, (tam.1 + (p.1 - tam.1) * rong) / Q as f64)).collect();
            let mut trong = vec![];
            to_da_giac(&[d], W, H, 0, 0, |j, a, b| trong.extend((a..b).map(|i| (i, j))));
            let buoc = (trong.len() as f64 / so as f64).max(1.0);
            let mut k = 0.0;
            while (k as usize) < trong.len() {
                let (i, j) = trong[k as usize];
                mau.push((i as f32 - (tam.0 / Q as f64) as f32, j as f32 - (tam.1 / Q as f64) as f32, q[j * W + i] as f32));
                k += buoc;
            }
        }
        Bam { tam, mau, ..Default::default() }
    }

    fn lech(&self, q: &[u8], t: &The) -> f32 {
        let (s, c) = (t.g.sin() as f32, t.g.cos() as f32);
        let (x0, y0) = (((self.tam.0 + t.x) / Q as f64) as f32, ((self.tam.1 + t.y) / Q as f64) as f32);
        let (mut tong, mut n) = (0.0, 0);
        for (x, y, v) in &self.mau {
            if let Some(o) = lay(q, x0 + x * c - y * s, y0 + x * s + y * c) {
                tong += (o - v).abs().min(CHAN);
                n += 1;
            }
        }
        if n * 2 < self.mau.len().max(1) { CHAN } else { tong / n as f32 }
    }

    /// Tìm vật ở khung hình mới. true: nó đã dời đi.
    pub fn theo(&mut self, q: &[u8]) -> bool {
        let dau = self.lech(q, &self.the);
        if self.mau.is_empty() || dau < YEN {
            self.da = (0.0, 0.0);
            return false;
        }
        let (mut tot, mut e) = (self.the, dau);
        // rà thưa quanh chỗ cũ và quanh chỗ đoán, rồi chỉnh dần cho khít
        for (dx, dy) in [(0.0, 0.0), self.da] {
            for j in -7..=7 {
                for i in -7..=7 {
                    let t = The { x: self.the.x + dx + i as f64 * 8.0, y: self.the.y + dy + j as f64 * 8.0, g: self.the.g };
                    let l = self.lech(q, &t);
                    if l < e {
                        (tot, e) = (t, l);
                    }
                }
            }
        }
        let mut buoc = (4.0, 0.06);
        while buoc.0 > 0.4 {
            let mut hon = false;
            for (x, y, g) in [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)] {
                let t = The { x: tot.x + x * buoc.0, y: tot.y + y * buoc.0, g: tot.g + g * buoc.1 };
                let l = self.lech(q, &t);
                if l < e - 1e-4 {
                    (tot, e, hon) = (t, l, true);
                }
            }
            if !hon {
                buoc = (buoc.0 / 2.0, buoc.1 / 2.0);
            }
        }
        // khớp hơn hẳn mới dời: tay che lên thì chỗ nào cũng không khớp
        if e > 0.8 * dau {
            self.da = (0.0, 0.0);
            return false;
        }
        self.da = (tot.x - self.the.x, tot.y - self.the.y);
        self.the = tot;
        true
    }

    /// Điểm p của viền lúc đầu giờ ở đâu.
    pub fn dat(&self, p: (f64, f64)) -> (f64, f64) {
        let ((s, c), x, y) = (self.the.g.sin_cos(), p.0 - self.tam.0, p.1 - self.tam.1);
        (self.tam.0 + self.the.x + x * c - y * s, self.tam.1 + self.the.y + x * s + y * c)
    }

    /// Vật cũ đã dời từ `luc_do` tới `gio` trong lúc AI còn đang khoanh khung cũ: viền mới cũng phải dời theo chừng đó.
    pub fn duoi_kip(&mut self, luc_do: &Bam, gio: &Bam) {
        let ((s, c), x, y) = ((gio.the.g - luc_do.the.g).sin_cos(), self.tam.0 - luc_do.tam.0 - luc_do.the.x, self.tam.1 - luc_do.tam.1 - luc_do.the.y);
        self.the = The { x: gio.tam.0 + gio.the.x + x * c - y * s - self.tam.0, y: gio.tam.1 + gio.the.y + x * s + y * c - self.tam.1, g: gio.the.g - luc_do.the.g };
        self.da = gio.da;
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    /// Hộp có vân đứng trên nền kẻ ô, dời (dx, dy) và xoay g.
    fn ve(dx: f64, dy: f64, g: f64) -> Vec<u8> {
        let (s, c) = g.sin_cos();
        let y: Vec<u8> = (0..1640 * 1232).map(|k| {
            let (x, y) = ((k % 1640) as f64, (k / 1640) as f64);
            let (a, b) = (x - 700.0 - dx, y - 600.0 - dy);
            let (u, v) = (a * c + b * s, b * c - a * s);
            if u.abs() < 150.0 && v.abs() < 40.0 {
                (70.0 + 25.0 * (u * 0.05).sin()) as u8
            } else if k % 1640 % 50 < 3 || k / 1640 % 50 < 3 {
                120
            } else {
                170
            }
        }).collect();
        thu_nho(&y, 1640)
    }

    #[test]
    fn bam_theo_vat_dang_dich_va_xoay() {
        let v = [(550.0, 560.0), (850.0, 560.0), (850.0, 640.0), (550.0, 640.0)];
        let mut b = Bam::moi(&v, &ve(0.0, 0.0, 0.0));
        assert!(!b.theo(&ve(0.0, 0.0, 0.0)));
        // mỗi khung dời hơn 20 pixel và xoay hơn một độ
        for k in 1..=12 {
            let k = k as f64;
            assert!(b.theo(&ve(18.0 * k, 11.0 * k, 0.025 * k)));
            let sai = (b.the.x - 18.0 * k).hypot(b.the.y - 11.0 * k);
            assert!(sai < 3.0 && (b.the.g - 0.025 * k).abs() < 0.02, "khung {k}: lệch {sai} {:?}", b.the);
        }
        // AI khoanh xong khung thứ 4 khi vật đã ở khung thứ 12
        let mut cu = Bam::moi(&v, &ve(0.0, 0.0, 0.0));
        (1..=4).for_each(|k| { cu.theo(&ve(18.0 * k as f64, 11.0 * k as f64, 0.025 * k as f64)); });
        let moi_v: Vec<_> = v.iter().map(|p| cu.dat(*p)).collect();
        let mut n = Bam::moi(&moi_v, &ve(72.0, 44.0, 0.1));
        n.duoi_kip(&cu, &b);
        for (p, q) in v.iter().zip(&moi_v) {
            let (p, q) = (b.dat(*p), n.dat(*q));
            assert!((p.0 - q.0).hypot(p.1 - q.1) < 1e-6);
        }
    }
}
