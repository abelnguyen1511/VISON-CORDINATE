//! Mặt nạ của một vật trên ảnh, kèm tổng dồn theo hàng để tính nhanh phần trùng với một đa giác lồi.

/// Vùng chữ nhật của ảnh chứa vật. Pixel (i, j) phủ ô vuông tâm (x0 + i, y0 + j), cạnh 1.
#[derive(Clone, Debug)]
pub struct MatNa {
    pub x0: i32,
    pub y0: i32,
    pub w: usize,
    pub h: usize,
    /// 1: thuộc vật
    pub m: Vec<u8>,
    /// 1: biết chắc có thuộc vật hay không; 0: bị vật khác hay tay che, hoặc ngoài ảnh
    pub ro: Vec<u8>,
    /// Tổng dồn theo hàng của m và ro, mỗi hàng w + 1 số
    don: Vec<[f32; 2]>,
    pub dien_tich: f64,
    /// Số pixel nằm trên đường viền
    pub chu_vi: f64,
    /// Bên kia cạnh trái, trên, phải, dưới của khung đã là ngoài hình: chưa rõ có gì. Không thì chỗ ngoài khung chắc chắn không phải vật này
    pub het: [bool; 4],
}

impl MatNa {
    /// Mép sai `mep` pixel thì độ trùng (IoU) hụt đi cỡ này.
    pub fn sai(&self, mep: f64) -> f64 {
        mep * self.chu_vi / self.dien_tich.max(1.0) + 0.003
    }

    pub fn moi(x0: i32, y0: i32, w: usize, h: usize, m: Vec<u8>, ro: Vec<u8>) -> MatNa {
        let mut don = vec![[0f32; 2]; (w + 1) * h];
        for j in 0..h {
            let mut s = [0.0; 2];
            for i in 0..w {
                s = [s[0] + m[j * w + i] as f32, s[1] + ro[j * w + i] as f32];
                don[j * (w + 1) + i + 1] = s;
            }
        }
        let dien_tich = m.iter().map(|&v| v as f64).sum();
        let co = |i: isize, j: isize| i >= 0 && j >= 0 && i < w as isize && j < h as isize && m[j as usize * w + i as usize] > 0;
        let chu_vi = (0..w * h).filter(|&k| m[k] > 0).filter(|&k| {
            let (i, j) = ((k % w) as isize, (k / w) as isize);
            !(co(i - 1, j) && co(i + 1, j) && co(i, j - 1) && co(i, j + 1))
        }).count() as f64;
        MatNa { x0, y0, w, h, m, ro, don, dien_tich, chu_vi, het: [false; 4] }
    }

    /// Cùng khung, mặt nạ khác.
    pub fn thay(&self, m: Vec<u8>, ro: Vec<u8>) -> MatNa {
        MatNa { het: self.het, ..MatNa::moi(self.x0, self.y0, self.w, self.h, m, ro) }
    }

    /// Cắt từ ảnh nhãn: vật số `so`, chừa `le` pixel xung quanh. Pixel của vật khác tính là chưa rõ.
    pub fn tu_nhan(nhan: &[u8], w: usize, h: usize, so: u8, le: i32) -> Option<MatNa> {
        let (mut a, mut b, mut c, mut d) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for y in 0..h {
            let dong = &nhan[y * w..][..w];
            if let Some(i) = dong.iter().position(|&v| v == so) {
                let k = dong.iter().rposition(|&v| v == so).unwrap();
                a = a.min(i as i32);
                c = c.max(k as i32);
                b = b.min(y as i32);
                d = y as i32;
            }
        }
        if a > c {
            return None;
        }
        Some(MatNa::cat(nhan, w, h, so, [a - le, b - le, c + 1 + le, d + 1 + le]))
    }

    /// Cắt từ ảnh nhãn đúng khung x0, y0, x1, y1.
    fn cat(nhan: &[u8], w: usize, h: usize, so: u8, [x0, y0, x1, y1]: [i32; 4]) -> MatNa {
        let (ww, hh) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let (mut m, mut ro) = (vec![0u8; ww * hh], vec![0u8; ww * hh]);
        for j in 0..hh as i32 {
            let y = y0 + j;
            if y < 0 || y >= h as i32 {
                continue;
            }
            for i in 0..ww as i32 {
                let x = x0 + i;
                if x < 0 || x >= w as i32 {
                    continue;
                }
                let v = nhan[y as usize * w + x as usize];
                let k = (j as usize) * ww + i as usize;
                m[k] = (v == so) as u8;
                ro[k] = (v == so || v == 0) as u8;
            }
        }
        MatNa::moi(x0, y0, ww, hh, m, ro)
    }

    /// Như `tu_nhan`, cho vật có thể bị che hay bị mép hình cắt. Cạnh vật có chỗ chưa rõ thì phần khuất của nó kéo dài vào đó bao xa cũng được: nới khung ra để
    /// chỗ ấy tính là chưa rõ, chứ để khung vừa khít thì hình dựng bị ép cho ngắn lại.
    pub fn tu_nhan_khuat(nhan: &[u8], w: usize, h: usize, so: u8, le: i32) -> Option<MatNa> {
        let m = MatNa::tu_nhan(nhan, w, h, so, le)?;
        // có chỗ chưa rõ nào cách vật không quá 2 pixel không
        let mo = |i: usize, j: usize| m.ro[j * m.w + i] == 0;
        let khuat = (0..m.w * m.h).filter(|&k| m.m[k] > 0).any(|k| {
            let (i, j) = (k % m.w, k / m.w);
            mo(i.saturating_sub(2), j) || mo((i + 2).min(m.w - 1), j) || mo(i, j.saturating_sub(2)) || mo(i, (j + 2).min(m.h - 1))
        });
        if !khuat {
            return Some(m);
        }
        let them = (m.w.max(m.h) as i32).max(60);
        let k = [(m.x0 - them).max(-le), (m.y0 - them).max(-le), (m.x0 + m.w as i32 + them).min(w as i32 + le), (m.y0 + m.h as i32 + them).min(h as i32 + le)];
        Some(MatNa { het: [k[0] <= 0, k[1] <= 0, k[2] >= w as i32, k[3] >= h as i32], ..MatNa::cat(nhan, w, h, so, k) })
    }

    /// Lỗ thủng lớn nhất mà qua đó nhìn thấy mặt gỗ (ít nhất 1,5% diện tích): bề ngang của nó, theo pixel.
    pub fn lo(&self) -> Option<f64> {
        let khong: Vec<u8> = self.m.iter().zip(&self.ro).map(|(m, r)| (*m == 0 && *r > 0) as u8).collect();
        let (_, v) = crate::anh::danh_so(&khong, self.w, self.h, false);
        v.iter().filter(|v| v.x0 > 0 && v.y0 > 0 && v.x1 < self.w && v.y1 < self.h && v.n as f64 > 0.015 * self.dien_tich)
            .max_by_key(|v| v.n).map(|v| (v.x1 - v.x0) as f64)
    }

    #[inline]
    pub fn co(&self, u: f64, v: f64) -> bool {
        let (i, j) = ((u + 0.5).floor() as i32 - self.x0, (v + 0.5).floor() as i32 - self.y0);
        i >= 0 && j >= 0 && (i as usize) < self.w && (j as usize) < self.h && self.m[j as usize * self.w + i as usize] > 0
    }

    /// Tại điểm này chưa rõ có gì: bị che, hay ngoài hình.
    #[inline]
    pub fn chua_ro(&self, u: f64, v: f64) -> bool {
        let (i, j) = ((u + 0.5).floor() as i32 - self.x0, (v + 0.5).floor() as i32 - self.y0);
        let (w, h) = (self.w as i32, self.h as i32);
        if i < 0 || j < 0 || i >= w || j >= h {
            return i < 0 && self.het[0] || j < 0 && self.het[1] || i >= w && self.het[2] || j >= h && self.het[3];
        }
        self.ro[(j * w + i) as usize] == 0
    }

    /// Trên hàng j, từ a tới b (tính từ mép trái khung): (số pixel thuộc vật, số pixel biết rõ).
    #[inline]
    fn tich(&self, j: usize, a: f64, b: f64) -> (f64, f64) {
        let d = &self.don[j * (self.w + 1)..][..self.w + 1];
        let f = |x: f64| {
            let t = x.clamp(0.0, self.w as f64);
            let i = (t as usize).min(self.w - 1);
            let p = (t - i as f64) as f32;
            let (u, v) = (d[i], d[i + 1]);
            [u[0] + (v[0] - u[0]) * p, u[1] + (v[1] - u[1]) * p]
        };
        let (p, q) = (f(a), f(b));
        ((q[0] - p[0]) as f64, (q[1] - p[1]) as f64)
    }

    /// Trên hàng j (có thể ngoài khung), đoạn từ a tới b: phần nằm ngoài khung mà chắc chắn là chỗ trống.
    #[inline]
    fn ngoai(&self, j: i64, a: f64, b: f64) -> f64 {
        let w = self.w as f64;
        let trai = if self.het[0] { 0.0 } else { (b.min(0.0) - a).max(0.0) };
        let phai = if self.het[2] { 0.0 } else { (b - a.max(w)).max(0.0) };
        let giua = if j < 0 && !self.het[1] || j >= self.h as i64 && !self.het[3] { (b.min(w) - a.max(0.0)).max(0.0) } else { 0.0 };
        trai + giua + phai
    }

    /// (phần đa giác lồi nằm trong vật, phần đa giác nằm ở chỗ biết rõ). Phần đa giác thò ra ngoài khung cũng tính là biết rõ.
    /// Cắt thành lát ngang, vật nhỏ thì cắt mỏng hơn pixel. Hai lát ngoài cùng cắt đúng ở đỉnh đa giác, nhờ vậy kết quả đổi trơn khi đa giác nhích
    /// từng chút.
    pub fn trung(&self, dg: &[(f64, f64)]) -> (f64, f64) {
        let n = dg.len();
        if n < 3 {
            return (0.0, 0.0);
        }
        let (mut dinh, mut duoi) = (0, f64::MIN);
        for (i, p) in dg.iter().enumerate() {
            if p.1 < dg[dinh].1 {
                dinh = i;
            }
            duoi = duoi.max(p.1);
        }
        let tren = dg[dinh].1;
        let cao = duoi - tren;
        let b = if cao < 24.0 { 1.0 / 6.0 } else if cao < 80.0 { 1.0 / 3.0 } else { 1.0 };
        // hai chuỗi cạnh trái, phải của đa giác lồi: chỗ bắt đầu, độ dốc, và mép dưới của cạnh đang xét
        let canh = |i: usize, j: usize| {
            let (p, q) = (dg[i], dg[j]);
            let m = if q.1 - p.1 > 1e-9 { (q.0 - p.0) / (q.1 - p.1) } else { 0.0 };
            (p.0 - m * p.1, m, q.1)
        };
        let (mut i, mut j) = ((dinh + 1) % n, (dinh + n - 1) % n);
        let (mut ci, mut cj) = (canh(dinh, i), canh(dinh, j));
        let (mut chung, mut ro) = (0.0, 0.0);
        let le = 0.5 - self.x0 as f64;
        let mut y0 = tren;
        // lát xếp thẳng hàng với hàng pixel (hàng r phủ từ r - 0,5 tới r + 0,5)
        let mut k = ((tren + 0.5) / b).floor() + 1.0;
        for _ in 0..4096 {
            let y1 = (k * b - 0.5).min(duoi);
            let (y, day) = (0.5 * (y0 + y1), y1 - y0);
            for _ in 0..n {
                if ci.2 >= y {
                    break;
                }
                let t = (i + 1) % n;
                ci = canh(i, t);
                i = t;
            }
            for _ in 0..n {
                if cj.2 >= y {
                    break;
                }
                let t = (j + n - 1) % n;
                cj = canh(j, t);
                j = t;
            }
            let (a, c) = (ci.0 + ci.1 * y + le, cj.0 + cj.1 * y + le);
            let (a, c) = (a.min(c), a.max(c));
            let dong = (y + 0.5).floor() as i64 - self.y0 as i64;
            ro += self.ngoai(dong, a, c) * day;
            if dong >= 0 && dong < self.h as i64 {
                let (m, r) = self.tich(dong as usize, a, c);
                chung += m * day;
                ro += r * day;
            }
            if y1 >= duoi {
                break;
            }
            y0 = y1;
            k += 1.0;
        }
        (chung, ro)
    }

    /// Như `trung` nhưng cho phần hợp của nhiều đa giác lồi.
    pub fn trung_hop(&self, dg: &[(f64, f64)], them: &[Vec<(f64, f64)>]) -> (f64, f64) {
        let cac = || std::iter::once(dg).chain(them.iter().map(|v| &v[..])).filter(|v| v.len() >= 3);
        let (mut tren, mut duoi) = (f64::MAX, f64::MIN);
        for p in cac().flatten() {
            tren = tren.min(p.1);
            duoi = duoi.max(p.1);
        }
        if duoi < tren {
            return (0.0, 0.0);
        }
        let day = if duoi - tren < 24.0 { 6 } else if duoi - tren < 80.0 { 3 } else { 1 };
        let b = 1.0 / day as f64;
        let k0 = ((tren + 0.5) * day as f64 - 0.5).ceil() as i64;
        let n = (((duoi + 0.5) * day as f64 - 0.5).floor() as i64 - k0 + 1).max(0) as usize;
        let sl = 1 + them.len();
        // mỗi lát ngang: khoảng [trái, phải] của từng đa giác
        let mut kh = vec![(f64::MAX, f64::MIN); n * sl];
        for (q, v) in cac().enumerate() {
            for i in 0..v.len() {
                let (p, r) = (v[i], v[(i + 1) % v.len()]);
                let (p, r) = if p.1 < r.1 { (p, r) } else { (r, p) };
                if r.1 - p.1 < 1e-9 {
                    continue;
                }
                let a = (((p.1 + 0.5) * day as f64 - 0.5).ceil() as i64 - k0).max(0) as usize;
                let m = (r.0 - p.0) / (r.1 - p.1);
                for k in a..n {
                    let y = (k as i64 + k0) as f64 * b + 0.5 * b - 0.5;
                    if y > r.1 {
                        break;
                    }
                    let x = p.0 + m * (y - p.1);
                    let o = &mut kh[k * sl + q];
                    *o = (o.0.min(x), o.1.max(x));
                }
            }
        }
        let (mut chung, mut ro) = (0.0, 0.0);
        for k in 0..n {
            let ds = &mut kh[k * sl..][..sl];
            ds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let y = (k as i64 + k0) as f64 * b + 0.5 * b - 0.5;
            let dong = (y + 0.5).floor() as i64 - self.y0 as i64;
            let mut het = f64::MIN;
            for &(a, c) in ds.iter().filter(|t| t.1 >= t.0) {
                let a = a.max(het);
                if c <= a {
                    continue;
                }
                het = c;
                let (a, c) = (a - self.x0 as f64 + 0.5, c - self.x0 as f64 + 0.5);
                ro += self.ngoai(dong, a, c) * b;
                if dong < 0 || dong >= self.h as i64 {
                    continue;
                }
                let (m, r) = self.tich(dong as usize, a, c);
                chung += m * b;
                ro += r * b;
            }
        }
        (chung, ro)
    }

    /// Phần còn lại khi các đa giác lồi này đã chiếm chỗ: mặt nạ mới, (phần của chúng nằm trong vật, phần nằm ở chỗ biết rõ).
    pub fn tru(&self, dg: &[Vec<(f64, f64)>]) -> (MatNa, f64, f64) {
        let (mut m, mut ro) = (self.m.clone(), self.ro.clone());
        for d in dg {
            crate::anh::to_da_giac(std::slice::from_ref(d), self.w, self.h, self.x0, self.y0, |j, a, b| {
                m[j * self.w + a..j * self.w + b].fill(0);
                ro[j * self.w + a..j * self.w + b].fill(0);
            });
        }
        let dem = |a: &[u8]| a.iter().map(|v| *v as u32).sum::<u32>() as f64;
        let (c, mut r) = (self.dien_tich - dem(&m), dem(&self.ro) - dem(&ro));
        // phần thò ra ngoài khung
        let (x0, y0) = (self.x0 as f64 - 0.5, self.y0 as f64 - 0.5);
        let (x1, y1) = (x0 + self.w as f64, y0 + self.h as f64);
        // bên nào đã hết hình thì phần ở bên đó không tính
        const XA: f64 = 1e5;
        let f = |het: bool, v: f64, xa: f64| if het { v } else { xa };
        let (a0, b0, a1, b1) = (f(self.het[0], x0, -XA), f(self.het[1], y0, -XA), f(self.het[2], x1, XA), f(self.het[3], y1, XA));
        for d in dg {
            let trong = |p: [(f64, f64); 4]| dien_tich(&giao_loi(d, &p));
            let ca = if self.het == [false; 4] { dien_tich(d) } else { trong([(a0, b0), (a1, b0), (a1, b1), (a0, b1)]) };
            r += (ca - trong([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])).max(0.0);
        }
        (self.thay(m, ro), c, r)
    }

    /// Mức không khớp giữa đa giác lồi và mặt nạ: 1 - IoU, chỉ tính chỗ biết rõ.
    pub fn lech(&self, dg: &[(f64, f64)]) -> f64 {
        let (chung, ro) = self.trung(dg);
        1.0 - chung / (ro + self.dien_tich - chung).max(1e-9)
    }
}

/// Điểm (x, y) có nằm trong đa giác lồi không (kể cả trên cạnh).
pub fn trong_loi(p: &[(f64, f64)], x: f64, y: f64) -> bool {
    let (mut duong, mut am) = (false, false);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let t = (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
        duong |= t > 0.0;
        am |= t < 0.0;
    }
    p.len() > 2 && !(duong && am)
}

/// Diện tích của một đa giác.
pub fn dien_tich(p: &[(f64, f64)]) -> f64 {
    0.5 * (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| a.0 * b.1 - b.0 * a.1).sum::<f64>().abs()
}

/// Bao lồi (chuỗi đơn điệu), đi một vòng.
pub fn bao_loi(p: &mut Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    p.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    p.dedup();
    let n = p.len();
    if n < 3 {
        return p.clone();
    }
    let xoay = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    let mut kq: Vec<(f64, f64)> = Vec::with_capacity(2 * n);
    for &q in p.iter() {
        while kq.len() >= 2 && xoay(kq[kq.len() - 2], kq[kq.len() - 1], q) <= 0.0 {
            kq.pop();
        }
        kq.push(q);
    }
    let duoi = kq.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while kq.len() >= duoi && xoay(kq[kq.len() - 2], kq[kq.len() - 1], q) <= 0.0 {
            kq.pop();
        }
        kq.push(q);
    }
    kq.pop();
    kq
}

/// Phần chung của hai đa giác lồi (cùng chiều đi).
pub fn giao_loi(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut kq = a.to_vec();
    for i in 0..b.len() {
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        let ben = |t: (f64, f64)| (q.0 - p.0) * (t.1 - p.1) - (q.1 - p.1) * (t.0 - p.0);
        let cu = std::mem::take(&mut kq);
        for j in 0..cu.len() {
            let (s, e) = (cu[j], cu[(j + 1) % cu.len()]);
            let (ds, de) = (ben(s), ben(e));
            if ds >= 0.0 {
                kq.push(s);
            }
            if (ds > 0.0 && de < 0.0) || (ds < 0.0 && de > 0.0) {
                let t = ds / (ds - de);
                kq.push((s.0 + t * (e.0 - s.0), s.1 + t * (e.1 - s.1)));
            }
        }
        if kq.len() < 3 {
            return vec![];
        }
    }
    kq
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn dien_tich_trung_dung() {
        // mặt nạ hình chữ nhật 20 x 10 đặt ở pixel (5..25, 7..17), khung rộng hơn
        let (w, h) = (40, 30);
        let m: Vec<u8> = (0..w * h).map(|k| ((5..25).contains(&(k % w)) && (7..17).contains(&(k / w))) as u8).collect();
        let a = MatNa::moi(0, 0, w, h, m, vec![1; w * h]);
        let khop = [(4.5, 6.5), (24.5, 6.5), (24.5, 16.5), (4.5, 16.5)];
        assert!(a.lech(&khop) < 1e-6, "{}", a.lech(&khop));
        // dời sang phải nửa pixel: phần chung mất 0,5 cột
        let doi: Vec<_> = khop.iter().map(|p| (p.0 + 0.5, p.1)).collect();
        let (c, r) = a.trung(&doi);
        assert!((c - 195.0).abs() < 1e-3 && (r - 200.0).abs() < 1e-3, "{c} {r}");
        // tam giác nằm trọn trong mặt nạ, đi ngược chiều cũng ra như nhau
        let tg = [(6.0, 8.0), (20.0, 8.0), (13.0, 15.0)];
        let (c, r) = a.trung(&tg);
        assert!((c - 49.0).abs() < 0.3 && (r - 49.0).abs() < 0.3, "{c} {r}");
        let nguoc = [tg[2], tg[1], tg[0]];
        assert!((a.trung(&nguoc).0 - c).abs() < 1e-6);
    }

    #[test]
    fn vat_bi_cat_hay_bi_che_thi_phan_khuat_khong_tinh() {
        let (w, h) = (200, 150);
        // vật 1 bị mép trên của hình cắt, và bị một chỗ chưa rõ (250) che mất nửa phải; vật 2 đứng riêng
        let nhan: Vec<u8> = (0..w * h).map(|k| match (k % w, k / w) {
            (60..=79, 0..=39) => 1,
            (80..=99, 0..=39) => 250,
            (20..=39, 100..=119) => 2,
            _ => 0,
        }).collect();
        let hcn = |x0: f64, y0: f64, x1: f64, y1: f64| vec![(x0 - 0.5, y0 - 0.5), (x1 - 0.5, y0 - 0.5), (x1 - 0.5, y1 - 0.5), (x0 - 0.5, y1 - 0.5)];
        let dai = hcn(60.0, -90.0, 100.0, 40.0);
        let cu = MatNa::tu_nhan(&nhan, w, h, 1, 4).unwrap();
        assert!(cu.lech(&dai) > 0.4, "khung vừa khít thì hình đúng lại bị chê");
        let m = MatNa::tu_nhan_khuat(&nhan, w, h, 1, 4).unwrap();
        assert_eq!(m.het, [true, true, false, false]);
        assert!(m.lech(&dai) < 1e-6, "{}", m.lech(&dai));
        // thò xuống dưới, chỗ chắc chắn là trống, thì vẫn bị chê
        let lo = m.lech(&hcn(60.0, -90.0, 100.0, 60.0));
        assert!((lo - 0.5).abs() < 0.02, "{lo}");
        // các cách tính khác phải ra cùng một số
        let (c, r) = m.trung(&dai);
        let (c2, r2) = m.trung_hop(&dai, &[]);
        assert!((c - c2).abs() < 1.0 && (r - r2).abs() < 1.0, "{c} {r} | {c2} {r2}");
        let (con, c3, r3) = m.tru(std::slice::from_ref(&dai));
        assert!((c - c3).abs() < 1.0 && (r - r3).abs() < 1.0 && con.het == m.het, "{c} {r} | {c3} {r3}");
        // vật không khuất thì y như cũ
        let (a, b) = (MatNa::tu_nhan(&nhan, w, h, 2, 4).unwrap(), MatNa::tu_nhan_khuat(&nhan, w, h, 2, 4).unwrap());
        assert_eq!((a.x0, a.y0, a.w, a.h, a.het), (b.x0, b.y0, b.w, b.h, b.het));
    }

    #[test]
    fn hop_hai_da_giac() {
        let (w, h) = (90, 70);
        let m = MatNa::moi(0, 0, w, h, (0..w * h).map(|k| (k % w < 40) as u8).collect(), vec![1; w * h]);
        let a = vec![(5.0, 5.0), (45.0, 8.0), (40.0, 50.0), (8.0, 44.0)];
        let b = vec![(30.0, 20.0), (70.0, 15.0), (80.0, 60.0), (35.0, 55.0)];
        let ((a1, a2), (b1, b2), (c1, c2)) = (m.trung(&a), m.trung(&b), m.trung(&giao_loi(&a, &b)));
        let (d, e) = m.trung_hop(&a, std::slice::from_ref(&b));
        assert!((d - (a1 + b1 - c1)).abs() < 8.0 && (e - (a2 + b2 - c2)).abs() < 8.0, "{d} {e}");
        let (d, e) = m.trung_hop(&a, &[]);
        assert!((d - a1).abs() < 1.0 && (e - a2).abs() < 1.0);
    }

    #[test]
    fn tru_bot_khoi_dung_san() {
        // đa giác chạy + đa giác đứng sẵn: tính qua mặt nạ đã trừ phải ra như hợp hai đa giác
        let (w, h) = (90, 70);
        let m = MatNa::moi(3, 4, w, h, (0..w * h).map(|k| (k % w < 40) as u8).collect(), (0..w * h).map(|k| (k / w > 6) as u8).collect());
        let mut a = vec![(5.0, 5.0), (45.0, 8.0), (40.0, 50.0), (8.0, 44.0)];
        let mut b = vec![(30.0, 20.0), (70.0, 15.0), (104.0, 60.0), (35.0, 55.0)];
        let (a, b) = (bao_loi(&mut a), vec![bao_loi(&mut b)]);
        let (m2, c, r) = m.tru(&b);
        let ((c1, r1), (c2, r2)) = (m.trung_hop(&a, &b), m2.trung(&a));
        assert!((c + c2 - c1).abs() < 25.0 && (r + r2 - r1).abs() < 25.0, "{} {c1}, {} {r1}", c + c2, r + r2);
    }

    #[test]
    fn trung_doi_tron() {
        // hộp nhích xuống từng 0,1 pixel: phần trùng phải đổi đều chứ không nhảy bậc
        let (w, h) = (160, 200);
        let m = MatNa::moi(0, 0, w, h, (0..w * h).map(|k| ((20..140).contains(&(k % w)) && (30..170).contains(&(k / w))) as u8).collect(), vec![1; w * h]);
        let c: Vec<f64> = (0..40).map(|i| 29.5 - 0.1 * i as f64).map(|y| m.trung(&[(19.5, y), (139.5, y), (139.5, y + 140.0), (19.5, y + 140.0)]).0).collect();
        for t in c.windows(2) {
            assert!((t[0] - t[1] - 12.0).abs() < 1.0, "{t:?}");
        }
    }

    #[test]
    fn giao_hai_hinh_vuong() {
        let v = |x: f64| vec![(x, x), (x + 2.0, x), (x + 2.0, x + 2.0), (x, x + 2.0)];
        let g = giao_loi(&v(0.0), &v(1.0));
        let s: f64 = (0..g.len()).map(|i| g[i].0 * g[(i + 1) % g.len()].1 - g[(i + 1) % g.len()].0 * g[i].1).sum::<f64>() / 2.0;
        assert!((s - 1.0).abs() < 1e-9, "{g:?}");
        assert!(giao_loi(&v(0.0), &v(5.0)).is_empty());
    }

    #[test]
    fn bao_loi_hinh_vuong() {
        let mut p = vec![(0.0, 0.0), (1.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.0, 1.0), (0.5, 0.0)];
        assert_eq!(bao_loi(&mut p).len(), 4);
    }
}
