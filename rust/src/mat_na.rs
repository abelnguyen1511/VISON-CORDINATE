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
    don_m: Vec<f32>,
    don_ro: Vec<f32>,
    pub dien_tich: f64,
    /// Số pixel nằm trên đường viền
    pub chu_vi: f64,
}

impl MatNa {
    /// Mép sai `mep` pixel thì độ trùng (IoU) hụt đi cỡ này.
    pub fn sai(&self, mep: f64) -> f64 {
        mep * self.chu_vi / self.dien_tich.max(1.0) + 0.003
    }

    pub fn moi(x0: i32, y0: i32, w: usize, h: usize, m: Vec<u8>, ro: Vec<u8>) -> MatNa {
        let don = |a: &[u8]| {
            let mut d = vec![0f32; (w + 1) * h];
            for j in 0..h {
                let mut s = 0.0;
                for i in 0..w {
                    s += a[j * w + i] as f32;
                    d[j * (w + 1) + i + 1] = s;
                }
            }
            d
        };
        let (don_m, don_ro) = (don(&m), don(&ro));
        let dien_tich = m.iter().map(|&v| v as f64).sum();
        let co = |i: isize, j: isize| i >= 0 && j >= 0 && i < w as isize && j < h as isize && m[j as usize * w + i as usize] > 0;
        let chu_vi = (0..w * h).filter(|&k| m[k] > 0).filter(|&k| {
            let (i, j) = ((k % w) as isize, (k / w) as isize);
            !(co(i - 1, j) && co(i + 1, j) && co(i, j - 1) && co(i, j + 1))
        }).count() as f64;
        MatNa { x0, y0, w, h, m, ro, don_m, don_ro, dien_tich, chu_vi }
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
        let (x0, y0) = (a - le, b - le);
        let (ww, hh) = ((c - a + 1 + 2 * le) as usize, (d - b + 1 + 2 * le) as usize);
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
        Some(MatNa::moi(x0, y0, ww, hh, m, ro))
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

    #[inline]
    fn tich(&self, d: &[f32], j: usize, a: f64, b: f64) -> f64 {
        let dong = &d[j * (self.w + 1)..][..self.w + 1];
        let f = |x: f64| {
            let t = x.clamp(0.0, self.w as f64);
            let i = (t as usize).min(self.w - 1);
            let p = (t - i as f64) as f32;
            (dong[i] * (1.0 - p) + dong[i + 1] * p) as f64
        };
        f(b) - f(a)
    }

    /// (phần đa giác lồi nằm trong vật, phần đa giác nằm ở chỗ biết rõ). Phần đa giác thò ra ngoài khung cũng tính là biết rõ.
    pub fn trung(&self, dg: &[(f64, f64)]) -> (f64, f64) {
        let n = dg.len();
        if n < 3 {
            return (0.0, 0.0);
        }
        let (mut tren, mut duoi) = (f64::MAX, f64::MIN);
        for p in dg {
            tren = tren.min(p.1);
            duoi = duoi.max(p.1);
        }
        // số lát ngang mỗi pixel: vật nhỏ thì cắt dày hơn để kết quả vẫn trơn
        let day = if duoi - tren < 24.0 { 6 } else if duoi - tren < 80.0 { 3 } else { 1 };
        let b = 1.0 / day as f64;
        let (k0, k1) = (((tren + 0.5) * day as f64 - 0.5).ceil() as i64, ((duoi + 0.5) * day as f64 - 0.5).floor() as i64);
        let (mut chung, mut ro) = (0.0, 0.0);
        // hai chuỗi cạnh trái, phải của đa giác lồi
        let dinh = (0..n).min_by(|&a, &c| dg[a].1.total_cmp(&dg[c].1)).unwrap();
        let (mut i, mut j) = (dinh, dinh);
        let mut nuoc_i = 0;
        let mut nuoc_j = 0;
        for k in k0..=k1 {
            let y = (k as f64 + 0.5) * b - 0.5;
            while nuoc_i < n && dg[(i + 1) % n].1 < y {
                i = (i + 1) % n;
                nuoc_i += 1;
            }
            while nuoc_j < n && dg[(j + n - 1) % n].1 < y {
                j = (j + n - 1) % n;
                nuoc_j += 1;
            }
            let cat = |p: (f64, f64), q: (f64, f64)| if (q.1 - p.1).abs() < 1e-9 { q.0 } else { p.0 + (q.0 - p.0) * ((y - p.1) / (q.1 - p.1)).clamp(0.0, 1.0) };
            let (a, c) = (cat(dg[i], dg[(i + 1) % n]), cat(dg[j], dg[(j + n - 1) % n]));
            let (a, c) = if a < c { (a, c) } else { (c, a) };
            let dong = (y + 0.5).floor() as i64 - self.y0 as i64;
            let (a, c) = (a - self.x0 as f64 + 0.5, c - self.x0 as f64 + 0.5);
            if dong < 0 || dong >= self.h as i64 {
                ro += (c - a) * b;
                continue;
            }
            chung += self.tich(&self.don_m, dong as usize, a, c) * b;
            let ngoai = (0f64.min(c) - a).max(0.0) + (c - (self.w as f64).max(a)).max(0.0);
            ro += (self.tich(&self.don_ro, dong as usize, a, c) + ngoai) * b;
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
                if dong < 0 || dong >= self.h as i64 {
                    ro += (c - a) * b;
                    continue;
                }
                chung += self.tich(&self.don_m, dong as usize, a, c) * b;
                let ngoai = (0f64.min(c) - a).max(0.0) + (c - (self.w as f64).max(a)).max(0.0);
                ro += (self.tich(&self.don_ro, dong as usize, a, c) + ngoai) * b;
            }
        }
        (chung, ro)
    }

    /// Mức không khớp giữa đa giác lồi và mặt nạ: 1 - IoU, chỉ tính chỗ biết rõ.
    pub fn lech(&self, dg: &[(f64, f64)]) -> f64 {
        let (chung, ro) = self.trung(dg);
        1.0 - chung / (ro + self.dien_tich - chung).max(1e-9)
    }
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
