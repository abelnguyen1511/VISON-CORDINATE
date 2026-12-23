//! Phép xử lý ảnh cơ bản: làm mờ hộp, nở, co, đánh số vùng, lần đường viền. Ảnh là mảng theo hàng.
use rayon::prelude::*;

/// Trung bình trong cửa sổ (2r + 1)². Sát biên thì chia cho số điểm thật sự có.
pub fn mo_hop(a: &[f32], w: usize, h: usize, r: usize, ra: &mut Vec<f32>) {
    ra.clear();
    ra.resize(w * h, 0.0);
    let mut ngang = vec![0f32; w * h];
    ngang.par_chunks_mut(w).zip(a.par_chunks(w)).for_each(|(o, a)| {
        let mut s: f32 = a[..(r + 1).min(w)].iter().sum();
        for x in 0..w {
            let n = (x + r).min(w - 1) - x.saturating_sub(r) + 1;
            o[x] = s / n as f32;
            if x + r + 1 < w {
                s += a[x + r + 1];
            }
            if x >= r {
                s -= a[x - r];
            }
        }
    });
    let khoi = (h / 6 + 1).max(16);
    ra.par_chunks_mut(w * khoi).enumerate().for_each(|(k, ra)| {
        let y0 = k * khoi;
        let mut s = vec![0f32; w];
        for y in y0.saturating_sub(r)..=(y0 + r).min(h - 1) {
            s.iter_mut().zip(&ngang[y * w..][..w]).for_each(|(s, v)| *s += v);
        }
        for (j, o) in ra.chunks_mut(w).enumerate() {
            let y = y0 + j;
            let n = 1.0 / ((y + r).min(h - 1) - y.saturating_sub(r) + 1) as f32;
            o.iter_mut().zip(&s).for_each(|(o, s)| *o = s * n);
            if y + r + 1 < h {
                s.iter_mut().zip(&ngang[(y + r + 1) * w..][..w]).for_each(|(s, v)| *s += v);
            }
            if y >= r {
                s.iter_mut().zip(&ngang[(y - r) * w..][..w]).for_each(|(s, v)| *s -= v);
            }
        }
    });
}

/// Nở mặt nạ 0/1 theo cửa sổ chữ nhật (2rx + 1) x (2ry + 1).
pub fn no(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    let mut t = vec![0u8; w * h];
    for (o, a) in t.chunks_mut(w).zip(m.chunks(w)) {
        let mut het = 0; // còn phủ tới cột nào
        for x in 0..w {
            if a[x] > 0 {
                let d = x.saturating_sub(rx).max(het);
                het = (x + rx + 1).min(w);
                o[d..het].fill(1);
            }
        }
    }
    let mut ra = vec![0u8; w * h];
    for y in 0..h {
        let o = &mut ra[y * w..][..w];
        for k in y.saturating_sub(ry)..=(y + ry).min(h - 1) {
            o.iter_mut().zip(&t[k * w..][..w]).for_each(|(o, v)| *o |= v);
        }
    }
    ra
}

pub fn dao(m: &[u8]) -> Vec<u8> {
    m.iter().map(|v| 1 - v).collect()
}

/// Co mặt nạ 0/1. Ngoài ảnh coi như có vật, để vật chạm biên không bị gặm.
pub fn co(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    dao(&no(&dao(m), w, h, rx, ry))
}

pub fn mo(m: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    no(&co(m, w, h, r, r), w, h, r, r)
}

pub fn dong(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    co(&no(m, w, h, rx, ry), w, h, rx, ry)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vung {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub n: usize,
}

/// Đánh số các vùng liền nhau (tám hướng nếu `tam`, không thì bốn hướng). Số 0 là nền, vùng k nằm ở vị trí k - 1 của danh sách.
pub fn danh_so(m: &[u8], w: usize, h: usize, tam: bool) -> (Vec<u32>, Vec<Vung>) {
    // từng đoạn ngang là một nút, nối các đoạn chạm nhau ở hai hàng kề
    struct Doan {
        a: usize,
        b: usize,
        y: usize,
    }
    let mut ds: Vec<Doan> = vec![];
    let mut cha: Vec<u32> = vec![];
    fn goc(cha: &mut [u32], mut i: u32) -> u32 {
        while cha[i as usize] != i {
            cha[i as usize] = cha[cha[i as usize] as usize];
            i = cha[i as usize];
        }
        i
    }
    let (mut truoc, mut nay) = (0..0, 0);
    for y in 0..h {
        let d = &m[y * w..][..w];
        let mut x = 0;
        let mut j = truoc.start;
        while x < w {
            if d[x] == 0 {
                x += 1;
                continue;
            }
            let a = x;
            while x < w && d[x] > 0 {
                x += 1;
            }
            let i = ds.len();
            ds.push(Doan { a, b: x, y });
            cha.push(i as u32);
            let le = tam as usize;
            while j < truoc.end && ds[j].b + le <= a {
                j += 1;
            }
            let mut k = j;
            while k < truoc.end && ds[k].a < x + le {
                let (p, q) = (goc(&mut cha, i as u32), goc(&mut cha, k as u32));
                cha[p.max(q) as usize] = p.min(q);
                k += 1;
            }
        }
        truoc = nay..ds.len();
        nay = ds.len();
    }
    let mut so = vec![0u32; ds.len()];
    let mut vung: Vec<Vung> = vec![];
    let mut nh = vec![0u32; w * h];
    for i in 0..ds.len() {
        let g = goc(&mut cha, i as u32) as usize;
        if so[g] == 0 {
            vung.push(Vung { x0: w, y0: h, x1: 0, y1: 0, n: 0 });
            so[g] = vung.len() as u32;
        }
        let s = so[g];
        let (d, v) = (&ds[i], &mut vung[s as usize - 1]);
        v.x0 = v.x0.min(d.a);
        v.x1 = v.x1.max(d.b);
        v.y0 = v.y0.min(d.y);
        v.y1 = v.y1.max(d.y + 1);
        v.n += d.b - d.a;
        nh[d.y * w + d.a..d.y * w + d.b].fill(s);
    }
    (nh, vung)
}

/// Đường viền ngoài của vùng chứa điểm bắt đầu (điểm trên cùng, trái nhất), đi một vòng qua các điểm biên.
pub fn vien(trong: impl Fn(i32, i32) -> bool, x: i32, y: i32) -> Vec<(i32, i32)> {
    const H: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
    let (mut p, mut huong) = ((x, y), 7usize);
    let mut kq = vec![p];
    let mut dau: Option<((i32, i32), usize)> = None;
    for _ in 0..200_000 {
        let bat = (huong + if huong % 2 == 0 { 7 } else { 6 }) % 8;
        let Some(d) = (0..8).map(|k| (bat + k) % 8).find(|&k| trong(p.0 + H[k].0, p.1 + H[k].1)) else { return kq };
        let q = (p.0 + H[d].0, p.1 + H[d].1);
        if dau == Some((p, d)) {
            kq.pop();
            return kq;
        }
        dau.get_or_insert((p, d));
        p = q;
        huong = d;
        kq.push(p);
    }
    kq
}

/// Tô đa giác bất kỳ (luật chẵn lẻ) lên mặt nạ: pixel thuộc đa giác khi tâm của nó nằm trong.
pub fn to_da_giac(cac: &[Vec<(f64, f64)>], w: usize, h: usize, x0: i32, y0: i32, mut dat: impl FnMut(usize, usize, usize)) {
    let mut giao: Vec<f64> = vec![];
    for j in 0..h {
        let y = (y0 + j as i32) as f64;
        giao.clear();
        for p in cac {
            for i in 0..p.len() {
                let (a, b) = (p[i], p[(i + 1) % p.len()]);
                if (a.1 <= y) != (b.1 <= y) {
                    giao.push(a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0));
                }
            }
        }
        giao.sort_unstable_by(f64::total_cmp);
        for c in giao.chunks_exact(2) {
            let a = ((c[0] - x0 as f64).ceil().max(0.0)) as usize;
            let b = ((c[1] - x0 as f64).floor() + 1.0).clamp(0.0, w as f64) as usize;
            if a < b {
                dat(j, a, b);
            }
        }
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    fn hinh(s: &[&str]) -> (Vec<u8>, usize, usize) {
        (s.iter().flat_map(|d| d.bytes().map(|c| (c == b'#') as u8)).collect(), s[0].len(), s.len())
    }

    #[test]
    fn danh_so_va_vien() {
        let (m, w, h) = hinh(&["..##....", ".####..#", ".#..#.#.", ".####...", "........", "...#...."]);
        let (nh, v) = danh_so(&m, w, h, true);
        assert_eq!(v.len(), 3);
        assert_eq!(nh[2], 1);
        assert_eq!((v[0].x0, v[0].y0, v[0].x1, v[0].y1, v[0].n), (1, 0, 5, 4, 12));
        assert_eq!(danh_so(&m, w, h, false).1.len(), 4);
        let p = vien(|x, y| x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && nh[y as usize * w + x as usize] == 1, 2, 0);
        assert_eq!(p.len(), 10, "{p:?}");
    }

    #[test]
    fn mo_hop_giu_hang_so() {
        let (w, h) = (37, 53);
        let mut r = vec![];
        mo_hop(&vec![3.5; w * h], w, h, 4, &mut r);
        assert!(r.iter().all(|v| (v - 3.5).abs() < 1e-4));
        let a: Vec<f32> = (0..w * h).map(|i| (i % w) as f32).collect();
        mo_hop(&a, w, h, 3, &mut r);
        assert!((r[20 * w + 18] - 18.0).abs() < 1e-3);
    }

    #[test]
    fn no_co_to() {
        let (m, w, h) = hinh(&["......", "......", "..#...", "......", "......"]);
        assert_eq!(no(&m, w, h, 1, 1).iter().filter(|v| **v > 0).count(), 9);
        assert_eq!(co(&no(&m, w, h, 1, 1), w, h, 1, 1).iter().filter(|v| **v > 0).count(), 1);
        let mut n = 0;
        to_da_giac(&[vec![(0.5, 0.5), (4.5, 0.5), (4.5, 3.5), (0.5, 3.5)]], 8, 8, 0, 0, |_, a, b| n += b - a);
        assert_eq!(n, 12);
    }
}
