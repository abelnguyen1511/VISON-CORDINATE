//! Phép xử lý ảnh cơ bản: làm mờ hộp, nở, co, đánh số vùng, lần đường viền. Ảnh là mảng theo hàng.
use rayon::prelude::*;

/// Trung bình ngang trên cửa sổ N điểm (N = 2r + 1) của một hàng. N biết trước nên trình dịch gom được bốn điểm một lệnh.
fn ngang<const N: usize>(a: &[f32], o: &mut [f32]) {
    let (w, r) = (a.len(), N / 2);
    if w >= N {
        o[r..w - r].iter_mut().zip(a.windows(N)).for_each(|(o, a)| *o = a[1..].iter().fold(a[0], |s, v| s + v) * (1.0 / N as f32));
    }
    for x in (0..w).filter(|&x| w < N || x < r || x >= w - r) {
        let a = &a[x.saturating_sub(r)..(x + r + 1).min(w)];
        o[x] = a.iter().sum::<f32>() / a.len() as f32;
    }
}

/// Trung bình trong cửa sổ (2r + 1)², r từ 1 tới 4. Sát biên thì chia cho số điểm thật sự có.
pub fn mo_hop(a: &[f32], w: usize, h: usize, r: usize, ra: &mut Vec<f32>) {
    let mot_hang = match r {
        1 => ngang::<3>,
        2 => ngang::<5>,
        3 => ngang::<7>,
        4 => ngang::<9>,
        _ => unreachable!("mo_hop chỉ viết cho cửa sổ nhỏ"),
    };
    ra.clear();
    ra.resize(w * h, 0.0);
    // mỗi luồng làm trọn một dải, cả ngang lẫn dọc, để số liệu nằm gọn trong bộ nhớ đệm
    let khoi = (h / 12 + 1).max(12);
    ra.par_chunks_mut(w * khoi).enumerate().for_each(|(k, ra)| {
        let y0 = k * khoi;
        let (a0, a1) = (y0.saturating_sub(r), (y0 + ra.len() / w + r).min(h));
        let mut ng = vec![0f32; w * (a1 - a0)];
        ng.chunks_mut(w).zip(a[a0 * w..].chunks(w)).for_each(|(o, a)| mot_hang(a, o));
        let hang = |y: usize| &ng[(y - a0) * w..][..w];
        let mut s = vec![0f32; w];
        for y in a0..=(y0 + r).min(h - 1) {
            s.iter_mut().zip(hang(y)).for_each(|(s, v)| *s += v);
        }
        for (j, o) in ra.chunks_mut(w).enumerate() {
            let y = y0 + j;
            let n = 1.0 / ((y + r).min(h - 1) - y.saturating_sub(r) + 1) as f32;
            o.iter_mut().zip(&s).for_each(|(o, s)| *o = s * n);
            // sang hàng sau: thêm một hàng, bớt một hàng
            let (them, bot) = ((y + r + 1 < a1).then(|| hang(y + r + 1)), (y >= r).then(|| hang(y - r)));
            match (them, bot) {
                (Some(t), Some(b)) => s.iter_mut().zip(t).zip(b).for_each(|((s, t), b)| *s += t - b),
                (Some(t), None) => s.iter_mut().zip(t).for_each(|(s, t)| *s += t),
                (None, Some(b)) => s.iter_mut().zip(b).for_each(|(s, b)| *s -= b),
                _ => {}
            }
        }
    });
}

/// Mặt nạ mỗi điểm một bit, 64 điểm một từ: nở hay co hàng chục điểm chỉ còn là vài phép dịch bit.
struct Bit {
    w: usize,
    h: usize,
    /// Số từ mỗi hàng
    n: usize,
    d: Vec<u64>,
}

const MOI: u64 = 0x0101_0101_0101_0101;
const BAY: u64 = 0x7f7f_7f7f_7f7f_7f7f;

impl Bit {
    fn goi(m: &[u8], w: usize, h: usize) -> Bit {
        let n = w.div_ceil(64);
        let mut d = vec![0u64; n * h];
        for (o, a) in d.chunks_mut(n.max(1)).zip(m.chunks(w.max(1))) {
            for (o, a) in o.iter_mut().zip(a.chunks(64)) {
                let tam = a.chunks_exact(8);
                let du = tam.remainder().iter().enumerate().fold(0u64, |t, (i, v)| t | ((*v > 0) as u64) << (a.len() / 8 * 8 + i));
                *o = tam.enumerate().fold(du, |t, (i, v)| {
                    let v = u64::from_le_bytes(v.try_into().unwrap());
                    // byte nào khác 0 thì thành 1, rồi gom tám bit thấp nhất của tám byte về một byte
                    let v = ((((v & BAY) + BAY) | v) >> 7) & MOI;
                    t | (v.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * i)
                });
            }
        }
        Bit { w, h, n, d }
    }

    fn mo_ra(&self) -> Vec<u8> {
        let mut m = vec![0u8; self.w * self.h];
        for (o, a) in m.chunks_mut(self.w.max(1)).zip(self.d.chunks(self.n.max(1))) {
            for (o, a) in o.chunks_mut(64).zip(a) {
                if *a == 0 {
                    continue;
                }
                for (i, o) in o.chunks_mut(8).enumerate() {
                    let t = ((a >> (8 * i) & 255).wrapping_mul(MOI) & 0x8040_2010_0804_0201) + BAY;
                    o.copy_from_slice(&((t >> 7) & MOI).to_le_bytes()[..o.len()]);
                }
            }
        }
        m
    }

    fn dao(mut self) -> Bit {
        let cuoi = if self.w % 64 == 0 { !0 } else { (1u64 << (self.w % 64)) - 1 };
        for r in self.d.chunks_mut(self.n.max(1)) {
            r.iter_mut().for_each(|v| *v = !*v);
            *r.last_mut().unwrap() &= cuoi;
        }
        self
    }

    fn no(self, rx: usize, ry: usize) -> Bit {
        let (n, h) = (self.n, self.h);
        // dọc: gộp dần 1, 2, 4... hàng cho đủ 2ry + 1 hàng; chừa ry hàng trống ở trên để cửa sổ cân hai phía
        let mut d = vec![0u64; n * ry];
        d.extend_from_slice(&self.d);
        let mut da = 0;
        while da < 2 * ry {
            let b = (da + 1).min(2 * ry - da);
            for i in 0..(d.len()).saturating_sub(b * n) {
                d[i] |= d[i + b * n];
            }
            da += b;
        }
        d.truncate(n * h);
        // ngang: cũng gộp dần như vậy về phía cao, xong dịch trả lại rx
        let cuoi = if self.w % 64 == 0 { !0 } else { (1u64 << (self.w % 64)) - 1 };
        let mut t = vec![0u64; n + 2 * rx / 64 + 2];
        for r in d.chunks_mut(n.max(1)) {
            if r.iter().all(|v| *v == 0) {
                continue;
            }
            t[..n].copy_from_slice(r);
            t[n..].fill(0);
            let mut da = 0;
            while da < 2 * rx {
                let b = (da + 1).min(2 * rx - da);
                let (tu, bit) = (b / 64, b % 64);
                for i in (tu..t.len()).rev() {
                    let thap = if bit > 0 && i > tu { t[i - tu - 1] >> (64 - bit) } else { 0 };
                    t[i] |= t[i - tu] << bit | thap;
                }
                da += b;
            }
            let (tu, bit) = (rx / 64, rx % 64);
            for (i, r) in r.iter_mut().enumerate() {
                *r = t[i + tu] >> bit | if bit > 0 { t[i + tu + 1] << (64 - bit) } else { 0 };
            }
            *r.last_mut().unwrap() &= cuoi;
        }
        Bit { d, ..self }
    }

    fn co(self, rx: usize, ry: usize) -> Bit {
        self.dao().no(rx, ry).dao()
    }
}

/// Nở mặt nạ theo cửa sổ chữ nhật (2rx + 1) x (2ry + 1).
pub fn no(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    Bit::goi(m, w, h).no(rx, ry).mo_ra()
}

pub fn dao(m: &[u8]) -> Vec<u8> {
    m.iter().map(|v| 1 - v).collect()
}

/// Co mặt nạ. Ngoài ảnh coi như có vật, để vật chạm biên không bị gặm.
pub fn co(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    Bit::goi(m, w, h).co(rx, ry).mo_ra()
}

pub fn mo(m: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    Bit::goi(m, w, h).co(r, r).no(r, r).mo_ra()
}

pub fn dong(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    Bit::goi(m, w, h).no(rx, ry).co(rx, ry).mo_ra()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vung {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub n: usize,
}

/// Đoạn điểm liền nhau trên một hàng: cột a tới b (không kể b), thuộc vùng số `so`.
#[derive(Clone, Copy, Debug)]
pub struct Doan {
    pub a: usize,
    pub b: usize,
    pub y: usize,
    pub so: u32,
}

/// Các vùng liền nhau (tám hướng nếu `tam`, không thì bốn hướng), kể theo từng đoạn ngang. Vùng số k nằm ở vị trí k - 1 của danh sách vùng.
pub fn cac_doan(m: &[u8], w: usize, h: usize, tam: bool) -> (Vec<Doan>, Vec<Vung>) {
    // từng đoạn ngang là một nút, nối các đoạn chạm nhau ở hai hàng kề
    let mut ds: Vec<Doan> = vec![];
    let mut cha: Vec<u32> = vec![];
    fn goc(cha: &mut [u32], mut i: u32) -> u32 {
        while cha[i as usize] != i {
            cha[i as usize] = cha[cha[i as usize] as usize];
            i = cha[i as usize];
        }
        i
    }
    let bit = Bit::goi(m, w, h);
    // từ cột x trở đi, điểm đầu tiên có (hoặc không có) vật
    let tim = |r: &[u64], x: usize, khong: u64| {
        let (mut i, mut v) = (x / 64, if x < w { (r[x / 64] ^ khong) >> (x % 64) << (x % 64) } else { 0 });
        while v == 0 {
            i += 1;
            if i >= r.len() {
                return w;
            }
            v = r[i] ^ khong;
        }
        (i * 64 + v.trailing_zeros() as usize).min(w)
    };
    let (mut truoc, mut nay) = (0..0, 0);
    for y in 0..h {
        let r = &bit.d[y * bit.n..][..bit.n];
        let mut j = truoc.start;
        let mut a = if w > 0 { tim(r, 0, 0) } else { w };
        while a < w {
            let x = tim(r, a, !0);
            let i = ds.len();
            ds.push(Doan { a, b: x, y, so: 0 });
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
            a = tim(r, x, 0);
        }
        truoc = nay..ds.len();
        nay = ds.len();
    }
    let mut vung: Vec<Vung> = vec![];
    for i in 0..ds.len() {
        // gốc luôn là đoạn đứng đầu vùng nên đã được đánh số trước
        let g = goc(&mut cha, i as u32) as usize;
        if ds[g].so == 0 {
            vung.push(Vung { x0: w, y0: h, x1: 0, y1: 0, n: 0 });
            ds[g].so = vung.len() as u32;
        }
        ds[i].so = ds[g].so;
        let (d, v) = (&ds[i], &mut vung[ds[i].so as usize - 1]);
        v.x0 = v.x0.min(d.a);
        v.x1 = v.x1.max(d.b);
        v.y0 = v.y0.min(d.y);
        v.y1 = v.y1.max(d.y + 1);
        v.n += d.b - d.a;
    }
    (ds, vung)
}

/// Như trên nhưng trả về số vùng của từng điểm, 0 là nền.
pub fn danh_so(m: &[u8], w: usize, h: usize, tam: bool) -> (Vec<u32>, Vec<Vung>) {
    let (ds, vung) = cac_doan(m, w, h, tam);
    let mut nh = vec![0u32; w * h];
    ds.iter().for_each(|d| nh[d.y * w + d.a..d.y * w + d.b].fill(d.so));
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
    // cạnh a-b cắt những hàng nào: hàng y mà đúng một đầu nằm từ y trở lên trên
    let hang = |a: (f64, f64), b: (f64, f64)| {
        let (p, q) = (a.1.min(b.1), a.1.max(b.1));
        let cat = |v: f64| (v.ceil() - y0 as f64).clamp(0.0, h as f64) as usize;
        cat(p)..cat(q)
    };
    let canh = || cac.iter().flat_map(|p| (0..p.len()).map(move |i| (p[i], p[if i + 1 < p.len() { i + 1 } else { 0 }])));
    // đếm số giao điểm mỗi hàng, rồi xếp vào đúng chỗ của hàng đó
    let mut dau = vec![0u32; h + 1];
    for (a, b) in canh() {
        hang(a, b).for_each(|j| dau[j + 1] += 1);
    }
    for j in 0..h {
        dau[j + 1] += dau[j];
    }
    let mut giao = vec![0f64; dau[h] as usize];
    let mut cho = dau.clone();
    for (a, b) in canh() {
        for j in hang(a, b) {
            let y = (y0 + j as i32) as f64;
            giao[cho[j] as usize] = a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0);
            cho[j] += 1;
        }
    }
    for j in 0..h {
        let giao = &mut giao[dau[j] as usize..dau[j + 1] as usize];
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
        // so với định nghĩa, kể cả ở biên và khi ảnh nhỏ hơn cửa sổ
        let mut g = Ngau(5);
        for (w, h) in [(37, 53), (5, 61), (64, 3), (2, 2)] {
            let a: Vec<f32> = (0..w * h).map(|_| g.f64() as f32 * 200.0 - 50.0).collect();
            for t in 1..=4usize {
                mo_hop(&a, w, h, t, &mut r);
                for k in 0..w * h {
                    let (x, y) = (k % w, k / w);
                    let (mut s, mut n) = (0.0, 0.0);
                    for j in y.saturating_sub(t)..=(y + t).min(h - 1) {
                        for i in x.saturating_sub(t)..=(x + t).min(w - 1) {
                            s += a[j * w + i];
                            n += 1.0;
                        }
                    }
                    assert!((r[k] - s / n).abs() < 2e-3, "{w}x{h} r {t} tại {x},{y}: {} so với {}", r[k], s / n);
                }
            }
        }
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

    /// Số ngẫu nhiên lặp lại được (xorshift).
    struct Ngau(u64);

    impl Ngau {
        fn f64(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Bản viết thẳng tuột theo định nghĩa, để đối chiếu.
    fn no_cham(m: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
        (0..w * h).map(|k| {
            let (x, y) = (k % w, k / w);
            (y.saturating_sub(ry)..=(y + ry).min(h - 1)).any(|j| (x.saturating_sub(rx)..=(x + rx).min(w - 1)).any(|i| m[j * w + i] > 0)) as u8
        }).collect()
    }

    #[test]
    fn hinh_thai_bang_bit_dung_nhu_dinh_nghia() {
        let mut g = Ngau(7);
        for (w, h) in [(1, 1), (5, 3), (8, 9), (63, 7), (64, 12), (65, 10), (130, 40), (200, 33)] {
            for thua in [0.02, 0.3, 0.93] {
                let m: Vec<u8> = (0..w * h).map(|_| (g.f64() < thua) as u8 * if g.f64() < 0.5 { 1 } else { 200 }).collect();
                let mot: Vec<u8> = m.iter().map(|v| (*v > 0) as u8).collect();
                for (rx, ry) in [(0, 0), (1, 1), (2, 2), (3, 0), (0, 4), (12, 10), (40, 3), (70, 20)] {
                    let dung = no_cham(&m, w, h, rx, ry);
                    assert_eq!(no(&m, w, h, rx, ry), dung, "{w}x{h} nở {rx},{ry}");
                    assert_eq!(co(&m, w, h, rx, ry), dao(&no_cham(&dao(&mot), w, h, rx, ry)), "{w}x{h} co {rx},{ry}");
                }
                assert_eq!(mo(&m, w, h, 2), no(&co(&m, w, h, 2, 2), w, h, 2, 2));
                assert_eq!(dong(&m, w, h, 2, 1), co(&no(&m, w, h, 2, 1), w, h, 2, 1));
            }
        }
    }

    #[test]
    fn danh_so_dung_nhu_loang() {
        let mut g = Ngau(11);
        for (w, h) in [(1, 1), (9, 6), (64, 20), (131, 37)] {
            for thua in [0.1, 0.45, 0.6, 0.97] {
                let m: Vec<u8> = (0..w * h).map(|_| (g.f64() < thua) as u8).collect();
                for tam in [false, true] {
                    // loang từng vùng theo thứ tự gặp trước
                    let (mut dung, mut so) = (vec![0u32; w * h], 0);
                    for k in 0..w * h {
                        if m[k] == 0 || dung[k] > 0 {
                            continue;
                        }
                        so += 1;
                        let mut cho = vec![k];
                        dung[k] = so;
                        while let Some(k) = cho.pop() {
                            let (x, y) = ((k % w) as i32, (k / w) as i32);
                            for (i, j) in (-1..=1).flat_map(|j| (-1..=1).map(move |i| (i, j))).filter(|(i, j)| tam || i * j == 0) {
                                let (x, y) = (x + i, y + j);
                                if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
                                    let k = y as usize * w + x as usize;
                                    if m[k] > 0 && dung[k] == 0 {
                                        dung[k] = so;
                                        cho.push(k);
                                    }
                                }
                            }
                        }
                    }
                    let (nh, vg) = danh_so(&m, w, h, tam);
                    assert_eq!(nh, dung);
                    assert_eq!(vg.len(), so as usize);
                    assert!(vg.iter().enumerate().all(|(i, v)| v.n == dung.iter().filter(|s| **s == i as u32 + 1).count()));
                }
            }
        }
    }

    #[test]
    fn to_da_giac_dung_nhu_dinh_nghia() {
        let mut g = Ngau(3);
        let (w, h) = (90usize, 70usize);
        for lan in 0..200 {
            // toạ độ có lúc nguyên có lúc lẻ, có lúc nằm ngoài ảnh; tự cắt cũng được
            let cac: Vec<Vec<(f64, f64)>> = (0..1 + lan % 3).map(|_| (0..3 + lan % 9).map(|_| {
                let p = (g.f64() * 130.0 - 20.0, g.f64() * 110.0 - 20.0);
                if lan % 2 == 0 { p } else { (p.0.round(), p.1.round()) }
            }).collect()).collect();
            let (x0, y0) = (lan as i32 % 7 - 3, lan as i32 % 5 - 2);
            let (mut nay, mut dung) = (vec![0u8; w * h], vec![0u8; w * h]);
            to_da_giac(&cac, w, h, x0, y0, |j, a, b| nay[j * w + a..j * w + b].iter_mut().for_each(|v| *v ^= 1));
            for j in 0..h {
                let y = (y0 + j as i32) as f64;
                let mut giao = vec![];
                for p in &cac {
                    for i in 0..p.len() {
                        let (a, b) = (p[i], p[(i + 1) % p.len()]);
                        if (a.1 <= y) != (b.1 <= y) {
                            giao.push(a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0));
                        }
                    }
                }
                giao.sort_unstable_by(f64::total_cmp);
                for c in giao.chunks_exact(2) {
                    (0..w).filter(|i| (*i as i32 + x0) as f64 >= c[0] && (*i as i32 + x0) as f64 <= c[1]).for_each(|i| dung[j * w + i] ^= 1);
                }
            }
            assert_eq!(nay, dung, "lần {lan}");
        }
    }
}
