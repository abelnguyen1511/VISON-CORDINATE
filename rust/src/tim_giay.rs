//! Tìm lại tờ giấy kẻ tay khi nó đã bị dời đi xa, không cần biết nó đang nằm đâu.
//!
//! 1. Tìm lưới thô từ các đoạn thẳng (`luoi::TimTho`): thử trên mặt bàn đã biết trước, vì giấy trượt trên bàn thì camera vẫn cao chừng đó.
//! 2. Lần ra từng giao điểm còn thấy, vật che chỗ nào thì đi vòng chỗ đó.
//! 3. Lưới ô nào cũng giống ô nào, nhưng nét kẻ tay mỗi nét lệch một kiểu: so các giao điểm với số đo hôm hiệu chuẩn thì biết đâu là ô (0; 0), kể cả khi
//!    tờ giấy bị quay ngang hay quay ngược.
//! 4. Các giao điểm ấy cho biết camera đứng đâu, đúng tới phần lẻ của pixel; hình quanh chúng làm mẫu để bám tiếp.
use crate::anh::mo_hop;
use crate::canh::xam;
use crate::giay::{dat_camera, hop_le, Bam, BoMau, CamGiay};
use crate::hinh_hoc::{chieu, nhan, TuThe, M3, V3};
use crate::luoi::{dao_ham, giai, giua, TimTho, VungO, Xam};
use crate::tach::AnhYuv;
use rayon::prelude::*;
use std::time::Instant;

type P2 = (f64, f64);

/// Giao điểm phải rõ hơn nền chừng này lần.
const RO: f32 = 1.2;
/// Ít hơn chừng này giao điểm thì không đủ để nhận ra nét kẻ tay.
const DU_DIEM: usize = 60;
/// Đặt đúng ô thì sai số phải nhỏ hơn hẳn mọi cách đặt khác: không quá chừng này phần của cách tốt nhì.
const HON: f64 = 0.7;
/// Và các giao điểm lệch nét kẻ tay không quá chừng này pixel (đo trên ảnh thật: đúng thì 0,3 tới 0,6; lệch một ô thì từ 1,3).
const SAI_NET: f64 = 1.0;
/// Tìm quá chừng này giây mà chưa ra thì thôi, đợi khung hình khác.
const HET_GIO: f64 = 2.0;

/// Tờ giấy vừa tìm được.
pub struct ThayGiay {
    pub bam: Bam,
    /// Mẫu nhìn từ chỗ đứng mới, để bám tiếp
    pub mau: BoMau,
    /// Số giao điểm đã dùng, chúng lệch nét kẻ tay bao nhiêu pixel (trung vị), và bằng mấy phần cách đặt tốt nhì
    pub diem: usize,
    pub sai_net: f64,
    pub hon: f64,
}

/// Ảnh đã lọc để dò nét chì.
struct AnhNet {
    w: usize,
    h: usize,
    /// Tối hơn chung quanh bao nhiêu nấc: chỉ còn các nét mảnh
    toi: Vec<f32>,
    /// Y, U, V đã làm mờ, nửa độ phân giải: bốn góc quanh một giao điểm phải cùng là giấy
    nho: [Vec<f32>; 3],
}

/// Ảnh nhỏ đi một nửa.
fn nho_nua(a: &Xam) -> Xam {
    let (w, h) = (a.w / 2, a.h / 2);
    let mut d = vec![0f32; w * h];
    d.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
        let (p, q) = (&a.d[2 * j * a.w..][..2 * w], &a.d[(2 * j + 1) * a.w..][..2 * w]);
        o.iter_mut().zip(p.chunks_exact(2)).zip(q.chunks_exact(2)).for_each(|((o, p), q)| *o = 0.25 * (p[0] + p[1] + q[0] + q[1]));
    });
    Xam { w, h, d }
}

/// Lớn nhất (hay nhỏ nhất) trên cửa sổ 2 r + 1 điểm, dọc rồi ngang.
pub(crate) fn cuc_tri(a: &[u8], w: usize, h: usize, r: usize, lon: bool) -> Vec<u8> {
    let f = |p: u8, q: u8| if lon { p.max(q) } else { p.min(q) };
    let mut doc = vec![0u8; w * h];
    doc.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        o.copy_from_slice(&a[y * w..][..w]);
        for j in y.saturating_sub(r)..(y + r + 1).min(h) {
            o.iter_mut().zip(&a[j * w..][..w]).for_each(|(o, v)| *o = f(*o, *v));
        }
    });
    let mut ra = vec![0u8; w * h];
    ra.par_chunks_mut(w).zip(doc.par_chunks(w)).for_each(|(o, a)| {
        o.copy_from_slice(a);
        for d in 1..=r {
            o[d..].iter_mut().zip(a).for_each(|(o, v)| *o = f(*o, *v));
            o[..w - d].iter_mut().zip(&a[d..]).for_each(|(o, v)| *o = f(*o, *v));
        }
    });
    ra
}

impl AnhNet {
    fn moi(a: &AnhYuv, co: impl Fn(f64, f64) -> bool + Sync) -> AnhNet {
        let (w, h) = (a.w, a.h);
        // làm mờ nhẹ 1 2 1 cho bớt nhiễu
        let mut mo = vec![0u8; w * h];
        mo.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            let d = |j: usize| &a.y[j * w..][..w];
            let (p, q, r) = (d(y.max(1) - 1), d(y), d((y + 1).min(h - 1)));
            let c: Vec<u16> = p.iter().zip(q).zip(r).map(|((p, q), r)| *p as u16 + 2 * *q as u16 + *r as u16).collect();
            for x in 0..w {
                o[x] = ((c[x.max(1) - 1] + 2 * c[x] + c[(x + 1).min(w - 1)] + 8) >> 4) as u8;
            }
        });
        // lấp các nét mảnh hơn 15 pixel rồi trừ đi: còn lại chính là nét
        let kin = cuc_tri(&cuc_tri(&mo, w, h, 7, true), w, h, 7, false);
        let mut toi = vec![0f32; w * h];
        toi.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            for (k, o) in o.chunks_mut(8).enumerate() {
                if co((k * 8 + 4) as f64, y as f64) {
                    let i = y * w + k * 8;
                    o.iter_mut().zip(&kin[i..]).zip(&mo[i..]).for_each(|((o, a), b)| *o = (*a - *b) as f32);
                }
            }
        });
        let (nw, nh) = (w / 2, h / 2);
        let nua: [Vec<f32>; 3] = [
            (0..nw * nh).map(|k| {
                let i = k / nw * 2 * w + k % nw * 2;
                (a.y[i] as f32 + a.y[i + 1] as f32 + a.y[i + w] as f32 + a.y[i + w + 1] as f32) / 4.0
            }).collect(),
            (0..nw * nh).map(|k| a.uv[2 * k] as f32).collect(),
            (0..nw * nh).map(|k| a.uv[2 * k + 1] as f32).collect(),
        ];
        // hai lượt trung bình hộp 5 x 5, gần như làm mờ kiểu chuông với độ rộng 2
        let nho = nua.map(|n| {
            let (mut t, mut r) = (vec![], vec![]);
            mo_hop(&n, nw, nh, 2, &mut t);
            mo_hop(&t, nw, nh, 2, &mut r);
            r
        });
        AnhNet { w, h, toi, nho }
    }

    fn doc(d: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
        let (x, y) = (x.clamp(0.0, w as f64 - 1.001) as f32, y.clamp(0.0, h as f64 - 1.001) as f32);
        let (i, j) = (x as usize, y as usize);
        let (p, q, k) = (x - i as f32, y - j as f32, j * w + i);
        (d[k] * (1.0 - p) + d[k + 1] * p) * (1.0 - q) + (d[k + w] * (1.0 - p) + d[k + w + 1] * p) * q
    }

    /// Nét chì chạy dọc theo a, qua gần p: (lệch về phía b, nghiêng, độ rõ), tính bằng ô. a, b: véc tơ một ô trên ảnh. ky: dò dày cho đúng tới phần lẻ của pixel,
    /// không thì dò thưa cho nhanh.
    fn net(&self, p: P2, a: P2, b: P2, ky: bool) -> (f64, f64, f32) {
        // lấy mẫu dọc theo nét ở hai bên, chừa ngay giao điểm; rồi các chỗ dò ngang nét, và các độ nghiêng
        let (nd, ng, nn) = if ky { (9, 39, 13) } else { (5, 21, 7) };
        let doc = |i: usize| 0.12 + 0.3 * i as f64 / (nd - 1) as f64;
        let (bn, bk) = (0.76 / (ng - 1) as f64, 0.6 / (nn - 1) as f64);
        let ngang = |j: usize| -0.38 + bn * j as f64;
        let nghieng = |k: usize| -0.3 + bk * k as f64;
        let mut tot = (-1f32, 0, 0);
        let mut giu = ([[0f32; 39]; 2], [0f32; 39]);
        for k in 0..nn {
            let mut s = [[0f32; 39]; 2];
            for (ben, s) in s.iter_mut().enumerate() {
                for i in 0..nd {
                    let t = if ben == 0 { -doc(i) } else { doc(i) };
                    let g = nghieng(k) * t;
                    for (j, s) in s[..ng].iter_mut().enumerate() {
                        let l = ngang(j) + g;
                        *s += Self::doc(&self.toi, self.w, self.h, p.0 + t * a.0 + l * b.0, p.1 + t * a.1 + l * b.1);
                    }
                }
            }
            // nét thật thì tối cả hai bên giao điểm
            let hai: [f32; 39] = std::array::from_fn(|j| s[0][j].min(s[1][j]) / nd as f32);
            let j = (0..ng).max_by(|&x, &y| hai[x].total_cmp(&hai[y])).unwrap();
            if hai[j] > tot.0 {
                tot = (hai[j], k, j);
                giu = (s, hai);
            }
        }
        let (r, k, j) = (tot.0, tot.1, tot.2.clamp(1, ng - 2));
        let c = |j: usize| (giu.0[0][j] + giu.0[1][j]) as f64 / (2 * nd) as f64;
        let cong = c(j - 1) - 2.0 * c(j) + c(j + 1);
        let dinh = if cong < -1e-6 { (0.5 * (c(j - 1) - c(j + 1)) / cong).clamp(-1.0, 1.0) } else { 0.0 };
        let nen = *giu.1[..ng].select_nth_unstable_by(ng / 2, f32::total_cmp).1;
        (ngang(j) + dinh * bn, nghieng(k), if r > 2.0 { r / (nen + 1.5) } else { 0.0 })
    }

    /// Chỗ hai nét cắt nhau gần p: (pixel, độ rõ của nét mờ hơn, dời bao nhiêu ô).
    fn giao(&self, p: P2, u: P2, v: P2, ky: bool) -> (P2, f32, f64) {
        let ((a, a1, r), (b, b1, w)) = (self.net(p, u, v, ky), self.net(p, v, u, ky));
        let x = (b + b1 * a) / (1.0 - a1 * b1);
        let y = a + a1 * x;
        ((p.0 + x * u.0 + y * v.0, p.1 + x * u.1 + y * v.1), r.min(w), x.hypot(y))
    }

    /// Bốn góc quanh giao điểm phải cùng là giấy; ở mép giấy thì có góc là mặt bàn, sát vật thì có góc là vật.
    fn cung_giay(&self, q: P2, u: P2, v: P2) -> bool {
        let goc = [(-0.35, -0.35), (-0.35, 0.35), (0.35, -0.35), (0.35, 0.35)].map(|(s, t)| (q.0 + s * u.0 + t * v.0, q.1 + s * u.1 + t * v.1));
        (0..3).all(|c| {
            let m = goc.map(|g| Self::doc(&self.nho[c], self.w / 2, self.h / 2, (g.0 - 0.5) / 2.0, (g.1 - 0.5) / 2.0));
            let tb = m.iter().sum::<f32>() / 4.0;
            let e = m.iter().map(|m| (m - tb).abs()).fold(0.0, f32::max);
            e < if c == 0 { 0.08 * tb } else { 3.5 }
        })
    }
}

/// Phép phối cảnh khớp nhất cho các cặp (điểm, pixel), bỏ dần những cặp lệch. nguong: lệch dưới chừng này pixel thì luôn giữ.
fn khop_diem(ds: &[(P2, P2)], nguong: f64, vong: usize) -> Option<M3> {
    if ds.len() < 8 {
        return None;
    }
    let n = ds.len() as f64;
    // đưa cả hai bên về quanh 0, cỡ 1, cho hệ phương trình khỏi hỏng vì làm tròn
    let chuan = |f: &dyn Fn(&(P2, P2)) -> P2| {
        let (x, y) = ds.iter().map(f).fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
        let c = ds.iter().map(f).map(|p| (p.0 - x).hypot(p.1 - y)).sum::<f64>() / n;
        (x, y, 1.0 / c.max(1e-9))
    };
    let (a, b) = (chuan(&|d| d.0), chuan(&|d| d.1));
    let d: Vec<[f64; 4]> = ds.iter().map(|(p, q)| [(p.0 - a.0) * a.2, (p.1 - a.1) * a.2, (q.0 - b.0) * b.2, (q.1 - b.1) * b.2]).collect();
    let mut nang = vec![1.0; d.len()];
    let mut h = [0.0; 9];
    for lan in 0..vong {
        let (mut m, mut t) = ([[0f64; 8]; 8], [0f64; 8]);
        for (d, w) in d.iter().zip(&nang).filter(|t| *t.1 > 0.0) {
            let [x, y, u, v] = *d;
            for (r, e) in [([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u), ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v)] {
                for i in 0..8 {
                    for j in i..8 {
                        m[i][j] += w * r[i] * r[j];
                    }
                    t[i] += w * r[i] * e;
                }
            }
        }
        for i in 0..8 {
            for j in 0..i {
                m[i][j] = m[j][i];
            }
            m[i][i] += 1e-12;
        }
        let r = giai(m, t)?;
        h = [r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], 1.0];
        if lan + 1 < vong {
            let e: Vec<f64> = d.iter().map(|d| {
                let p = chieu(&h, d[0], d[1]);
                (p.0 - d[2]).hypot(p.1 - d[3]) / b.2
            }).collect();
            let bo = (3.0 * giua(&mut e.clone())).max(nguong);
            // chia cho mẫu số để độ lệch tính bằng pixel chứ không theo đại số
            nang = d.iter().zip(&e).map(|(d, e)| if *e < bo { 1.0 / (h[6] * d[0] + h[7] * d[1] + 1.0).powi(2).max(1e-6) } else { 0.0 }).collect();
        }
    }
    // trả về hệ toạ độ gốc: pixel = B⁻¹ · h · A
    let h = nhan(&nhan(&[1.0 / b.2, 0.0, b.0, 0.0, 1.0 / b.2, b.1, 0.0, 0.0, 1.0], &h), &[a.2, 0.0, -a.0 * a.2, 0.0, a.2, -a.1 * a.2, 0.0, 0.0, 1.0]);
    h.iter().all(|v| v.is_finite()).then_some(h)
}

/// Pixel d ứng với bao nhiêu ô theo hai chiều của lưới.
fn ra_o(j: &[f64; 4], d: P2) -> P2 {
    let t = j[0] * j[3] - j[1] * j[2];
    ((d.0 * j[3] - d.1 * j[1]) / t, (j[0] * d.1 - j[2] * d.0) / t)
}

/// Từ mảng lưới v0 mà h đã khớp, lần ra mọi giao điểm còn thấy trên giấy: (chỉ số, pixel) và phép phối cảnh. ky: dò dày từ đầu, chậm hơn nhưng đỡ sót.
fn lan(net: &AnhNet, h: &M3, v0: VungO, ky: bool) -> Option<(Vec<((i32, i32), P2)>, M3)> {
    const N: i32 = 60;
    const C: usize = 2 * N as usize + 1;
    let (gx, gy) = ((v0[0] + v0[1]).div_euclid(2) - N, (v0[2] + v0[3]).div_euclid(2) - N);
    let mut h = nhan(h, &[1.0, 0.0, gx as f64, 0.0, 1.0, gy as f64, 0.0, 0.0, 1.0]);
    // pixel của từng giao điểm, và nó lệch chỗ h đoán bao nhiêu ô
    let mut g: Vec<Option<P2>> = vec![None; C * C];
    let mut x: Vec<Option<P2>> = vec![None; C * C];
    // chỗ này đã thử lúc có mấy hàng xóm
    let mut da = vec![0u8; C * C];
    let mut da_nhay = vec![false; C * C];
    (0..C).for_each(|i| [i, (C - 1) * C + i, i * C, i * C + C - 1].iter().for_each(|k| da[*k] = 9));
    let giua_ = N as usize;
    let mut k: Vec<(usize, P2)> = (0..25).map(|i| ((giua_ - 2 + i / 5) * C + giua_ - 2 + i % 5, (0.0, 0.0))).collect();
    let (w, cao) = (net.w as f64 - 8.0, net.h as f64 - 8.0);
    let mut luot = 0;
    while !k.is_empty() && luot < 120 {
        luot += 1;
        let moi: Vec<Option<P2>> = k.par_iter().with_min_len(2).map(|&(k, doi)| {
            let (p, j) = dao_ham(&h, (k % C) as f64, (k / C) as f64);
            let (u, v) = ((j[0], j[2]), (j[1], j[3]));
            let mut q = (p.0 + doi.0 * u.0 + doi.1 * v.0, p.1 + doi.0 * u.1 + doi.1 * v.1);
            let (a, b) = (u.0.hypot(u.1), v.0.hypot(v.1));
            if a.min(b) < 9.0 || a.max(b) > 250.0 || !(q.0 > 8.0 && q.1 > 8.0 && q.0 < w && q.1 < cao) {
                return None;
            }
            for xa in [0.3, 9.0] {
                let (t, r, l) = net.giao(q, u, v, ky);
                if r <= RO || l >= xa {
                    return None;
                }
                q = t;
            }
            let e = ra_o(&j, (q.0 - p.0, q.1 - p.1));
            (e.0.abs().max(e.1.abs()) < 0.45 && net.cung_giay(q, u, v)).then_some(q)
        }).collect();
        k.iter().zip(moi).for_each(|(k, m)| g[k.0] = m);
        let co: Vec<(usize, P2)> = g.iter().enumerate().filter_map(|(k, g)| g.map(|g| (k, g))).collect();
        if co.len() < 12 {
            return None;
        }
        h = khop_diem(&co.iter().map(|(k, q)| (((k % C) as f64, (k / C) as f64), *q)).collect::<Vec<_>>(), 2.0, 4)?;
        for &(k, q) in &co {
            let (p, j) = dao_ham(&h, (k % C) as f64, (k / C) as f64);
            let e = ra_o(&j, (q.0 - p.0, q.1 - p.1));
            x[k] = Some(e);
            if e.0.abs().max(e.1.abs()) > 0.45 {
                (g[k], x[k]) = (None, None);
            }
        }
        // thử tiếp những chỗ kề bên; chỗ từng thử mà nay có thêm hàng xóm thì thử lại
        k.clear();
        for i in (0..C * C).filter(|&i| g[i].is_none()) {
            // sát mép bảng thì da là 9 nên không bao giờ đọc ra ngoài bảng
            if da[i] >= 9 || ![i - 1, i + 1, i - C, i + C].iter().any(|i| g[*i].is_some()) {
                continue;
            }
            let ke: Vec<P2> = (0..9).filter_map(|t| x[i + C * (t / 3) + t % 3 - C - 1]).collect();
            if ke.len() as u8 > da[i] {
                da[i] = ke.len() as u8;
                k.push((i, (giua(&mut ke.iter().map(|e| e.0).collect::<Vec<_>>()), giua(&mut ke.iter().map(|e| e.1).collect::<Vec<_>>()))));
            }
        }
        // hết đường đi thì nhảy qua chỗ bị vật che, tối đa ba ô: gần thế thì h còn đoán đúng
        if k.is_empty() {
            for &(q, _) in &co {
                let (x0, y0) = ((q % C) as i32, (q / C) as i32);
                for (x, y) in (-3..=3).flat_map(|y| (-3..=3).map(move |x| (x0 + x, y0 + y))) {
                    if x > 0 && y > 0 && x < C as i32 - 1 && y < C as i32 - 1 {
                        let i = y as usize * C + x as usize;
                        if g[i].is_none() && !da_nhay[i] {
                            da_nhay[i] = true;
                            k.push((i, (0.0, 0.0)));
                        }
                    }
                }
            }
        }
    }
    // đo kỹ một lượt từ chỗ đã biết
    let ra: Vec<((i32, i32), P2)> = (0..C * C).into_par_iter().filter_map(|k| {
        let j = dao_ham(&h, (k % C) as f64, (k / C) as f64).1;
        let (q, r, l) = net.giao(g[k]?, (j[0], j[2]), (j[1], j[3]), true);
        (r > RO && l < 0.15).then_some((((k % C) as i32, (k / C) as i32), q))
    }).collect();
    Some((ra, h))
}

/// Một cách đặt các giao điểm tìm được vào lưới đã đo.
struct Dat {
    xoay: usize,
    doi: (i32, i32),
    sai: f64,
}

/// Bốn cách xoay tờ giấy.
fn xoay(k: usize, (i, j): (i32, i32)) -> (i32, i32) {
    [(i, j), (-j, i), (-i, -j), (j, -i)][k]
}

/// Bảng tra giao điểm đã đo theo số nét dọc, nét ngang.
struct Net {
    cot: i32,
    hang: i32,
    p: Vec<Option<V3>>,
}

impl Net {
    fn moi(g: &CamGiay) -> Net {
        let (cot, hang) = (g.go.luoi.cot, g.go.luoi.hang);
        let mut p = vec![None; ((cot + 1) * (hang + 1)) as usize];
        for d in &g.diem {
            let (x, y) = (d[0].round() as i32, d[1].round() as i32);
            if (0..=cot).contains(&x) && (0..=hang).contains(&y) {
                p[(y * (cot + 1) + x) as usize] = Some(*d);
            }
        }
        Net { cot, hang, p }
    }

    fn tai(&self, (x, y): (i32, i32)) -> Option<V3> {
        ((0..=self.cot).contains(&x) && (0..=self.hang).contains(&y)).then(|| self.p[(y * (self.cot + 1) + x) as usize]).flatten()
    }

    fn cap(&self, ds: &[((i32, i32), P2)], d: &Dat) -> Vec<(V3, P2)> {
        ds.iter().filter_map(|(k, q)| {
            let k = xoay(d.xoay, *k);
            self.tai((k.0 + d.doi.0, k.1 + d.doi.1)).map(|p| (p, *q))
        }).collect()
    }

    /// Thử mọi cách đặt, chấm bằng độ lệch còn lại sau khi khớp một phép phối cảnh. Tốt nhất trước.
    fn dat(&self, ds: &[((i32, i32), P2)]) -> Vec<Dat> {
        let can = DU_DIEM.max(ds.len() * 7 / 10);
        let mut thu = vec![];
        for k in 0..4 {
            let b = ds.iter().map(|d| xoay(k, d.0)).fold([i32::MAX, i32::MAX, i32::MIN, i32::MIN], |b, p| [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)]);
            // vệt lạ có thể làm lưới tìm được lố ra ngoài tới hai nét
            for x in -b[0] - 2..=self.cot - b[2] + 2 {
                thu.extend((-b[1] - 2..=self.hang - b[3] + 2).map(|y| (k, (x, y))));
            }
        }
        let mut kq: Vec<Dat> = thu.into_par_iter().filter_map(|(xoay, doi)| {
            let mut d = Dat { xoay, doi, sai: 0.0 };
            let c: Vec<(P2, P2)> = self.cap(ds, &d).iter().map(|(p, q)| ((p[0], p[1]), *q)).collect();
            if c.len() < can {
                return None;
            }
            let h = khop_diem(&c, 0.0, 3)?;
            d.sai = giua(&mut c.iter().map(|(p, q)| {
                let t = chieu(&h, p.0, p.1);
                (t.0 - q.0).hypot(t.1 - q.1)
            }).collect::<Vec<_>>());
            Some(d)
        }).collect();
        kq.sort_by(|a, b| a.sai.total_cmp(&b.sai));
        kq
    }
}

impl CamGiay {
    /// Tìm tờ giấy trên cả khung hình. ban: camera đứng thế nào so với mặt bàn (chỗ đứng gần nhất đã biết); giấy trượt đi đâu trên bàn thì hướng và độ cao này vẫn
    /// đúng. Không thấy trên mặt bàn đó thì tìm lại không cần biết trước gì.
    pub fn tim_xa(&self, a: &AnhYuv, ban: &TuThe) -> Option<ThayGiay> {
        let t0 = Instant::now();
        let (n, cao) = ([-ban.r[2], -ban.r[5], -ban.r[8]], ban.tam()[2]);
        // lưới thô thì ảnh nhỏ một nửa thường là đủ; pixel x của ảnh nhỏ là 2 x + 0,5 của ảnh gốc
        let k2 = [self.k[0] / 2.0, self.k[1] / 2.0, (self.k[2] - 0.5) / 2.0, self.k[3] / 2.0, self.k[4] / 2.0, (self.k[5] - 0.5) / 2.0, 0.0, 0.0, 1.0];
        let x = xam(a);
        let (tho, net) = rayon::join(|| TimTho::moi(&nho_nua(&x), &k2, 6.0), || AnhNet::moi(a, |u, v| hop_le(&self.k, &self.d, u, v, 9.0)));
        let bang = Net::moi(self);
        // thấy lưới rõ ràng mà nét kẻ không giống: gặp vài lần thì đó không phải tờ giấy của mình
        let mut la = 0;
        let mut thu = |cac: Vec<(f64, M3, VungO)>, len: f64, ky: bool| -> Option<ThayGiay> {
            for (_, h, v) in cac {
                if la > 2 || t0.elapsed().as_secs_f64() > HET_GIO {
                    return None;
                }
                match self.nhan_ra(a, &net, &bang, &nhan(&[len, 0.0, 0.5 * (len - 1.0), 0.0, len, 0.5 * (len - 1.0), 0.0, 0.0, 1.0], &h), v, ky) {
                    Ok(t) => return Some(t),
                    Err(ro) => la += ro as usize,
                }
            }
            None
        };
        if let Some(t) = thu(tho.tren_mat(&n, cao), 2.0, false) {
            return Some(t);
        }
        // vật che gần hết, hay ô ở xa nhỏ quá: làm lại trên ảnh gốc và dò kỹ hơn
        let tho = TimTho::moi(&x, &self.k, 8.0);
        thu(tho.tren_mat(&n, cao), 1.0, true).or_else(|| thu(tho.moi_huong(), 1.0, false))
    }

    /// Từ một mảng lưới thô, nhận ra tờ giấy. Lỗi true: lưới thì rõ, nhưng nét kẻ không giống tờ giấy đã đo.
    fn nhan_ra(&self, a: &AnhYuv, net: &AnhNet, bang: &Net, h: &M3, v0: VungO, ky: bool) -> Result<ThayGiay, bool> {
        let (mut ds, h) = lan(net, h, v0, ky).ok_or(false)?;
        if ds.len() < DU_DIEM {
            return Err(false);
        }
        // nhìn từ mặt trên xuống thì lưới không thể lật gương
        let j = dao_ham(&h, ds[ds.len() / 2].0 .0 as f64, ds[ds.len() / 2].0 .1 as f64).1;
        if j[0] * j[3] - j[1] * j[2] > 0.0 {
            ds.iter_mut().for_each(|d| d.0 = (d.0 .1, d.0 .0));
        }
        let kq = bang.dat(&ds);
        let tot = kq.first().ok_or(ds.len() > 2 * DU_DIEM)?;
        let hon = kq.get(1).map_or(0.0, |k| tot.sai / k.sai.max(1e-6));
        if hon > HON || tot.sai > SAI_NET {
            return Err(true);
        }
        let cap = bang.cap(&ds, tot);
        let hp = khop_diem(&cap.iter().map(|(p, q)| ((p[0], p[1]), *q)).collect::<Vec<_>>(), 1.0, 5).ok_or(false)?;
        let (tt, e) = dat_camera(&TuThe::tu_h(&hp, &self.k), &cap, 1.0).ok_or(false)?;
        let dung = |c: f64| e.iter().filter(|e| **e < c).count();
        if dung(2.5) < DU_DIEM.max(cap.len() * 7 / 10) {
            return Err(false);
        }
        // mẫu để bám tiếp: lấy luôn hình quanh các giao điểm đang thấy. Chỗ đang bị che thì lúc rảnh hãy thêm (`them_mau`)
        let thay: Vec<V3> = cap.iter().zip(&e).filter(|t| *t.1 < 1.5).map(|t| t.0 .0).collect();
        let r = crate::giay::R as f64 + 4.0;
        let mau = BoMau::cat(&self.k, a, &thay, |p| {
            let (u, v, z) = tt.chieu3(p);
            (z > 0.0 && hop_le(&self.k, &self.d, u, v, r)).then_some((u, v))
        });
        if mau.so() < 30 {
            return Err(false);
        }
        let bam = Bam { tt, sai: giua(&mut e.clone()), khop: dung(1.5), xet: cap.len(), doi: 0.0 };
        Ok(ThayGiay { bam, mau, diem: ds.len(), sai_net: tot.sai, hon })
    }
}
