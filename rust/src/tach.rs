//! Tách vật khỏi mặt gỗ: so ảnh lúc này với ảnh mặt gỗ trống, rồi kéo đường viền về đúng mép vật.
//!
//! Bóng đổ chỉ làm gỗ tối đi (giảm Y), còn U, V thì camera giữ gần như nguyên: đo trên ảnh thật, gỗ sáng 136 xuống 64 mà U, V chỉ xê dịch
//! 1 đến 3 nấc. Nên U, V lệch khỏi gỗ là vật, chỉ tối đi thôi thì là bóng. Đường kẻ phải còn đúng chỗ: mất đường kẻ là có vật che, kể cả
//! vật cùng màu gỗ.
use crate::anh::{co, danh_so, dao, dong, mo, mo_hop, no, vien, Vung};
use rayon::prelude::*;

/// Ảnh Y đủ nét, U V xen kẽ một nửa độ phân giải (như NV12), đã khử méo và cắt quanh tấm gỗ.
#[derive(Clone, Debug, Default)]
pub struct AnhYuv {
    pub w: usize,
    pub h: usize,
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct Nguong {
    /// Lệch màu, tính theo độ đậm của màu gỗ. Trắng, đen, xám lệch khoảng 1.
    pub mau: f32,
    /// Đỏ hơn gỗ chừng này là da tay hoặc vật đỏ, gỗ không bao giờ tới mức đó
    pub do_: f32,
    pub sang: f32,
    pub toi: f32,
    /// Sai nét (đường kẻ, vân gỗ) so với ảnh mặt gỗ, theo phần trăm độ sáng
    pub net: f32,
    /// Đường kẻ quanh đó chỉ còn rõ dưới mức này thì có vật che
    pub con: f32,
}

impl Default for Nguong {
    fn default() -> Self {
        Nguong { mau: 0.55, do_: 0.28, sang: 1.35, toi: 0.42, net: 0.16, con: 0.55 }
    }
}

/// Một vật tìm được.
#[derive(Clone, Debug)]
pub struct Manh {
    /// Đường viền ngoài rồi các lỗ, toạ độ pixel của ảnh đủ nét
    pub vien: Vec<Vec<(f64, f64)>>,
    pub khung: Vung,
    /// Chạm mép vùng gỗ
    pub cham_mep: bool,
    /// Phần diện tích giống màu da tay
    pub da: f32,
}

/// Các lớp đặc trưng ở nửa độ phân giải, chỉ trong khung chữ nhật bao mặt gỗ (`Chuan::khung`).
pub struct DacTrung {
    pub mau: Vec<f32>,
    pub do_: Vec<f32>,
    pub sang: Vec<f32>,
    pub net: Vec<f32>,
    /// Điểm này sáng tối hơn chung quanh bao nhiêu: đường kẻ là số âm
    pub ke: Vec<f32>,
    /// Đường kẻ quanh đó còn rõ bao nhiêu, 0 tới 1; tính cho từng ô 2x2 điểm
    pub con: Vec<f32>,
    /// Cả tấm gỗ lệch màu bao nhiêu so với ảnh chuẩn
    pub lech_uv: (f32, f32),
}

impl DacTrung {
    /// Điểm thứ k có màu như da tay không (vật đỏ cũng vậy).
    pub fn la_da(&self, k: usize) -> bool {
        self.do_[k] > 0.17 && self.mau[k] < 0.95
    }
}

/// Lớp Y thu nhỏ một nửa, lấy phần trong khung k.
fn nua(a: &AnhYuv, k: &Vung) -> Vec<f32> {
    let w = k.x1 - k.x0;
    let mut r = vec![0f32; w * (k.y1 - k.y0)];
    r.par_chunks_mut(w).with_min_len(16).enumerate().for_each(|(j, o)| {
        let q = 2 * (k.y0 + j) * a.w + 2 * k.x0;
        let (p, q) = (&a.y[q..][..2 * w], &a.y[q + a.w..][..2 * w]);
        for ((o, p), q) in o.iter_mut().zip(p.chunks_exact(2)).zip(q.chunks_exact(2)) {
            *o = (p[0] as u16 + p[1] as u16 + q[0] as u16 + q[1] as u16) as f32 * 0.25 - 16.0;
        }
    });
    r
}

/// Hai lớp U, V quanh số 0, lấy phần trong khung k, làm mờ nhẹ.
fn mau_uv(a: &AnhYuv, k: &Vung) -> [Vec<f32>; 2] {
    let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
    [0, 1].map(|c| {
        let mut r = vec![0f32; w * h];
        r.par_chunks_mut(w).with_min_len(16).enumerate().for_each(|(j, o)| {
            let d = &a.uv[(k.y0 + j) * a.w + 2 * k.x0..][..2 * w];
            o.iter_mut().zip(d.chunks_exact(2)).for_each(|(o, d)| *o = d[c] as f32 - 128.0);
        });
        let mut m = vec![];
        mo_hop(&r, w, h, 1, &mut m);
        m
    })
}

/// Số ở giữa của dãy, xếp vào 512 nấc trong khoảng a..b.
fn giua(v: impl Iterator<Item = f32>, a: f32, b: f32) -> f32 {
    let mut dem = [0u32; 512];
    let k = 512.0 / (b - a);
    let mut n = 0;
    for x in v {
        dem[((x - a) * k).clamp(0.0, 511.0) as usize] += 1;
        n += 1;
    }
    let mut s = 0;
    for (i, d) in dem.iter().enumerate() {
        s += d;
        if 2 * s >= n {
            return a + (i as f32 + 0.5) / k;
        }
    }
    0.0
}

/// Ảnh mặt gỗ trống, đã đưa về đúng góc nhìn lúc này, và vùng được phép tìm vật.
pub struct Chuan {
    pub anh: AnhYuv,
    /// 1: mặt gỗ (nửa độ phân giải)
    pub vung: Vec<u8>,
    /// Khung chữ nhật bao mặt gỗ, chừa thêm vài điểm. Các lớp bên dưới chỉ tính trong khung này
    pub khung: Vung,
    trong: Vec<u8>,
    y: Vec<f32>,
    ym: Vec<f32>,
    /// Trung bình rộng hơn quanh từng điểm
    yb: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    /// Điểm này sáng tối hơn chung quanh bao nhiêu (đường kẻ là số âm); tổng bình phương của nó trong mỗi ô 2x2, lấy trung bình quanh từng ô
    ke: Vec<f32>,
    nl: Vec<f32>,
    /// Độ dốc sáng của ảnh chuẩn: chỗ có đường kẻ thì lệch nửa pixel cũng đã sai nhiều
    doc: Vec<f32>,
    dam: f32,
}

impl Chuan {
    pub fn moi(anh: AnhYuv, vung: Vec<u8>) -> Chuan {
        let (w, h) = (anh.w / 2, anh.h / 2);
        let hang: Vec<usize> = (0..h).filter(|&j| vung[j * w..][..w].contains(&1)).collect();
        let cot: Vec<usize> = (0..w).filter(|&i| hang.iter().any(|&j| vung[j * w + i] > 0)).collect();
        let bien = |v: &[usize], n: usize| v.first().map_or((0, n), |a| (a.saturating_sub(4), (v[v.len() - 1] + 5).min(n)));
        let ((x0, x1), (y0, y1)) = (bien(&cot, w), bien(&hang, h));
        let khung = Vung { x0, y0, x1, y1, n: vung.iter().filter(|v| **v > 0).count() };
        let (w, h) = (x1 - x0, y1 - y0);
        let trong: Vec<u8> = (y0..y1).flat_map(|j| vung[j * (anh.w / 2) + x0..][..w].iter().copied()).collect();
        let y = nua(&anh, &khung);
        let (mut ym, mut yb) = (vec![], vec![]);
        mo_hop(&y, w, h, 1, &mut ym);
        mo_hop(&ym, w, h, 3, &mut yb);
        let [u, v] = mau_uv(&anh, &khung);
        let mut doc = vec![0f32; w * h];
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let k = j * w + i;
                doc[k] = (y[k + 1] - y[k - 1]).abs().max((y[k + w] - y[k - w]).abs()) * 0.5;
            }
        }
        let dam = giua((0..w * h).filter(|&k| trong[k] > 0).map(|k| u[k].hypot(v[k])), 0.0, 64.0).max(4.0);
        let ke: Vec<f32> = ym.iter().zip(&yb).map(|(a, b)| a - b).collect();
        let mut nl = vec![];
        mo_hop(&gop_o(w, h, |y, t| t.iter_mut().zip(&ke[y * w..]).for_each(|(t, k)| *t = [k * k, 0.0]))[0], w / 2, h / 2, RK, &mut nl);
        Chuan { anh, vung, khung, trong, y, ym, yb, ke, nl, u, v, doc, dam }
    }
}

/// Đường kẻ còn hay mất thì xem trên cửa sổ rộng, nên tính theo ô 2x2 điểm (một phần tư độ phân giải ảnh) cho nhanh. Đây là nửa cửa sổ, tính bằng ô.
const RK: usize = 3;

/// Cộng từng ô 2x2 điểm của hàng ngang. `f` tính một hàng điểm.
fn gop_o(w: usize, h: usize, f: impl Fn(usize, &mut [[f32; 2]]) + Sync) -> [Vec<f32>; 2] {
    let (wo, ho) = (w / 2, h / 2);
    let (mut a, mut b) = (vec![0f32; wo * ho], vec![0f32; wo * ho]);
    a.par_chunks_mut(wo).zip(b.par_chunks_mut(wo)).with_min_len(16).enumerate().for_each_init(|| vec![[0f32; 2]; w], |t, (j, (a, b))| {
        for y in 2 * j..2 * j + 2 {
            f(y, t);
            for ((a, b), t) in a.iter_mut().zip(b.iter_mut()).zip(t.chunks_exact(2)) {
                *a += t[0][0] + t[1][0];
                *b += t[0][1] + t[1][1];
            }
        }
    });
    [a, b]
}

/// Quanh mỗi ô, đường kẻ và vân gỗ còn rõ bao nhiêu so với lúc gỗ trống: 1 là còn nguyên, 0 là mất hẳn. Bóng đổ có đậm tới đâu thì vẫn ra 1, vì đường
/// kẻ tối đi cùng một tỉ lệ với gỗ; vật nào che lên thì về 0, kể cả vật cùng màu gỗ.
fn con_ke(ke: &[f32], yb: &[f32], c: &Chuan, w: usize, h: usize) -> Vec<f32> {
    // chỗ sáng tối đổi gấp hơn hẳn đường kẻ (mép vật, mép bóng gắt) thì không nói lên điều gì: bỏ ra khỏi cả hai vế
    let [p, q] = gop_o(w, h, |y, t| {
        let r = y * w..(y + 1) * w;
        for ((((t, ke), ck), yb), cyb) in t.iter_mut().zip(&ke[r.clone()]).zip(&c.ke[r.clone()]).zip(&yb[r.clone()]).zip(&c.yb[r]) {
            let (q, p) = (yb.max(1.0) / cyb.max(6.0) * ck * ck, ke * ck);
            *t = if p > -0.6 * q - 0.5 && p < 1.6 * q + 0.5 { [p, q] } else { [0.0; 2] };
        }
    });
    let (wo, ho) = (w / 2, h / 2);
    let (mut m, mut t) = (vec![], vec![]);
    mo_hop(&p, wo, ho, RK, &mut m);
    mo_hop(&q, wo, ho, RK, &mut t);
    for k in 0..wo * ho {
        let i = k / wo * 2 * w + k % wo * 2;
        m[k] = if c.nl[k] > 12.0 && t[k] > 0.35 * yb[i].max(1.0) / c.yb[i].max(6.0) * c.nl[k] { m[k] / t[k] } else { 1.0 };
    }
    // cả tấm gỗ đều mờ đường kẻ: gỗ vừa bị xê dịch hay ống kính mất nét, dấu hiệu này không tin được
    let chung = giua((0..wo * ho).step_by(3).filter(|k| c.trong[k / wo * 2 * w + k % wo * 2] > 0).map(|k| m[k]), 0.0, 2.0);
    let chia = if chung < 0.6 { 0.0 } else { 1.0 / chung };
    m.iter_mut().for_each(|m| *m = if chia > 0.0 { *m * chia } else { 1.0 });
    m
}

/// Màu lệch khỏi gỗ bao nhiêu (tính theo độ đậm của màu gỗ). (a, b): U, V lúc này trừ U, V của gỗ; (gu, gv): U, V của gỗ; r: sáng bằng
/// mấy phần gỗ. Trong bóng, camera làm màu gỗ đậm thêm tới 15% khi còn nửa sáng: phần đậm thêm cùng hướng màu đó không tính là lệch.
#[inline(always)]
fn lech_mau(a: f32, b: f32, gu: f32, gv: f32, r: f32, dam: f32) -> f32 {
    let l = (gu * gu + gv * gv).sqrt().max(4.0);
    let (p, q) = ((a * gu + b * gv) / l, (a * gv - b * gu) / l);
    let p = if p > 0.0 { (p - 0.6 * (1.0 - r).max(0.0) * dam).max(0.0) } else { p };
    (p * p + q * q).sqrt() / dam
}

/// Cạnh ô khi tính độ sáng chung quanh từng chỗ, và nửa cửa sổ (số ô).
const OL: usize = 4;
const RL: usize = 10;

pub fn dac_trung(a: &AnhYuv, c: &Chuan) -> DacTrung {
    let (w, h) = (c.khung.x1 - c.khung.x0, c.khung.y1 - c.khung.y0);
    let y = nua(a, &c.khung);
    let (mut ym, mut yb) = (vec![], vec![]);
    mo_hop(&y, w, h, 1, &mut ym);
    mo_hop(&ym, w, h, 3, &mut yb);
    let [mut u, mut v] = mau_uv(a, &c.khung);
    let trong = || (0..w * h).step_by(3).filter(|&k| c.trong[k] > 0);
    // đèn đổi màu, đổi sáng làm cả tấm gỗ lệch đi một lượng như nhau
    let (du, dv) = (giua(trong().map(|k| u[k] - c.u[k]), -32.0, 32.0), giua(trong().map(|k| v[k] - c.v[k]), -32.0, 32.0));
    let g0 = giua(trong().map(|k| ym[k].max(0.0) / c.ym[k].max(6.0)), 0.0, 4.0).max(0.05);
    // độ sáng chung quanh từng chỗ: trung bình rộng, chỉ tính những điểm còn giống gỗ. Nó đổi rất chậm nên tính trên lưới ô 4 x 4 là đủ
    let (lw, lh) = (w.div_ceil(OL), h.div_ceil(OL));
    let han = (0.3 * c.dam).powi(2);
    let mut tong = vec![[0f32; 2]; lw * lh];
    tong.par_chunks_mut(lw).with_min_len(4).enumerate().for_each(|(lj, o)| {
        for j in lj * OL..((lj + 1) * OL).min(h) {
            let hang = j * w..(j + 1) * w;
            let (ym, cy, tr) = (&ym[hang.clone()], &c.ym[hang.clone()], &c.trong[hang.clone()]);
            let (u, v, cu, cv) = (&u[hang.clone()], &v[hang.clone()], &c.u[hang.clone()], &c.v[hang]);
            for (li, o) in o.iter_mut().enumerate() {
                for i in li * OL..((li + 1) * OL).min(w) {
                    let s = ym[i].max(0.0) / cy[i].max(6.0);
                    let (a, b) = (u[i] - cu[i] - du, v[i] - cv[i] - dv);
                    let go = tr[i] > 0 && s >= 0.7 * g0 && s < 1.25 * g0 && a * a + b * b < han;
                    o[0] += go as u8 as f32;
                    o[1] += if go { s } else { 0.0 };
                }
            }
        }
    });
    let mut tl = vec![g0; lw * lh];
    {
        // cộng dồn theo hai chiều cho nhanh
        let mut don = vec![[0f64; 2]; (lw + 1) * (lh + 1)];
        for j in 0..lh {
            for i in 0..lw {
                for t in 0..2 {
                    don[(j + 1) * (lw + 1) + i + 1][t] = tong[j * lw + i][t] as f64 + don[j * (lw + 1) + i + 1][t] + don[(j + 1) * (lw + 1) + i][t] - don[j * (lw + 1) + i][t];
                }
            }
        }
        for j in 0..lh {
            for i in 0..lw {
                let (a, b, p, q) = (i.saturating_sub(RL), (i + RL + 1).min(lw), j.saturating_sub(RL), (j + RL + 1).min(lh));
                let s = [0, 1].map(|t| don[q * (lw + 1) + b][t] - don[p * (lw + 1) + b][t] - don[q * (lw + 1) + a][t] + don[p * (lw + 1) + a][t]);
                if s[0] > 0.02 * ((b - a) * (q - p) * OL * OL) as f64 {
                    tl[j * lw + i] = (s[1] / s[0]) as f32;
                }
            }
        }
    }
    let mut sang = vec![0f32; w * h];
    let mut net = vec![0f32; w * h];
    sang.par_chunks_mut(w).zip(net.par_chunks_mut(w)).zip(u.par_chunks_mut(w)).zip(v.par_chunks_mut(w)).with_min_len(8).enumerate().for_each(|(j, (((sang, net), u), v))| {
        let hang = j * w..(j + 1) * w;
        let (y, ym, yb) = (&y[hang.clone()], &ym[hang.clone()], &yb[hang.clone()]);
        let (cy, cym, cyb, cd) = (&c.y[hang.clone()], &c.ym[hang.clone()], &c.yb[hang.clone()], &c.doc[hang.clone()]);
        let (cu, cv) = (&c.u[hang.clone()], &c.v[hang]);
        // độ sáng chung quanh, nội suy giữa các ô
        let tq = |x: usize, n: usize| {
            let t = ((x as f32 + 0.5) / OL as f32 - 0.5).clamp(0.0, (n - 1) as f32);
            (t as usize, (t as usize + 1).min(n - 1), t.fract())
        };
        let (j0, j1, t) = tq(j, lh);
        let cot: Vec<f32> = (0..lw).map(|i| tl[j0 * lw + i] * (1.0 - t) + tl[j1 * lw + i] * t).collect();
        for i in 0..w {
            let (i0, i1, t) = tq(i, lw);
            sang[i] = ym[i].max(0.0) / cym[i].max(6.0) / (cot[i0] * (1.0 - t) + cot[i1] * t);
        }
        for i in 0..w {
            let g = yb[i].max(1.0) / cyb[i].max(6.0);
            let e = y[i] - g * cy[i];
            let du = e.abs() - g * 0.55 * cd[i] - 2.0;
            // sát chân vật bóng đậm nhạt rất gấp nên cũng lệch nét. Ở chỗ đang tối đi thì chỉ tin khi mất một đường kẻ
            let ke = cy[i] < 0.86 * cyb[i] && e > 0.0;
            let toi = ym[i] < 0.92 * g0 * cym[i];
            net[i] = if toi && !ke { 0.0 } else { du.max(0.0) / (g * cyb[i]).max(12.0) };
        }
        for i in 0..w {
            let (a, b) = (u[i] - cu[i] - du, v[i] - cv[i] - dv);
            u[i] = lech_mau(a, b, cu[i], cv[i], sang[i], c.dam);
            v[i] = b / c.dam;
        }
    });
    let mut nm = vec![];
    mo_hop(&net, w, h, 1, &mut nm);
    let ke: Vec<f32> = ym.iter().zip(&yb).map(|(a, b)| a - b).collect();
    let con = con_ke(&ke, &yb, c, w, h);
    DacTrung { mau: u, do_: v, sang, net: nm, ke, con, lech_uv: (du, dv) }
}

/// Mặt nạ thô ở nửa độ phân giải: (vật, chắc chắn là vật).
///
/// Vật cao từ khoảng 4 ô trở lên thò khỏi mép xa của tấm gỗ, mà ở đó không có mặt gỗ để so. `cao` nhận mặt nạ tìm được trong vùng gỗ, trả về
/// độ cao của từng điểm theo mạng đo độ sâu (âm: thứ đó không đứng trên tấm gỗ); nhờ vậy nối tiếp được phần thò ra ngoài.
pub fn tho(d: &DacTrung, c: &Chuan, n: &Nguong, cao: impl FnOnce(&[u8]) -> Option<Vec<f32>>) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let kh = &c.khung;
    let (w, h) = (kh.x1 - kh.x0, kh.y1 - kh.y0);
    let (mut chac, mut hoi, mut go) = (vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h]);
    let mut toi = vec![0u8; w * h];
    chac.par_chunks_mut(w).zip(hoi.par_chunks_mut(w)).zip(go.par_chunks_mut(w)).zip(toi.par_chunks_mut(w)).with_min_len(16).enumerate().for_each(|(j, (((chac, hoi), go), toi))| {
        let hang = j * w..(j + 1) * w;
        let (mau, do_, sang, net, trong) = (&d.mau[hang.clone()], &d.do_[hang.clone()], &d.sang[hang.clone()], &d.net[hang.clone()], &c.trong[hang]);
        for i in 0..w {
            let (m, r, s, t) = (mau[i], do_[i], sang[i], net[i]);
            let a = (m > n.mau) | (r > n.do_) | (s > n.sang) | (t > n.net);
            // quanh chỗ chắc chắn thì hạ ngưỡng. Vừa tối đi vừa chỉ hơi lệch màu là bóng, không lấy
            let b = (m > 0.36) | ((m > 0.2) & (s > 0.87)) | (r > 0.17) | (s > 1.14) | (t > 0.6 * n.net);
            chac[i] = (a | (s < n.toi)) as u8 & trong[i];
            hoi[i] = (b | (s < n.toi + 0.08)) as u8 & trong[i];
            toi[i] = (!b & (s < n.toi + 0.08)) as u8 & trong[i];
            // chắc chắn là mặt gỗ, có thể đang bị bóng che
            go[i] = ((m < 0.25) & (r < 0.12) & (s > n.toi + 0.08) & (s < 1.12) & (t < 0.4 * n.net)) as u8;
        }
    });
    bo_bong_dam(&toi, d, c, &mut chac, &mut hoi, &mut go);
    let mut chac = mo(&chac, w, h, 1);
    let quanh = no(&chac, w, h, 12, 10);
    let mut m: Vec<u8> = chac.iter().zip(&quanh).zip(&hoi).map(|((a, b), c)| a | (b & c)).collect();
    // lấp khe hẹp, trừ khe nhìn thấy rõ mặt gỗ: đó là kẽ giữa hai vật đứng gần nhau
    let day = dong(&m, w, h, 2, 2);
    m.iter_mut().zip(day).zip(&go).for_each(|((m, d), g)| *m |= d & !g & 1);
    let mat = them_mat_ke(d, c, n, &mut m, &mut chac);
    // từ đây trở đi có thể có phần thò ra ngoài khung
    let (fw, fh) = (c.anh.w / 2, c.anh.h / 2);
    let trai = |a: &[u8]| {
        let mut r = vec![0u8; fw * fh];
        a.chunks_exact(w).enumerate().for_each(|(j, d)| r[(kh.y0 + j) * fw + kh.x0..][..w].copy_from_slice(d));
        r
    };
    let mat = if mat.is_empty() { mat } else { trai(&mat) };
    let day = trai(&m);
    let Some(z) = cao(&day) else {
        let m = don_vun(m, &chac, w, h);
        return (trai(&m.iter().zip(&c.trong).map(|(a, b)| a & b).collect::<Vec<_>>()), trai(&chac), mat);
    };
    let (mut m, mut vung, chac) = (day, c.vung.clone(), trai(&chac));
    for k in 0..fw * fh {
        if vung[k] == 0 && z[k] > CAO_NGOAI {
            (m[k], vung[k]) = (1, 1);
        }
    }
    let m = don_vun(m, &chac, fw, fh);
    (m.iter().zip(&vung).map(|(a, b)| a & b).collect(), chac, mat)
}

/// Mảng rất tối mà vẫn đúng màu gỗ (`toi`): bóng đậm dưới đèn gắt, hay vật nâu sẫm? Trong bóng thì đường kẻ lưới còn nguyên chỗ, dưới vật thì mất.
fn bo_bong_dam(toi: &[u8], d: &DacTrung, c: &Chuan, chac: &mut [u8], hoi: &mut [u8], go: &mut [u8]) {
    if toi.iter().map(|v| *v as usize).sum::<usize>() < 80 {
        return;
    }
    let (w, h) = (c.khung.x1 - c.khung.x0, c.khung.y1 - c.khung.y0);
    let (nh, vg) = danh_so(toi, w, h, true);
    // sát mép bóng thì sáng tối đổi gấp, lấn át đường kẻ: chỉ xét phần bên trong
    let trong = co(toi, w, h, 3, 3);
    let mut t = vec![[0f32; 4]; vg.len() + 1];
    for k in (0..w * h).filter(|&k| trong[k] > 0) {
        let (a, b, o) = (d.ke[k], c.ke[k], &mut t[nh[k] as usize]);
        *o = [o[0] + a * b, o[1] + a * a, o[2] + b * b, o[3] + 1.0];
    }
    let bong: Vec<bool> = t.iter().map(|t| t[3] >= 40.0 && t[2] > 4.0 * t[3] && t[0] > 0.5 * (t[1] * t[2]).sqrt()).collect();
    for k in (0..w * h).filter(|&k| toi[k] > 0 && bong[nh[k] as usize]) {
        (chac[k], hoi[k], go[k]) = (0, 0, 1);
    }
}

/// Vật trơn cùng màu gỗ (hộp các-tông, khối gỗ) thì màu và độ sáng đều không thấy, chỉ thấy đường kẻ biến mất. Dấu hiệu này tính trên cửa sổ to nên mép
/// không sắc bằng: sát cạnh vật đã thấy thì phải mất hẳn mới tính (cửa sổ nằm ngoài một mép thẳng không bao giờ thấy mất quá nửa).
/// Trả về những chỗ thêm vào, rỗng nếu không có.
fn them_mat_ke(d: &DacTrung, c: &Chuan, n: &Nguong, m: &mut [u8], chac: &mut [u8]) -> Vec<u8> {
    let w = c.khung.x1 - c.khung.x0;
    let wo = w / 2;
    let ho = d.con.len() / wo;
    let co_o = |a: &[u8], k: usize| {
        let i = k / wo * 2 * w + k % wo * 2;
        a[i] | a[i + 1] | a[i + w] | a[i + w + 1]
    };
    let mut mat: Vec<u8> = d.con.iter().map(|k| (*k < n.con) as u8).collect();
    let mut hat = vec![0u8; wo * ho];
    let mut dem = 0;
    for (k, (mat, hat)) in mat.iter_mut().zip(hat.iter_mut()).enumerate().filter(|(_, (mat, _))| **mat > 0) {
        *mat = co_o(&c.trong, k);
        *hat = *mat & !co_o(m, k) & 1;
        dem += *hat as usize;
    }
    if dem < 9 {
        return vec![];
    }
    let mut da_co = vec![0u8; wo * ho];
    da_co.par_chunks_mut(wo).with_min_len(16).enumerate().for_each(|(j, r)| (0..wo).for_each(|i| r[i] = co_o(m, j * wo + i)));
    let gan = no(&da_co, wo, ho, RK + 1, RK + 1);
    hat.iter_mut().zip(&gan).zip(&d.con).for_each(|((o, g), k)| *o &= (*g == 0 || *k < 0.6 * n.con) as u8);
    let hat = mo(&hat, wo, ho, 1);
    let quanh = no(&hat, wo, ho, RK + 1, RK + 1);
    let mut them = vec![0u8; m.len()];
    for k in (0..wo * ho).filter(|&k| quanh[k] & mat[k] > 0) {
        let i = k / wo * 2 * w + k % wo * 2;
        for i in [i, i + 1, i + w, i + w + 1] {
            them[i] = c.trong[i] & !m[i] & 1;
            m[i] |= them[i];
            chac[i] |= hat[k] & (d.con[k] < 0.5 * n.con) as u8 & c.trong[i];
        }
    }
    them
}

/// Bỏ gai và mảnh vụn, chỉ giữ vùng có đủ điểm chắc chắn, lấp lỗ nhỏ.
fn don_vun(m: Vec<u8>, chac: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut m = mo(&m, w, h, 1);
    let (nh, vg) = danh_so(&m, w, h, true);
    let mut dem = vec![0u32; vg.len() + 1];
    nh.iter().zip(chac).for_each(|(s, c)| dem[*s as usize] += *c as u32);
    m.iter_mut().zip(&nh).for_each(|(m, s)| *m = (*s > 0 && dem[*s as usize] >= 5) as u8);
    // lỗ to mới là lỗ thật (cuộn băng dính)
    let (nh, vg) = danh_so(&dao(&m), w, h, false);
    m.iter_mut().zip(&nh).for_each(|(m, s)| {
        if *s > 0 && vg[*s as usize - 1].n < 40 {
            *m = 1;
        }
    });
    m
}

/// Ngoài vùng gỗ: cao hơn mặt gỗ chừng này (ô) mới tính là phần thò ra của vật.
const CAO_NGOAI: f32 = 0.4;

/// Đọc mặt nạ nửa độ phân giải tại pixel (u, v) của ảnh đủ nét.
#[inline]
pub fn tai_nua(m: &[u8], w: usize, h: usize, u: f64, v: f64) -> bool {
    let (i, j) = ((u * 0.5 + 0.25) as isize, (v * 0.5 + 0.25) as isize);
    i >= 0 && j >= 0 && i < w as isize && j < h as isize && m[j as usize * w + i as usize] > 0
}

/// Đọc ảnh u8 tại toạ độ lẻ.
#[inline]
fn doc(a: &[u8], w: usize, h: usize, x: f32, y: f32, buoc: usize, lop: usize) -> f32 {
    let (x, y) = (x.clamp(0.0, w as f32 - 1.001), y.clamp(0.0, h as f32 - 1.001));
    let (i, j) = (x as usize, y as usize);
    let (p, q) = (x - i as f32, y - j as f32);
    let f = |i: usize, j: usize| a[(j * w + i) * buoc + lop] as f32;
    (f(i, j) * (1.0 - p) + f(i + 1, j) * p) * (1.0 - q) + (f(i, j + 1) * (1.0 - p) + f(i + 1, j + 1) * p) * q
}

/// Kéo đường viền thô về đúng mép vật. Dọc mỗi pháp tuyến, chọn chỗ ảnh đổi mạnh nhất mà ảnh mặt gỗ không giải thích được, sao cho phía trong
/// toàn điểm giống vật, phía ngoài toàn điểm giống gỗ hay bóng; các điểm kề nhau không được nhảy khác nhau quá. Lời giải tốt nhất cho cả
/// vòng tìm bằng quy hoạch động. mat: chỗ nhận ra vật nhờ mất đường kẻ (rỗng nếu không có), ở đó màu vật giống màu gỗ. m: mặt nạ thô; ngoài vùng gỗ không có ảnh chuẩn để so nên chỉ dựa vào nó và chỗ ảnh đổi mạnh.
pub fn keo_mep(a: &AnhYuv, c: &Chuan, lech_uv: (f32, f32), m: &[u8], mat: &[u8], vien: &[(f64, f64)], lo: bool) -> Vec<(f64, f64)> {
    // chia đều đường viền, cách nhau khoảng 1,5 pixel
    let n0 = vien.len();
    let mut dai = vec![0.0; n0 + 1];
    for i in 0..n0 {
        let (p, q) = (vien[i], vien[(i + 1) % n0]);
        dai[i + 1] = dai[i] + (q.0 - p.0).hypot(q.1 - p.1);
    }
    let n = ((dai[n0] / 1.5) as usize).clamp(12, 1200);
    let mut p: Vec<(f64, f64)> = Vec::with_capacity(n);
    let mut k = 0;
    for i in 0..n {
        let s = dai[n0] * i as f64 / n as f64;
        while dai[k + 1] < s {
            k += 1;
        }
        let t = (s - dai[k]) / (dai[k + 1] - dai[k]).max(1e-9);
        let (a, b) = (vien[k], vien[(k + 1) % n0]);
        p.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
    }
    // làm trơn bậc thang của lưới pixel
    let r = (n / 24).clamp(1, 2);
    let tron = |p: &[(f64, f64)], r: usize| -> Vec<(f64, f64)> {
        (0..n).map(|i| {
            let (mut x, mut y, mut t) = (0.0, 0.0, 0.0);
            for k in 0..=2 * r {
                let w = (r + 1 - k.abs_diff(r)) as f64;
                let q = p[(i + n + k - r) % n];
                x += w * q.0;
                y += w * q.1;
                t += w;
            }
            (x / t, y / t)
        }).collect()
    };
    let p = tron(&p, r);
    // pháp tuyến hướng ra ngoài vật
    let dt: f64 = (0..n).map(|i| p[i].0 * p[(i + 1) % n].1 - p[(i + 1) % n].0 * p[i].1).sum();
    let dau = if (dt > 0.0) != lo { 1.0 } else { -1.0 };
    const R: usize = 13; // số chỗ đứng thử mỗi bên
    const B: f32 = 0.5; // cách nhau nửa pixel
    const M: usize = 2 * R + 1;
    let (hw, hh) = (a.w / 2, a.h / 2);
    let mut ngoai = vec![false; n];
    let (e, mut giong): (Vec<[f32; M]>, Vec<[f32; M]>) = ngoai.iter_mut().enumerate()
        .map(|(i, ngoai)| {
            let (a0, b0) = (p[(i + n - 2) % n], p[(i + 2) % n]);
            let l = (b0.0 - a0.0).hypot(b0.1 - a0.1).max(1e-6);
            let (nx, ny) = ((dau * (b0.1 - a0.1) / l) as f32, (-dau * (b0.0 - a0.0) / l) as f32);
            let (px, py) = (p[i].0 as f32, p[i].1 as f32);
            // lát cắt: ảnh lúc này và ảnh mặt gỗ, thò thêm mỗi bên 2 nấc để lấy đạo hàm
            let mut f = [[0f32; 3]; M + 4];
            let mut g = [[0f32; 3]; M + 4];
            // 0: trong vùng gỗ; 1, -1: ngoài vùng gỗ, mặt nạ thô bảo là vật hay không
            let mut ng = [0f32; M + 4];
            // vật cùng màu gỗ: so màu không phân được trong ngoài, dựa vào mặt nạ thô
            let mut th = [0f32; M + 4];
            let mut giong_go = false;
            for k in 0..M + 4 {
                let t = (k as f32 - (R + 2) as f32) * B;
                let (x, y) = (px + t * nx, py + t * ny);
                let (hx, hy) = (x * 0.5 - 0.25, y * 0.5 - 0.25);
                f[k] = [doc(&a.y, a.w, a.h, x, y, 1, 0) - 16.0, doc(&a.uv, a.w / 2, a.h / 2, hx, hy, 2, 0) - 128.0, doc(&a.uv, a.w / 2, a.h / 2, hx, hy, 2, 1) - 128.0];
                let b = &c.anh;
                g[k] = [doc(&b.y, b.w, b.h, x, y, 1, 0) - 16.0, doc(&b.uv, b.w / 2, b.h / 2, hx, hy, 2, 0) - 128.0, doc(&b.uv, b.w / 2, b.h / 2, hx, hy, 2, 1) - 128.0];
                let q = (hy.round().clamp(0.0, hh as f32 - 1.0) as usize) * hw + hx.round().clamp(0.0, hw as f32 - 1.0) as usize;
                th[k] = if m[q] > 0 { 1.0 } else { -1.0 };
                if c.vung[q] == 0 {
                    ng[k] = th[k];
                }
                giong_go |= !mat.is_empty() && (R - 6..R + 2).contains(&k) && mat[q] > 0;
            }
            *ngoai = ng[R + 2] != 0.0;
            // độ sáng của gỗ ngay phía ngoài
            let s = f[M..M + 4].iter().map(|v| v[0]).sum::<f32>() / g[M..M + 4].iter().map(|v| v[0]).sum::<f32>().max(8.0);
            let s = if ng[M] != 0.0 { 1.0 } else { s.clamp(0.25, 2.0) };
            let doi = std::array::from_fn(|k| {
                let sg = if ng[k] != 0.0 || ng[k + 4] != 0.0 { 0.0 } else { s };
                let d = |c: usize, h: f32| ((f[k + 4][c] - f[k][c]) - sg * (g[k + 4][c] - g[k][c])).abs() * h;
                (d(0, 1.0) + d(1, 2.0) + d(2, 2.0)).min(90.0)
            });
            // giống vật (+1) hay giống gỗ, bóng (-1): lệch màu, hoặc sáng hơn gỗ ngay bên ngoài (bóng thì không thể sáng hơn)
            let gv = std::array::from_fn(|k| {
                if ng[k + 2] != 0.0 {
                    return 0.5 * ng[k + 2];
                }
                let (f, g) = (&f[k + 2], &g[k + 2]);
                let r = f[0].max(1.0) / (s * g[0]).max(8.0);
                let m = lech_mau(f[1] - g[1] - lech_uv.0, f[2] - g[2] - lech_uv.1, g[1], g[2], r, c.dam);
                let v = ((m - 0.26) / 0.12).max((r - 1.14) / 0.08).max((0.36 - r) / 0.08);
                if giong_go { v.clamp(0.5 * th[k + 2], 1.0) } else { v.clamp(-1.0, 1.0) }
            });
            (doi, gv)
        })
        .unzip();
    // cộng dồn phần giống vật ở phía trong trừ phía ngoài
    for g in giong.iter_mut() {
        let tong: f32 = g.iter().sum();
        let mut s = 0.0;
        for v in g.iter_mut() {
            s += *v;
            *v = 2.0 * s - tong - *v;
        }
    }
    // phần thưởng: độ đổi (đã chia cho mức mạnh nhất quanh đó) cộng bằng chứng vùng, trừ tiền xa chỗ thô
    let manh: Vec<f32> = e.iter().map(|v| v.iter().copied().fold(0.0, f32::max)).collect();
    let mut diem = vec![[0f32; M]; n];
    for i in 0..n {
        let m = (0..9).map(|k| manh[(i + n + k - 4) % n]).fold(12.0, f32::max);
        for k in 0..M {
            let x = (k as f32 - R as f32) * B;
            diem[i][k] = e[i][k] / m + 0.05 * giong[i][k] - if ngoai[i] { 0.015 } else { 0.004 } * x * x;
        }
    }
    // quy hoạch động trên vòng kín: chạy hai vòng rồi lấy vòng sau
    let phat = [0.0f32, 0.10, 0.45];
    let mut tot = diem[0];
    let mut vet: Vec<[u8; M]> = Vec::with_capacity(2 * n);
    vet.push([0; M]);
    for i in 1..2 * n {
        let mut moi = [0f32; M];
        let mut v = [0u8; M];
        for k in 0..M {
            let mut b = (f32::MIN, 0);
            for q in k.saturating_sub(2)..(k + 3).min(M) {
                let t = tot[q] - phat[q.abs_diff(k)];
                if t > b.0 {
                    b = (t, q);
                }
            }
            moi[k] = b.0 + diem[i % n][k];
            v[k] = b.1 as u8;
        }
        tot = moi;
        vet.push(v);
    }
    let mut k = (0..M).max_by(|&a, &b| tot[a].total_cmp(&tot[b])).unwrap();
    let mut chon = vec![0usize; n];
    for i in (n / 2..2 * n).rev() {
        if i >= n / 2 && i < n / 2 + n {
            chon[i % n] = k;
        }
        k = vet[i][k] as usize;
    }
    // tinh chỉnh tới phần lẻ bằng parabol qua ba điểm
    let q: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let k = chon[i];
            let mut t = k as f32;
            if k > 0 && k + 1 < M {
                let (a, b, c) = (e[i][k - 1], e[i][k], e[i][k + 1]);
                let d = a - 2.0 * b + c;
                if d < -1e-3 {
                    t += (0.5 * (a - c) / d).clamp(-0.5, 0.5);
                }
            }
            let t = ((t - R as f32) * B) as f64;
            let (a0, b0) = (p[(i + n - 2) % n], p[(i + 2) % n]);
            let l = (b0.0 - a0.0).hypot(b0.1 - a0.1).max(1e-6);
            (p[i].0 + t * dau * (b0.1 - a0.1) / l, p[i].1 - t * dau * (b0.0 - a0.0) / l)
        })
        .collect();
    tron(&q, 1)
}

/// Tìm mọi vật trên mặt gỗ. nho_nhat: số pixel nửa độ phân giải ít nhất của một vật. cao: xem `tho`; không có độ sâu thì trả về None.
pub fn tim(a: &AnhYuv, c: &Chuan, n: &Nguong, nho_nhat: usize, cao: impl FnOnce(&[u8]) -> Option<Vec<f32>>) -> (Vec<Manh>, DacTrung) {
    let d = dac_trung(a, c);
    let (m, _, mat) = tho(&d, c, n, cao);
    let (w, h) = (c.anh.w / 2, c.anh.h / 2);
    let (nh, vg) = danh_so(&m, w, h, true);
    let trong_go = co(&c.vung, w, h, 1, 1);
    let ds: Vec<Manh> = vg
        .par_iter()
        .enumerate()
        .filter(|(_, v)| v.n >= nho_nhat)
        .map(|(i, v)| {
            let s = i as u32 + 1;
            let la = |x: i32, y: i32| x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && nh[y as usize * w + x as usize] == s;
            let x0 = (0..w).find(|&x| la(x as i32, v.y0 as i32)).unwrap() as i32;
            let len = |p: Vec<(i32, i32)>| -> Vec<(f64, f64)> { p.into_iter().map(|(x, y)| (2.0 * x as f64 + 0.5, 2.0 * y as f64 + 0.5)).collect() };
            let ngoai = vien(la, x0, v.y0 as i32);
            // chạm mép vùng gỗ bao nhiêu điểm
            let cham = ngoai.iter().filter(|p| c.vung[p.1 as usize * w + p.0 as usize] > 0 && trong_go[p.1 as usize * w + p.0 as usize] == 0).count();
            let mut vs = vec![if ngoai.len() >= 6 { keo_mep(a, c, d.lech_uv, &m, &mat, &len(ngoai.clone()), false) } else { len(ngoai.clone()) }];
            // các lỗ bên trong
            let (bw, bh) = (v.x1 - v.x0 + 2, v.y1 - v.y0 + 2);
            let khong: Vec<u8> = (0..bw * bh).map(|k| !la((v.x0 + k % bw) as i32 - 1, (v.y0 + k / bw) as i32 - 1) as u8).collect();
            let (ln, lv) = danh_so(&khong, bw, bh, false);
            for (j, l) in lv.iter().enumerate() {
                if l.x0 == 0 || l.y0 == 0 || l.x1 == bw || l.y1 == bh || l.n < 30 {
                    continue;
                }
                let t = j as u32 + 1;
                let la = |x: i32, y: i32| x >= 0 && y >= 0 && x < bw as i32 && y < bh as i32 && ln[y as usize * bw + x as usize] == t;
                let x0 = (0..bw).find(|&x| la(x as i32, l.y0 as i32)).unwrap() as i32;
                let p: Vec<_> = vien(la, x0, l.y0 as i32).into_iter().map(|(x, y)| (x + v.x0 as i32 - 1, y + v.y0 as i32 - 1)).collect();
                if p.len() >= 8 {
                    vs.push(keo_mep(a, c, d.lech_uv, &m, &mat, &len(p), true));
                }
            }
            let mut da = 0;
            for y in v.y0..v.y1 {
                for x in v.x0..v.x1 {
                    let k = y * w + x;
                    if nh[k] == s && (c.khung.x0..c.khung.x1).contains(&x) && (c.khung.y0..c.khung.y1).contains(&y) {
                        let k = (y - c.khung.y0) * (c.khung.x1 - c.khung.x0) + x - c.khung.x0;
                        da += d.la_da(k) as usize;
                    }
                }
            }
            Manh { vien: vs, khung: *v, cham_mep: cham > 4.max(ngoai.len() / 25), da: da as f32 / v.n as f32 }
        })
        .collect();
    (ds, d)
}
