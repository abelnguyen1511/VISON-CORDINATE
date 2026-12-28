//! Nhìn tờ giấy trắng: chấm điểm từng pixel xem đó là vật hay là giấy, kể cả giấy nằm trong bóng đổ. Hai camera soi lẫn nhau.
//!
//! Vật xám đặt trên giấy trắng và bóng đổ của nó cùng một màu, nhìn từ một phía thì khó phân. Nhưng bóng nằm trên mặt giấy: cùng một chỗ trên giấy thì
//! hai camera thấy tối như nhau (đo trên ảnh thật: lệch chừng 1%). Vật nhô cao thì mỗi camera thấy nó che một chỗ khác.
//!
//! Điểm là log của tỉ số hai xác suất: dương thì giống vật hơn, âm thì giống giấy hơn. Mỗi dấu hiệu góp một phần, cộng lại là xong.
use crate::anh::{danh_so, mo_hop, no, to_da_giac, Vung};
use crate::canh::O;
use crate::hinh_hoc::{nghich_dao, nhan, M3};
use crate::tach::{giua, mau_uv, nua, quanh_hang, sang_quanh, AnhYuv, Chuan, OL};
use rayon::prelude::*;

/// Vật thì sáng tối thế nào cũng được: mật độ như nhau từ đen tới sáng gấp rưỡi giấy.
const VAT: f32 = 0.67;
/// Hai camera thấy cùng một chỗ giấy thì độ sáng lệch nhau chừng này là cùng (tỉ lệ), màu chừng này nấc.
const LECH_SANG: f32 = 0.025;
const LECH_MAU: f32 = 1.5;

/// e^x gần đúng, sai dưới 0,1%. Không rẽ nhánh để trình dịch gom được bốn số một lệnh.
#[inline(always)]
fn mu(x: f32) -> f32 {
    let t = x.clamp(-60.0, 60.0) * std::f32::consts::LOG2_E;
    let i = t.floor();
    let f = t - i;
    f32::from_bits(((i as i32 + 127) << 23) as u32) * (0.999_893 + f * (0.696_475_4 + f * (0.224_411_6 + f * 0.079_204_34)))
}

/// Log tự nhiên gần đúng của số dương, sai chừng 0,005.
#[inline(always)]
fn lo(x: f32) -> f32 {
    let b = x.to_bits() as i32;
    let m = f32::from_bits((b & 0x007f_ffff | 0x3f80_0000) as u32);
    (((b >> 23) - 127) as f32 + (-0.344_845 * m + 2.024_658) * m - 1.674_873) * std::f32::consts::LN_2
}

/// Mật độ xác suất của độ sáng s (so với giấy quanh đó) khi chỗ đó là giấy: phần lớn đúng bằng 1, còn lại nằm trong bóng, bóng nhạt thường gặp hơn bóng đậm nhiều.
#[inline(always)]
fn giay(s: f32) -> f32 {
    let d = (s - 1.0) * (1.0 / 0.022);
    let t = ((s - 0.2) * 1.25).clamp(0.0, 1.0);
    0.6 * 18.13 * mu(-0.5 * d * d) + if s < 1.02 { 1.4 * t * t * (0.8 + 0.2 * t) } else { 0.0 } + 2e-3
}

/// Một ảnh đã so với giấy trống. Mọi lớp ở nửa độ phân giải, trong khung chữ nhật bao tờ giấy (`Chuan::khung`).
#[derive(Default)]
pub struct SoGiay {
    pub khung: Vung,
    /// Sáng bằng mấy phần giấy trống (cả tờ là 1), và U, V lệch khỏi giấy mấy nấc
    pub r: Vec<f32>,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    /// Điểm nếu chỉ nhìn từ camera này
    pub l: Vec<f32>,
    /// Để camera kia đọc cho nhanh: r nhỏ nhất và lớn nhất trong 3 x 3 điểm, u, v, xác suất là vật, mật độ `giay`, có nằm trên giấy không
    goi: Vec<[f32; 8]>,
}

/// Điểm của nét: đường kẻ còn đúng chỗ thì là giấy; mất đường kẻ, hay có nét lạ, thì là vật. Trơn mà không có đường kẻ nào thì hơi nghiêng về giấy.
#[inline(never)]
fn hang_net([y, yb, tren, duoi]: [&[f32]; 4], [cy, cyb, cd]: [&[f32]; 3], ra: &mut [f32]) {
    let n = ra.len();
    let (y, tren, duoi, cy, cyb, cd) = (&y[..n], &tren[..n], &duoi[..n], &cy[..n], &cyb[..n], &cd[..n]);
    let (m, a, b) = (&yb[..n], &yb[..n - 2], &yb[2..n]);
    let mut dx = [0f32; 2048];
    dx[1..n - 1].iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = b - a);
    let dx = &dx[..n];
    for i in 0..n {
        let g = m[i].max(1.0) / cyb[i].max(6.0);
        let (hy, hn) = (y[i] - m[i], cy[i] - cyb[i]);
        let e = hy - g * hn;
        // sai số: nhiễu, ảnh lệch nhau một phần pixel, và mép vật hay mép bóng ngay cạnh kéo lệch trung bình quanh đó
        let dy = duoi[i] - tren[i];
        let (a, b, c) = (0.35 * g * cd[i], 0.012 * m[i], 0.12 * m[i]);
        let sp = 1.44 + a * a + b * b + 0.56 * (dx[i] * dx[i] + dy * dy);
        let so = sp + c * c;
        // phần lớn vật có mặt trơn, số còn lại có hoa văn
        let vat = 0.7 * mu(-0.5 * hy * hy / sp) + 0.3 * (sp / so).sqrt() * mu(-0.5 * hy * hy / so) + 5e-5;
        ra[i] = lo(vat / (mu(-0.5 * e * e / sp) + 5e-5)).clamp(-4.0, 6.0);
    }
}

/// Điểm của độ sáng và màu; ghi luôn độ sáng so với cả tờ.
#[inline(never)]
fn hang_mau([ym, cym, quanh]: [&[f32]; 3], [u, v]: [&[f32]; 2], g0: f32, ra: &mut [f32], r: &mut [f32], pg: &mut [f32]) {
    let n = ra.len();
    let (ym, cym, quanh, u, v, r, pg) = (&ym[..n], &cym[..n], &quanh[..n], &u[..n], &v[..n], &mut r[..n], &mut pg[..n]);
    for i in 0..n {
        let t = ym[i].max(0.0) / cym[i].max(6.0);
        let s = t / quanh[i];
        r[i] = t * g0;
        pg[i] = giay(s);
        // trong bóng thì màu cũng ngả đi chút ít. Đã tối thì vật xám hay bóng đều không có màu: đúng màu giấy cũng không nói lên gì
        let toi = (1.0 - s).clamp(0.0, 1.0);
        let k = 1.0 + 4.0 * toi;
        ra[i] = lo(VAT / pg[i]) + (0.5 * (u[i] * u[i] + v[i] * v[i]) / (k * k) - 2.0).clamp((3.0 * toi - 0.5).min(-0.05), 5.0);
    }
}

/// Nhỏ nhất, lớn nhất trong 3 x 3 điểm.
fn hai_dau(a: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut ngang = vec![[0f32; 2]; w * h];
    ngang.par_chunks_mut(w).with_min_len(16).zip(a.par_chunks(w)).for_each(|(o, a)| {
        for i in 0..w {
            let (p, q, r) = (a[i.max(1) - 1], a[i], a[(i + 1).min(w - 1)]);
            o[i] = [p.min(q).min(r), p.max(q).max(r)];
        }
    });
    let (mut x, mut y) = (vec![0f32; w * h], vec![0f32; w * h]);
    x.par_chunks_mut(w).zip(y.par_chunks_mut(w)).with_min_len(16).enumerate().for_each(|(j, (x, y))| {
        let h = |j: usize| &ngang[j * w..][..w];
        let (p, q, r) = (h(j.max(1) - 1), h(j), h((j + 1).min(h_cuoi(ngang.len(), w))));
        for i in 0..w {
            x[i] = p[i][0].min(q[i][0]).min(r[i][0]);
            y[i] = p[i][1].max(q[i][1]).max(r[i][1]);
        }
    });
    (x, y)
}

fn h_cuoi(n: usize, w: usize) -> usize {
    n / w - 1
}

impl SoGiay {
    pub fn moi(a: &AnhYuv, c: &Chuan) -> SoGiay {
        SoGiay::theo(a, c, &[])
    }

    /// giay: những pixel của ảnh chắc chắn đang là giấy trống, để biết giấy lúc này sáng bao nhiêu. Ít quá thì đành lấy theo cả tờ, và khi đó vật mà che quá
    /// nửa tờ giấy là lấy nhầm độ sáng của vật.
    pub fn theo(a: &AnhYuv, c: &Chuan, giay: &[(f32, f32)]) -> SoGiay {
        let k = &c.khung;
        let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
        let y = nua(a, k);
        let (mut ym, mut yb) = (vec![], vec![]);
        mo_hop(&y, w, h, 1, &mut ym);
        mo_hop(&ym, w, h, 3, &mut yb);
        let [mut u, mut v] = mau_uv(a, k);
        let mut cho: Vec<usize> = giay.iter().map(|p| ((p.0 / 2.0) as usize, (p.1 / 2.0) as usize)).filter(|p| (k.x0..k.x1).contains(&p.0) && (k.y0..k.y1).contains(&p.1)).map(|p| (p.1 - k.y0) * w + p.0 - k.x0).filter(|&k| c.trong[k] > 0).collect();
        if cho.len() < 400 {
            cho = (0..w * h).step_by(7).filter(|&k| c.trong[k] > 0).collect();
        }
        let thua = || cho.iter().copied();
        // đèn đổi màu, đổi sáng làm cả tờ giấy lệch đi một lượng như nhau
        let (du, dv) = (giua(thua().map(|k| u[k] - c.u[k]), -32.0, 32.0), giua(thua().map(|k| v[k] - c.v[k]), -32.0, 32.0));
        let g0 = giua(thua().map(|k| ym[k].max(0.0) / c.ym[k].max(6.0)), 0.0, 4.0).max(0.05);
        for (a, (b, d)) in [(&mut u, (&c.u, du)), (&mut v, (&c.v, dv))] {
            a.par_chunks_mut(w).with_min_len(32).zip(b.par_chunks(w)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a -= b + d));
        }
        // độ sáng của giấy quanh từng chỗ
        let (lo_, hi) = (0.88 * g0, 1.12 * g0);
        let tl = sang_quanh(w, h, g0, |j, dem, tg| {
            let r = j * w..(j + 1) * w;
            for (((d, t), ((ym, cy), tr)), (u, v)) in dem.iter_mut().zip(tg).zip(ym[r.clone()].iter().zip(&c.ym[r.clone()]).zip(&c.trong[r.clone()])).zip(u[r.clone()].iter().zip(&v[r])) {
                let s = ym.max(0.0) / cy.max(6.0);
                let la = (*tr > 0) & (s > lo_) & (s < hi) & (u * u + v * v < 16.0);
                *d += if la { 1.0 } else { 0.0 };
                *t += if la { s } else { 0.0 };
            }
        });
        let (mut l, mut r, mut pg, mut net) = (vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h]);
        l.par_chunks_mut(w).zip(r.par_chunks_mut(w)).zip(pg.par_chunks_mut(w)).zip(net.par_chunks_mut(w)).with_min_len(12).enumerate().for_each_init(|| (vec![], vec![0f32; w + 2 * OL]), |(cot, quanh), (j, (((l, r), pg), net))| {
            quanh_hang(&tl, w, h, j, cot, quanh);
            let k = j * w..(j + 1) * w;
            let hang = |j: usize| &yb[j * w..][..w];
            hang_net([&y[k.clone()], hang(j), hang(j.max(1) - 1), hang((j + 1).min(h - 1))], [&c.y[k.clone()], &c.yb[k.clone()], &c.doc[k.clone()]], net);
            hang_mau([&ym[k.clone()], &c.ym[k.clone()], quanh], [&u[k.clone()], &v[k]], 1.0 / g0, l, r, pg);
        });
        let mut nm = vec![];
        mo_hop(&net, w, h, 1, &mut nm);
        l.par_chunks_mut(w).with_min_len(32).zip(nm.par_chunks(w)).zip(c.trong.par_chunks(w)).for_each(|((l, n), t)| {
            l.iter_mut().zip(n).zip(t).for_each(|((l, n), t)| *l = if *t > 0 { *l + n } else { -3.0 });
        });
        let mut lm = vec![];
        mo_hop(&l, w, h, 1, &mut lm);
        let (nho, to) = hai_dau(&r, w, h);
        let mut goi = vec![[0f32; 8]; w * h];
        goi.par_chunks_mut(w).with_min_len(16).enumerate().for_each(|(j, o)| {
            for (i, o) in o.iter_mut().enumerate() {
                let k = j * w + i;
                let pi = 1.0 / (1.0 + mu(0.5 - lm[k].clamp(-8.0, 8.0)));
                *o = [nho[k], to[k], u[k], v[k], pi.clamp(0.01, 0.99), pg[k], (c.trong[k] > 0) as u8 as f32, 0.0];
            }
        });
        SoGiay { khung: *k, r, u, v, l, goi }
    }

    /// Đỏ như da tay (vật đỏ cũng vậy).
    pub fn la_da(&self, k: usize) -> bool {
        self.v[k] > 6.3 && self.u[k].hypot(self.v[k]) < 45.0
    }

    /// Đọc `goi` tại toạ độ lẻ. Trả về None nếu quanh đó không phải giấy.
    #[inline]
    fn tai(&self, x: f32, y: f32) -> Option<[f32; 8]> {
        let (w, h) = (self.khung.x1 - self.khung.x0, self.khung.y1 - self.khung.y0);
        let (x, y) = (x - self.khung.x0 as f32, y - self.khung.y0 as f32);
        if !(x >= 0.0 && y >= 0.0 && x < w as f32 - 1.0 && y < h as f32 - 1.0) {
            return None;
        }
        let (i, j) = (x as usize, y as usize);
        let (p, q) = (x - i as f32, y - j as f32);
        let k = j * w + i;
        let (a, b, c, d) = (&self.goi[k], &self.goi[k + 1], &self.goi[k + w], &self.goi[k + w + 1]);
        let t = [(1.0 - p) * (1.0 - q), p * (1.0 - q), (1.0 - p) * q, p * q];
        let r: [f32; 8] = std::array::from_fn(|n| a[n] * t[0] + b[n] * t[1] + c[n] * t[2] + d[n] * t[3]);
        (r[6] > 0.999).then_some(r)
    }
}

/// Khối nào của một ảnh đang nằm yên (`Loc::yen`), và phải yên ít nhất mấy khung.
pub struct Yen<'a> {
    pub yen: &'a [u16],
    pub bw: usize,
    pub it_nhat: u16,
}

impl Yen<'_> {
    /// Coi như chỗ nào cũng yên.
    pub fn ca() -> Yen<'static> {
        Yen { yen: &[], bw: 0, it_nhat: 0 }
    }

    /// (i, j): điểm ở nửa độ phân giải
    #[inline]
    fn co(&self, i: usize, j: usize) -> bool {
        self.yen.is_empty() || self.yen.get(j / (O / 2) * self.bw + i / (O / 2)).is_some_and(|y| *y >= self.it_nhat)
    }
}

/// Camera kia thấy gì ở đúng chỗ giấy đó: sửa điểm `ra` của ảnh a (cùng cỡ với `a.l`, 0 là chưa biết gì thêm). Đi kèm mỗi ảnh là ma trận đổi toạ độ trên giấy
/// sang pixel của nó.
///
/// Giấy và bóng đổ thì hai camera phải thấy như nhau, trừ khi camera kia bị vật che mất chỗ đó. Chỉ so được khi cả hai ảnh nằm yên, vì hai camera không chụp
/// cùng lúc: chỗ nào của a đang động thì xoá về 0, chỗ nào của b đang động thì giữ điểm đã tính lần trước.
pub fn soi((a, ha): (&SoGiay, &M3), (b, hb): (&SoGiay, &M3), ya: Yen, yb: Yen, ra: &mut Vec<f32>) {
    let k = &a.khung;
    let w = k.x1 - k.x0;
    if ra.len() != a.l.len() {
        ra.clear();
        ra.resize(a.l.len(), 0.0);
    }
    // toạ độ nửa độ phân giải của a sang của b, qua mặt giấy
    let g = nhan(&nhan(&[0.5, 0.0, -0.25, 0.0, 0.5, -0.25, 0.0, 0.0, 1.0], &nhan(hb, &nghich_dao(ha))), &[2.0, 0.0, 0.5, 0.0, 2.0, 0.5, 0.0, 0.0, 1.0]);
    let g = g.map(|v| (v / g[8]) as f32);
    ra.par_chunks_mut(w).with_min_len(8).enumerate().for_each(|(j, o)| {
        let y = k.y0 + j;
        for (i, o) in o.iter_mut().enumerate() {
            let (n, x) = (j * w + i, k.x0 + i);
            if !ya.co(x, y) {
                *o = 0.0;
                continue;
            }
            // chắc chắn là giấy trống rồi thì khỏi hỏi
            if a.l[n] < -2.5 && a.l[n.max(1) - 1] < -2.5 && a.l[(n + 1).min(a.l.len() - 1)] < -2.5 {
                *o = 0.0;
                continue;
            }
            let (fx, fy) = (x as f32, y as f32);
            let t = 1.0 / (g[6] * fx + g[7] * fy + g[8]);
            let (p, q) = ((g[0] * fx + g[1] * fy + g[2]) * t, (g[3] * fx + g[4] * fy + g[5]) * t);
            let Some([nho, to, u, v, pi, pg, ..]) = b.tai(p, q) else {
                *o = 0.0;
                continue;
            };
            if !yb.co(p as usize, q as usize) {
                continue;
            }
            let dr = (a.r[n] - to).max(nho - a.r[n]).max(0.0) * (1.0 / LECH_SANG);
            let dc = (((a.u[n] - u).powi(2) + (a.v[n] - v).powi(2)).sqrt() - 1.0).max(0.0) * (1.0 / LECH_MAU);
            // là giấy: hoặc camera kia thấy y như vậy, hoặc nó bị vật che. Là vật: camera kia thấy gì cũng được
            let giay = (1.0 - pi) * 16.0 * mu(-0.5 * (dr * dr + dc * dc)) + pi * VAT;
            let vat = (1.0 - pi) * pg + pi * VAT;
            *o = lo(vat / giay.max(1e-4)).clamp(-5.0, 7.0);
        }
    });
}

/// Không có ảnh mới của camera kia: chỗ nào đang động thì điểm soi lần trước hết đúng.
pub fn bo_dong(a: &SoGiay, ya: Yen, ra: &mut [f32]) {
    let k = &a.khung;
    let w = k.x1 - k.x0;
    if ra.len() == a.l.len() {
        ra.par_chunks_mut(w).with_min_len(32).enumerate().for_each(|(j, o)| {
            o.iter_mut().enumerate().filter(|t| *t.1 != 0.0 && !ya.co(k.x0 + t.0, k.y0 + j)).for_each(|t| *t.1 = 0.0);
        });
    }
}

/// Cộng điểm của riêng ảnh với điểm do camera kia soi (rỗng nếu không có), rồi san đều trong từng mảng cùng màu: giữa thân vật có chỗ tình cờ trông như bóng,
/// nhưng cả mảng thì không. Dương là vật.
pub fn gop(a: &SoGiay, them: &[f32]) -> Vec<f32> {
    let k = &a.khung;
    let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
    let mut t: Vec<f32> = vec![0.0; a.l.len()];
    t.par_chunks_mut(w).with_min_len(32).enumerate().for_each(|(j, o)| {
        let r = j * w..(j + 1) * w;
        if them.len() == a.l.len() {
            o.iter_mut().zip(&a.l[r.clone()]).zip(&them[r]).for_each(|((o, l), t)| *o = (l + t).clamp(-4.0, 4.0));
        } else {
            o.iter_mut().zip(&a.l[r]).for_each(|(o, l)| *o = l.clamp(-4.0, 4.0));
        }
    });
    let mut m = vec![];
    mo_hop(&t, w, h, 1, &mut m);
    // chỉ làm quanh những chỗ còn phải phân vân
    let ngo: Vec<u8> = m.iter().map(|t| (*t > -1.5) as u8).collect();
    let ngo = no(&ngo, w, h, 10, 10);
    let (nh, vg) = danh_so(&ngo, w, h, true);
    let moi: Vec<Vec<f32>> = vg.par_iter().map(|v| san(a, &m, w, v)).collect();
    for ((v, s), so) in vg.iter().zip(&moi).zip(1u32..) {
        for (j, s) in s.chunks_exact(v.x1 - v.x0).enumerate() {
            let k = (v.y0 + j) * w + v.x0;
            m[k..].iter_mut().zip(&nh[k..]).zip(s).for_each(|((m, n), s)| if *n == so { *m = *s });
        }
    }
    m
}

/// Bên trong vật trong suốt thì giấy vẫn hiện qua nên điểm chỉ âm nhẹ (đo trên ống tiêm nhựa: -1,6 tới 0,3), còn giấy trống thì âm hẳn (từ -3,4 trở xuống).
/// Trên mức này là còn ngờ, chưa chắc là giấy.
pub const CON_NGO: f32 = -1.7;

/// Chỗ các vật đã biết đang nằm yên (bong: bóng của chúng, pixel của ảnh đủ nét): chừng nào chưa chắc là giấy trống thì vẫn là vật. Nhờ vậy vật trong suốt không bị
/// vỡ vụn từ khung này sang khung khác. k: khung của `diem`.
pub fn con_nam_do<'a>(diem: &mut [f32], k: &Vung, bong: impl Iterator<Item = &'a Vec<(f64, f64)>>) {
    let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
    for d in bong {
        let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 0.5) * 0.5, (p.1 - 0.5) * 0.5)).collect();
        to_da_giac(&[d], w, h, k.x0 as i32, k.y0 as i32, |j, a, b| diem[j * w + a..j * w + b].iter_mut().filter(|d| **d > CON_NGO).for_each(|d| *d = d.max(0.3)));
    }
}

/// San điểm trong khung v: đi xuôi rồi ngược theo hàng và theo cột, mỗi bước mang theo điểm của bước trước, gặp mép (sáng tối hay màu đổi gấp) thì bỏ lại gần hết.
/// Bóng mờ dần nên không có mép, viền vật thì có.
fn san(a: &SoGiay, t: &[f32], w: usize, v: &Vung) -> Vec<f32> {
    let (bw, bh) = (v.x1 - v.x0, v.y1 - v.y0);
    let hang = |l: &[f32]| -> Vec<f32> { (v.y0..v.y1).flat_map(|j| l[j * w + v.x0..][..bw].iter().copied()).collect() };
    let mut t = hang(t);
    let (mut r, u, d) = (hang(&a.r), hang(&a.u), hang(&a.v));
    r.iter_mut().for_each(|r| *r = lo(r.clamp(0.05, 3.0)));
    let giu = |k: usize, q: usize| mu(-(0.07 + 14.0 * (r[k] - r[q]).abs() + 0.3 * ((u[k] - u[q]).abs() + (d[k] - d[q]).abs())));
    // mang theo bao nhiêu khi bước từ điểm trước (bên trái, bên trên) sang điểm này
    let mut ngang = vec![0f32; bw * bh];
    let mut doc = vec![0f32; bw * bh];
    for j in 0..bh {
        (j * bw + 1..(j + 1) * bw).for_each(|k| ngang[k] = giu(k, k - 1));
        if j > 0 {
            (j * bw..(j + 1) * bw).for_each(|k| doc[k] = giu(k, k - bw));
        }
    }
    for _ in 0..3 {
        for (t, g) in t.chunks_exact_mut(bw).zip(ngang.chunks_exact(bw)) {
            (1..bw).for_each(|i| t[i] += g[i] * (t[i - 1] - t[i]));
            (1..bw).rev().for_each(|i| t[i - 1] += g[i] * (t[i] - t[i - 1]));
        }
        for j in 1..bh {
            let (p, q) = t.split_at_mut(j * bw);
            q[..bw].iter_mut().zip(&p[(j - 1) * bw..]).zip(&doc[j * bw..]).for_each(|((t, p), g)| *t += g * (p - *t));
        }
        for j in (1..bh).rev() {
            let (p, q) = t.split_at_mut(j * bw);
            p[(j - 1) * bw..].iter_mut().zip(&q[..bw]).zip(&doc[j * bw..]).for_each(|((t, q), g)| *t += g * (q - *t));
        }
    }
    t
}

/// Chỗ trong đa giác v của ảnh có phải chỉ còn là giấy trống không: đúng màu giấy, và so với giấy trống thì chỗ nào cũng tối đi như nhau (nằm gọn trong bóng tay
/// cũng vậy). None: chỗ đó nhỏ quá hay ở ngoài tờ giấy nên không biết.
pub fn la_giay(a: &AnhYuv, c: &Chuan, v: &[(f64, f64)]) -> Option<bool> {
    let k = &c.khung;
    let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
    // một điểm sáng bằng mấy phần giấy trống, màu lệch bao nhiêu
    let doc = |i: usize, j: usize| -> Option<[f32; 3]> {
        let q = j * w + i;
        if i < 1 || j < 1 || i + 1 >= w || j + 1 >= h || c.trong[q] == 0 || k.x0 + i < 1 || k.y0 + j < 1 || 2 * (k.x0 + i) + 4 > a.w || 2 * (k.y0 + j) + 4 > a.h {
            return None;
        }
        let (x, y) = (k.x0 + i, k.y0 + j);
        let sang: u32 = (2 * y - 2..2 * y + 4).map(|n| a.y[n * a.w + 2 * x - 2..][..6].iter().map(|v| *v as u32).sum::<u32>()).sum();
        let mau = |t: usize| (y - 1..y + 2).map(|n| (x - 1..x + 2).map(|m| a.uv[n * a.w + 2 * m + t] as u32).sum::<u32>()).sum::<u32>() as f32 / 9.0 - 128.0;
        Some([(sang as f32 / 36.0 - 16.0).max(0.0) / c.ym[q].max(6.0), mau(0) - c.u[q], mau(1) - c.v[q]])
    };
    let mut o = vec![];
    let b: Vec<(f64, f64)> = v.iter().map(|p| (p.0 / 2.0 - k.x0 as f64, p.1 / 2.0 - k.y0 as f64)).collect();
    to_da_giac(&[b], w, h, 0, 0, |j, x0, x1| o.extend((x0..x1).filter(|i| (i + j) % 2 == 0).filter_map(|i| doc(i, j))));
    if o.len() < 20 {
        return None;
    }
    // cả tờ giấy lúc này sáng bao nhiêu, ngả màu gì
    let ca: Vec<[f32; 3]> = (0..h).step_by(h / 24 + 1).flat_map(|j| (0..w).step_by(w / 32 + 1).map(move |i| (i, j))).filter_map(|(i, j)| doc(i, j)).collect();
    let (g, du, dv) = (giua(ca.iter().map(|p| p[0]), 0.0, 4.0), giua(ca.iter().map(|p| p[1]), -32.0, 32.0), giua(ca.iter().map(|p| p[2]), -32.0, 32.0));
    let s = giua(o.iter().map(|p| p[0]), 0.0, 4.0).max(0.01);
    let dung = o.iter().filter(|p| (p[0] / s - 1.0).abs() < 0.15 && (p[1] - du).hypot(p[2] - dv) < 6.0).count();
    Some((0.5 * g..1.3 * g).contains(&s) && dung * 100 > o.len() * 85)
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn mu_va_log_gan_dung() {
        for i in -400..400 {
            let x = i as f32 * 0.02;
            assert!((mu(x) / x.exp() - 1.0).abs() < 2e-3, "{x}");
            assert!((lo(x.exp()) - x).abs() < 0.01, "{x} {}", lo(x.exp()));
        }
    }

    #[test]
    fn giay_trang_am_vat_dam_duong() {
        let d = |s: f32| lo(VAT / giay(s));
        assert!(d(1.0) < -2.5 && d(0.99) < -2.0 && d(0.85).abs() < 0.5 && d(0.5) > 1.0 && d(0.25) > 2.0 && d(1.2) > 4.0);
    }
}
