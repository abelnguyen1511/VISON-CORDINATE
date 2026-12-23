//! Cảnh quanh tấm gỗ. Trên tấm gỗ thì có ảnh gỗ trống để so; ở ngoài thì không biết trước có gì, chỉ biết nhớ lại lúc cảnh đứng yên: chỗ nào khác
//! lúc đó là có thứ vừa tới đứng trước. Nhờ vậy vật được nhấc lên cao, hay vật cao đứng ở mép xa, vẫn theo dõi được khi bóng của nó ra ngoài tấm gỗ.
use crate::anh::{cac_doan, dong, to_da_giac};
use crate::canh::{Loc, O};
use crate::tach::AnhYuv;
use crate::theo::MauVat;
use rayon::prelude::*;

/// Chưa biết gì về chỗ này.
pub const CHUA_BIET: u8 = 0;
/// Vẫn là cảnh nền.
pub const NEN: u8 = 1;
/// Có thứ khác đứng trước nền.
pub const CO_VAT: u8 = 2;

/// Yên chừng này khung thì nhớ làm nền; khác nền mà yên chừng kia khung thì nó đã thành nền mới (để thêm món đồ cạnh tấm gỗ). Phải thật lâu: tay
/// robot dừng chờ vài giây thì vẫn là tay.
const NHO: u16 = 12;
const NHO_LAI: u16 = 900;

#[derive(Default)]
pub struct QuanhGo {
    w: usize,
    h: usize,
    /// Nền đã nhớ, ở nửa độ phân giải. Độ sáng là tổng bốn điểm ảnh
    y: Vec<u16>,
    uv: Vec<u8>,
    /// Khối này đã nhớ nền chưa, và đã khác nền mà nằm yên bao nhiêu khung
    khoi: Vec<(bool, u16)>,
    /// Trạng thái từng điểm ở nửa độ phân giải; trên mặt gỗ luôn là CHUA_BIET
    pub tt: Vec<u8>,
}

impl QuanhGo {
    /// Quên hết: camera hay tấm gỗ vừa dời.
    pub fn quen(&mut self) {
        *self = QuanhGo::default();
    }

    /// a: ảnh đã lọc nhiễu. vung: phần tấm gỗ, nửa độ phân giải. bong: bóng của các vật đã biết (kèm: nó có đang nằm yên không). Dưới bóng thì không học;
    /// vật nằm yên mà chỗ đó lại giống nền tức là nền đã nhớ có sẵn vật, phải quên đi.
    pub fn cap_nhat(&mut self, a: &AnhYuv, vung: &[u8], loc: &Loc, bong: &[(Vec<(f64, f64)>, bool)]) {
        let (w, h, hw) = (a.w, a.h, a.w / 2);
        let bw = w.div_ceil(O);
        if (self.w, self.h) != (w, h) {
            *self = QuanhGo { w, h, y: vec![0; hw * (h / 2)], uv: vec![0; w * h / 2], khoi: vec![(false, 0); bw * h.div_ceil(O)], tt: vec![CHUA_BIET; hw * (h / 2)] };
        }
        // bóng của vật, ở nửa độ phân giải
        let mut phu = vec![0u8; hw * (h / 2)];
        for (d, yen) in bong {
            let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 0.5) * 0.5, (p.1 - 0.5) * 0.5)).collect();
            to_da_giac(&[d], hw, h / 2, 0, 0, |j, a, b| phu[j * hw + a..j * hw + b].iter_mut().for_each(|v| *v = (*v).max(1 + *yen as u8)));
        }
        let co_toi = 10.0 + 3.0 * loc.nhieu;
        const N: usize = O / 2;
        let (co, ro): (usize, usize) = self.y.par_chunks_mut(hw * N).zip(self.uv.par_chunks_mut(w * N)).zip(self.khoi.par_chunks_mut(bw)).zip(self.tt.par_chunks_mut(hw * N)).with_min_len(2).enumerate().map(|(bj, (((ry, ruv), khoi), tt))| {
            let (vung, phu) = (&vung[bj * N * hw..][..tt.len()], &phu[bj * N * hw..][..tt.len()]);
            if vung.iter().all(|v| *v > 0) {
                return (0, 0);
            }
            let (hang, auv) = (tt.len() / hw, &a.uv[bj * N * w..][..ruv.len()]);
            let mut ay = vec![0u16; hw * hang];
            for (j, o) in ay.chunks_mut(hw).enumerate() {
                let (p, q) = a.y[(bj * O + 2 * j) * w..][..2 * w].split_at(w);
                o.iter_mut().zip(p.chunks_exact(2)).zip(q.chunks_exact(2)).for_each(|((o, p), q)| *o = p[0] as u16 + p[1] as u16 + q[0] as u16 + q[1] as u16);
                let r = j * hw..(j + 1) * hw;
                so_hang(o, &ry[r.clone()], &auv[j * w..][..w], &ruv[j * w..][..w], &vung[r.clone()], co_toi, &mut tt[r]);
            }
            for (bi, k) in khoi.iter_mut().enumerate() {
                let (x0, x1) = (bi * N, ((bi + 1) * N).min(hw));
                let hang_o = || (0..hang).map(|j| j * hw + x0..j * hw + x1);
                if hang_o().all(|r| vung[r].iter().all(|v| *v > 0)) {
                    continue;
                }
                let yen = loc.yen.get(bj * bw + bi).copied().unwrap_or(0);
                if !k.0 {
                    hang_o().for_each(|r| tt[r].fill(CHUA_BIET));
                }
                let (mut khac, mut giong_duoi_bong, mut duoi_bong, mut co_vat) = (0, 0, 0, false);
                for r in hang_o() {
                    for ((t, p), v) in tt[r.clone()].iter().zip(&phu[r.clone()]).zip(&vung[r]) {
                        khac += (*t == CO_VAT) as usize;
                        co_vat |= *p > 0 && *v == 0;
                        duoi_bong += (*p > 1 && *v == 0) as usize;
                        giong_duoi_bong += (*p > 1 && *t == NEN) as usize;
                    }
                }
                if k.0 && yen >= NHO && duoi_bong >= 6 && giong_duoi_bong * 3 > duoi_bong * 2 {
                    // nền đã nhớ có sẵn vật này trong đó
                    *k = (false, 0);
                    hang_o().for_each(|r| tt[r].fill(CHUA_BIET));
                    continue;
                }
                k.1 = if khac > 0 && yen > 0 && !co_vat { k.1.saturating_add(1) } else { 0 };
                if !k.0 && yen >= NHO && !co_vat || k.0 && (k.1 >= NHO_LAI || khac == 0 && yen % 64 == 63) {
                    for r in hang_o() {
                        ry[r.clone()].copy_from_slice(&ay[r.clone()]);
                        let r = 2 * r.start..2 * r.end;
                        ruv[r.clone()].copy_from_slice(&auv[r]);
                    }
                    *k = (true, 0);
                }
            }
            (tt.iter().map(|t| (*t == CO_VAT) as usize).sum(), vung.iter().map(|v| (*v == 0) as usize).sum())
        }).reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        // bật tắt đèn thì chỗ nào cũng khác: học lại từ đầu
        if co * 2 > ro {
            self.quen();
        }
    }

    /// Thứ thò từ ngoài khung hình vào (cánh tay, cánh robot): những mảng khác nền nối tới mép ảnh, ở một phần tư độ phân giải. Trong bóng của các vật
    /// đã biết (kèm màu của nó) thì chỉ tính chỗ mang màu khác hẳn: đó là tay đang đưa ngang trước vật. Rỗng nếu chưa biết gì.
    pub fn tho_vao(&self, a: &AnhYuv, vung: &[u8], biet: &[(Vec<(f64, f64)>, &MauVat)]) -> Vec<u8> {
        if !self.tt.contains(&CO_VAT) || (a.w, a.h) != (self.w, self.h) {
            return vec![];
        }
        let hw = self.w / 2;
        let (w, h) = (hw / 2, self.h / 4);
        let mut m = vec![0u8; w * h];
        for (m, tt) in m.chunks_mut(w).zip(self.tt.chunks(2 * hw)) {
            let (a, b) = tt.split_at(hw);
            for ((m, a), b) in m.iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
                *m = ((a[0] == CO_VAT) as u8 + (a[1] == CO_VAT) as u8 + (b[0] == CO_VAT) as u8 + (b[1] == CO_VAT) as u8 >= 2) as u8;
            }
        }
        // 0: không nằm trong bóng nào, 1: khác màu mọi vật có bóng ở đó, 2: giống một vật
        let mut la = vec![0u8; if biet.is_empty() { 0 } else { w * h }];
        for (d, mau) in biet {
            let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 1.5) * 0.25, (p.1 - 1.5) * 0.25)).collect();
            to_da_giac(&[d], w, h, 0, 0, |j, x0, x1| {
                for i in x0..x1 {
                    let khac = (0..4).filter(|t| {
                        let (x, y) = (2 * i + t % 2, 2 * j + t / 2);
                        let k = y * hw + x;
                        vung[k] == 0 && self.tt[k] != NEN && !mau.giong(a.y[2 * (y * self.w + x)], a.uv[2 * k], a.uv[2 * k + 1])
                    }).count();
                    la[j * w + i] = la[j * w + i].max(if khac >= 3 { 1 } else { 2 });
                }
            });
        }
        m.iter_mut().zip(&la).filter(|t| *t.1 > 0).for_each(|(m, la)| *m = (*la == 1) as u8);
        // mảng nào có từ hai điểm nằm trên mép ảnh (điểm góc tính hai lần) thì giữ
        let (ds, vg) = cac_doan(&dong(&m, w, h, 1, 1), w, h, true);
        let mut cham = vec![0; vg.len() + 1];
        for d in &ds {
            cham[d.so as usize] += if d.y == 0 || d.y == h - 1 { d.b - d.a } else { 0 } + (d.a == 0) as usize + (d.b == w) as usize;
        }
        m.fill(0);
        ds.iter().filter(|d| cham[d.so as usize] >= 2).for_each(|d| m[d.y * w + d.a..d.y * w + d.b].fill(1));
        m
    }
}

/// So một hàng điểm với nền đã nhớ, bỏ qua mặt gỗ. Bóng tay làm nền tối đi mà không đổi màu, nên tối vừa vừa thì chưa kết luận.
#[inline(never)]
fn so_hang(y: &[u16], yn: &[u16], uv: &[u8], uvn: &[u8], vung: &[u8], co_toi: f32, ra: &mut [u8]) {
    let n = ra.len();
    let (y, yn, uv, uvn, vung) = (&y[..n], &yn[..n], &uv[..2 * n], &uvn[..2 * n], &vung[..n]);
    for i in 0..n {
        let (y, yn) = (y[i] as f32 * 0.25 - 16.0, yn[i] as f32 * 0.25 - 16.0);
        let r = y.max(1.0) / yn.max(1.0);
        // nền tối đi r lần thì màu cũng nhạt đi r lần
        let s = r.max(0.5).min(1.2);
        let (mu, mv) = (uv[2 * i] as f32 - 128.0 - s * (uvn[2 * i] as f32 - 128.0), uv[2 * i + 1] as f32 - 128.0 - s * (uvn[2 * i + 1] as f32 - 128.0));
        let (m, sang) = (mu.abs().max(mv.abs()), (y - yn).abs());
        let co = (m > 11.0) | ((sang > 2.0 * co_toi) & ((r < 0.58) | (r > 1.35)));
        let nen = (m < 6.0) & ((sang < co_toi) | ((r >= 0.8) & (r <= 1.12)));
        // CO_VAT là 2, NEN là 1
        ra[i] = ((co as u8) << 1 | (nen & !co) as u8) * (vung[i] == 0) as u8;
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::mat_na::MatNa;

    #[test]
    fn nho_nen_roi_thay_vat() {
        let (w, h) = (160usize, 96usize);
        // nửa trên là ngoài tấm gỗ
        let vung: Vec<u8> = (0..w * h / 4).map(|k| (k / (w / 2) >= h / 4) as u8).collect();
        let trong = AnhYuv { w, h, y: (0..w * h).map(|k| if k % w < 80 { 60 } else { 190 }).collect(), uv: vec![128; w * h / 2] };
        let (mut loc, mut sach, mut q) = (Loc::default(), AnhYuv::default(), QuanhGo::default());
        for _ in 0..16 {
            loc.them(&trong, &mut sach);
            q.cap_nhat(&sach, &vung, &loc, &[]);
        }
        let dem = |q: &QuanhGo, t: u8| q.tt.iter().filter(|v| **v == t).count();
        assert_eq!((dem(&q, NEN), dem(&q, CO_VAT)), (w * h / 8, 0));
        // vật vàng bay qua, kèm một vệt bóng mờ
        let mut a = trong.clone();
        for j in 16..32 {
            a.y[j * w + 96..j * w + 128].fill(150);
            a.y[j * w + 136..j * w + 152].fill(125);
            if j % 2 == 0 {
                (96..128).step_by(2).for_each(|i| a.uv[j / 2 * w + i] = 80);
            }
        }
        loc.them(&a, &mut sach);
        q.cap_nhat(&sach, &vung, &loc, &[]);
        let tai = |q: &QuanhGo, x: usize, y: usize| q.tt[y / 2 * (w / 2) + x / 2];
        assert_eq!((tai(&q, 110, 24), tai(&q, 144, 24), tai(&q, 40, 24)), (CO_VAT, CHUA_BIET, NEN));
        // vật đậu lại đó mà mình đã biết nó: không được nhớ nó thành nền
        let bong = vec![(vec![(96.0, 16.0), (128.0, 16.0), (128.0, 32.0), (96.0, 32.0)], true)];
        for _ in 0..200 {
            loc.them(&a, &mut sach);
            q.cap_nhat(&sach, &vung, &loc, &bong);
        }
        assert_eq!(tai(&q, 110, 24), CO_VAT);
        // còn thứ lạ để cạnh tấm gỗ thì lâu lâu thành nền
        for _ in 0..NHO_LAI + 20 {
            loc.them(&a, &mut sach);
            q.cap_nhat(&sach, &vung, &loc, &[]);
        }
        assert_eq!(tai(&q, 110, 24), NEN);
        // cánh tay thò từ mép trên xuống thì nhận ra, vật lơ lửng không nối tới mép thì không
        for j in 0..30 {
            a.y[j * w + 20..j * w + 40].fill(20);
            if (8..20).contains(&j) {
                a.y[j * w + 60..j * w + 70].fill(20);
            }
        }
        loc.them(&a, &mut sach);
        q.cap_nhat(&sach, &vung, &loc, &[]);
        let t = q.tho_vao(&sach, &vung, &[]);
        assert_eq!((t[3 * 40 + 7], t[3 * 40 + 16], t[3 * 40 + 30]), (1, 0, 0));
        // cả cánh tay nằm trong bóng của một vật đã biết: cùng màu với vật thì đó là vật, khác màu thì là tay đưa ngang trước nó
        let bong = vec![(18.0, -2.0), (42.0, -2.0), (42.0, 34.0), (18.0, 34.0)];
        let mau = |y: u8| MauVat::hoc(&AnhYuv { w: 32, h: 32, y: vec![y; 1024], uv: vec![128; 512] }, &MatNa::moi(0, 0, 32, 32, vec![1; 1024], vec![1; 1024]));
        let (toi, sang) = (mau(20), mau(200));
        let dem = |m: &MauVat| q.tho_vao(&sach, &vung, &[(bong.clone(), m)]).iter().filter(|v| **v > 0).count();
        assert_eq!(dem(&toi), 0);
        assert!(dem(&sang) >= 30, "{}", dem(&sang));
    }
}
