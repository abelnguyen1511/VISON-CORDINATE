//! Cảnh quanh tấm gỗ. Trên tấm gỗ thì có ảnh gỗ trống để so; ở ngoài thì không biết trước có gì, chỉ biết nhớ lại lúc cảnh đứng yên: chỗ nào khác
//! lúc đó là có thứ vừa tới đứng trước. Nhờ vậy vật được nhấc lên cao, hay vật cao đứng ở mép xa, vẫn theo dõi được khi bóng của nó ra ngoài tấm gỗ.
use crate::anh::{danh_so, dong, to_da_giac};
use crate::canh::{Loc, O};
use crate::tach::AnhYuv;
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
    y: Vec<u8>,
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
            *self = QuanhGo { w, h, y: vec![0; w * h], uv: vec![0; w * h / 2], khoi: vec![(false, 0); bw * h.div_ceil(O)], tt: vec![CHUA_BIET; hw * (h / 2)] };
        }
        // bóng của vật, ở nửa độ phân giải
        let mut phu = vec![0u8; hw * (h / 2)];
        for (d, yen) in bong {
            let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 0.5) * 0.5, (p.1 - 0.5) * 0.5)).collect();
            to_da_giac(&[d], hw, h / 2, 0, 0, |j, a, b| phu[j * hw + a..j * hw + b].iter_mut().for_each(|v| *v = (*v).max(1 + *yen as u8)));
        }
        let co_toi = 10.0 + 3.0 * loc.nhieu;
        self.y.par_chunks_mut(w * O).zip(self.uv.par_chunks_mut(w * O / 2)).zip(self.khoi.par_chunks_mut(bw)).zip(self.tt.par_chunks_mut(hw * O / 2)).enumerate().for_each(|(bj, (((ry, ruv), khoi), tt))| {
            let (ay, auv) = (&a.y[bj * O * w..][..ry.len()], &a.uv[bj * O * w / 2..][..ruv.len()]);
            let hang = tt.len() / hw;
            let (vung, phu) = (&vung[bj * O / 2 * hw..][..tt.len()], &phu[bj * O / 2 * hw..][..tt.len()]);
            for (bi, k) in khoi.iter_mut().enumerate() {
                let (x0, x1) = (bi * O / 2, ((bi + 1) * O / 2).min(hw));
                if (0..hang).all(|j| vung[j * hw + x0..j * hw + x1].iter().all(|v| *v > 0)) {
                    continue;
                }
                let yen = loc.yen.get(bj * bw + bi).copied().unwrap_or(0);
                let (mut khac, mut giong_duoi_bong, mut duoi_bong, mut co_vat) = (0, 0, 0, false);
                for j in 0..hang {
                    for i in x0..x1 {
                        let q = j * hw + i;
                        if vung[q] > 0 {
                            tt[q] = CHUA_BIET;
                            continue;
                        }
                        let t = if k.0 {
                            let y4 = |p: &[u8]| (p[2 * j * w + 2 * i] as f32 + p[2 * j * w + 2 * i + 1] as f32 + p[(2 * j + 1) * w + 2 * i] as f32 + p[(2 * j + 1) * w + 2 * i + 1] as f32) * 0.25 - 16.0;
                            so(y4(ay), y4(ry), [auv[j * w + 2 * i] as f32 - 128.0, auv[j * w + 2 * i + 1] as f32 - 128.0], [ruv[j * w + 2 * i] as f32 - 128.0, ruv[j * w + 2 * i + 1] as f32 - 128.0], co_toi)
                        } else {
                            CHUA_BIET
                        };
                        tt[q] = t;
                        khac += (t == CO_VAT) as usize;
                        co_vat |= phu[q] > 0;
                        duoi_bong += (phu[q] > 1) as usize;
                        giong_duoi_bong += (phu[q] > 1 && t == NEN) as usize;
                    }
                }
                if k.0 && yen >= NHO && duoi_bong >= 6 && giong_duoi_bong * 3 > duoi_bong * 2 {
                    // nền đã nhớ có sẵn vật này trong đó
                    *k = (false, 0);
                    (0..hang).for_each(|j| (x0..x1).for_each(|i| tt[j * hw + i] = CHUA_BIET));
                    continue;
                }
                k.1 = if khac > 0 && yen > 0 && !co_vat { k.1.saturating_add(1) } else { 0 };
                if !k.0 && yen >= NHO && !co_vat || k.0 && (k.1 >= NHO_LAI || khac == 0 && yen % 64 == 63) {
                    for j in 0..2 * hang {
                        ry[j * w + 2 * x0..j * w + 2 * x1].copy_from_slice(&ay[j * w + 2 * x0..j * w + 2 * x1]);
                    }
                    for j in 0..hang {
                        ruv[j * w + 2 * x0..j * w + 2 * x1].copy_from_slice(&auv[j * w + 2 * x0..j * w + 2 * x1]);
                    }
                    *k = (true, 0);
                }
            }
        });
        // bật tắt đèn thì chỗ nào cũng khác: học lại từ đầu
        let (co, ro) = self.tt.iter().zip(vung).filter(|t| *t.1 == 0).fold((0, 0), |a, t| (a.0 + (*t.0 == CO_VAT) as usize, a.1 + 1));
        if co * 2 > ro {
            self.quen();
        }
    }

    /// Thứ thò từ ngoài khung hình vào (cánh tay, cánh robot): những mảng khác nền nối tới mép ảnh, ở một phần tư độ phân giải. Bóng của các vật đã biết
    /// thì bỏ ra. Rỗng nếu chưa biết gì.
    pub fn tho_vao(&self, biet: &[Vec<(f64, f64)>]) -> Vec<u8> {
        if !self.tt.contains(&CO_VAT) {
            return vec![];
        }
        let hw = self.w / 2;
        let (w, h) = (hw / 2, self.h / 4);
        let mut m: Vec<u8> = (0..w * h).map(|k| {
            let d = 2 * (k / w) * hw + 2 * (k % w);
            ([d, d + 1, d + hw, d + hw + 1].iter().filter(|i| self.tt[**i] == CO_VAT).count() >= 2) as u8
        }).collect();
        for d in biet {
            let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 1.5) * 0.25, (p.1 - 1.5) * 0.25)).collect();
            to_da_giac(&[d], w, h, 0, 0, |j, a, b| m[j * w + a..j * w + b].fill(0));
        }
        let (nh, vg) = danh_so(&dong(&m, w, h, 1, 1), w, h, true);
        let mut cham = vec![0; vg.len() + 1];
        for k in (0..w).chain((h - 1) * w..h * w).chain((0..h).flat_map(|j| [j * w, j * w + w - 1])) {
            cham[nh[k] as usize] += 1;
        }
        cham[0] = 0;
        nh.iter().map(|s| (cham[*s as usize] >= 2) as u8).collect()
    }
}

/// So một điểm với nền đã nhớ. Bóng tay làm nền tối đi mà không đổi màu, nên tối vừa vừa thì chưa kết luận.
#[inline]
fn so(y: f32, yn: f32, uv: [f32; 2], uvn: [f32; 2], co_toi: f32) -> u8 {
    let r = y.max(1.0) / yn.max(1.0);
    // nền tối đi r lần thì màu cũng nhạt đi r lần
    let s = r.clamp(0.5, 1.2);
    let m = (uv[0] - s * uvn[0]).abs().max((uv[1] - s * uvn[1]).abs());
    let sang = (y - yn).abs();
    if m > 11.0 || sang > 2.0 * co_toi && !(0.58..=1.35).contains(&r) {
        CO_VAT
    } else if m < 6.0 && (sang < co_toi || (0.8..=1.12).contains(&r)) {
        NEN
    } else {
        CHUA_BIET
    }
}

#[cfg(test)]
mod thu {
    use super::*;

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
        let t = q.tho_vao(&[]);
        assert_eq!((t[3 * 40 + 7], t[3 * 40 + 16], t[3 * 40 + 30]), (1, 0, 0));
        assert_eq!(q.tho_vao(&[vec![(18.0, -2.0), (42.0, -2.0), (42.0, 34.0), (18.0, 34.0)]]).iter().filter(|v| **v > 0).count(), 0);
    }
}
