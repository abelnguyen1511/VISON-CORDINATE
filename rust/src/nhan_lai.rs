//! Sổ nhớ các vật đã biết để giữ số: nhớ dáng (dài, rộng của vết chiếu) và màu ở từng camera lúc vật nằm yên. Vật bị che rồi hiện lại thì so với sổ mà nhận lại số;
//! cứ yên là đối chiếu lại tất cả cùng lúc, nên số lỡ gán sai lúc động sẽ tự sửa.

/// Dáng của vật nhìn từ một camera. Vết chiếu tính theo ô, màu là Y, U, V trung bình.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dang {
    pub dai: f64,
    pub rong: f64,
    pub mau: [f32; 3],
}

/// Một vật đang thấy.
#[derive(Clone, Debug, Default)]
pub struct Thay {
    pub x: f64,
    pub y: f64,
    pub dang: [Option<Dang>; 2],
    /// Số nó đang mang ở từng camera nhờ bám theo được (0: chưa có)
    pub truoc: [u32; 2],
    /// Thấy được bao lâu rồi (giây)
    pub tuoi: f64,
}

#[derive(Clone, Debug)]
struct Biet {
    so: u32,
    x: f64,
    y: f64,
    dang: [Option<Dang>; 2],
    /// Đã được nhìn lúc nằm yên, dáng nhớ được là dáng trọn vẹn
    chac: bool,
    luc: f64,
}

#[derive(Default)]
pub struct So {
    ds: Vec<Biet>,
}

/// Khác nhau quá chừng này thì là vật khác
const NGUONG: f64 = 1.2;
/// Vật chắc chắn thì nhớ 5 phút; vật mới thoáng thấy lúc động thì 3 giây
const NHO: f64 = 300.0;
const THOANG: f64 = 3.0;
/// Lúc động, thấy liên tục chừng này giây mà không giống vật nào thì mới cấp số mới
const DU_LAU: f64 = 0.6;

pub fn lech_mau(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (a[1] - b[1]).hypot(a[2] - b[2]) + 0.15 * (a[0] - b[0]).abs()
}

/// 0 là giống hệt. Lúc động vật hay bị che bớt nên ngắn hơn thì phạt nhẹ.
fn khac(cu: &Dang, moi: &Dang, yen: bool) -> f64 {
    let l = (moi.dai.max(0.1) / cu.dai.max(0.1)).ln();
    let r = (moi.rong.max(0.1) / cu.rong.max(0.1)).ln();
    l.abs() * if !yen && l < 0.0 { 0.4 } else { 1.0 } + 0.5 * r.abs() + lech_mau(&cu.mau, &moi.mau) as f64 / 12.0
}

fn khac_dang(cu: &[Option<Dang>; 2], moi: &[Option<Dang>; 2], yen: bool) -> f64 {
    let mut t = f64::MAX;
    for (i, a) in cu.iter().enumerate() {
        for (j, b) in moi.iter().enumerate() {
            // camera kia có thể thấy vật bị cắt ở mép ảnh, nên lấy camera nào giống nhất. Khác camera thì màu và dáng vốn lệch chút ít
            if let (Some(a), Some(b)) = (a, b) {
                t = t.min(khac(a, b, yen) + if i == j { 0.0 } else { 0.3 });
            }
        }
    }
    t
}

impl So {
    /// Có vật nào trong sổ trông như vậy không (nhìn từ camera thứ i).
    pub fn quen(&self, i: usize, d: Dang) -> bool {
        let mut x = [None; 2];
        x[i] = Some(d);
        self.ds.iter().any(|b| b.chac && khac_dang(&b.dang, &x, false) < 0.8)
    }

    /// Số của từng vật đang thấy; 0: chưa đủ chắc để cấp số. yen: cả hai camera đều yên và đã khoanh kỹ xong.
    pub fn gan(&mut self, ds: &[Thay], yen: bool, gio: f64) -> Vec<u32> {
        self.ds.retain(|b| gio - b.luc < if b.chac { NHO } else { THOANG });
        let gia = |o: &Thay, b: &Biet| {
            // vật chỉ thoáng thấy lúc động: có thể là một mẩu của vật khác, nên khi yên thì ưu tiên vật chắc chắn
            if yen && !b.chac {
                return if o.truoc.contains(&b.so) { NGUONG - 0.05 } else { 9.0 };
            }
            let d = khac_dang(&b.dang, &o.dang, yen);
            let xa = ((o.x - b.x).hypot(o.y - b.y) / 20.0).min(0.3);
            d + xa - if !o.truoc.contains(&b.so) { 0.0 } else if yen { 0.3 } else { 1.0 }
        };
        let g: Vec<Vec<f64>> = ds.iter().map(|o| self.ds.iter().map(|b| gia(o, b)).collect()).collect();
        let phi = |i: usize, k: Option<usize>| k.map_or(NGUONG, |k| g[i][k]);
        let mut chon: Vec<Option<usize>> = vec![None; ds.len()];
        // bắt đầu từ chưa gán gì, đổi dần từng vật hoặc từng cặp cho tới khi tổng không giảm được nữa
        for _ in 0..200 {
            let mut tot = (-1e-6, None);
            for i in 0..ds.len() {
                for k in (0..self.ds.len()).map(Some).chain([None]) {
                    if k == chon[i] {
                        continue;
                    }
                    let j = k.and_then(|k| chon.iter().position(|c| *c == Some(k)));
                    let mut doi = phi(i, k) - phi(i, chon[i]);
                    let cho_j = [chon[i], None];
                    if let Some(j) = j {
                        // vật đang giữ số đó thì đổi lấy số của vật này, hoặc nhả ra
                        let (p, q) = (phi(j, cho_j[0]), phi(j, None));
                        doi += p.min(q) - phi(j, chon[j]);
                        if doi < tot.0 {
                            tot = (doi, Some((i, k, Some((j, if p <= q { cho_j[0] } else { None })))));
                        }
                    } else if doi < tot.0 {
                        tot = (doi, Some((i, k, None)));
                    }
                }
            }
            let Some((i, k, kem)) = tot.1 else { break };
            chon[i] = k;
            if let Some((j, k)) = kem {
                chon[j] = k;
            }
        }
        let mut ra = vec![0; ds.len()];
        for (i, o) in ds.iter().enumerate() {
            let k = match chon[i] {
                Some(k) => k,
                None if yen || o.tuoi > DU_LAU => {
                    let so = (1..).find(|s| self.ds.iter().all(|b| b.so != *s)).unwrap();
                    self.ds.push(Biet { so, x: o.x, y: o.y, dang: o.dang, chac: yen, luc: gio });
                    self.ds.len() - 1
                }
                None => continue,
            };
            let b = &mut self.ds[k];
            (b.x, b.y, b.luc, ra[i]) = (o.x, o.y, gio, b.so);
            for (c, m) in b.dang.iter_mut().zip(&o.dang) {
                match (c.as_mut(), m) {
                    (Some(c), Some(m)) if yen && b.chac => {
                        c.dai += 0.3 * (m.dai - c.dai);
                        c.rong += 0.3 * (m.rong - c.rong);
                        c.mau.iter_mut().zip(m.mau).for_each(|(c, m)| *c += 0.3 * (m - *c));
                    }
                    (_, Some(_)) if yen => *c = *m,
                    _ => {}
                }
            }
            b.chac |= yen;
        }
        ra
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    // số đo thật ngày 24/12/2026
    fn ong(x: f64) -> Thay {
        Thay { x, y: 15.0, dang: [Some(Dang { dai: 20.5, rong: 4.5, mau: [161.0, 126.0, 125.0] }), Some(Dang { dai: 16.0, rong: 6.0, mau: [136.0, 127.0, 126.0] })], ..Default::default() }
    }
    fn but(x: f64) -> Thay {
        Thay { x, y: 24.0, dang: [Some(Dang { dai: 12.0, rong: 2.2, mau: [120.0, 127.7, 121.6] }), Some(Dang { dai: 11.2, rong: 2.3, mau: [97.0, 127.0, 125.4] })], ..Default::default() }
    }
    fn nut(x: f64) -> Thay {
        Thay { x, y: 18.0, dang: [Some(Dang { dai: 3.4, rong: 1.3, mau: [61.8, 123.6, 118.0] }), Some(Dang { dai: 4.2, rong: 1.5, mau: [56.0, 124.6, 119.6] })], ..Default::default() }
    }

    #[test]
    fn che_roi_hien_lai_van_giu_so() {
        let mut s = So::default();
        assert_eq!(s.gan(&[ong(5.0), but(9.0), nut(3.0)], true, 0.0), [1, 2, 3]);
        // nút bị che 40 giây, hiện lại chỗ khác, chỉ camera 1 thấy
        assert_eq!(s.gan(&[ong(5.0), but(9.0)], true, 20.0), [1, 2]);
        let mut n = nut(16.0);
        n.dang[1] = None;
        assert_eq!(s.gan(&[n, but(9.0), ong(5.0)], false, 40.0), [3, 2, 1]);
        // cả ba bị nhấc đi rồi đặt lại, đổi chỗ cho nhau
        assert_eq!(s.gan(&[], true, 50.0), [0u32; 0]);
        assert_eq!(s.gan(&[but(3.0), nut(5.0), ong(9.0)], true, 60.0), [2, 3, 1]);
    }

    #[test]
    fn so_gan_sai_luc_dong_thi_yen_tu_sua() {
        let mut s = So::default();
        s.gan(&[ong(5.0), but(9.0), nut(3.0)], true, 0.0);
        // lúc động bám nhầm, bút mang số của nút và nút mang số của bút
        let (mut b, mut n) = (but(9.0), nut(3.0));
        (b.truoc, n.truoc) = ([3, 3], [2, 2]);
        assert_eq!(s.gan(&[ong(5.0), b, n], true, 2.0), [1, 2, 3]);
        // nửa cây bút ló ra khỏi tay vẫn là bút; mẩu lạ thoáng qua thì chưa có số
        let mut nua = but(9.0);
        nua.dang.iter_mut().flatten().for_each(|d| d.dai *= 0.5);
        let la = Thay { x: 12.0, y: 25.0, dang: [Some(Dang { dai: 5.0, rong: 2.6, mau: [90.0, 122.0, 150.0] }), None], ..Default::default() };
        assert_eq!(s.gan(&[nua, la.clone()], false, 3.0), [2, 0]);
        // mẩu lạ ở lâu thì có số mới, nhưng khi yên hoá ra là cái nút thì trả lại số cũ
        assert_eq!(s.gan(&[Thay { tuoi: 1.0, ..la }], false, 4.0), [4]);
        let n = Thay { truoc: [4, 0], ..nut(12.0) };
        assert_eq!(s.gan(&[ong(5.0), n, but(9.0)], true, 5.0), [1, 3, 2]);
        // tai nghe bị nhấc lên, xoay đi (dáng khác chút ít), lúc động mang số tạm: yên thì về số cũ
        let tai = |dai, so| Thay { x: 10.0, y: 14.0, dang: [Some(Dang { dai, rong: 1.8, mau: [150.0, 118.0, 131.0] }), None], truoc: [so, 0], tuoi: 1.0 };
        assert_eq!(s.gan(&[tai(3.0, 0)], true, 20.0), [4]);
        s.gan(&[Thay { dang: [Some(Dang { dai: 9.0, rong: 5.0, mau: [90.0, 110.0, 150.0] }), None], ..tai(9.0, 0) }], false, 21.0);
        assert_eq!(s.gan(&[tai(4.3, 5)], true, 22.0), [4]);
        // vật mới thật thì có số mới
        let moi = Thay { x: 8.0, y: 8.0, dang: [Some(Dang { dai: 6.0, rong: 6.0, mau: [150.0, 100.0, 170.0] }), None], ..Default::default() };
        assert_eq!(s.gan(&[ong(5.0), nut(12.0), but(9.0), moi], true, 30.0), [1, 3, 2, 5]);
    }
}
