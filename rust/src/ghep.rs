//! Vật không phải một khối đơn (tai nghe, cốc có quai, chữ L), hoặc nhiều vật che nhau dính thành một mảng: ghép hai, ba khối cơ bản.
//!
//! Bắt đầu từ vài cách chia khác nhau, rồi lần lượt chỉnh từng khối trong khi các khối kia đứng yên, sao cho bóng của cả nhóm trùng mặt nạ.
use crate::khop::{khop_c, CaiDat, Cham, Dang, GocNhin, Khoi, San};
use crate::mat_na::MatNa;

#[derive(Clone, Debug)]
pub struct Ghep {
    pub cac: Vec<Khoi>,
    pub lech: f64,
    /// Phần bóng không trùng (1 - IoU)
    pub lech_bong: f64,
    pub he: f64,
}

/// Thêm một khối thì phải khớp hơn chừng này mới đáng.
const PHAT_THEM: f64 = 2.5;
/// Các dáng hay làm một phần của vật.
const DANG_PHAN: [Dang; 8] = [Dang::Hop, Dang::Tru, Dang::Cau, Dang::BauDuc, Dang::Nam, Dang::Non, Dang::Vom, Dang::Nem];

fn san(goc: &[GocNhin], ks: &[Khoi], bo: usize) -> Vec<San> {
    let con: Vec<Khoi> = ks.iter().enumerate().filter(|t| t.0 != bo).map(|t| *t.1).collect();
    goc.iter().map(|g| San::moi(g, &con)).collect()
}

/// Chấm cả nhóm khối.
fn cham(goc: &[GocNhin], cd: CaiDat, ks: &[Khoi]) -> (f64, f64, f64) {
    let s = san(goc, ks, 0);
    let k = ks[0];
    let c = Cham { goc, cd, san: &s, sot: 1.0, tho: false };
    let t = c.xong(k.dang, &k.p[..k.dang.so_ts()]);
    let phat: f64 = ks[1..].iter().map(|k| k.dang.phat() + if matches!(k.dang, Dang::BauDuc | Dang::Vom) { cd.tron * (k.p[3] / k.p[4]).ln().powi(2) } else { 0.0 }).sum();
    (t.lech + phat + PHAT_THEM * (ks.len() - 1) as f64, t.he, t.lech_bong)
}

/// Chỉnh lần lượt từng khối, các khối kia đứng yên.
fn chinh(goc: &[GocNhin], cd: CaiDat, ks: &mut [Khoi], luot: usize, vong: usize) {
    for l in 0..luot {
        for i in 0..ks.len() {
            let s = san(goc, ks, i);
            let c = Cham { goc, cd, san: &s, sot: 1.0, tho: false };
            let k = ks[i];
            let (x, _) = c.chinh(k.dang, &k.p[..k.dang.so_ts()], if l % 2 == 0 { 0.6 } else { -0.35 }, vong);
            ks[i].p = Cham::hop_le(k.dang, &x);
        }
    }
}

/// Góc nhìn mà chỉ những pixel có giu = 1 là vật; pixel khác của mặt nạ cũ thành chưa rõ.
pub fn loc(g: &GocNhin, giu: impl Fn(usize) -> bool) -> Option<GocNhin> {
    let (mut m, mut ro) = (g.m.m.clone(), g.m.ro.clone());
    let mut n = 0;
    for k in 0..m.len() {
        if m[k] > 0 {
            if giu(k) {
                n += 1;
            } else {
                m[k] = 0;
                ro[k] = 0;
            }
        }
    }
    (n >= 25).then(|| GocNhin::moi(g.tt, MatNa::moi(g.m.x0, g.m.y0, g.m.w, g.m.h, m, ro), g.cao.as_deref()))
}

/// Chia pixel của mặt nạ làm hai nhóm theo đặc trưng (k trung bình, k = 2).
fn chia_doi(dt: &[(usize, [f64; 3])]) -> Option<Vec<bool>> {
    let n = dt.len() as f64;
    if n < 60.0 {
        return None;
    }
    let mut tb = [0.0; 3];
    dt.iter().for_each(|(_, x)| (0..3).for_each(|i| tb[i] += x[i] / n));
    // bắt đầu từ điểm xa tâm nhất và điểm xa nó nhất
    let xa = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>();
    let a = dt.iter().max_by(|p, q| xa(&p.1, &tb).total_cmp(&xa(&q.1, &tb)))?.1;
    let b = dt.iter().max_by(|p, q| xa(&p.1, &a).total_cmp(&xa(&q.1, &a)))?.1;
    let mut t = [a, b];
    let mut nh = vec![false; dt.len()];
    for _ in 0..12 {
        let mut s = [[0.0; 4]; 2];
        for ((_, x), h) in dt.iter().zip(nh.iter_mut()) {
            *h = xa(x, &t[1]) < xa(x, &t[0]);
            let o = &mut s[*h as usize];
            (0..3).for_each(|i| o[i] += x[i]);
            o[3] += 1.0;
        }
        if s[0][3] < 20.0 || s[1][3] < 20.0 {
            return None;
        }
        t = [0, 1].map(|j| [0, 1, 2].map(|i| s[j][i] / s[j][3]));
    }
    Some(nh)
}

/// Khớp sơ một phần của vật: sau đó cả nhóm còn được chỉnh chung.
fn khop_so(g: &GocNhin, cd: CaiDat) -> Vec<Khoi> {
    khop_c(&Cham::moi(std::slice::from_ref(g), cd), &DANG_PHAN, false)
}

/// Khớp hai khối vào hai nhóm pixel: mỗi khối coi phần của khối kia là chưa rõ.
fn tu_nhom(goc: &[GocNhin], cd: CaiDat, dt: &[(usize, [f64; 3])]) -> Option<Vec<Khoi>> {
    let nh = chia_doi(dt)?;
    let g = &goc[0];
    let mut so = vec![2u8; g.m.m.len()];
    dt.iter().zip(&nh).for_each(|((k, _), h)| so[*k] = *h as u8);
    let mut ks = vec![];
    for j in 0..2u8 {
        let g = loc(g, |k| so[k] == j)?;
        ks.push(*khop_so(&g, cd).first()?);
    }
    Some(ks)
}

/// Khớp khối đầu tiên sao cho nằm gọn trong mặt nạ (chịu bỏ sót), rồi khớp khối thứ hai vào phần còn lại.
fn boc_dan(goc: &[GocNhin], cd: CaiDat, truoc: Option<Khoi>) -> Option<Vec<Khoi>> {
    let g = &goc[0];
    let a = match truoc {
        Some(k) => k,
        None => *khop_c(&Cham { goc: std::slice::from_ref(g), cd, san: &[], sot: 0.3, tho: false }, &DANG_PHAN, false).first()?,
    };
    // phần chưa được khối thứ nhất che, bỏ dải mỏng sát mép
    let (w, h) = (g.m.w, g.m.h);
    let mut con = g.m.m.clone();
    crate::anh::to_da_giac(&[a.bong(g)], w, h, g.m.x0, g.m.y0, |j, x0, x1| con[j * w + x0..j * w + x1].fill(0));
    let r = ((g.m.dien_tich.sqrt() / 60.0) as usize).max(1);
    let con = crate::anh::mo(&con, w, h, r);
    let (nh, vg) = crate::anh::danh_so(&con, w, h, true);
    let (s, v) = vg.iter().enumerate().max_by_key(|t| t.1.n)?;
    if (v.n as f64) < 0.03 * g.m.dien_tich {
        return None;
    }
    let g2 = loc(g, |k| nh[k] == s as u32 + 1)?;
    let b = *khop_so(&g2, cd).first()?;
    Some(vec![a, b])
}

/// Thử tả vật bằng hai (rồi ba) khối. don: khối đơn khớp nhất. Trả về None nếu ghép không khớp hơn hẳn.
pub fn khop_ghep(goc: &[GocNhin], cd: CaiDat, don: &Khoi, toi_da: usize) -> Option<Ghep> {
    use rayon::prelude::*;
    let g = &goc[0];
    let w = g.m.w;
    let pix: Vec<usize> = (0..g.m.m.len()).filter(|&k| g.m.m[k] > 0).collect();
    // chia theo chỗ trên ảnh, và theo chỗ trong không gian (nhờ độ cao mạng đo)
    let anh: Vec<(usize, [f64; 3])> = pix.iter().map(|&k| (k, [(k % w) as f64, (k / w) as f64, 0.0])).collect();
    let khong_gian: Vec<(usize, [f64; 3])> = g.cao.as_ref().map_or(vec![], |z| {
        pix.iter().map(|&k| {
            let d = g.tt.tia((g.m.x0 + (k % w) as i32) as f64, (g.m.y0 + (k / w) as i32) as f64);
            let h = (z[k] as f64 * don.he.clamp(0.6, 1.4)).clamp(0.0, 0.9 * g.o[2]);
            let t = (h - g.o[2]) / d[2];
            (k, [g.o[0] + t * d[0], g.o[1] + t * d[1], 0.0])
        }).collect()
    });
    let kieu: Vec<usize> = (0..4).collect();
    let mut thu: Vec<(Vec<Khoi>, f64)> = kieu
        .par_iter()
        .filter_map(|k| match k {
            0 => boc_dan(goc, cd, None),
            1 => boc_dan(goc, cd, Some(*don)),
            2 => tu_nhom(goc, cd, &anh),
            _ => tu_nhom(goc, cd, &khong_gian),
        })
        .map(|mut ks| {
            chinh(goc, cd, &mut ks, 2, 90);
            let e = cham(goc, cd, &ks).0;
            (ks, e)
        })
        .collect();
    thu.sort_by(|a, b| a.1.total_cmp(&b.1));
    thu.truncate(2);
    let (mut ks, mut e) = thu
        .into_par_iter()
        .map(|(mut ks, _)| {
            chinh(goc, cd, &mut ks, 3, 160);
            // đổi dáng từng khối xem có hơn không
            for i in 0..ks.len() {
                let s = san(goc, &ks, i);
                let c = Cham { goc, cd, san: &s, sot: 1.0, tho: false };
                let k = ks[i];
                if let Some(t) = doi_dang(&c, &k) {
                    ks[i] = t;
                }
            }
            chinh(goc, cd, &mut ks, 2, 160);
            let e = cham(goc, cd, &ks).0;
            (ks, e)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    // còn hụt nhiều thì thêm khối nữa vào chỗ hụt
    while ks.len() < toi_da {
        let (_, _, b) = cham(goc, cd, &ks);
        if b < 5.0 * g.m.sai(cd.sai_mep) {
            break;
        }
        let (h, w) = (g.m.h, g.m.w);
        let mut con = g.m.m.clone();
        for k in &ks {
            crate::anh::to_da_giac(&[k.bong(g)], w, h, g.m.x0, g.m.y0, |j, x0, x1| con[j * w + x0..j * w + x1].fill(0));
        }
        let con = crate::anh::mo(&con, w, h, ((g.m.dien_tich.sqrt() / 60.0) as usize).max(1));
        let (nh, vg) = crate::anh::danh_so(&con, w, h, true);
        let Some((s, v)) = vg.iter().enumerate().max_by_key(|t| t.1.n) else { break };
        if (v.n as f64) < 0.03 * g.m.dien_tich {
            break;
        }
        let Some(g2) = loc(g, |k| nh[k] == s as u32 + 1) else { break };
        let Some(k) = khop_so(&g2, cd).first().copied() else { break };
        let mut moi = ks.clone();
        moi.push(k);
        chinh(goc, cd, &mut moi, 3, 140);
        let e2 = cham(goc, cd, &moi).0;
        if e2 + 0.5 > e {
            break;
        }
        (ks, e) = (moi, e2);
    }
    if e + 1.0 > don.lech {
        return None;
    }
    let (lech, he, lech_bong) = cham(goc, cd, &ks);
    ks.sort_by(|a, b| b.the_tich().total_cmp(&a.the_tich()));
    Some(Ghep { cac: ks, lech, lech_bong, he })
}

/// Giữ chỗ và cỡ của khối, thử các dáng khác.
fn doi_dang(c: &Cham, k: &Khoi) -> Option<Khoi> {
    let p = &k.p;
    // tâm, góc, dài, rộng, cao chung cho mọi dáng
    let (g, l, w, h) = match k.dang {
        Dang::Hop | Dang::BauDuc | Dang::Vom | Dang::Nem => (p[2], p[3], p[4], p[5]),
        Dang::Tru | Dang::Coc | Dang::Vong => (0.0, 1.9 * p[2], 1.9 * p[2], p[3]),
        Dang::Cau => (0.0, 2.0 * p[2], 2.0 * p[2], 2.0 * p[2]),
        Dang::Nam => (p[2], p[3], 2.0 * p[4], 2.0 * p[4]),
        Dang::Non => (0.0, 1.8 * p[2].max(p[3]), 1.8 * p[2].max(p[3]), p[4]),
    };
    let r = 0.5 * (l * w).sqrt();
    let cu = c.xong(k.dang, &p[..k.dang.so_ts()]);
    DANG_PHAN.iter().filter(|d| **d != k.dang).map(|&d| {
        let x0 = match d {
            Dang::Hop | Dang::BauDuc | Dang::Vom | Dang::Nem => vec![p[0], p[1], g, l, w, h],
            Dang::Tru | Dang::Coc | Dang::Vong => vec![p[0], p[1], r, h],
            Dang::Cau => vec![p[0], p[1], r.min(0.6 * h)],
            Dang::Nam => vec![p[0], p[1], g, l, 0.25 * (w + h)],
            Dang::Non => vec![p[0], p[1], r, 0.7 * r, h],
        };
        let (x, _) = c.chinh(d, &x0, 0.8, 130);
        c.xong(d, &x)
    }).chain([cu]).min_by(|a, b| a.lech.total_cmp(&b.lech)).filter(|t| t.dang != k.dang)
}

/// Hai khối cách nhau bao xa trên mặt gỗ (ô), 0 nếu chạm nhau. Chỉ đếm tới 1 ô.
pub fn cach(a: &Khoi, b: &Khoi) -> f64 {
    const B: f64 = 0.08;
    let ban = |k: &Khoi| -> Vec<(f64, f64, f64, f64)> {
        let r = k.ban_kinh();
        let n = (2.0 * r / B) as i32 + 1;
        (0..n * n).filter_map(|i| {
            let (x, y) = (k.p[0] - r + ((i % n) as f64 + 0.5) * B, k.p[1] - r + ((i / n) as f64 + 0.5) * B);
            k.cot(x, y).map(|(d, c)| (x, y, d, c))
        }).collect()
    };
    if (a.p[0] - b.p[0]).hypot(a.p[1] - b.p[1]) > a.ban_kinh() + b.ban_kinh() + 1.0 {
        return 1.0;
    }
    let (pa, pb) = (ban(a), ban(b));
    let (it, nhieu) = if pa.len() < pb.len() { (&pa, b) } else { (&pb, a) };
    let mut gan = 1.0f64;
    for (x, y, d, c) in it.iter() {
        // dò vòng quanh từng cột của khối nhỏ
        for r in 0..=(1.0 / B) as i32 {
            let r = r as f64 * B;
            if r >= gan {
                break;
            }
            let n = ((r / B) * 6.3).ceil().max(1.0) as i32;
            if (0..n).any(|i| {
                let (s, co) = (std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
                nhieu.cot(x + r * co, y + r * s).is_some_and(|(e, f)| e < c + 0.1 && f > d - 0.1)
            }) {
                gan = r;
                break;
            }
        }
    }
    gan
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::{camera_thu, khop, CAC_DANG};

    fn canh(ks: &[Khoi]) -> GocNhin {
        let tt = camera_thu();
        let o = tt.tam();
        let (w, h) = (1160usize, 700usize);
        let gap = |x: f64, y: f64| ks.iter().filter_map(|k| k.gap(&o, &tt.tia(x, y))).fold(f64::NAN, f64::max);
        let nhan: Vec<u8> = (0..w * h).map(|i| !gap((i % w) as f64, (i / w) as f64).is_nan() as u8).collect();
        let m = MatNa::tu_nhan(&nhan, w, h, 1, 4).unwrap();
        let cao: Vec<f32> = (0..m.w * m.h).map(|i| gap((m.x0 + (i % m.w) as i32) as f64, (m.y0 + (i / m.w) as i32) as f64)).map(|z| if z.is_nan() { 0.0 } else { 1.15 * z as f32 }).collect();
        GocNhin::moi(tt, m, Some(&cao))
    }

    fn khoi(dang: Dang, p: [f64; 6]) -> Khoi {
        Khoi { dang, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }
    }

    #[test]
    fn hai_vat_che_nhau() {
        let that = [khoi(Dang::Hop, [8.0, 9.0, 0.4, 4.0, 3.0, 3.0]), khoi(Dang::Tru, [10.5, 14.5, 1.6, 3.4, 0.0, 0.0])];
        let g = [canh(&that)];
        let cd = CaiDat::default();
        let don = khop(&g, cd, &CAC_DANG)[0];
        let gh = khop_ghep(&g, cd, &don, 3).unwrap();
        println!("đơn {don:?}\n{gh:?}");
        assert_eq!(gh.cac.len(), 2);
        assert!(cach(&gh.cac[0], &gh.cac[1]) > 0.5, "hai vật rời nhau");
        for t in &that {
            assert!(gh.cac.iter().any(|k| (k.p[0] - t.p[0]).abs() < 0.3 && (k.p[1] - t.p[1]).abs() < 0.5 && (k.cao() - t.cao()).abs() < 0.4), "{gh:?}");
        }
    }

    #[test]
    fn chu_l_la_mot_vat() {
        let that = [khoi(Dang::Hop, [9.0, 12.0, 0.0, 6.0, 1.8, 1.8]), khoi(Dang::Hop, [6.9, 14.6, 0.0, 1.8, 4.0, 1.8])];
        let g = [canh(&that)];
        let cd = CaiDat::default();
        let don = khop(&g, cd, &CAC_DANG)[0];
        let gh = khop_ghep(&g, cd, &don, 3).unwrap();
        println!("đơn {don:?}\n{gh:?}");
        assert!(gh.lech_bong < 0.05, "{gh:?}");
    }

    #[test]
    fn khoang_cach() {
        let a = khoi(Dang::Hop, [5.0, 5.0, 0.0, 2.0, 2.0, 1.0]);
        assert!(cach(&a, &khoi(Dang::Hop, [7.5, 5.0, 0.0, 2.0, 2.0, 1.0])) > 0.35);
        assert!(cach(&a, &khoi(Dang::Tru, [7.0, 5.0, 1.0, 2.0, 0.0, 0.0])) < 0.15);
        assert_eq!(cach(&a, &khoi(Dang::Cau, [12.0, 5.0, 1.0, 0.0, 0.0, 0.0])), 1.0);
    }
}
