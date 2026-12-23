//! Hình 3D cuối cùng của vật: khối cơ bản nếu khớp tốt, không thì lăng trụ đáy bất kỳ, hoặc trường độ cao.
//!
//! Dù là dáng nào cũng đọc ra được cùng một kiểu: mỗi cột đứng trên mặt gỗ là một đoạn [đáy, đỉnh].
use crate::hinh_hoc::chieu;
use crate::khop::{khop, CaiDat, GocNhin, Khoi, CAC_DANG};

/// Bản đồ cột trên mặt gỗ, ô nhỏ cạnh `buoc`. Đỉnh 0 là trống.
#[derive(Clone, Debug, Default)]
pub struct BanDo {
    pub x0: f64,
    pub y0: f64,
    pub buoc: f64,
    pub nx: usize,
    pub ny: usize,
    pub dinh: Vec<f32>,
}

impl BanDo {
    pub fn tai(&self, x: f64, y: f64) -> f64 {
        let (i, j) = ((x - self.x0) / self.buoc, (y - self.y0) / self.buoc);
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 || j >= self.ny as f64 {
            return 0.0;
        }
        self.dinh[j as usize * self.nx + i as usize] as f64
    }

    fn tam(&self, i: usize, j: usize) -> (f64, f64) {
        (self.x0 + (i as f64 + 0.5) * self.buoc, self.y0 + (j as f64 + 0.5) * self.buoc)
    }
}

#[derive(Clone, Debug)]
pub enum TuDo {
    LangTru(BanDo),
    TruongCao(BanDo),
}

#[derive(Clone, Debug)]
pub struct HinhVat {
    /// Khối cơ bản khớp nhất: luôn có, dùng khi cần mô tả gọn.
    pub khoi: Khoi,
    /// Dáng tự do, khi khối cơ bản không tả nổi vật.
    pub tu_do: Option<TuDo>,
    /// Mức không khớp của dáng được chọn.
    pub lech: f64,
}

impl HinhVat {
    pub fn cot(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        match &self.tu_do {
            None => self.khoi.cot(x, y),
            Some(TuDo::LangTru(b) | TuDo::TruongCao(b)) => {
                let d = b.tai(x, y);
                (d > 0.0).then_some((0.0, d))
            }
        }
    }

    pub fn dang(&self) -> i32 {
        match self.tu_do {
            None => self.khoi.dang as i32,
            Some(TuDo::LangTru(_)) => 10,
            Some(TuDo::TruongCao(_)) => 11,
        }
    }
}

/// Khung làm việc trên mặt gỗ: bao mặt nạ chiếu xuống z = 0 và z = h.
fn khung(g: &GocNhin, h: f64) -> BanDo {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let (i0, i1) = (crate::hinh_hoc::nghich_dao(&g.tt.h_tai(0.0)), crate::hinh_hoc::nghich_dao(&g.tt.h_tai(h)));
    for j in 0..g.m.h {
        let dong = &g.m.m[j * g.m.w..][..g.m.w];
        let (Some(a), Some(c)) = (dong.iter().position(|&v| v > 0), dong.iter().rposition(|&v| v > 0)) else { continue };
        for i in [a, c] {
            for t in [&i0, &i1] {
                let (x, y) = chieu(t, (g.m.x0 + i as i32) as f64, (g.m.y0 + j as i32) as f64);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
    }
    let buoc = ((b[2] - b[0]).max(b[3] - b[1]) / 160.0).clamp(0.025, 0.1);
    let (x0, y0) = (b[0] - 2.0 * buoc, b[1] - 2.0 * buoc);
    let (nx, ny) = (((b[2] - x0) / buoc) as usize + 3, ((b[3] - y0) / buoc) as usize + 3);
    BanDo { x0, y0, buoc, nx, ny, dinh: vec![0.0; nx * ny] }
}

/// Đáy của lăng trụ cao h: chỗ mà cả chân (z = 0) lẫn đỉnh (z = h) đều chiếu vào trong mặt nạ.
fn day_lang_tru(g: &GocNhin, h: f64, b: &mut BanDo) -> usize {
    let (h0, h1) = (g.tt.h_tai(0.0), g.tt.h_tai(h));
    let mut n = 0;
    for j in 0..b.ny {
        for i in 0..b.nx {
            let (x, y) = b.tam(i, j);
            let (u, v) = chieu(&h0, x, y);
            let trong = g.m.co(u, v) && {
                let (u, v) = chieu(&h1, x, y);
                g.m.co(u, v)
            };
            b.dinh[j * b.nx + i] = if trong { h as f32 } else { 0.0 };
            n += trong as usize;
        }
    }
    n
}

/// Độ cao điểm đầu tiên tia gặp trên bản đồ cột, đi từ độ cao h xuống.
fn gap(b: &BanDo, g: &GocNhin, d: &[f64; 3], h: f64) -> Option<f64> {
    let n = ((h * 2.4 / b.buoc) as usize).clamp(6, 90);
    (0..=n).map(|k| h * (1.0 - k as f64 / n as f64)).find(|z| {
        let t = (z - g.o[2]) / d[2];
        b.tai(g.o[0] + t * d[0], g.o[1] + t * d[1]) >= *z - 1e-9 && b.tai(g.o[0] + t * d[0], g.o[1] + t * d[1]) > 0.0
    })
}

/// Mức không khớp của lăng trụ: phần mặt nạ không giải thích được + lệch với độ cao mạng đo (đã chỉnh hệ số chung).
fn cham_lang_tru(g: &GocNhin, b: &BanDo, h: f64, cd: &CaiDat) -> (f64, f64) {
    let n = g.tia.len();
    let z: Vec<Option<f64>> = g.tia.iter().map(|(d, _)| gap(b, g, d, h)).collect();
    let (mut a, mut c, mut truot) = (0.0, 0.0, 0);
    for (z, (_, d)) in z.iter().zip(&g.tia) {
        match z {
            Some(z) => {
                a += z;
                c += d;
            }
            None => truot += 1,
        }
    }
    let he = if c > 1e-6 { (a / c).clamp(0.4, 2.5) } else { 1.0 };
    let s = 0.06 + cd.sai_cao * h;
    let r: f64 = z.iter().zip(&g.tia).map(|(z, (_, d))| z.map_or(3.0, |z| ((z - he * d).abs() / s).min(3.0))).sum::<f64>() / n as f64;
    let sh = cd.sai_he + 0.12 / h.max(0.1);
    (truot as f64 / n as f64 + cd.tin_cao * (r + 0.5 * (he.ln() / sh).powi(2).min(9.0)), he)
}

fn lang_tru(g: &GocNhin, cd: &CaiDat) -> Option<(BanDo, f64)> {
    let h0 = g.phan_vi(0.9)?.clamp(0.08, 0.7 * g.o[2]);
    let mut b = khung(g, 1.5 * h0);
    let mut thu = |h: f64| if day_lang_tru(g, h, &mut b) < 6 { 9.0 } else { cham_lang_tru(g, &b, h, cd).0 };
    let ds: Vec<f64> = (0..16).map(|i| h0 * (0.6 + 0.06 * i as f64)).collect();
    let e: Vec<f64> = ds.iter().map(|&h| thu(h)).collect();
    let i = (0..ds.len()).min_by(|&a, &b| e[a].total_cmp(&e[b])).unwrap();
    let (mut tot, mut h) = (e[i], ds[i]);
    for k in -4..=4 {
        let q = ds[i] + 0.012 * k as f64 * h0;
        let v = thu(q);
        if v < tot {
            (tot, h) = (v, q);
        }
    }
    if day_lang_tru(g, h, &mut b) < 6 {
        return None;
    }
    Some((b, tot))
}

/// Đưa từng điểm nhìn thấy về đúng chỗ theo độ cao mạng đo (nhân hệ số he), ghi độ cao lớn nhất mỗi cột.
fn truong_cao(g: &GocNhin, z: &[f32], he: f64) -> BanDo {
    let dinh = z.iter().zip(&g.m.m).filter(|t| *t.1 > 0).map(|t| *t.0).fold(0.0f32, f32::max) as f64 * he;
    let mut b = khung(g, dinh.clamp(0.08, 0.7 * g.o[2]));
    // lấy dày hơn pixel để không bị thủng
    let day = 3;
    for j in 0..g.m.h {
        for i in 0..g.m.w {
            let k = j * g.m.w + i;
            if g.m.m[k] == 0 {
                continue;
            }
            let zz = (z[k] as f64 * he).max(0.03);
            for s in 0..day * day {
                let (u, v) = (((s % day) as f64 + 0.5) / day as f64 - 0.5, ((s / day) as f64 + 0.5) / day as f64 - 0.5);
                let d = g.tt.tia((g.m.x0 + i as i32) as f64 + u, (g.m.y0 + j as i32) as f64 + v);
                let t = (zz - g.o[2]) / d[2];
                let (x, y) = ((g.o[0] + t * d[0] - b.x0) / b.buoc, (g.o[1] + t * d[1] - b.y0) / b.buoc);
                if x >= 0.0 && y >= 0.0 && x < b.nx as f64 && y < b.ny as f64 {
                    let o = &mut b.dinh[y as usize * b.nx + x as usize];
                    *o = o.max(zz as f32);
                }
            }
        }
    }
    let r = (0.25 / b.buoc).round() as usize;
    lap(&mut b, r);
    b
}

/// Lấp khe hẹp giữa các điểm: nở rồi co (phép đóng) theo hai chiều.
fn lap(b: &mut BanDo, r: usize) {
    let qua = |a: &[f32], nx: usize, ny: usize, lon: bool| -> Vec<f32> {
        let chon = |x: f32, y: f32| if lon { x.max(y) } else { x.min(y) };
        let mut t = vec![0f32; a.len()];
        for j in 0..ny {
            for i in 0..nx {
                let (p, q) = (i.saturating_sub(r), (i + r).min(nx - 1));
                t[j * nx + i] = a[j * nx + p..=j * nx + q].iter().copied().reduce(chon).unwrap();
            }
        }
        let mut u = vec![0f32; a.len()];
        for j in 0..ny {
            let (p, q) = (j.saturating_sub(r), (j + r).min(ny - 1));
            for i in 0..nx {
                u[j * nx + i] = (p..=q).map(|k| t[k * nx + i]).reduce(chon).unwrap();
            }
        }
        u
    };
    let no = qua(&b.dinh, b.nx, b.ny, true);
    let co = qua(&no, b.nx, b.ny, false);
    b.dinh.iter_mut().zip(co).for_each(|(a, c)| *a = a.max(c));
}

/// Độ cao sát mép vật bị mạng trộn với nền: lấy lại từ điểm bên trong gần nhất.
fn sach_mep(g: &GocNhin, z: &[f32]) -> Vec<f32> {
    let (w, h) = (g.m.w, g.m.h);
    let mut r = z.to_vec();
    let mut lop = vec![0u8; w * h]; // số lớp tính từ mép vào, tối đa 3
    for l in 1..=2u8 {
        let truoc = lop.clone();
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                if g.m.m[k] == 0 || truoc[k] > 0 {
                    continue;
                }
                let bien = |x: isize, y: isize| x < 0 || y < 0 || x >= w as isize || y >= h as isize || {
                    let q = y as usize * w + x as usize;
                    g.m.m[q] == 0 || truoc[q] > 0
                };
                let (x, y) = (i as isize, j as isize);
                if bien(x - 1, y) || bien(x + 1, y) || bien(x, y - 1) || bien(x, y + 1) {
                    lop[k] = l;
                }
            }
        }
    }
    let lay = |i: usize, j: usize, r: &[f32], lop: &[u8]| -> Option<f32> {
        let mut gan: Option<(usize, f32)> = None;
        for b in j.saturating_sub(4)..(j + 5).min(h) {
            for a in i.saturating_sub(4)..(i + 5).min(w) {
                let q = b * w + a;
                if g.m.m[q] > 0 && lop[q] == 0 {
                    let d = a.abs_diff(i).pow(2) + b.abs_diff(j).pow(2);
                    if gan.is_none_or(|g| d < g.0) {
                        gan = Some((d, r[q]));
                    }
                }
            }
        }
        gan.map(|g| g.1)
    };
    let goc = r.clone();
    for j in 0..h {
        for i in 0..w {
            let k = j * w + i;
            if lop[k] > 0 {
                if let Some(v) = lay(i, j, &goc, &lop) {
                    r[k] = v;
                }
            }
        }
    }
    r
}

/// Dựng hình của một vật từ các góc nhìn (góc đầu tiên là góc mới nhất, có độ cao mạng đo thì tốt hơn).
pub fn dung_hinh(goc: &[GocNhin], cd: CaiDat) -> Option<HinhVat> {
    let ds = khop(goc, cd, &CAC_DANG);
    let khoi = *ds.first()?;
    let mut kq = HinhVat { khoi, tu_do: None, lech: khoi.lech };
    let g = &goc[0];
    if g.tia.is_empty() || goc.len() > 1 {
        return Some(kq);
    }
    let lt = lang_tru(g, &cd);
    let e = lt.as_ref().map_or(9.0, |t| t.1);
    // khối cơ bản mà bóng đã trùng mặt nạ thì tin nó: mặt nạ chính xác hơn độ cao mạng đo nhiều
    if khoi.lech_bong > cd.phat_lang_tru && e + cd.phat_lang_tru < khoi.lech {
        kq.lech = e;
        kq.tu_do = lt.map(|t| TuDo::LangTru(t.0));
    }
    if khoi.lech_bong > cd.phat_truong && e > cd.phat_truong {
        if let Some(z) = &g.cao {
            let he = if khoi.lech < 0.2 { khoi.he } else { 1.0 };
            kq.tu_do = Some(TuDo::TruongCao(truong_cao(g, &sach_mep(g, z), he)));
        }
    }
    Some(kq)
}

/// Dựng riêng từng dáng, để so sánh: 0 khối cơ bản, 1 lăng trụ, 2 trường độ cao. Kèm mức không khớp của lăng trụ.
pub fn dung_thu(goc: &[GocNhin], cd: CaiDat, kieu: i32) -> Option<HinhVat> {
    let khoi = *khop(goc, cd, &CAC_DANG).first()?;
    let g = &goc[0];
    let (tu_do, lech) = match kieu {
        1 => lang_tru(g, &cd).map(|t| (Some(TuDo::LangTru(t.0)), t.1))?,
        2 => (Some(TuDo::TruongCao(truong_cao(g, &sach_mep(g, g.cao.as_ref()?), if khoi.lech < 0.2 { khoi.he } else { 1.0 }))), 0.0),
        _ => (None, khoi.lech),
    };
    Some(HinhVat { khoi, tu_do, lech })
}
