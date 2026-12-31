//! Vật nằm đâu trong không gian: từ một cặp hình ra x, y, z và độ nghiêng của từng vật. Bản Rust của lớp BaChieu trong he_thong/ba_chieu.py (chỉ phần dùng với lưới chuẩn), cùng cách làm, cùng ngưỡng.
//! Bộ giải không được cho biết mặt bàn ở đâu, nên z đọc được là đo thật.
use super::nhin::*;
use super::toan::*;
use crate::cam::bay_gio;
use crate::yolo::Yolo;
use serde_json::Value;
use std::f64::consts::PI;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, OnceLock};

/// Phần hình camera ngang đưa cho mạng: góc và cỡ (16:9), trên hình đã nắn thẳng
pub const VUNG: [usize; 4] = [185, 518, 1270, 714];
pub const RT: (usize, usize) = (1280, 720);
/// Ngưỡng mạng. Mạng chỉ hơi ngờ ở một camera (từ YEU) mà camera kia thấy rõ (từ RO_KIA) thì cũng thử: khối có khớp sát hay không mới là cái quyết định
const NGUONG: f32 = 0.46;
const YEU: f32 = 0.12;
const RO_KIA: f32 = 0.6;
/// Phần viền phải khớp để báo "chắc", để còn bám tiếp
const CHAC: f64 = 0.85;
const TAM: f64 = 0.6;
/// Nghiêng dưới chừng này độ thì không phân biệt được với nằm phẳng; cách bàn dưới chừng này mm thì coi là nằm trên bàn. Hộp bo tròn mọi phía nên đo kém hơn
const NGHIENG_NHO: [f64; 3] = [2.5, 2.5, 5.];
const SAT_BAN: [f64; 3] = [0.8, 0.8, 1.3];
/// Vật nằm ngoài ±x chừng này mm thì không tính
const RONG_VUNG: f64 = 150.;

pub fn day_dinh(ten: usize, r: &M3, t: V3) -> (f64, f64) {
    hs().vat[ten].khoi.iter().map(|p| cham(r[2], *p) + t[2]).fold((f64::MAX, f64::MIN), |(a, b), z| (a.min(z), b.max(z)))
}

// ---------- hình đưa vào
/// Ba lớp Y U V của một hình, thu nhỏ một nửa.
pub struct Nua {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub w: usize,
}
/// Hình camera trên đủ cỡ, để đọc màu dọc thân bút.
pub struct MauTren {
    pub y: Arc<Vec<u8>>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub cw: usize,
    pub ch: usize,
}
/// Một cặp hình đã chuẩn bị xong. Mọi độ sáng, màu đều ở dải đủ 0 tới 255.
pub struct Anh {
    pub xam: [AnhXam; 2],
    pub nua: [Nua; 2],
    pub tren: MauTren,
}
const VAO: (usize, usize) = (640, 360);
/// Từng điểm của hình vào mạng (đã nắn thẳng) nằm ở đâu trên hình gốc thu nhỏ một nửa.
struct BangNan(Vec<(u32, u8, u8)>);
impl BangNan {
    /// vung: phần hình đã nắn mà mạng xem; goc, co: góc và cỡ (đủ nét) của phần hình gốc có trong `Nua`.
    fn moi(k: &M3, d: &[f64; 5], vung: [f64; 4], goc: [f64; 2], (w, h): (usize, usize)) -> BangNan {
        BangNan((0..VAO.1).flat_map(|j| (0..VAO.0).map(move |i| (i, j))).map(|(i, j)| {
            let (u, v) = (vung[0] + (i as f64 + 0.5) * vung[2] / VAO.0 as f64 - 0.5, vung[1] + (j as f64 + 0.5) * vung[3] / VAO.1 as f64 - 0.5);
            let (a, b) = meo(d, (u - k[0][2]) / k[0][0], (v - k[1][2]) / k[1][1]);
            let x = ((a * k[0][0] + k[0][2] - goc[0] + 0.5) / 2. - 0.5).clamp(0., w as f64 - 1.01);
            let y = ((b * k[1][1] + k[1][2] - goc[1] + 0.5) / 2. - 0.5).clamp(0., h as f64 - 1.01);
            ((y as usize * w + x as usize) as u32, (x.fract() * 256.) as u8, (y.fract() * 256.) as u8)
        }).collect())
    }
    /// Ghi hình vào chỗ `ra` của mạng: ba lớp R G B từ 0 tới 1, cỡ w x h, hình nằm giữa, trên dưới là xám.
    fn nap(&self, n: &Nua, ra: &mut [f32], w: usize, h: usize) {
        ra.fill(114. / 255.);
        let le = (h - VAO.1) / 2;
        let (r, con) = ra.split_at_mut(w * h);
        let (g, b) = con.split_at_mut(w * h);
        for (j, hang) in self.0.chunks_exact(VAO.0).enumerate() {
            let d = (le + j) * w;
            for (i, &(o, fx, fy)) in hang.iter().enumerate() {
                let (o, fx, fy) = (o as usize, fx as i32, fy as i32);
                let lay = |a: &[u8]| {
                    let (p, q) = (&a[o..o + 2], &a[o + n.w..o + n.w + 2]);
                    ((p[0] as i32 * (256 - fx) + p[1] as i32 * fx) * (256 - fy) + (q[0] as i32 * (256 - fx) + q[1] as i32 * fx) * fy) as f32 * (1. / 65536.)
                };
                let (y, u, v) = (lay(&n.y), lay(&n.u) - 128., lay(&n.v) - 128.);
                r[d + i] = (y + 1.402 * v).clamp(0., 255.) * (1. / 255.);
                g[d + i] = (y - 0.344136 * u - 0.714136 * v).clamp(0., 255.) * (1. / 255.);
                b[d + i] = (y + 1.772 * u).clamp(0., 255.) * (1. / 255.);
            }
        }
    }
}
/// Vật mạng thấy: mặt nạ theo cỡ hình đã nắn, và điểm.
pub struct Thay {
    pub m: MatNa,
    pub diem: f32,
}
type CacVat = [Option<Thay>; 3];
fn khoanh(mang: &mut Yolo, bang: &BangNan, n: &Nua, (w, h): (usize, usize)) -> Result<CacVat, String> {
    let (d, z, mw, mh) = mang.chay_tho(|ra, w, h| bang.nap(n, ra, w, h))?;
    let (sx, sy) = (w as f64 / VAO.0 as f64, h as f64 / VAO.1 as f64);
    let mut ds: Vec<(usize, &[f32])> = d.chunks_exact(6).enumerate().filter(|d| d.1[4] >= YEU).collect();
    ds.sort_by(|a, b| b.1[4].total_cmp(&a.1[4]));
    let mut ra: CacVat = [None, None, None];
    for (k, d) in ds {
        let ten = d[5] as usize;
        if ten > 2 || ra[ten].is_some() {
            continue;
        }
        let so = |v: f32, le: f64, s: f64| ((v as f64 - le) * s) as i32;
        let o = [(so(d[0], 0., sx) - 6).max(0), (so(d[1], 12., sy) - 6).max(0), (so(d[2], 0., sx) + 7).min(w as i32), (so(d[3], 12., sy) + 7).min(h as i32)];
        if o[2] - o[0] < 8 || o[3] - o[1] < 8 {
            continue;
        }
        let mut m = vec![0u8; w * h];
        // SAFETY: mặt nạ thứ k đủ mw * mh số; m đủ w * h byte, o nằm trong hình
        if unsafe { vt_mat_na(z[k * mw * mh..][..mw * mh].as_ptr(), mw as i32, mh as i32, sx, sy, o.as_ptr(), w as i32, h as i32, m.as_mut_ptr()) } != 0 {
            ra[ten] = MatNa::moi(m, w, h).map(|m| Thay { m, diem: d[4] });
        }
    }
    Ok(ra)
}

// ---------- cân chỉnh
pub struct CanChinh {
    /// Hai camera lúc cân chỉnh. Camera ngang đã trừ góc của `VUNG`
    pub cam0: [Cam; 2],
    /// Camera ngang theo cả khung hình
    pub ngang: Cam,
    pub meo: [[f64; 5]; 2],
    pub lech_tuong: V3,
    pub kiem: Value,
    pub tuong: Value,
    nan: [BangNan; 2],
}
/// Phần hình gốc của camera ngang được thu nhỏ cho mạng (góc, cỡ): rộng hơn VUNG một chút vì nắn méo làm xê dịch mép
pub const LAY: [usize; 4] = [160, 496, 1320, 736];
impl CanChinh {
    /// j: hieu_chinh.json; hai_cam: hai_cam.json (có số méo thật của camera ngang).
    pub fn doc(j: &Value, hai_cam: &Value) -> Option<CanChinh> {
        let c = |v: &Value| Some(Cam { k: m3(&v["K"])?, r: m3(&v["R"])?, t: v3(&v["t"])? });
        let nam = |v: &Value| { let mut d = [0.; 5]; so(v).iter().zip(&mut d).for_each(|(a, b)| *b = *a); d };
        let (ngang, tren) = (c(&j["ngang"])?, c(&j["tren"])?);
        let meo = [nam(&hai_cam["cam"]["0"]["D"]), nam(&j["tren"]["d"])];
        let mut cat = ngang;
        cat.k[0][2] -= VUNG[0] as f64;
        cat.k[1][2] -= VUNG[1] as f64;
        let nan = [BangNan::moi(&ngang.k, &meo[0], VUNG.map(|v| v as f64), [LAY[0] as f64, LAY[1] as f64], (LAY[2] / 2, LAY[3] / 2)), BangNan::moi(&tren.k, &meo[1], [0., 0., RT.0 as f64, RT.1 as f64], [0.; 2], (RT.0 / 2, RT.1 / 2))];
        Some(CanChinh { cam0: [cat, tren], ngang, meo, lech_tuong: v3(&j["lech_tuong"]).unwrap_or_default(), kiem: j["kiem"].clone(), tuong: j["tuong"].clone(), nan })
    }
}

// ---------- dò từ đầu
fn huong_deu(n: usize, xoay: usize) -> Vec<M3> {
    (0..n).flat_map(|i| {
        let i = i as f64 + 0.5;
        let (ph, th) = ((1. - 2. * i / n as f64).acos(), PI * (1. + 5f64.sqrt()) * i);
        let z = [th.cos() * ph.sin(), th.sin() * ph.sin(), ph.cos()];
        let k = (0..3).min_by(|a, b| z[*a].abs().total_cmp(&z[*b].abs())).unwrap();
        let x = don_vi(cheo(z, E3[k]));
        let y = cheo(z, x);
        (0..xoay).map(move |a| {
            let a = a as f64 * 2. * PI / xoay as f64;
            let u = cong(lan(x, a.cos()), lan(y, a.sin()));
            tu_cot(u, cheo(z, u), z)
        })
    }).collect()
}
/// Các hướng cần thử của một vật: khi nằm trên bàn (mỗi mặt lớn úp xuống, xoay đủ vòng; vật hầu như lúc nào cũng nằm như vậy), và mọi hướng trong không gian.
fn cac_huong(ten: usize) -> &'static [Vec<M3>; 2] {
    static H: OnceLock<[[Vec<M3>; 2]; 3]> = OnceLock::new();
    &H.get_or_init(|| std::array::from_fn(|ten| {
        let nen: Vec<M3> = if ten == BUT { vec![E3] } else {
            hs().vat[ten].tua.iter().map(|(n, _)| {
                let v = cheo(*n, [0., 0., -1.]);
                let l = dai(v);
                quay(lan(if l > 1e-6 { lan(v, 1. / l) } else { [1., 0., 0.] }, (-n[2]).clamp(-1., 1.).acos()))
            }).collect()
        };
        let nam = nen.iter().flat_map(|r| (0..24).map(|a| nhan(&quay([0., 0., (15. * a as f64).to_radians()]), r))).collect();
        [nam, match ten {
            0 => huong_deu(120, 16),
            BUT => huong_deu(400, 1).iter().map(|r| tu_cot(cot(r, 2), cot(r, 0), cot(r, 1))).collect(), // bút tròn xoay: chỉ cần rải hướng của trục dọc
            _ => huong_deu(100, 12),
        }]
    }))[ten]
}
fn loc(mut l: Vec<(f64, M3, V3)>, ten: usize, n: usize, do_: f64, mm: f64) -> Vec<(M3, V3)> {
    l.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut ra: Vec<(M3, V3)> = vec![];
    for (_, r, t) in l {
        if ra.iter().all(|j| goc(&r, &j.0, ten) > do_ || dai(tru(t, j.1)) > mm) {
            ra.push((r, t));
            if ra.len() == n {
                break;
            }
        }
    }
    ra
}
/// Mấy luồng cho việc dò từ đầu
const LUONG: i32 = 2;
/// Chưa biết vật xoay thế nào: thử các hướng `h` rồi chỉnh kỹ dần các hướng tốt nhất.
fn tim(n: &[Nhin; 2], ten: usize, x: V3, h: &[M3]) -> (M3, V3) {
    let l = loc(lm(n, ten, &h.iter().map(|r| (*r, x)).collect::<Vec<_>>(), true, 3, 4, 30, LUONG), ten, 24, 15., 1e9);
    let l = loc(lm(n, ten, &l, false, 8, 2, 50, LUONG), ten, 6, 5., 3.);
    loc(lm(n, ten, &l, false, 25, 1, 100, LUONG), ten, 1, 12., 1e9)[0]
}
/// Các chỗ đoán, và có coi như chân vật bị che không.
type DoLai = Vec<(M3, V3, bool)>;
/// Dò chỗ nằm từ đầu, thử lần lượt: vật nằm trên bàn; mọi hướng trong không gian; và chân vật bị thứ đứng trước che.
fn do_lai(kin: &[Nhin; 2], ten: usize, x: V3, xam: &[AnhXam; 2]) -> DoLai {
    let [nam, het] = cac_huong(ten);
    let mut a = tim(kin, ten, x, nam); // luôn thử trước với giả thiết thấy trọn vật
    let mut k = khop2(kin, ten, &a.0, a.1);
    if 0.5 < k && k < 0.9 {
        // mép thật trên cả hai ảnh trùng khối: đúng chỗ rồi, chỉ là đường khoanh chưa sát, khỏi dò tiếp
        if let Some(m) = tinh_chinh(kin, xam, ten, &a.0, a.1, DAN).filter(|m| m.lech() < 0.16 && m.phan > 0.4) {
            return vec![(m.r, m.t, false)];
        }
    }
    if k < 0.9 {
        let b = tim(kin, ten, x, het);
        let kb = khop2(kin, ten, &b.0, b.1);
        if kb > k {
            (a, k) = (b, kb);
        }
    }
    let mut ra = vec![(a.0, a.1, false)];
    if k < 0.8 {
        let c = tim(&[kin[0].che_chan(), kin[1].clone()], ten, x, het);
        ra.push((c.0, c.1, true));
    }
    ra
}

/// Vật gần như nằm phẳng: dựng cho mặt tựa song song mặt bàn rồi tính lại chỗ. Kích thước khối cho biết tâm phải cao bao nhiêu khi nằm trên bàn.
/// lai: tính lại chỗ theo mép thật. Trả về (R, t, cách bàn đo được, có nằm trên bàn không), hoặc None nếu vật nghiêng thật.
fn tua(n: &[Nhin; 2], ten: usize, r: &M3, t: V3, lai: impl Fn(&M3, V3) -> Option<Mep>) -> Option<(M3, V3, f64, bool)> {
    let (lech, x) = if ten == BUT {
        let a = cot(r, 0);
        (a[2].abs().min(1.).asin().to_degrees(), cheo(a, don_vi([a[0], a[1], 0.])))
    } else {
        let m = hs().vat[ten].tua.iter().min_by(|a, b| cham(r[2], a.0).total_cmp(&cham(r[2], b.0)))?.0;
        let a = mv(r, m);
        ((-a[2]).clamp(-1., 1.).acos().to_degrees(), cheo(a, [0., 0., -1.]))
    };
    if lech > NGHIENG_NHO[ten] {
        return None;
    }
    let r = nhan(&quay(lan(x, lech.to_radians() / dai(x).max(1e-9))), r);
    let cao = if ten == BUT { hs().co_but } else { -day_dinh(ten, &r, [0.; 3]).0 }; // điểm thấp nhất của khối chạm bàn
    let t = lai(&r, t).map_or_else(|| lm1(n, ten, &[(r, t)], true, 12).1, |m| m.t);
    let ho = t[2] - cao;
    let nam = ho.abs() < SAT_BAN[ten];
    Some((r, if nam { [t[0], t[1], cao] } else { t }, ho, nam))
}
/// Tia nhìn có đi qua khoảng không trên nền, trước tường không.
fn trong_vung((o, d): (V3, V3)) -> bool {
    (0..111).map(|i| cong(o, lan(d, 150. + 5. * i as f64))).any(|p| p[0].abs() < RONG_VUNG && p[1] > -140. && p[1] < 145. && p[2] > 0. && p[2] < 115.)
}

// ---------- kết quả một vật
#[derive(Clone)]
pub struct Cho {
    pub r: M3,
    pub t: V3,
    pub day: f64,
    pub dinh: f64,
    pub yaw: f64,
    pub nghieng: f64,
    pub khop: f64,
    pub khuat: bool,
    /// Khối trùng mép thật trên ảnh
    pub ro: bool,
    /// Đã phân biệt rõ đầu nào ra đầu nào
    pub chieu: bool,
    pub mep: Option<[Option<f64>; 3]>,
    pub do_ho: f64,
    pub nam: bool,
}
#[derive(Clone)]
pub struct Ra {
    pub ten: usize,
    pub chac: bool,
    pub ly_do: String,
    pub cho: Option<Cho>,
    /// Vật nằm yên, lượt này không đo lại nó: số của lượt trước
    pub lap: bool,
}
fn chua(ten: usize, ly: &str) -> Option<Ra> {
    Some(Ra { ten, chac: false, ly_do: ly.into(), cho: None, lap: false })
}
struct Cu {
    r: M3,
    t: V3,
    x: V3,
    che: bool,
}
/// Tâm và diện tích mặt nạ của một vật trên từng camera, đủ để biết nó có vừa động đậy không.
type Van = [Option<([f64; 2], f64)>; 2];
fn van_the(a: &Van, b: &Van) -> bool {
    a.iter().zip(b).all(|k| match k {
        (None, None) => true,
        (Some(a), Some(b)) => (a.0[0] - b.0[0]).abs().max((a.0[1] - b.0[1]).abs()) < 1. && (a.1 / b.1 - 1.).abs() < 0.015,
        _ => false,
    })
}
/// Những gì nhớ về một vật giữa hai lượt.
#[derive(Default)]
struct Nho {
    cu: Option<Cu>,
    hoi: f64,
    ro: f64,
    lat: f64,
    chieu: bool,
    /// Dò mọi hướng mấy lần liền không ra, ở chỗ nào
    truot: Option<(V3, i32)>,
    /// Hai mặt nạ lúc bắt đầu nằm yên, kết quả lần đo gần nhất, đã đo mấy lần liền
    giu: Option<(Van, Ra, i32)>,
}
pub struct BaChieu {
    pub cc: Arc<CanChinh>,
    pub cam: [Cam; 2],
    pub troi: [Option<V3>; 2],
    nho: [Nho; 3],
    /// Việc dò từ đầu đang chạy ở luồng riêng: vật nào, ở chỗ nào. Rất nặng nên mỗi lúc chỉ dò cho một vật
    viec: Option<(usize, V3, Receiver<DoLai>)>,
    luot: usize,
}
/// Mọi thứ của một lượt mà các vật cùng đọc.
struct Luot<'a> {
    m: [CacVat; 2],
    cam: [Cam; 2],
    meo: [f64; 5],
    a: &'a Anh,
    /// Mỗi vật cách từng camera bao xa, để biết hai vật kề nhau trên hình thì vật nào che vật nào
    xa: [Option<[f64; 2]>; 3],
}
impl Luot<'_> {
    /// Mặt nạ của các vật khác trên một hình.
    fn khac(&self, i: usize, ten: usize) -> Vec<&MatNa> {
        (0..3).filter(|k| *k != ten).filter_map(|k| self.m[i][k].as_ref().map(|v| &v.m)).collect()
    }
}

impl BaChieu {
    pub fn moi(cc: CanChinh) -> BaChieu {
        // SAFETY: chỉ đặt số luồng của OpenCV
        unsafe { vt_mo() };
        BaChieu { cam: cc.cam0, cc: Arc::new(cc), troi: [None; 2], nho: Default::default(), viec: None, luot: 0 }
    }
    pub fn doi_can_chinh(&mut self, cc: CanChinh) {
        // việc dò đang chạy dở là dò với số cũ: bỏ luôn, khỏi bắt vật chờ nó xong
        (self.cam, self.cc, self.troi, self.nho, self.viec) = (cc.cam0, Arc::new(cc), [None; 2], Default::default(), None);
    }
    pub fn dang_do_lai(&self) -> bool {
        self.viec.is_some()
    }
    /// Vật vừa sang chỗ mới: so lại hai hướng ngay, trước khi báo là yên.
    pub fn vua_doi(&mut self, ten: usize) {
        self.nho[ten].lat = 0.;
    }
    /// Nhận độ trôi vừa đo của hai camera: xoay lại chừng đó, trộn với lần trước cho êm.
    pub fn bu_troi(&mut self, w: [Option<V3>; 2]) {
        for i in 0..2 {
            if let Some(w) = w[i] {
                self.troi[i] = Some(self.troi[i].map_or(w, |t| cong(lan(t, 0.6), lan(w, 0.4))));
            }
            if let Some(w) = self.troi[i] {
                self.cam[i] = self.cc.cam0[i].xoay(w);
            }
        }
    }

    pub fn mot_luot(&mut self, mang: &mut Yolo, a: &Anh) -> Result<Vec<Ra>, String> {
        let mut m = [khoanh(mang, &self.cc.nan[0], &a.nua[0], (VUNG[2], VUNG[3]))?, khoanh(mang, &self.cc.nan[1], &a.nua[1], RT)?];
        for ten in 0..3 {
            let d = [0, 1].map(|i: usize| m[i][ten].as_ref().map_or(0., |t| t.diem));
            for i in 0..2 {
                if d[i] < NGUONG && d[1 - i] < RO_KIA {
                    m[i][ten] = None;
                }
            }
        }
        let co: Vec<usize> = (0..3).filter(|k| m[0][*k].is_some() || m[1][*k].is_some()).collect();
        let cam = self.cam;
        let xa = std::array::from_fn(|k| {
            let (a, b) = m[0][k].as_ref().zip(m[1][k].as_ref()).filter(|_| co.len() > 1)?;
            let (x, cach) = giao(&[cam[0].tia(a.m.tam), cam[1].tia(b.m.tam)]);
            (cach < 25.).then(|| cam.map(|c| dai(tru(x, c.tam()))))
        });
        let l = Luot { m, cam, meo: self.cc.meo[1], a, xa };
        self.luot += 1;
        let mut ra: Vec<Ra> = vec![];
        for (i, &ten) in co.iter().enumerate() {
            let t: Van = [0, 1].map(|i: usize| l.m[i][ten].as_ref().map(|t| (t.m.tam, t.m.dien)));
            let yen = self.nho[ten].giu.take().filter(|g| van_the(&t, &g.0));
            if let Some(g) = yen.as_ref().filter(|g| g.2 >= 5 && self.viec.as_ref().is_none_or(|v| v.0 != ten) && self.luot % co.len() != i) {
                // vật nằm yên, đã đo đủ: mỗi lượt chỉ đo lại một vật
                ra.push(Ra { lap: true, ..g.1.clone() });
                self.nho[ten].giu = yen;
                continue;
            }
            if let Some(r) = self.mot_vat(ten, &l) {
                self.nho[ten].giu = Some(yen.map_or((t, r.clone(), 1), |g| (g.0, r.clone(), g.2 + 1)));
                ra.push(r);
            }
        }
        for k in 0..3 {
            if !co.contains(&k) {
                self.nho[k].giu = None;
            }
            if !ra.iter().any(|r| r.ten == k && r.cho.is_some()) {
                self.nho[k].cu = None;
            }
        }
        // vật đang dò mà đã biến mất thì bỏ kết quả, đừng để nó chặn việc dò vật khác
        if self.viec.as_ref().is_some_and(|v| !co.contains(&v.0) && !matches!(v.2.try_recv(), Err(TryRecvError::Empty))) {
            self.viec = None;
        }
        Ok(ra)
    }

    fn mot_vat(&mut self, ten: usize, l: &Luot) -> Option<Ra> {
        let co = [0, 1].map(|i: usize| l.m[i][ten].as_ref());
        if ten == BUT && co[1].is_some_and(|m| m.diem >= RO_KIA) && co[0].is_none_or(|m| m.diem < NGUONG) {
            if let Some(r) = self.tu_tren(l) {
                return Some(r);
            }
        }
        let (Some(m0), Some(m1)) = (co[0], co[1]) else {
            let i = co[0].is_none() as usize;
            // thứ gì đó ngoài bàn hay sau tường thì thôi
            return if trong_vung(l.cam[i].tia(co[i]?.m.tam)) { chua(ten, ["chỉ camera ngang thấy", "chỉ camera trên thấy"][i]) } else { None };
        };
        let luc = bay_gio();
        let mot = |i: usize, m: &MatNa| {
            // vật khác nằm xa camera hơn thì không che được vật này: mép giáp nó vẫn dùng
            let xa_hon = |k: usize| l.xa[k].zip(l.xa[ten]).is_some_and(|(k, t)| k[i] > t[i] + 5.);
            let khac = |sau: bool| (0..3).filter(|k| *k != ten && xa_hon(*k) == sau).filter_map(|k| l.m[i][k].as_ref().map(|v| &v.m)).collect::<Vec<_>>();
            Nhin::moi(m, l.cam[i], &khac(false), &khac(true))
        };
        let kin = [mot(0, &m0.m), mot(1, &m1.m)];
        let (x, cach) = giao(&[kin[0].tia(), kin[1].tia()]);
        if !(cach <= 25.) || x.iter().any(|v| !v.is_finite()) {
            return chua(ten, "hai camera khoanh hai chỗ khác nhau");
        }
        if kin.iter().any(|n| n.vien.len() < 40) {
            return chua(ten, "vật bị che hoặc ra ngoài hình");
        }
        let che_n = || [kin[0].che_chan(), kin[1].clone()];
        let s = &mut self.nho[ten];
        let mut n = if s.cu.as_ref().is_some_and(|c| c.che) { che_n() } else { kin.clone() };
        let (mut p, mut k): (Option<(M3, V3)>, f64) = (None, 0.);
        if let Some(cu) = &s.cu {
            let d = tru(x, cu.x);
            let q = lm1(&n, ten, &[(cu.r, cu.t), (cu.r, cong(cu.t, d))][..if dai(d) < 0.4 { 1 } else { 2 }], false, 12); // vật nằm yên thì hai chỗ đoán là một
            k = khop2(&n, ten, &q.0, q.1);
            p = Some(q);
        }
        let ro = s.ro > luc - 1. && k > 0.65; // lượt trước khối trùng mép thật trên ảnh: mặt nạ có dính bóng tối cũng không phải dò lại
        let lan_truot = s.truot.filter(|t| dai(tru(t.0, x)) <= 5.).map_or(0, |t| t.1); // vật sang chỗ khác: thử lại từ đầu
        let mut moi: Option<DoLai> = None;
        if self.viec.as_ref().is_some_and(|v| v.0 == ten) {
            let v = self.viec.as_ref().unwrap();
            match v.2.try_recv() {
                Err(TryRecvError::Empty) => {}
                r => {
                    moi = Some(r.unwrap_or_default()).filter(|_| dai(tru(v.1, x)) < 5.); // trong lúc dò mà vật đã đi chỗ khác thì bỏ
                    self.viec = None;
                }
            }
        } else if !ro && (k < 0.8 || n[0].day.is_some()) && self.viec.is_none() && luc - s.hoi > if k < 0.8 { 0.7 * f64::powi(2., lan_truot.min(3)) } else { 2. } {
            // dò từ đầu rất nặng: vật dò mãi không ra thì thưa dần
            let (g, nhan) = channel();
            let (kin, xam) = (kin.clone(), l.a.xam.clone());
            std::thread::spawn(move || {
                // SAFETY: chỉ hạ mức ưu tiên của chính luồng này
                unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 5) };
                let _ = g.send(do_lai(&kin, ten, x, &xam));
            });
            self.viec = Some((ten, x, nhan));
        }
        if let Some(ds) = moi {
            for (r, t, che) in ds {
                let n2 = if che { che_n() } else { kin.clone() };
                let k2 = khop2(&n2, ten, &r, t);
                if if che { k2 > k.max(0.8) && n2[0].khuat(ten, &r, t) > 3. } else { p.is_none() || k2 > k.max(0.8) || n[0].day.is_none() && k2 > k } {
                    (p, k, n) = (Some((r, t)), k2, n2);
                }
            }
            (s.hoi, s.truot) = (bay_gio(), Some((x, if k >= 0.8 { 0 } else { lan_truot + 1 })));
        }
        if let Some(q) = p.filter(|_| !ro && n[0].day.is_none() && 0.7 < k && k < 0.93) {
            // khớp tạm được: có khi chỉ vì chân vật bị che chút ít, kéo khối cao lên
            let che = che_n();
            let q = lm1(&che, ten, &[q, (q.0, tru(q.1, [0., 0., 3.]))], false, 15);
            let k2 = khop2(&che, ten, &q.0, q.1);
            if k2 > k + 0.04 && che[0].khuat(ten, &q.0, q.1) > 3. {
                (p, k, n) = (Some(q), k2, che);
            }
        }
        let Some((mut r, mut t)) = p.filter(|_| k >= TAM) else { return chua(ten, "khối chưa khớp với hình") };
        if ten == HOP && r[2][2] < 0. {
            // hộp úp hay ngửa thì vỏ ngoài như nhau: lấy chiều mặt trên quay lên, điểm gắp tính theo chiều đó
            let q = lm1(&n, ten, &[(nhan(&r, &[[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]), t)], false, 25);
            let k2 = khop2(&n, ten, &q.0, q.1);
            if k2 > k - 0.1 {
                (r, t, k) = (q.0, q.1, k2);
            }
        }
        let che = n[0].day.is_some();
        s.cu = Some(Cu { r, t, x, che });
        let xam = &l.a.xam;
        let chinh = |r: &M3, t: V3| tinh_chinh(&n, xam, ten, r, t, DAN).or_else(|| tinh_tren(&n, xam, ten, r, t, &[8., 5., 3.]));
        let mut me = if k > 0.65 { chinh(&r, t) } else { None };
        if k > 0.65 && luc - s.lat > 1.5 {
            // vật gần giống nhau khi quay nửa vòng: mặt nạ khó phân biệt, mép thật thì rõ
            s.lat = luc;
            let mut nguoc = if ten == BUT { super::than::chinh(&l.a.tren, &l.cam[1], &l.meo, &r, t).map(|d| d.1) } else { None }; // bút thì hỏi màu dọc thân trước, không rõ mới so mép
            s.chieu = nguoc.is_some();
            if nguoc != Some(false) {
                let (r2, t2) = lm1(&n, ten, &[(if ten == BUT { nhan(&r, &NUA_VONG) } else { nhan(&NUA_VONG, &r) }, t)], false, 25);
                let m2 = chinh(&r2, t2);
                if nguoc.is_none() {
                    if let (Some(a), Some(b)) = (&me, &m2) {
                        let (d1, d2, dem) = so_hai_cho(&n, xam, ten, (a.r, a.t), (b.r, b.t));
                        s.chieu = dem > 12 && d1.min(d2) < 0.8 * d1.max(d2);
                        nguoc = Some(dem > 12 && d2 < d1 * 0.8);
                    } else {
                        nguoc = Some(m2.is_some() && me.is_none());
                    }
                }
                if nguoc == Some(true) {
                    (me, r, t) = (m2, r2, t2);
                    k = khop2(&n, ten, &r, t);
                    s.cu = Some(Cu { r, t, x, che });
                }
            }
        }
        let ro = me.as_ref().is_some_and(|m| m.lech() < 0.16 && m.phan > 0.4);
        if ro && me.as_ref().is_some_and(|m| m.e[0].is_some()) {
            s.ro = luc;
        }
        let chieu = s.chieu;
        ket(ten, &n, xam, r, t, k, me, ro, chieu, false)
    }

    /// Bút chĩa gần thẳng vào camera ngang thì mạng không nhận ra trên hình đó. Coi như bút nằm trên bàn, dựng chỗ nằm từ hình camera trên, rồi chỉ nhận nếu trên hình camera ngang có mép thật
    /// ở đúng chỗ khối phải hiện ra. Bút được kê cao hay nhấc lên thì mép không trùng, nên không nhận nhầm.
    fn tu_tren(&mut self, l: &Luot) -> Option<Ra> {
        let (ten, cao, xam) = (BUT, hs().co_but, &l.a.xam);
        let n1 = Nhin::moi(&l.m[1][ten].as_ref()?.m, l.cam[1], &l.khac(1, ten), &[]);
        if n1.vien.len() < 40 {
            return None;
        }
        let ([x, y], rong, hep, a) = hop_nho(&n1.vien.iter().map(|p| n1.cam.roi(*p, cao)).collect::<Vec<_>>());
        if !(90. < rong && rong < 150.) || hep > 30. {
            return None; // khuất bớt thì không dựng được
        }
        let mut ung: Vec<(Mep, Nhin)> = vec![];
        for h in [a, a + PI] {
            let r = quay([0., 0., h]);
            let t = lm1(&[n1.clone()], ten, &[(r, [x, y, cao])], true, 8).1;
            let t = [t[0], t[1], cao];
            // bóng của khối trên hình camera ngang, dùng thay mặt nạ của mạng
            let Some(n0) = MatNa::cua_khoi(ten, &r, t, &l.cam[0], VUNG[2], VUNG[3]).map(|m| Nhin::moi(&m, l.cam[0], &l.khac(0, ten), &[])).filter(|n| n.vien.len() >= 40) else { continue };
            let hai = [n0, n1.clone()];
            if let Some(m) = tinh_chinh(&hai, xam, ten, &r, t, DAN) {
                let [n0, _] = hai;
                ung.push((m, n0));
            }
        }
        let m0 = ung.first()?.0;
        let mut nguoc = super::than::chinh(&l.a.tren, &l.cam[1], &l.meo, &m0.r, m0.t).map(|d| d.1);
        let mut chieu = nguoc.is_some();
        if ung.len() > 1 {
            if nguoc.is_none() {
                let m1 = ung[1].0;
                let (d1, d2, _) = so_hai_cho(&[ung[1].1.clone(), n1.clone()], xam, ten, (m0.r, m0.t), (m1.r, m1.t));
                (chieu, nguoc) = (d1.min(d2) < 0.8 * d1.max(d2), Some(d2 < d1));
            }
        } else if nguoc == Some(true) {
            return None; // chỉ dựng được một chiều mà màu lại nói ngược
        }
        self.nho[ten].chieu = chieu;
        let (me, n0) = ung.swap_remove((nguoc == Some(true)) as usize);
        let k = n1.khop(ten, &me.r, me.t);
        if !(me.lech() < 0.2 && me.phan > 0.4 && k > 0.65) {
            return None;
        }
        ket(ten, &[n0, n1], xam, me.r, me.t, k, Some(me), true, chieu, true)
    }
}

/// Từ khối đã khớp ra kết quả của một vật. bat_buoc: chỗ này dựng từ giả thiết vật nằm trên bàn, nên phải ra đúng là nằm trên bàn mới nhận.
#[allow(clippy::too_many_arguments)]
fn ket(ten: usize, n: &[Nhin; 2], xam: &[AnhXam; 2], mut r: M3, mut t: V3, k: f64, me: Option<Mep>, mut ro: bool, chieu: bool, bat_buoc: bool) -> Option<Ra> {
    if let Some(m) = &me {
        (r, t) = (m.r, m.t);
    }
    let tren = me.as_ref().is_some_and(|m| m.e[0].is_none()); // chỉ chỉnh được theo camera trên
    let mut kq = tua(n, ten, &r, t, |r, t| if me.is_none() { None } else if tren { tinh_tren(n, xam, ten, r, t, &[3.]) } else { tinh_chinh(n, xam, ten, r, t, DAN_TUA) });
    let nam = kq.as_ref().is_some_and(|q| q.3);
    if tren {
        ro = ro && nam; // độ cao chưa có mép nào xác nhận: chỉ tin khi vật nằm trên bàn
        if let Some(q) = kq.as_mut().filter(|_| ro) {
            // biết chắc độ cao rồi thì chỉnh lại x, y theo đúng độ cao đó
            if let Some(m) = tinh_tren(n, xam, ten, &q.0, q.1, &[3.]) {
                (q.0, q.1) = (m.r, m.t);
            }
        }
    }
    if bat_buoc && !nam {
        return None;
    }
    if let Some(q) = &kq {
        (r, t) = (q.0, q.1);
    }
    if ten == BUT && r[2][0].abs() < 0.9 {
        // bút tròn, xoay quanh trục thì hình không đổi: lấy cách xoay có mặt trên quay lên, điểm gắp tính theo đó
        let a = cot(&r, 0);
        let y = don_vi(cheo([0., 0., 1.], a));
        r = tu_cot(a, y, cheo(a, y));
    }
    let ((day, dinh), a) = (day_dinh(ten, &r, t), cot(&r, 0));
    let nghieng = if ten == BUT { a[2].clamp(-1., 1.).asin().to_degrees().abs() } else { r[2][2].abs().min(1.).acos().to_degrees() };
    let (m0, m1) = (n[0].cham_mep.min(n[1].cham_mep), n[0].cham_mep.max(n[1].cham_mep)); // một camera thấy trọn vật, camera kia hụt một góc mà vẫn khớp sát thì số vẫn tin được
    let ngoai = m0 > 0.03 || m1 > if k >= 0.95 { 0.25 } else { 0.03 };
    let do_ho = kq.as_ref().map_or(day, |q| q.2);
    let chim = do_ho < -1.2; // thấp hơn mặt bàn là chuyện không thể có: khớp nhầm hướng, hay cân chỉnh đã lệch
    let chac = (k >= CHAC || ro) && !ngoai && !chim;
    let ly = if chac { "" } else if ngoai { "vật ra ngoài mép hình" } else if chim { "đo ra thấp hơn mặt bàn, chưa tin được" } else { "khớp chưa sát (bị che hoặc khoanh hỏng)" };
    let cho = Cho { r, t, day, dinh, yaw: a[1].atan2(a[0]).to_degrees(), nghieng, khop: k, khuat: n[0].day.is_some(), ro, chieu, mep: me.map(|m| [m.e[0], m.e[1], Some(m.phan)]), do_ho, nam };
    Some(Ra { ten, chac, ly_do: ly.into(), cho: Some(cho), lap: false })
}
