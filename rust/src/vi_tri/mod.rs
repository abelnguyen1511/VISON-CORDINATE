//! Hệ thống định vị vật khi dùng nền lưới và tường lưới chuẩn, trọn trong một chương trình: đọc hai camera, khoanh vật bằng mạng mini, khớp khối ra vị trí 3D, chọn chỗ gắp, và đưa ra trang xem.
//!   hinh         hai camera, và xem hình có đổi không        bo (nhin, toan, than)   vị trí 3D của từng vật
//!   luoi_chuan   camera còn đứng đúng chỗ không              trang_thai              gắp được chưa, gắp chỗ nào
//!   trang        trang xem và các số đưa ra
//! Cảnh đứng yên thì gần như không làm gì: chỉ xem hình thô có đổi không, mỗi giây đo lại một vật cho chắc.
mod bo;
mod hinh;
mod luoi_chuan;
mod nhin;
mod than;
mod toan;
mod trang;
mod trang_thai;

use crate::cam::{bay_gio, RONG};
use crate::yolo::Yolo;
use crate::DUNG;
use bo::{BaChieu, CanChinh, Cho};
use hinh::{Chuong, Khung, Mat};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime};
use toan::*;
use trang_thai::{So, TrangThai};

/// Đang có gì đổi thì mỗi lượt đo cách nhau ít nhất chừng này giây
const NHANH: f64 = 0.055;
/// Camera lệch quá chừng này pixel so với lúc cân chỉnh thì coi là đã bị chạm, phải định vị lại (nhỏ hơn thì tự bù)
const CHAM: [f64; 2] = [1.5, 2.5];

/// Các số đã dựng sẵn thành chữ, ai hỏi thì đưa.
#[derive(Default)]
pub struct DuaRa {
    ban: u64,
    gap: String,
    khoi: String,
}
pub struct Chung {
    ngang: Mat,
    tren: Mat,
    /// Reo khi hình của camera nào đó đổi
    doi: Chuong,
    /// Thư mục số liệu của chỗ đặt camera này
    bo: PathBuf,
    ra: (Mutex<Arc<DuaRa>>, Condvar),
    /// Cả hai camera còn thấy nét kẻ đúng chỗ lúc cân chỉnh
    giay: Mutex<bool>,
    luong: [trang::Luong; 2],
    kinh: Mutex<trang::Kinh>,
}
impl Chung {
    fn dua(&self, gap: String, khoi: String) {
        let mut r = self.ra.0.lock().unwrap();
        *r = Arc::new(DuaRa { ban: r.ban + 1, gap, khoi });
        self.ra.1.notify_all();
    }
    fn cho_ra(&self, da: u64, giay: f64) -> Arc<DuaRa> {
        self.ra.1.wait_timeout_while(self.ra.0.lock().unwrap(), Duration::from_secs_f64(giay), |r| r.ban == da).unwrap().0.clone()
    }
}

pub fn mo_xem(bo: PathBuf) -> Arc<Chung> {
    Arc::new(Chung { ngang: Mat::default(), tren: Mat::default(), doi: Chuong::default(), bo, ra: Default::default(), giay: Mutex::new(false), luong: Default::default(), kinh: Default::default() })
}
/// Mở camera và trang xem.
pub fn mo(c: &Arc<Chung>) -> Result<(), String> {
    trang::mo(c)?;
    for (ten, f) in [("ngang", hinh::luong_ngang as fn(&Mat, &Chuong)), ("tren", hinh::luong_tren)] {
        let c = c.clone();
        std::thread::Builder::new().name(ten.into()).spawn(move || f(if ten == "ngang" { &c.ngang } else { &c.tren }, &c.doi)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn doc_json(t: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(t).ok()?).ok()
}
fn luc_tep(t: &Path) -> Option<SystemTime> {
    std::fs::metadata(t).and_then(|m| m.modified()).ok()
}

/// Các lần đo gần nhất của một vật từ lúc nó nằm ở chỗ này: lấy số giữa cho đỡ rung.
type Nho = VecDeque<(Cho, f64)>;
fn giua(q: &Nho, f: impl Fn(&Cho) -> f64) -> f64 {
    trung_vi(&mut q.iter().map(|c| f(&c.0)).collect::<Vec<_>>())
}

/// Trông chừng hai camera: có còn đứng đúng chỗ không, bị chạm thì gọi định vị lại.
#[derive(Default)]
struct Soat {
    /// Mấy lần liền không thấy nét kẻ đúng chỗ; mấy lần liền thấy lệch quá `CHAM`
    hut: [i32; 2],
    lech: [i32; 2],
    luc: f64,
    /// Lần gần nhất cả hai camera đều đúng chỗ
    tot: f64,
    con: Option<Child>,
    lan: i32,
    xong: f64,
}
impl Soat {
    /// Những camera chắc là đã bị chạm.
    fn cham(&self) -> Vec<&'static str> {
        [(0, "camera ngang"), (1, "camera trên")].into_iter().filter(|(i, _)| self.hut[*i] > 2 || self.lech[*i] > 1).map(|k| k.1).collect()
    }
    fn ngo(&self) -> bool {
        self.hut.iter().chain(&self.lech).any(|h| *h > 0)
    }
    fn xem(&mut self, b: &mut BaChieu, ngang: &Khung, tren: &Khung) {
        self.luc = bay_gio();
        let cc = b.cc.clone();
        let y = hinh::sang_tren(tren);
        let h = [Some(luoi_chuan::Hinh { y: &ngang.d[..RONG * crate::cam::CAO], w: RONG, h: crate::cam::CAO, hep: true }), y.as_ref().map(|y| luoi_chuan::Hinh { y, w: bo::RT.0, h: bo::RT.1, hep: false })];
        let cam = [&cc.ngang, &cc.cam0[1]];
        let w = [0, 1].map(|i: usize| luoi_chuan::do_troi(h[i].as_ref()?, cam[i], &cc.meo[i], cc.lech_tuong));
        for i in 0..2 {
            self.hut[i] = if w[i].is_some() { 0 } else { self.hut[i] + 1 };
            self.lech[i] = if w[i].is_some_and(|w| w.iter().any(|x| x.abs() * cam[i].k[0][0] > CHAM[i])) { self.lech[i] + 1 } else { 0 };
        }
        if self.cham().is_empty() {
            b.bu_troi(w);
        }
        if !self.ngo() {
            self.tot = self.luc;
        }
    }
    /// Định vị lại bằng can_chinh.py --cho (vài giây), chạy riêng. yen: cảnh đã yên bao lâu.
    fn dinh_vi_lai(&mut self, yen: f64) {
        let n = bay_gio();
        if let Some(Ok(Some(r))) = self.con.as_mut().map(|c| c.try_wait()) {
            (self.lan, self.con, self.xong) = (if r.success() { 0 } else { self.lan + 1 }, None, n);
        }
        if self.con.is_none() && !self.cham().is_empty() && yen > 1.5 && n - self.xong > if self.lan == 0 { 3. } else { f64::min(60., 10. * self.lan as f64) } {
            let l = std::env::var("CAN_CHINH").unwrap_or_default();
            let mut l = l.split('\n');
            self.con = l.next().filter(|l| !l.is_empty()).and_then(|p| Command::new(p).args(l).arg("--cho").stdin(std::process::Stdio::null()).spawn().map_err(|e| eprintln!("không gọi được can_chinh.py: {e}")).ok());
            self.xong = n;
        }
    }
}
impl Drop for Soat {
    fn drop(&mut self) {
        if let Some(c) = &mut self.con {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Vòng đo: chạy tới khi được bảo dừng.
pub fn chay(c: &Chung, mang: &mut Yolo) {
    let (hc, hai_cam) = (c.bo.join("hieu_chinh.json"), c.bo.join("du_lieu/hai_cam.json"));
    let mut b: Option<BaChieu> = None;
    let (mut luc_hc, mut nho, mut tt, mut soat) = (None, <[Nho; 3]>::default(), TrangThai::default(), Soat::default());
    let (mut do_luc, mut do_doi, mut dua_luc, mut reo, mut dau) = (0f64, 0f64, 0f64, 0u64, String::new());
    let (mut ds, mut ms, mut nhip): (Vec<bo::Ra>, f64, VecDeque<f64>) = (vec![], 0., VecDeque::new());
    while !DUNG.load(Ordering::Relaxed) {
        let mut n = bay_gio();
        // số cân chỉnh vừa có bản mới thì đọc lại
        let l = luc_tep(&hc);
        if l != luc_hc && l.is_some() {
            match doc_json(&hc).zip(doc_json(&hai_cam)).and_then(|(a, b)| CanChinh::doc(&a, &b)) {
                Some(cc) => {
                    match &mut b {
                        Some(b) => b.doi_can_chinh(cc),
                        None => b = Some(BaChieu::moi(cc)),
                    }
                    (luc_hc, soat.hut, soat.lech, soat.luc, do_luc) = (l, [0; 2], [0; 2], 0., 0.);
                    nho.iter_mut().for_each(|q| q.clear());
                }
                None => eprintln!("hieu_chinh.json chưa đọc được"),
            }
        }
        let (hong, doi, lac, toi) = {
            let (a, t) = (c.ngang.xem(), c.tren.xem());
            let l: Vec<String> = [("ngang", &a), ("trên", &t)].iter().filter_map(|(k, m)| m.hong().map(|h| format!("camera {k}: {h}"))).collect();
            (l.join("; "), a.doi.max(t.doi), a.lac.max(t.lac), a.toi.min(t.toi))
        };
        let mut ly = if b.is_none() { "chưa cân chỉnh camera".into() } else { hong };
        let mut moi = false;
        if let Some(b) = b.as_mut().filter(|_| ly.is_empty()) {
            let dang_doi = n - doi < 0.35;
            // khung hình của lượt này, nếu có việc cần tới hình
            let mut khung = None;
            let mut lay = || {
                if khung.is_none() {
                    // đang đổi thì khung nào cũng được giữ lại: lấy khung mới nhất đang có, khỏi chờ khung sau
                    let sau = n - if dang_doi { 0.045 } else { 0.02 };
                    c.tren.xin();
                    khung = c.ngang.khung(sau, 0.4).zip(c.tren.khung(sau, 0.4));
                }
                khung.clone()
            };
            let can_soat = n - soat.luc > if soat.ngo() || lac > soat.tot { 0.5 } else if dang_doi || doi > soat.luc { 1.5 } else { 5. };
            if let Some((a, t)) = can_soat.then(&mut lay).flatten() {
                soat.xem(b, &a, &t);
            }
            soat.dinh_vi_lai(n - doi);
            // đang đổi thì đo liền tay; đo chưa đủ, chưa chắc thì đo dày; đủ cả rồi thì một, hai giây mới xem lại một vật
            let thieu = ds.iter().any(|r| r.chac && nho[r.ten].len() < 9);
            let ngo = ds.iter().any(|r| !r.chac) || b.dang_do_lai();
            let nghi = if dang_doi || do_doi < doi { NHANH } else if thieu { 0.1 } else if ngo && n - doi < 8. { 0.3 } else if n - doi < 10. { 1. } else { 2. };
            if n - do_luc >= nghi {
                if let Some(a) = lay().and_then(|(a, t)| hinh::chuan_bi(&a, &t, [(b.cam[0].k, b.cc.meo[0]), (b.cam[1].k, b.cc.meo[1])])) {
                    let t0 = bay_gio();
                    (do_luc, do_doi) = (n, doi);
                    match b.mot_luot(mang, &a) {
                        Ok(r) => ds = r,
                        Err(e) => {
                            eprintln!("{e}");
                            DUNG.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                    for r in &ds {
                        let (q, Some(p)) = (&mut nho[r.ten], &r.cho) else { continue };
                        if q.back().is_some_and(|(k, _)| dai(tru(k.t, p.t)) > 3. || goc(&k.r, &p.r, r.ten) > 5.) {
                            q.clear();
                            b.vua_doi(r.ten);
                        }
                        if !r.lap || q.is_empty() {
                            q.push_back((p.clone(), n));
                        }
                        while q.len() > 9 {
                            q.pop_front();
                        }
                    }
                    for (k, q) in nho.iter_mut().enumerate() {
                        if !ds.iter().any(|r| r.ten == k && r.cho.is_some()) {
                            q.clear();
                        }
                    }
                    n = bay_gio();
                    ms = (n - t0) * 1e3;
                    nhip.push_back(n);
                    moi = true;
                }
            }
        }
        while nhip.front().is_some_and(|l| n - l > 1.) {
            nhip.pop_front();
        }
        // ---- đưa ra
        let cham = soat.cham();
        let nghi = soat.ngo() || lac > soat.tot; // chưa chắc camera còn đứng yên: chưa cho dùng số
        if ly.is_empty() && !cham.is_empty() {
            ly = format!("{} vừa bị chạm, {}", cham.join(" và "), if soat.lan > 1 { "chưa tự định vị lại được: xem tường lưới có bị che không" } else { "đang tự định vị lại, số 3D lúc này chưa dùng được" });
        }
        *c.giay.lock().unwrap() = b.is_some() && cham.is_empty();
        let bang = b.as_ref().filter(|_| ly.is_empty());
        let (mut ba, mut so, mut con) = (vec![], vec![], [false; 3]);
        for r in ds.iter().filter(|_| b.is_some()) {
            let b = b.as_ref().unwrap();
            con[r.ten] = true;
            let chac = r.chac && cham.is_empty() && !nghi;
            let ld = if !r.ly_do.is_empty() { r.ly_do.as_str() } else if !cham.is_empty() { "camera vừa bị chạm" } else if nghi { "đang soát lại chỗ đứng của camera" } else { "" };
            let q = &nho[r.ten];
            let (Some(p), Some(q0)) = (&r.cho, q.front()) else {
                ba.push(json!({"ten": TEN[r.ten], "nhan": NHAN[r.ten], "chac": chac, "ly_do": ld}));
                continue;
            };
            let yen = q.len() >= 3 && n - q0.1 > 0.4;
            let t = std::array::from_fn(|i| giua(q, |c| c.t[i]));
            let g = |f: fn(&Cho) -> f64| tron(giua(q, f), 1);
            let px = |cam: &Cam, d: &[f64; 5], dich: [f64; 2]| nhin::ve(r.ten, &p.r, t, cam, Some(d), dich).into_iter().map(|q| q.into_iter().map(|p| p.map(|x| tron(x, 1))).collect::<Vec<_>>()).collect::<Vec<_>>();
            ba.push(json!({"ten": TEN[r.ten], "nhan": NHAN[r.ten], "chac": chac, "ly_do": ld, "x": tron(t[0], 1), "y": tron(t[1], 1), "z": tron(t[2], 1), "day": g(|c| c.day), "dinh": g(|c| c.dinh), "nghieng": g(|c| c.nghieng), "do_ho": g(|c| c.do_ho),
                "nam": p.nam, "khuat": p.khuat, "ro": p.ro, "chieu": p.chieu, "mep": p.mep.map(|m| m.map(|e| e.map(|e| tron(e, 2)))), "yaw": tron(p.yaw, 1), "khop": tron(p.khop, 2), "yen": yen, "R": p.r.map(|h| h.map(|x| tron(x, 4))), "t": t.map(|x| tron(x, 2)),
                "px": [px(&b.cam[1], &b.cc.meo[1], [0.; 2]), px(&b.cam[0], &b.cc.meo[0], [bo::VUNG[0] as f64, bo::VUNG[1] as f64])]}));
            let v = &hs().vat[r.ten];
            so.push(So {
                ten: r.ten, r: p.r, t, yaw: p.yaw, nghieng: p.nghieng, cach_ban: giua(q, |c| c.do_ho), nam: p.nam, sai: if p.ro { v.sai } else { v.sai.max(3.) }, sai_doc: v.sai_doc.min(if p.chieu || r.ten != BUT { 3. } else { 4.5 }),
                cho_3d: if !chac { Some(format!("chưa đo được độ cao: {ld}")) } else if !yen { Some("đang đo độ cao".into()) } else { None },
            });
        }
        let vat = if let Some(b) = bang {
            tt.cap(&so, con, n, |x| [b.cam[1].chieu(x, Some(&b.cc.meo[1])).map(|v| tron(v, 1)), { let p = b.cam[0].chieu(x, Some(&b.cc.meo[0])); [tron(p[0] + bo::VUNG[0] as f64, 1), tron(p[1] + bo::VUNG[1] as f64, 1)] }])
        } else {
            tt.ngung(n);
            ds.clear();
            vec![]
        };
        let fps = [c.ngang.xem().fps(), c.tren.xem().fps()];
        // cảnh yên thì số đo lúc trước vẫn đúng với hình mới nhất
        let tuoi = ((n - if do_doi < doi { do_luc } else { toi }) * 1e3).round().max(0.);
        let lyj = if ly.is_empty() { Value::Null } else { json!(ly) };
        let ba = json!({"vat": if bang.is_some() || !cham.is_empty() { ba } else { vec![] }, "ly_do": lyj, "ms": [tron(ms, 1)], "kiem": b.as_ref().map(|b| &b.cc.kiem), "tuong": b.as_ref().map(|b| &b.cc.tuong), "nhip": nhip.len(), "tuoi_ms": tuoi});
        // có gì đáng kể đổi thì đưa ra ngay, không thì nửa giây một lần
        let nay = vat.iter().map(|v| format!("{}{}{}{}{}", v.gon["ten"], v.gon["ma"], v.gon["x"], v.gon["y"], v.gon["z"])).collect::<String>() + &ly;
        if moi && (n - doi < 0.5 || ds.iter().any(|r| nho[r.ten].len() < 9)) || nay != dau || n - dua_luc >= 0.5 {
            (dau, dua_luc) = (nay, n);
            let chung = json!({"hop_le": bang.is_some(), "ly_do": lyj, "tuoi_ms": tuoi, "luc": tron(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0., |t| t.as_secs_f64()) - tuoi / 1e3, 3), "fps_trai": fps[0], "fps_tren": fps[1], "vong_giay": nhip.len(), "usb": b.is_some(), "ms": tron(ms, 1)});
            let (mut g, mut d) = (chung.clone(), chung);
            g.as_object_mut().unwrap().extend([("ba_chieu".into(), ba), ("cam".into(), json!(0)), ("nhip".into(), json!(if n - doi < 1. { nhip.len() } else { 0 })), ("vat".into(), vat.iter().map(|v| v.gon.clone()).collect())]);
            d.as_object_mut().unwrap().extend([("don_vi".into(), json!("mm, độ")), ("goc".into(), json!("giao điểm của nền, đường kẻ đậm x = 0 và y = 0")), ("camera".into(), json!([0, 2])), ("vat".into(), vat.into_iter().map(|v| v.du).collect())]);
            c.dua(g.to_string(), d.to_string());
        }
        // ngủ tới lúc có việc
        let cho = if n - doi < 0.35 { NHANH - (n - do_luc) } else if tt.dang_cho(n) || ds.iter().any(|r| nho[r.ten].len() < 9) { 0.1 } else if bang.is_none() { 0.25 } else { 0.5 };
        reo = c.doi.cho((n - doi >= 0.35).then_some(reo), cho.max(0.004));
    }
}
