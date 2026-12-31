//! PHÁT HÌNH MÔ PHỎNG như hai camera thật: canh-mo-phong [--ong tam/ong] [--cong 8090] [--may 0.0.0.0] [--nha mo_phong]
//!
//! Bên ngoài chỉ nối với cảnh qua hai ổ cắm, giống hai sợi dây camera:
//!   ngang.sock   camera nhìn ngang: NV12 1640 x 1232, 30 khung mỗi giây, như nvarguscamerasrc qua nvvidconv đưa ra
//!   tren.sock    camera nhìn từ trên: JPEG 4:2:2 1280 x 720, 30 khung mỗi giây, như camera USB ở chế độ MJPG đưa ra
//! Mỗi khung là 24 byte đầu (loại hình 4 chữ, rộng, cao, số thứ tự, số byte, giờ chụp CLOCK_MONOTONIC) rồi tới các byte hình. Không kèm gì khác.
//! Như camera thật: không ai đọc thì không phát, người đọc không kịp thì mất khung, các khung liền nhau khác nhiễu, hai camera chạy theo nhịp riêng.
//!
//! Để nhẹ máy, làm như game:
//!   không có gì đổi thì không vẽ: mỗi camera phát xen nhau mấy khung khác nhiễu đã làm sẵn
//!   vật đang dời thì vẽ nháp, 30 lần mỗi giây; vật dừng thì vẽ lại một lần cho nét
//!   chỉ vẽ, cộng nhiễu và nén lại những ô có đổi
//!
//! Cổng web (mặc định 8090) là "bàn tay" của người thử: xem hai hình, dời vật. Vật thật nằm đâu (/that) cũng chỉ có ở cổng này, dành cho bên chấm. Hệ thống đo chạy
//! trong hộp kín, không có mạng nên không với tới cổng này được.
mod ve;

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

const VAN_TOC: f64 = 260.; // tay dời vật: mm mỗi giây
const NHAC: f64 = 45.; // nhấc cao chừng này, mm
const NHIP_TAY: f64 = 1. / 30.;
const CHO_NET: f64 = 0.15; // vật dừng chừng này giây rồi mới vẽ lại cho nét: người thử có thể còn kéo tiếp
const PHA_DOI: usize = 4; // lúc hình đang đổi chỉ xoay vòng chừng này khung, cho đỡ phải làm lại
const NHIP_XEM: f64 = 0.05; // người xem: nhiều nhất 20 hình mỗi giây
const BAO: [(&str, f64, f64); 3] = [("camera_mount", 100., 46.), ("but", 122., 10.), ("hop_tai_nghe", 61., 48.)]; // dài, rộng của vật

fn gio() -> f64 { let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 }; unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) }; t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9 }
fn ngu(giay: f64) { if giay > 0. { thread::sleep(Duration::from_secs_f64(giay)) } }
fn khoa<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

/// Số ngẫu nhiên, đủ dùng để xáo thứ tự khung và đặt vật.
struct Xuc(u64);
impl Xuc {
    fn moi() -> Self { let mut b = [0u8; 8]; let _ = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)); Xuc(u64::from_le_bytes(b) | 1) }
    fn ke(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
    fn trong(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.ke() }
}

// ---------- một sợi dây camera: khung mới nhất cho mọi người đang đọc ----------
#[derive(Clone, Copy)]
struct Khung { k: usize, so: u32, luc: f64, byte: ve::Byte }
struct Dang { nguoi: usize, so: u32, moi: Option<Khung>, ban: Vec<u32> } // ban: mỗi khung đang có mấy người đọc
struct Day { ten: String, loai: [u8; 4], co: (u16, u16), nhip: f64, dang: Mutex<Dang>, cv: Condvar }

impl Day {
    fn them_nguoi(&self) -> u32 { let mut d = khoa(&self.dang); d.nguoi += 1; self.cv.notify_all(); d.so }
    fn bot_nguoi(&self) { khoa(&self.dang).nguoi -= 1; }
    /// Khung mới hơn `cuoi`. Khung còn giữ nguyên tới khi gọi `tra`.
    fn lay(&self, cuoi: u32) -> Khung {
        let mut d = khoa(&self.dang);
        loop {
            match d.moi { Some(h) if h.so != cuoi => { d.ban[h.k] += 1; return h; } _ => d = self.cv.wait(d).unwrap_or_else(|e| e.into_inner()) }
        }
    }
    fn tra(&self, h: &Khung) { khoa(&self.dang).ban[h.k] -= 1; }

    fn gui(&self, mut k: UnixStream) {
        let co = 1i32 << 20;
        unsafe { libc::setsockopt(k.as_raw_fd(), libc::SOL_SOCKET, libc::SO_SNDBUF, &co as *const i32 as *const libc::c_void, 4) };
        let _ = k.set_write_timeout(Some(Duration::from_secs(5)));
        let mut cuoi = self.them_nguoi();
        loop {
            let h = self.lay(cuoi); cuoi = h.so; let b = h.byte.xem(); let mut dau = [0u8; 24];
            dau[..4].copy_from_slice(&self.loai); dau[4..6].copy_from_slice(&self.co.0.to_le_bytes()); dau[6..8].copy_from_slice(&self.co.1.to_le_bytes());
            dau[8..12].copy_from_slice(&h.so.to_le_bytes()); dau[12..16].copy_from_slice(&(b.len() as u32).to_le_bytes()); dau[16..].copy_from_slice(&h.luc.to_le_bytes());
            let r = k.write_all(&dau).and_then(|_| k.write_all(b)); self.tra(&h); if r.is_err() { break; }
        }
        self.bot_nguoi();
    }
}

/// Mở ổ cắm. Tên ổ cắm chỉ được dài 107 ký tự nên mở qua thư mục chứa nó.
fn mo_o_cam(ong: &Path, ten: &str) -> io::Result<UnixListener> {
    std::fs::create_dir_all(ong)?; let _ = std::fs::remove_file(ong.join(ten));
    let t = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_PATH).open(ong)?;
    UnixListener::bind(format!("/proc/self/fd/{}/{ten}", t.as_raw_fd()))
}

// ---------- vật và bàn tay dời vật ----------
/// Chỗ của vật: x, y, xoay, cao, nghiêng, lăn (mm và độ). Cao: điểm thấp nhất cách nền chừng ấy; (x, y): chỗ của tâm hộp bao.
type Cho = [f64; 6];
const TEN_CHO: [&str; 6] = ["x", "y", "xoay", "cao", "nghieng", "lan"];
#[derive(Clone)]
struct Vat { q: Cho, r: ve::M3, t: [f64; 3] }
struct Di { tu: Cho, toi: Cho, luc: f64, lau: f64, nhac: f64 }
type Luot = (f64, Vec<(usize, [f64; 3], ve::M3)>); // một dòng nhật ký: lúc nào, từng vật nằm đâu
struct Tay { vat: BTreeMap<usize, Vat>, di: BTreeMap<usize, Di>, ve_lai: bool, nhat_ky: VecDeque<Luot>, xuc: Xuc }

struct Canh { nha: PathBuf, muc: Value, ten: Vec<String>, y0: f64, day: [Day; 2], hinh: [Mutex<()>; 2], tay: Mutex<Tay>, cv_tay: Condvar, luot: Mutex<(u64, f64)>, cv_luot: Condvar } // luot: hình đã đổi mấy lần, lần cuối lúc nào

fn bao(i: usize, q: &Cho) -> [(f64, f64); 4] {
    let (a, b, (k, c)) = (BAO[i].1 / 2. + 1.5, BAO[i].2 / 2. + 1.5, q[2].to_radians().sin_cos());
    [(-a, -b), (a, -b), (a, b), (-a, b)].map(|(u, v)| (q[0] + c * u - k * v, q[1] + k * u + c * v))
}
/// Hai tứ giác lồi có đè lên nhau không.
fn de_nhau(p: &[(f64, f64); 4], q: &[(f64, f64); 4]) -> bool {
    for a in [p, q] { for i in 0..4 {
        let (s, e) = (a[i], a[(i + 1) % 4]); let n = (e.1 - s.1, s.0 - e.0);
        let tam = |r: &[(f64, f64); 4]| r.iter().map(|v| v.0 * n.0 + v.1 * n.1).fold((f64::MAX, f64::MIN), |m, x| (m.0.min(x), m.1.max(x)));
        let (u, v) = (tam(p), tam(q)); if u.1 <= v.0 || v.1 <= u.0 { return false; }
    } }
    true
}

impl Tay {
    fn dat_vat(&mut self, i: usize, q: Cho) { let r = ve::quay(q[2], q[4], q[5]); self.vat.insert(i, Vat { q, r, t: [q[0], q[1], q[3] - ve::day(i, &r)] }); }
}

impl Canh {
    /// Vì sao không đặt được ở đây; None là đặt được.
    fn vuong(&self, s: &Tay, i: usize, q: &Cho) -> Option<String> {
        let p = bao(i, q); let lon = |f: fn(&(f64, f64)) -> f64| p.iter().map(f).fold(f64::MIN, f64::max);
        if !q.iter().all(|x| x.is_finite()) { return Some("số không hợp lệ".into()); }
        if lon(|v| v.1) > self.y0 - 1. { return Some("đụng tường".into()); }
        if -lon(|v| -v.1) < -160. || lon(|v| v.0.abs()) > 180. { return Some("ra ngoài tầm nhìn của hai camera".into()); }
        if q[3] < 30. { for (&j, v) in &s.vat { let d = s.di.get(&j).map_or(&v.q, |d| &d.toi); if j != i && d[3] < 30. && de_nhau(&p, &bao(j, d)) { return Some(format!("đè lên {}", self.ten[j])); } } }
        None
    }
    /// truot: kéo sát mặt nền, không nhấc; ngay: đặt luôn vào chỗ, không dời dần.
    fn dat(&self, i: usize, mut b: Cho, truot: bool, ngay: bool) -> Option<String> {
        let mut s = khoa(&self.tay); if let Some(l) = self.vuong(&s, i, &b) { return Some(l); }
        match s.vat.get(&i).map(|v| v.q) {
            Some(a) if !ngay => {
                b[2] = a[2] + (b[2] - a[2] + 180.).rem_euclid(360.) - 180.; let xa = (b[0] - a[0]).hypot(b[1] - a[1]); let goc = [2, 4, 5].iter().map(|&k| (b[k] - a[k]).abs()).fold(0., f64::max);
                let lau = (if truot { 0.05f64 } else { 0.3 }).max((xa + (b[3] - a[3]).abs()) / VAN_TOC).max(goc / 200.); s.di.insert(i, Di { tu: a, toi: b, luc: gio(), lau, nhac: if truot || xa < 8. { 0. } else { NHAC } });
            }
            _ => { s.di.remove(&i); s.dat_vat(i, b); s.ve_lai = true; }
        }
        self.cv_tay.notify_all(); None
    }
    fn bo(&self, i: usize) { let mut s = khoa(&self.tay); s.di.remove(&i); s.vat.remove(&i); s.ve_lai = true; self.cv_tay.notify_all(); }
    /// Đặt lại ngẫu nhiên cả ba vật.
    fn xao(&self) {
        let mut s = khoa(&self.tay); s.di.clear(); s.vat.clear();
        for i in 0..self.ten.len() { for _ in 0..400 { let q = [s.xuc.trong(-75., 75.), s.xuc.trong(-100., 105.), s.xuc.trong(-180., 180.), 0., 0., 0.]; if self.vuong(&s, i, &q).is_none() { s.dat_vat(i, q); break; } } }
        s.ve_lai = true; self.cv_tay.notify_all();
    }

    /// Bàn tay: dời vật dần tới chỗ đã hẹn, rồi vẽ. Không có gì để dời thì ngủ hẳn.
    fn chay_tay(&self) {
        let mut nhap = false; // hình đang có là bản nháp
        loop {
            let vat; let dang_doi; let t;
            {
                let mut s = khoa(&self.tay);
                while s.di.is_empty() && !s.ve_lai {
                    if !nhap { s = self.cv_tay.wait(s).unwrap_or_else(|e| e.into_inner()); continue; }
                    let (g, het) = self.cv_tay.wait_timeout(s, Duration::from_secs_f64(CHO_NET)).unwrap_or_else(|e| e.into_inner()); s = g; if het.timed_out() { break; }
                }
                t = gio(); s.ve_lai = false; let mut toi = Vec::new();
                s.di.retain(|&i, d| {
                    let k = ((t - d.luc) / d.lau).clamp(0., 1.); let m = 3. * k * k - 2. * k * k * k; let mut q = d.toi; if k < 1. { for e in 0..6 { q[e] = d.tu[e] + (d.toi[e] - d.tu[e]) * m; } }
                    if d.nhac > 0. && k > 0. && k < 1. { q[3] = q[3].max(d.tu[3] + (d.toi[3] - d.tu[3]) * k + d.nhac * (std::f64::consts::PI * k).sin().sqrt()); }
                    toi.push((i, q)); k < 1.
                });
                dang_doi = !toi.is_empty(); for (i, q) in toi { s.dat_vat(i, q); } vat = s.vat.clone();
            }
            for i in 0..self.ten.len() { match vat.get(&i) { Some(v) => ve::dat(i, &v.r, &v.t, true), None => ve::dat(i, &[1., 0., 0., 0., 1., 0., 0., 0., 1.], &[0.; 3], false) } }
            let doi = { let _a = khoa(&self.hinh[0]); let _b = khoa(&self.hinh[1]); ve::ve(dang_doi) }; nhap = dang_doi;
            if doi {
                let luc = gio(); { let mut s = khoa(&self.tay); if s.nhat_ky.len() > 3000 { s.nhat_ky.pop_front(); } s.nhat_ky.push_back((luc, vat.iter().map(|(&i, v)| (i, v.t, v.r)).collect())); }
                let mut l = khoa(&self.luot); *l = (l.0 + 1, luc); self.cv_luot.notify_all();
            }
            ngu((NHIP_TAY - (gio() - t)).max(0.004));
        }
    }

    /// Một camera: cứ mỗi nhịp đưa ra một khung. Không ai đọc thì nghỉ.
    fn chup(&self, b: usize) {
        let d = &self.day[b]; let mut xuc = Xuc::moi(); let mut ke = gio() + b as f64 * d.nhip * 0.37; let mut truoc = usize::MAX;
        loop {
            { let mut g = khoa(&d.dang); if g.nguoi == 0 { while g.nguoi == 0 { g = d.cv.wait(g).unwrap_or_else(|e| e.into_inner()); } ke = gio() + 2. * d.nhip; } }
            ngu(ke - gio()); let bay_gio = gio(); ke = (ke + d.nhip).max(bay_gio - d.nhip);
            let so_khung = if bay_gio - khoa(&self.luot).1 < 0.3 { PHA_DOI } else { ve::so_pha() - 1 }; // khung cuối để riêng cho người xem
            let trong: Vec<usize> = { let g = khoa(&d.dang); (0..so_khung).filter(|&k| g.ban[k] == 0 && g.moi.map_or(true, |m| m.k != k)).collect() };
            if trong.is_empty() { continue; } // người đọc giữ hết khung: camera thật cũng mất khung lúc này
            let mut k = trong[(xuc.ke() * trong.len() as f64) as usize]; if k == truoc && trong.len() > 1 { k = trong[(trong.iter().position(|&x| x == k).unwrap_or(0) + 1) % trong.len()]; } truoc = k;
            let (luc, byte) = { let _k = khoa(&self.hinh[b]); (gio(), ve::pha(b, k)) };
            let mut g = khoa(&d.dang); g.so = g.so.wrapping_add(1); let so = g.so; g.moi = Some(Khung { k, so, luc, byte }); d.cv.notify_all();
        }
    }

    /// Sự thật, chỉ dành cho bên chấm.
    fn that(&self) -> Value {
        let s = khoa(&self.tay); let mut vat = Map::new();
        for (&i, v) in &s.vat { let mut m: Map<String, Value> = TEN_CHO.iter().zip(v.q).map(|(k, x)| (k.to_string(), json!(x))).collect(); m.insert("R".into(), json!(v.r)); m.insert("t".into(), json!(v.t)); vat.insert(self.ten[i].clone(), Value::Object(m)); }
        let cam: Vec<Value> = self.muc["cam"].as_array().into_iter().flatten().map(|c| ["ten", "co", "K", "D", "R", "C"].iter().map(|k| (k.to_string(), c[*k].clone())).collect::<Map<_, _>>().into()).collect();
        json!({"luc": gio(), "dang_dong": s.di.keys().map(|&i| &self.ten[i]).collect::<Vec<_>>(), "vat": vat, "cam": cam, "y0": self.y0})
    }
    fn nhat_ky(&self) -> Value {
        let s = khoa(&self.tay); s.nhat_ky.iter().map(|(luc, v)| json!([luc, v.iter().map(|(i, t, r)| (self.ten[*i].clone(), json!([t, r]))).collect::<Map<_, _>>()])).collect()
    }
}

// ---------- cổng web ----------
fn tra(w: &mut TcpStream, ma: &str, loai: &str, than: &[u8]) -> io::Result<()> {
    let mut a = format!("HTTP/1.1 {ma}\r\nContent-Type: {loai}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\r\n", than.len()).into_bytes(); a.extend_from_slice(than); w.write_all(&a)
}
fn tra_json(w: &mut TcpStream, ma: &str, v: &Value) -> io::Result<()> { tra(w, ma, "application/json", v.to_string().as_bytes()) }

/// Hình cho người thử xem: chỉ gửi khi hình có đổi, nhiều nhất 20 lần mỗi giây. Đứng yên thì hai giây gửi lại một lần, để biết người xem còn đó.
fn cho_xem(c: &Canh, b: usize, w: &mut TcpStream) -> io::Result<()> {
    w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=anh\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n--anh\r\n")?; let mut cu = u64::MAX; let mut a = Vec::new();
    loop {
        { let g = khoa(&c.luot); cu = c.cv_luot.wait_timeout_while(g, Duration::from_secs(2), |l| l.0 == cu).unwrap_or_else(|e| e.into_inner()).0 .0; }
        let t = gio(); a.clear();
        { let _k = khoa(&c.hinh[b]); let h = if b == 0 { ve::xem() } else { ve::pha(b, ve::so_pha() - 1) }; write!(a, "Content-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", h.xem().len())?; a.extend_from_slice(h.xem()); }
        a.extend_from_slice(b"\r\n--anh\r\n"); w.write_all(&a)?; ngu(NHIP_XEM - (gio() - t));
    }
}

fn tra_loi(c: &Canh, cach: &str, duong: &str, than: &[u8], w: &mut TcpStream) -> io::Result<()> {
    let khong = |w: &mut TcpStream| tra(w, "404 Not Found", "text/plain", b"");
    if cach == "GET" {
        return match duong {
            "/" => match std::fs::read(c.nha.join("web/canh.html")) { Ok(b) => tra(w, "200 OK", "text/html; charset=utf-8", &b), Err(_) => khong(w) },
            "/that" => tra_json(w, "200 OK", &c.that()),
            "/nhat_ky" => tra_json(w, "200 OK", &c.nhat_ky()),
            "/xem0" | "/xem1" => { cho_xem(c, (duong == "/xem1") as usize, w)?; Err(io::ErrorKind::ConnectionAborted.into()) }
            _ => khong(w),
        };
    }
    let Ok(v) = serde_json::from_slice::<Value>(if than.is_empty() { b"{}" } else { than }) else { return tra_json(w, "400 Bad Request", &json!({"loi": "không đọc được yêu cầu"})) };
    let loi = if duong == "/xao" { c.xao(); None } else {
        let Some(i) = c.ten.iter().position(|t| v["ten"] == t.as_str()) else { return tra_json(w, "400 Bad Request", &json!({"loi": "không có vật này"})) };
        let co = |k: &str| v[k].as_bool().unwrap_or(false);
        match duong { "/bo" => { c.bo(i); None } "/dat" => c.dat(i, TEN_CHO.map(|k| v[k].as_f64().unwrap_or(0.)), co("truot"), co("ngay")), _ => return khong(w) }
    };
    tra_json(w, "200 OK", &json!({"loi": loi}))
}

fn phuc_vu(c: &Canh, k: TcpStream) -> io::Result<()> {
    k.set_nodelay(true)?; k.set_read_timeout(Some(Duration::from_secs(90)))?; k.set_write_timeout(Some(Duration::from_secs(10)))?; let mut r = BufReader::new(k.try_clone()?); let mut w = k;
    loop {
        let mut dau = Vec::new(); let mut dai = 0usize; let mut dong = 0; // phần đầu của yêu cầu, nhiều nhất 16 KB
        loop { let n = (&mut r).take(16384 - dau.len() as u64).read_until(b'\n', &mut dau)?; if n == 0 { return Ok(()); } let d = &dau[dau.len() - n..]; if d == b"\r\n" || d == b"\n" { break; } if let Some(v) = String::from_utf8_lossy(d).to_ascii_lowercase().strip_prefix("content-length:") { dai = v.trim().parse().unwrap_or(0); } dong += 1; }
        if dong == 0 { continue; } if dai > 1 << 16 { return Ok(()); }
        let mut than = vec![0; dai]; r.read_exact(&mut than)?; let dau = String::from_utf8_lossy(&dau); let mut tu = dau.split_whitespace(); let (cach, duong) = (tu.next().unwrap_or(""), tu.next().unwrap_or("/"));
        tra_loi(c, cach, duong.split('?').next().unwrap_or("/"), &than, &mut w)?;
    }
}

fn dung_lai(s: String) -> ! { eprintln!("{s}"); std::process::exit(1) }

fn main() {
    let nha0 = std::env::current_exe().ok().and_then(|p| p.ancestors().nth(3).map(Path::to_path_buf)).unwrap_or_else(|| "mo_phong".into()); // mo_phong/target/release/canh-mo-phong
    let (mut ong, mut cong, mut may, mut nha) = (None, 8090u16, "0.0.0.0".to_string(), nha0); let mut a = std::env::args().skip(1);
    while let Some(t) = a.next() {
        let v = a.next().unwrap_or_else(|| dung_lai(format!("{t} thiếu giá trị")));
        match t.as_str() { "--ong" => ong = Some(PathBuf::from(v)), "--cong" => cong = v.parse().unwrap_or_else(|_| dung_lai(format!("--cong {v} không phải số"))), "--may" => may = v, "--nha" => nha = v.into(), _ => dung_lai(format!("không hiểu {t}; dùng: canh-mo-phong [--ong thư_mục] [--cong 8090] [--may 0.0.0.0] [--nha mo_phong]")) }
    }
    let ong = ong.unwrap_or_else(|| nha.join("../tam/ong"));
    // Mở cổng trước: cổng bận thì dừng luôn, không giành hai sợi dây của cảnh đang chạy.
    let web = TcpListener::bind((may.as_str(), cong)).unwrap_or_else(|e| dung_lai(format!("Không mở được cổng {cong}: {e}. Cảnh mô phỏng (hay chương trình khác) đang chạy ở đó rồi.")));
    let muc = ve::nap(&nha.join("san")).unwrap_or_else(|e| dung_lai(e));
    let ten: Vec<String> = muc["luoi"].as_array().into_iter().flatten().map(|l| l["ten"].as_str().unwrap_or("").to_string()).collect();
    if ten.iter().zip(BAO).any(|(t, b)| t != b.0) || ten.len() != BAO.len() { dung_lai(format!("cảnh có vật lạ: {ten:?}")); }
    let cam = |b: usize| { let c = &muc["cam"][b]; let mut loai = [b' '; 4]; for (a, b) in loai.iter_mut().zip(c["dang"].as_str().unwrap_or("").bytes()) { *a = b; } let so = |v: &Value| v.as_u64().unwrap_or(0) as u16;
        Day { ten: format!("{}.sock", c["ten"].as_str().unwrap_or("")), loai, co: (so(&c["co"][0]), so(&c["co"][1])), nhip: 1. / c["fps"].as_f64().unwrap_or(30.), dang: Mutex::new(Dang { nguoi: 0, so: 0, moi: None, ban: vec![0; ve::so_pha()] }), cv: Condvar::new() } };
    let mut tay = Tay { vat: BTreeMap::new(), di: BTreeMap::new(), ve_lai: true, nhat_ky: VecDeque::new(), xuc: Xuc::moi() };
    let dau: Value = std::fs::read(nha.join("canh.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| dung_lai("không đọc được canh.json".into()));
    for (i, t) in ten.iter().enumerate() { let v = &dau["vat"][t]; if v.is_object() { tay.dat_vat(i, TEN_CHO.map(|k| v[k].as_f64().unwrap_or(0.))); } }
    let c = Arc::new(Canh { y0: muc["y0"].as_f64().unwrap_or(0.), day: [cam(0), cam(1)], hinh: Default::default(), tay: Mutex::new(tay), cv_tay: Condvar::new(), luot: Mutex::new((0, 0.)), cv_luot: Condvar::new(), nha, muc, ten });
    { let c = c.clone(); thread::spawn(move || c.chay_tay()); }
    for b in 0..2 {
        let o = mo_o_cam(&ong, &c.day[b].ten).unwrap_or_else(|e| dung_lai(format!("không mở được dây camera ở {}: {e}", ong.display())));
        let (c1, c2) = (c.clone(), c.clone()); thread::spawn(move || c1.chup(b));
        thread::spawn(move || for k in o.incoming().flatten() { let c = c2.clone(); thread::spawn(move || c.day[b].gui(k)); });
    }
    println!("Cảnh mô phỏng: http://{may}:{cong}/ ; hai dây camera ở {}", ong.display());
    for k in web.incoming().flatten() { let c = c.clone(); thread::spawn(move || { let _ = phuc_vu(&c, k); }); }
}
