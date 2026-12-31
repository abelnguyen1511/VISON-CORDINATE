//! Trang chung của hệ thống, một cổng duy nhất (CONG, mặc định 8091).
//!   /                 trang xem: hai camera, vị trí 3D, điểm gắp
//!   /gap              điểm gắp và vị trí 3D, tự đẩy ra khi có số mới (server-sent events)
//!   /khoi.json        vị trí các vật và mọi cách gắp, cho phần mềm tay máy đọc
//!   /luong_ngang /anh_ngang.jpg      camera ngang      /luong_tren /usb.jpg /usb.json      camera trên và chỗ đứng của nó
//!   /trang_thai.json  từng phần đang chạy hay hỏng, vì sao          POST /can_chinh   xin cân chỉnh lại từ đầu
use super::hinh::Mat;
use super::toan::hs;
use super::{doc_json, luc_tep, Chung};
use crate::cam::{bay_gio, CAO, RONG};
use crate::nen::BoNen;
use crate::DUNG;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::net::UnixListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime};
use tam_go::meo::{KhuMeo, Lop};
use tam_go::tach::AnhYuv;

/// Phần hình camera ngang đưa lên trang (góc, cỡ), hình gốc chưa nắn
const XEM: [usize; 4] = [184, 520, 1272, 712];
/// Đang có gì động thì gửi chừng này hình mỗi giây; đứng yên thì chừng này giây mới gửi lại một hình
const NHIP: f64 = 15.;
const NGHI: f64 = 3.;

/// Luồng hình cho trang xem: làm một lần, mọi người xem dùng chung. Không ai xem thì không làm.
#[derive(Default)]
pub struct Luong {
    khach: AtomicUsize,
    hinh: Mutex<(u64, Arc<Vec<u8>>)>,
    co: Condvar,
}
/// Để nắn thẳng hình camera ngang khi cân chỉnh cần: bảng nắn, theo hai_cam.json lúc nào.
#[derive(Default)]
pub struct Kinh(Option<(SystemTime, KhuMeo, BoNen)>);

/// Hình camera ngang đã nắn thẳng, trọn khung, JPEG.
fn anh_thang(c: &Chung) -> Option<Vec<u8>> {
    let k = c.ngang.khung(bay_gio(), 2.)?;
    let mut o = c.kinh.lock().unwrap();
    let t = c.bo.join("du_lieu/hai_cam.json");
    let l = luc_tep(&t)?;
    if o.0.as_ref().is_none_or(|k| k.0 != l) {
        let j = doc_json(&t)?;
        let (m, s) = (super::so(&j["cam"]["0"]["K"]), super::so(&j["cam"]["0"]["D"]));
        let mut d = [0.; 5];
        s.iter().zip(&mut d).for_each(|(a, b)| *b = *a);
        o.0 = Some((l, KhuMeo::moi(&m.try_into().ok()?, &d, 0, 0, RONG, CAO), BoNen::moi(80)));
    }
    let (_, khu, nen) = o.0.as_mut()?;
    let mut a = AnhYuv::default();
    khu.ca(Lop { d: &k.d, w: RONG, h: CAO, buoc: RONG }, Lop { d: &k.d[RONG * CAO..], w: RONG / 2, h: CAO / 2, buoc: RONG }, &mut a);
    let j = nen.jpeg(&a);
    (!j.is_empty()).then_some(j)
}
/// Một phần của hình NV12. nho: thu nhỏ một nửa.
fn cat(d: &[u8], [x0, y0, w, h]: [usize; 4], nho: bool) -> AnhYuv {
    let hang = |j: usize| &d[(y0 + j) * RONG + x0..][..w];
    let mau = |j: usize| &d[RONG * CAO + (y0 / 2 + j) * RONG + x0..][..w];
    if !nho {
        return AnhYuv { w, h, y: (0..h).flat_map(|j| hang(j).iter().copied()).collect(), uv: (0..h / 2).flat_map(|j| mau(j).iter().copied()).collect() };
    }
    let mut a = AnhYuv { w: w / 2, h: h / 2, y: vec![0; w * h / 4], uv: vec![0; w * h / 8] };
    for (j, o) in a.y.chunks_exact_mut(w / 2).enumerate() {
        o.iter_mut().zip(hang(2 * j).chunks_exact(2).zip(hang(2 * j + 1).chunks_exact(2))).for_each(|(o, (p, q))| *o = ((p[0] as u16 + p[1] as u16 + q[0] as u16 + q[1] as u16 + 2) >> 2) as u8);
    }
    for (j, o) in a.uv.chunks_exact_mut(w / 2).enumerate() {
        for (o, (p, q)) in o.chunks_exact_mut(2).zip(mau(2 * j).chunks_exact(4).zip(mau(2 * j + 1).chunks_exact(4))) {
            (0..2).for_each(|c| o[c] = ((p[c] as u16 + p[c + 2] as u16 + q[c] as u16 + q[c + 2] as u16 + 2) >> 2) as u8);
        }
    }
    a
}
/// Luồng làm hình cho trang xem. i: 0 camera ngang, 1 camera trên. Đang động thì hình ngang nhỏ một nửa cho nhẹ, đứng yên lại thì gửi một hình đủ nét.
fn lam_hinh(c: &Chung, i: usize) {
    // SAFETY: chỉ hạ mức ưu tiên của chính luồng này
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 5) };
    let (m, l): (&Mat, &Luong) = ([&c.ngang, &c.tren][i], &c.luong[i]);
    let mut nen = [BoNen::moi(80), BoNen::moi(76)];
    let (mut gui, mut net, mut reo) = (0f64, false, 0);
    while !DUNG.load(Ordering::Relaxed) {
        if l.khach.load(Ordering::Relaxed) == 0 {
            (gui, net) = (0., false);
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        let (n, dong) = (bay_gio(), m.xem().doi);
        let yen = n - dong > 0.3;
        let toi = gui + if !yen { 1. / NHIP } else if net { NGHI } else { 0. };
        if n < toi {
            // đứng yên thì ngủ tới khi có gì đổi
            reo = c.doi.cho(yen.then_some(reo), (toi - n).min(0.5));
            continue;
        }
        let Some(k) = m.khung(n - 0.03, 1.) else { continue };
        let j = if i == 1 { k.d.clone() } else { nen[!yen as usize].jpeg(&cat(&k.d, XEM, !yen)) };
        (gui, net) = (n, yen);
        if !j.is_empty() {
            let mut h = l.hinh.lock().unwrap();
            *h = (h.0 + 1, Arc::new(j));
            l.co.notify_all();
        }
    }
}

pub fn mo(c: &Arc<Chung>) -> Result<(), String> {
    let cong = std::env::var("CONG").unwrap_or_else(|_| "8091".into());
    let nghe = format!("{}:{cong}", std::env::var("NGHE").unwrap_or_else(|_| "0.0.0.0".into()));
    let t = TcpListener::bind(&nghe).map_err(|e| format!("Không mở được cổng {nghe}: {e}"))?;
    for i in 0..2 {
        let c = c.clone();
        std::thread::spawn(move || lam_hinh(&c, i));
    }
    let w = c.clone();
    std::thread::spawn(move || t.incoming().flatten().for_each(|s| {
        let _ = s.set_nodelay(true).and_then(|_| s.set_read_timeout(Some(Duration::from_secs(10)))).and_then(|_| s.set_write_timeout(Some(Duration::from_secs(10))));
        if let Ok(d) = s.try_clone() {
            tiep(&w, d, s);
        }
    }));
    // cùng trang đó, nghe trên một ổ cắm Unix: dùng khi hệ thống chạy trong hộp kín không có mạng
    if let Ok(d) = std::env::var("TRANG_ONG") {
        let _ = std::fs::remove_file(&d);
        let l = UnixListener::bind(&d).map_err(|e| format!("{d}: {e}"))?;
        let w = c.clone();
        std::thread::spawn(move || l.incoming().flatten().for_each(|s| {
            let _ = s.set_read_timeout(Some(Duration::from_secs(10))).and_then(|_| s.set_write_timeout(Some(Duration::from_secs(10))));
            if let Ok(d) = s.try_clone() {
                tiep(&w, d, s);
            }
        }));
    }
    println!("Trang xem ở cổng {cong}");
    Ok(())
}
fn tiep(c: &Arc<Chung>, doc: impl Read + Send + 'static, ghi: impl Write + Send + 'static) {
    let c = c.clone();
    let _ = std::thread::Builder::new().stack_size(256 << 10).spawn(move || khach(&c, BufReader::new(doc), ghi));
}

fn khach(c: &Chung, mut r: impl BufRead, mut s: impl Write) -> std::io::Result<()> {
    let (mut dau, mut d, mut dai) = (String::new(), String::new(), 0usize);
    r.by_ref().take(8192).read_line(&mut dau)?;
    while r.by_ref().take(8192).read_line(&mut d)? > 2 {
        if let Some((k, v)) = d.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                dai = v.trim().parse().unwrap_or(0);
            }
        }
        d.clear();
    }
    let mut dau = dau.split(' ');
    let (cach, duong) = (dau.next().unwrap_or(""), dau.next().unwrap_or("/"));
    let duong = duong.split('?').next().unwrap_or("/");
    fn tra(s: &mut impl Write, ma: &str, kieu: &str, t: &[u8]) -> std::io::Result<()> {
        s.write_all(format!("HTTP/1.1 {ma}\r\nContent-Type: {kieu}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", t.len()).as_bytes())?;
        s.write_all(t)
    }
    let anh = |s: &mut _, a: Option<Vec<u8>>, m: &Mat| match a {
        Some(a) => tra(s, "200 OK", "image/jpeg", &a),
        None => tra(s, "503 Service Unavailable", "text/plain; charset=utf-8", m.xem().hong().unwrap_or_default().as_bytes()),
    };
    if cach == "POST" {
        std::io::copy(&mut r.take(dai.min(1 << 16) as u64), &mut std::io::sink())?;
        if duong != "/can_chinh" {
            return tra(&mut s, "404 Not Found", "text/plain", b"");
        }
        std::fs::File::create(c.bo.join("xin_can_chinh"))?;
        return tra(&mut s, "200 OK", "application/json", b"{}");
    }
    let mat = |m: &Mat| { let t = m.xem(); json!({"fps": t.fps(), "loi": t.hong()}) };
    match duong {
        "/" | "/nhanh" => tra(&mut s, "200 OK", "text/html; charset=utf-8", include_bytes!("../../../he_thong/nhanh.html")),
        "/khoi.json" => tra(&mut s, "200 OK", "application/json", c.cho_ra(u64::MAX, 0.).khoi.as_bytes()),
        "/khoi_3d.json" => tra(&mut s, "200 OK", "application/json", hs().hinh_3d.as_bytes()),
        "/gap" => {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
            let mut da = u64::MAX;
            while !DUNG.load(Ordering::Relaxed) {
                let r = c.cho_ra(da, if da == u64::MAX { 0. } else { 1. });
                da = r.ban;
                if !r.gap.is_empty() {
                    s.write_all(format!("data: {}\n\n", r.gap).as_bytes())?;
                }
            }
            Ok(())
        }
        "/luong_ngang" | "/luong_tren" | "/luong_usb" => {
            let l = &c.luong[(duong != "/luong_ngang") as usize];
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=khung\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n--khung\r\n")?;
            l.khach.fetch_add(1, Ordering::Relaxed);
            // người mới vào: hình đang có, dù cũ, cũng hiện ngay; hình mới tới sau
            let mut da = 0;
            let r = (|| {
                while !DUNG.load(Ordering::Relaxed) {
                    let h = l.co.wait_timeout_while(l.hinh.lock().unwrap(), Duration::from_secs(1), |h| h.0 == da).unwrap().0.clone();
                    if h.0 != da {
                        da = h.0;
                        // dấu ngăn đi liền sau hình: trình duyệt thấy nó mới vẽ hình lên
                        s.write_all(format!("Content-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", h.1.len()).as_bytes()).and_then(|_| s.write_all(&h.1)).and_then(|_| s.write_all(b"\r\n--khung\r\n"))?;
                    }
                }
                Ok(())
            })();
            l.khach.fetch_sub(1, Ordering::Relaxed);
            r
        }
        "/anh0.jpg" | "/anh_ngang.jpg" => anh(&mut s, anh_thang(c), &c.ngang),
        "/usb.jpg" => anh(&mut s, c.tren.khung(bay_gio(), 2.).map(|k| k.d.clone()), &c.tren),
        "/usb.json" => tra(&mut s, "200 OK", "application/json", doc_json(&c.bo.join("hieu_chinh.json")).map_or(Value::Null, |mut j| { j["tren"]["lech"] = json!(0); j["tren"].take() }).to_string().as_bytes()),
        "/cam.json" => { let mut a = mat(&c.ngang); a["giay"] = json!(*c.giay.lock().unwrap()); tra(&mut s, "200 OK", "application/json", json!({"ngang": a, "tren": mat(&c.tren)}).to_string().as_bytes()) }
        "/trang_thai.json" => {
            let mut j = doc_json(&c.bo.join("trang_thai.json")).unwrap_or_else(|| json!({}));
            let mut a = mat(&c.ngang);
            a["giay"] = json!(*c.giay.lock().unwrap());
            (j["ngang"], j["tren"]) = (a, mat(&c.tren));
            tra(&mut s, "200 OK", "application/json", j.to_string().as_bytes())
        }
        _ => tra(&mut s, "404 Not Found", "text/plain", b""),
    }
}
