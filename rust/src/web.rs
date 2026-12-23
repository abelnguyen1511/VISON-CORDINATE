//! Máy chủ web nhỏ: trang xem, hình trực tiếp, và các địa chỉ cho chương trình khác lấy số.
use crate::may::{Lenh, May};
use crate::nen::BoNen;
use crate::phat::Phat;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const TRANG: &str = include_str!("../web/trang.html");
/// Nhiều kết nối hơn chừng này thì từ chối.
const NHIEU: usize = 64;
const CHAT_LUONG: i32 = 82;

pub struct Web {
    may: Arc<May>,
    phat: Arc<Phat>,
    /// Bộ nén và ảnh nén mới nhất, nhiều người xem dùng chung
    anh: Mutex<(BoNen, u64, Arc<Vec<u8>>)>,
    noi: AtomicUsize,
}

/// Đếm số người xem hình: có người xem thì luồng hình mới chép ảnh ra.
struct NguoiXem<'a>(&'a AtomicUsize);

impl<'a> NguoiXem<'a> {
    fn moi(a: &'a AtomicUsize) -> NguoiXem<'a> {
        a.fetch_add(1, Ordering::Relaxed);
        NguoiXem(a)
    }
}

impl Drop for NguoiXem<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct YeuCau {
    cach: String,
    duong: String,
    hoi: String,
    json: bool,
    than: Vec<u8>,
    giu: bool,
}

fn doc(r: &mut BufReader<TcpStream>) -> Option<YeuCau> {
    let mut dong = String::new();
    let mut lay = |r: &mut BufReader<TcpStream>| -> Option<String> {
        dong.clear();
        let n = r.by_ref().take(8192).read_line(&mut dong).ok()?;
        (n > 0 && dong.ends_with('\n')).then(|| dong.trim_end().to_string())
    };
    let dau = lay(r)?;
    let mut p = dau.split(' ');
    let (cach, url, ban) = (p.next()?.to_string(), p.next()?.to_string(), p.next()?.to_string());
    let (mut dai, mut json, mut giu) = (0usize, false, ban == "HTTP/1.1");
    for _ in 0..100 {
        let d = lay(r)?;
        if d.is_empty() {
            let mut than = vec![0; dai.min(10000)];
            r.read_exact(&mut than).ok()?;
            let (duong, hoi) = url.split_once('?').unwrap_or((&url, ""));
            return Some(YeuCau { cach, duong: duong.into(), hoi: hoi.into(), json, than, giu: giu && dai <= 10000 });
        }
        let (t, v) = d.split_once(':')?;
        let v = v.trim();
        match t.to_ascii_lowercase().as_str() {
            "content-length" => dai = v.parse().ok()?,
            "content-type" => json = v.starts_with("application/json"),
            "connection" => giu = !v.eq_ignore_ascii_case("close"),
            _ => {}
        }
    }
    None
}

fn tra(s: &mut TcpStream, ma: &str, kieu: &str, than: &[u8]) -> std::io::Result<()> {
    let dau = format!("HTTP/1.1 {ma}\r\nContent-Type: {kieu}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n", than.len());
    s.write_all(&[dau.as_bytes(), than].concat())
}

fn tra_json(s: &mut TcpStream, ma: &str, v: &Value) -> std::io::Result<()> {
    tra(s, ma, "application/json; charset=utf-8", v.to_string().as_bytes())
}

impl Web {
    /// Mở cổng rồi phục vụ ở luồng riêng.
    pub fn mo(may: Arc<May>, phat: Arc<Phat>, dia_chi: &str, cong: u16) -> Result<(), String> {
        let l = TcpListener::bind((dia_chi, cong)).map_err(|e| format!("Không mở được cổng {cong}: {e}. Chọn cổng khác bằng --cong"))?;
        let w = Arc::new(Web { may, phat, anh: Mutex::new((BoNen::moi(CHAT_LUONG), 0, Arc::default())), noi: AtomicUsize::new(0) });
        std::thread::Builder::new().name("web".into()).spawn(move || {
            for s in l.incoming().flatten() {
                if w.noi.load(Ordering::Relaxed) >= NHIEU {
                    continue;
                }
                let w = w.clone();
                w.noi.fetch_add(1, Ordering::Relaxed);
                let _ = std::thread::Builder::new().name("web-khach".into()).spawn(move || {
                    let _ = w.khach(s);
                    w.noi.fetch_sub(1, Ordering::Relaxed);
                });
            }
        }).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn khach(&self, mut s: TcpStream) -> std::io::Result<()> {
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(Duration::from_secs(30)))?;
        s.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut r = BufReader::new(s.try_clone()?);
        while let Some(y) = doc(&mut r) {
            match (y.cach.as_str(), y.duong.as_str()) {
                ("GET", "/") => tra(&mut s, "200 OK", "text/html; charset=utf-8", TRANG.as_bytes())?,
                ("GET", "/api/trang_thai") => tra(&mut s, "200 OK", "application/json; charset=utf-8", self.phat.web().1.as_bytes())?,
                ("GET", "/api/dong") => return self.dong(&mut s),
                ("GET", "/luong") => return self.luong(&mut s),
                ("GET", "/anh.jpg") => {
                    let _n = NguoiXem::moi(&self.may.nguoi);
                    // khung đang làm dở có thể chưa kịp biết là có người xem: lấy khung sau nó
                    let stt = self.may.moi_nhat().stt;
                    let j = self.nen(stt + 1).1;
                    tra(&mut s, "200 OK", "image/jpeg", &j)?
                }
                ("GET", "/api/dac_ta") => tra_json(&mut s, "200 OK", &self.phat.dac_ta())?,
                ("GET", "/api/quan_sat") => tra_json(&mut s, "200 OK", &self.phat.nhanh_json())?,
                ("GET", "/api/quan_sat.bin") => tra(&mut s, "200 OK", "application/octet-stream", &self.phat.byte(y.hoi.contains("nhom=day")))?,
                ("GET", "/api/canh.xml") => match self.phat.mjcf() {
                    Some(m) => tra(&mut s, "200 OK", "application/xml; charset=utf-8", m.as_bytes())?,
                    None => tra_json(&mut s, "503 Service Unavailable", &json!({"loi": "Chưa thấy lưới nên chưa có cảnh"}))?,
                },
                ("GET", d) if d.starts_with("/api/hinh/") => match d[10..].parse().ok().and_then(|b| self.phat.hinh(b)) {
                    Some(h) => tra_json(&mut s, "200 OK", &h)?,
                    None => tra_json(&mut s, "404 Not Found", &json!({"loi": "Không có hình này"}))?,
                },
                ("POST", "/api/lenh") => {
                    // đòi đúng kiểu JSON: trang web lạ không thể lén gửi lệnh tới đây qua trình duyệt của người dùng
                    let lenh = y.json.then(|| serde_json::from_slice::<Value>(&y.than).ok()).flatten().and_then(|v| v["lenh"].as_str().map(String::from));
                    let l = match lenh.as_deref() {
                        Some("tim_luoi") => Lenh::TimLuoi,
                        Some("chup_go") => Lenh::ChupGo,
                        Some("bo_go") => Lenh::BoGo,
                        _ => {
                            tra_json(&mut s, "400 Bad Request", &json!({"ok": false, "loi": "Lệnh là tim_luoi, chup_go hoặc bo_go, gửi dưới dạng JSON"}))?;
                            continue;
                        }
                    };
                    let r = self.may.lam(l);
                    tra_json(&mut s, "200 OK", &json!({"ok": r.is_ok(), "loi": r.err()}))?
                }
                _ => tra_json(&mut s, "404 Not Found", &json!({"loi": "Không có trang này"}))?,
            }
            if !y.giu {
                break;
            }
        }
        Ok(())
    }

    /// Đẩy trạng thái mới xuống trang web ngay khi có (Server-Sent Events).
    fn dong(&self, s: &mut TcpStream) -> std::io::Result<()> {
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n\r\n")?;
        let mut cu = 0;
        while !self.may.dung.load(Ordering::Relaxed) {
            let (stt, j) = self.phat.web();
            if stt != cu {
                cu = stt;
                s.write_all(format!("data: {j}\n\n").as_bytes())?;
            }
            let _ = self.may.cho_moi(stt, Duration::from_secs(1));
            // chờ luồng công bố làm xong bản JSON của khung đó
            std::thread::sleep(Duration::from_millis(3));
        }
        Ok(())
    }

    /// Ảnh nén của khung mới hơn `cu`.
    fn nen(&self, cu: u64) -> (u64, Arc<Vec<u8>>) {
        let (x, a) = self.may.cho_moi(cu, Duration::from_secs(2));
        let mut k = self.anh.lock().unwrap();
        if k.1 != x.stt {
            (k.1, k.2) = (x.stt, Arc::new(k.0.jpeg(&a)));
        }
        (k.1, k.2.clone())
    }

    fn luong(&self, s: &mut TcpStream) -> std::io::Result<()> {
        let _n = NguoiXem::moi(&self.may.nguoi);
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=khung\r\nCache-Control: no-store\r\n\r\n--khung\r\n")?;
        let mut cu = 0;
        while !self.may.dung.load(Ordering::Relaxed) {
            let (stt, j) = self.nen(cu);
            if stt == cu || j.is_empty() {
                cu = stt;
                continue;
            }
            cu = stt;
            let dau = format!("Content-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j.len());
            s.write_all(&[dau.as_bytes(), &j, b"\r\n--khung\r\n"].concat())?;
        }
        Ok(())
    }
}
