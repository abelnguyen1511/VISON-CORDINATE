//! Các nguồn hình: camera CSI, hình của chương trình 2D đang chạy (xem ké, không giành camera), và tệp đã ghi để chấm thử.
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::*;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tam_go::hinh_hoc::M3;
use tam_go::meo::Lop;

pub const RONG: usize = 1640;
pub const CAO: usize = 1232;

/// Đồng hồ CLOCK_MONOTONIC, giây: cùng đồng hồ với time.monotonic() của Python.
pub fn bay_gio() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

/// Hình đã khử méo và cắt sẵn thì kèm lưới và ma trận camera của phần cắt.
#[derive(Clone, Debug)]
pub struct DaThang {
    pub h: M3,
    pub k: M3,
    pub cot: i32,
    pub hang: i32,
}

pub trait Nguon: Send {
    /// Mở nguồn. Trả về Some nếu hình đã khử méo sẵn.
    fn mo(&mut self) -> Result<Option<DaThang>, String>;
    /// Chờ khung kế tiếp rồi gọi `f(Y, UV, lúc chụp)`. Ok(false): hết hình.
    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String>;
    fn dong(&mut self);
    /// Hình ghi sẵn thì đợi được: nạp xong mạng đo độ sâu rồi mới phát, để chạy lần nào cũng ra kết quả như nhau.
    fn doi_duoc(&self) -> bool {
        false
    }
}

/// Chương trình khác đang giữ camera CSI: (pid, lệnh).
pub fn ai_giu_camera() -> Option<(u32, String)> {
    let minh = std::process::id();
    std::fs::read_dir("/proc").ok()?.flatten().find_map(|p| {
        let pid: u32 = p.file_name().to_str()?.parse().ok()?;
        if pid == minh || !std::fs::read_to_string(p.path().join("maps")).ok()?.contains("nvarguscamerasrc") {
            return None;
        }
        let l = std::fs::read(p.path().join("cmdline")).ok()?;
        Some((pid, String::from_utf8_lossy(&l).replace('\0', " ").trim().to_string()))
    })
}

struct Ong {
    ong: gst::Pipeline,
    ra: gst_app::AppSink,
}

impl Ong {
    fn mo(lenh: &str) -> Result<Ong, String> {
        gst::init().map_err(|e| e.to_string())?;
        let ong = gst::parse::launch(lenh).map_err(|e| e.to_string())?.downcast::<gst::Pipeline>().map_err(|_| "không dựng được đường ống hình")?;
        let ra = ong.by_name("ra").and_then(|e| e.downcast::<gst_app::AppSink>().ok()).ok_or("thiếu đầu ra")?;
        ong.set_state(gst::State::Playing).map_err(|e| e.to_string())?;
        Ok(Ong { ong, ra })
    }

    /// Đếm vào `dem` mọi khung camera đưa tới, kể cả khung bị khung sau đè mất trước khi có ai lấy.
    fn dem_toi(&self, dem: Arc<AtomicU64>) {
        if let Some(p) = self.ra.static_pad("sink") {
            p.add_probe(gst::PadProbeType::BUFFER, move |_, _| {
                dem.fetch_add(1, Ordering::Relaxed);
                gst::PadProbeReturn::Ok
            });
        }
    }

    /// thoi: lấy lúc chụp theo dấu thời gian của khung (camera), không thì lấy lúc nhận được.
    fn lay(&self, thoi: bool, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        let Some(m) = self.ra.try_pull_sample(gst::ClockTime::from_seconds(5)) else {
            let loi = self.ong.bus().and_then(|b| b.pop_filtered(&[gst::MessageType::Error])).and_then(|m| match m.view() {
                gst::MessageView::Error(e) => Some(e.error().to_string()),
                _ => None,
            });
            return Err(loi.unwrap_or_else(|| "quá 5 giây không có ảnh".into()));
        };
        let nhan = bay_gio();
        let (b, c) = (m.buffer().ok_or("khung rỗng")?, m.caps().ok_or("khung rỗng")?);
        let tt = gst_video::VideoInfo::from_caps(c).map_err(|e| e.to_string())?;
        let v = gst_video::VideoFrameRef::from_buffer_ref_readable(b, &tt).map_err(|e| e.to_string())?;
        let (w, h) = (tt.width() as usize, tt.height() as usize);
        let y = Lop { d: v.plane_data(0).map_err(|e| e.to_string())?, w, h, buoc: v.plane_stride()[0] as usize };
        let uv = Lop { d: v.plane_data(1).map_err(|e| e.to_string())?, w: w / 2, h: h / 2, buoc: v.plane_stride()[1] as usize };
        let luc = match (thoi, b.pts(), self.ong.base_time(), self.ong.clock()) {
            (true, Some(p), Some(goc), Some(dh)) => {
                // tuổi của khung tính theo đồng hồ của đường ống
                let tuoi = dh.time().map_or(0.0, |t| t.nseconds() as f64 - (goc.nseconds() + p.nseconds()) as f64) * 1e-9;
                if (0.0..1.0).contains(&tuoi) { bay_gio() - tuoi } else { nhan }
            }
            _ => nhan,
        };
        f(y, uv, luc);
        Ok(true)
    }
}

impl Drop for Ong {
    fn drop(&mut self) {
        let _ = self.ong.set_state(gst::State::Null);
    }
}

/// Khung 60 hình/giây của IMX219: phần giữa của khung 1640x1232, cùng cỡ pixel. Góc trái trên và cỡ của nó (đo trên ảnh thật, cả hai camera).
pub const NHANH: [usize; 4] = [180, 256, 1280, 720];

/// Camera CSI (IMX219) ở chế độ 1640x1232, trọn góc nhìn; hay chế độ 60 hình/giây chỉ có phần giữa (`NHANH`).
pub struct CamCsi {
    pub so: i32,
    pub fps: i32,
    co: (usize, usize),
    ong: Option<Ong>,
    /// Số khung camera đã đưa tới từ lúc mở máy
    pub toi: Arc<AtomicU64>,
}

impl CamCsi {
    pub fn moi(so: i32, fps: i32) -> CamCsi {
        CamCsi { so, fps, co: (RONG, CAO), ong: None, toi: Arc::default() }
    }

    pub fn nhanh(so: i32) -> CamCsi {
        CamCsi { so, fps: 60, co: (NHANH[2], NHANH[3]), ong: None, toi: Arc::default() }
    }
}

impl Nguon for CamCsi {
    fn mo(&mut self) -> Result<Option<DaThang>, String> {
        if let Some((pid, lenh)) = ai_giu_camera() {
            return Err(format!("Camera đang được chương trình khác dùng: {lenh} (PID {pid}). Dừng nó thì ở đây tự chạy tiếp"));
        }
        self.ong = Some(Ong::mo(&format!(
            "nvarguscamerasrc sensor-id={} ee-mode=0 tnr-mode=1 ! video/x-raw(memory:NVMM),width={},height={},framerate={}/1 ! \
             nvvidconv ! video/x-raw,format=NV12 ! appsink name=ra max-buffers=1 drop=true sync=false",
            self.so, self.co.0, self.co.1, self.fps
        ))?);
        self.ong.iter().for_each(|o| o.dem_toi(self.toi.clone()));
        Ok(None)
    }

    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        self.ong.as_ref().ok_or("camera chưa mở")?.lay(true, f)
    }

    fn dong(&mut self) {
        self.ong = None;
    }
}

/// Lấy JSON từ một địa chỉ http://máy:cổng/đường.
pub fn tai_json(url: &str) -> Result<serde_json::Value, String> {
    let r = url.strip_prefix("http://").ok_or("địa chỉ phải bắt đầu bằng http://")?;
    let (may, duong) = r.split_once('/').unwrap_or((r, ""));
    let mut s = std::net::TcpStream::connect(may).map_err(|e| format!("không nối được {may}: {e}"))?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok();
    std::io::Write::write_all(&mut s, format!("GET /{duong} HTTP/1.0\r\nHost: {may}\r\n\r\n").as_bytes()).map_err(|e| e.to_string())?;
    let mut d = vec![];
    s.read_to_end(&mut d).map_err(|e| e.to_string())?;
    let k = d.windows(4).position(|w| w == b"\r\n\r\n").ok_or("trả lời không hợp lệ")?;
    serde_json::from_slice(&d[k + 4..]).map_err(|e| e.to_string())
}

pub fn m3(v: &serde_json::Value) -> Option<M3> {
    let mut r = [0.0; 9];
    for (i, o) in r.iter_mut().enumerate() {
        *o = v.get(i / 3)?.get(i % 3)?.as_f64()?;
    }
    Some(r)
}

/// Xem ké hình của `toa_do.py` đang chạy (đã khử méo, cắt quanh tấm gỗ, nén JPEG), không đụng tới camera.
pub struct XemKe {
    pub dia_chi: String,
    /// H của trọn khung hình do chương trình đó ghi ra: so với H của phần cắt thì biết phần cắt nằm ở đâu
    pub tep_luoi: std::path::PathBuf,
    pub k: M3,
    ong: Option<Ong>,
}

impl XemKe {
    pub fn moi(dia_chi: String, tep_luoi: std::path::PathBuf, k: M3) -> XemKe {
        XemKe { dia_chi, tep_luoi, k, ong: None }
    }
}

impl Nguon for XemKe {
    fn mo(&mut self) -> Result<Option<DaThang>, String> {
        let j = tai_json(&format!("{}/api/trang_thai", self.dia_chi))?;
        let h = m3(&j["H"]).ok_or("chương trình kia chưa thấy lưới")?;
        let ca: serde_json::Value = std::fs::read(&self.tep_luoi).ok().and_then(|d| serde_json::from_slice(&d).ok()).ok_or("không đọc được tệp lưới của chương trình kia")?;
        let hc = m3(&ca["H"]).ok_or("tệp lưới hỏng")?;
        let mut k = self.k;
        k[2] -= (hc[2] / hc[8] - h[2] / h[8]).round();
        k[5] -= (hc[5] / hc[8] - h[5] / h[8]).round();
        self.ong = Some(Ong::mo(&format!(
            "souphttpsrc location={}/luong is-live=true ! multipartdemux ! jpegdec ! videoconvert ! video/x-raw,format=NV12,colorimetry=bt601 ! \
             appsink name=ra max-buffers=1 drop=true sync=false",
            self.dia_chi
        ))?);
        Ok(Some(DaThang { h, k, cot: j["cot"].as_i64().unwrap_or(19) as i32, hang: j["hang"].as_i64().unwrap_or(26) as i32 }))
    }

    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        self.ong.as_ref().ok_or("chưa mở")?.lay(false, f)
    }

    fn dong(&mut self) {
        self.ong = None;
    }
}

/// Tệp mo_ta.json: (rộng, cao), số khung mỗi giây, và lưới với thông số camera nếu hình đã khử méo.
fn doc_mo_ta(t: &Path) -> Result<((usize, usize), f64, Option<DaThang>), String> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(t).map_err(|e| format!("{}: {e}", t.display()))?).map_err(|e| format!("{}: {e}", t.display()))?;
    let so = |k: &str| j[k].as_u64().filter(|v| (16..=8192).contains(v) && v % 2 == 0).map(|v| v as usize).ok_or(format!("{}: \"{k}\" phải là số chẵn từ 16 đến 8192", t.display()));
    let thang = m3(&j["H"]).zip(m3(&j["K"])).map(|(h, k)| DaThang { h, k, cot: j["cot"].as_i64().unwrap_or(19) as i32, hang: j["hang"].as_i64().unwrap_or(26) as i32 });
    Ok(((so("rong")?, so("cao")?), j["fps"].as_f64().filter(|f| *f > 0.0).unwrap_or(30.0), thang))
}

/// Khung mới nhất vừa tới qua ống, và đã hết hình chưa.
type HopThu = Arc<(Mutex<(Option<(f64, Vec<u8>)>, bool)>, std::sync::Condvar)>;

/// Nhận hình từ chương trình khác (bộ mô phỏng, trình phát) qua đầu vào chuẩn. Mỗi khung: f64 giờ chụp (CLOCK_MONOTONIC; 0 là ngay lúc nhận) rồi tới
/// ảnh NV12 đúng cỡ ghi trong `mo_ta.json`. Như camera thật: xử lý không kịp thì chỉ giữ khung mới nhất.
pub struct TuOng {
    mo_ta: std::path::PathBuf,
    hop: Option<HopThu>,
    co: (usize, usize),
}

impl TuOng {
    pub fn moi(mo_ta: &Path) -> TuOng {
        TuOng { mo_ta: mo_ta.into(), hop: None, co: (0, 0) }
    }
}

impl Nguon for TuOng {
    fn mo(&mut self) -> Result<Option<DaThang>, String> {
        let (co, _, thang) = doc_mo_ta(&self.mo_ta)?;
        self.co = co;
        if self.hop.is_none() {
            let hop = HopThu::default();
            self.hop = Some(hop.clone());
            std::thread::Builder::new().name("ong".into()).spawn(move || {
                let mut vao = std::io::stdin().lock();
                let (mut gio, mut dem) = ([0u8; 8], vec![0u8; co.0 * co.1 * 3 / 2]);
                while vao.read_exact(&mut gio).and_then(|_| vao.read_exact(&mut dem)).is_ok() {
                    let t = f64::from_le_bytes(gio);
                    let mut k = hop.0.lock().unwrap();
                    // đổi chỗ với khung cũ chưa ai lấy, khỏi phải xin bộ nhớ mới
                    let cu = k.0.replace((if t > 0.0 { t } else { bay_gio() }, std::mem::take(&mut dem)));
                    dem = cu.map_or_else(|| vec![0; co.0 * co.1 * 3 / 2], |c| c.1);
                    hop.1.notify_one();
                }
                hop.0.lock().unwrap().1 = true;
                hop.1.notify_one();
            }).map_err(|e| e.to_string())?;
        }
        Ok(thang)
    }

    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        let h = self.hop.as_ref().ok_or("chưa mở")?;
        let (mut k, het) = h.1.wait_timeout_while(h.0.lock().unwrap(), std::time::Duration::from_secs(3), |k| k.0.is_none() && !k.1).unwrap();
        if het.timed_out() {
            return Err("chưa có hình nào tới qua ống".into());
        }
        let Some((luc, d)) = k.0.take() else { return Ok(false) };
        drop(k);
        let (w, h) = self.co;
        f(Lop { d: &d, w, h, buoc: w }, Lop { d: &d[w * h..], w: w / 2, h: h / 2, buoc: w }, luc);
        Ok(true)
    }

    fn dong(&mut self) {}
}

/// 24 byte đứng trước mỗi khung trên ổ cắm: loại hình (4 chữ), rộng, cao (u16), số thứ tự, số byte (u32), giờ chụp (f64, CLOCK_MONOTONIC). Little endian.
pub const DAU_KHUNG: usize = 24;

/// Đọc phần đầu của một khung NV12 đúng cỡ `co`: (số thứ tự, giờ chụp).
fn doc_dau(d: &[u8; DAU_KHUNG], co: (usize, usize)) -> Result<(u32, f64), String> {
    let (w, h) = (u16::from_le_bytes([d[4], d[5]]) as usize, u16::from_le_bytes([d[6], d[7]]) as usize);
    let (so, n) = (u32::from_le_bytes(d[8..12].try_into().unwrap()), u32::from_le_bytes(d[12..16].try_into().unwrap()) as usize);
    if &d[..4] != b"NV12" || (w, h) != co || n != w * h * 3 / 2 {
        return Err(format!("dây camera đưa hình {} {w}x{h}, cần NV12 {}x{}", String::from_utf8_lossy(&d[..4]), co.0, co.1));
    }
    Ok((so, f64::from_le_bytes(d[16..].try_into().unwrap())))
}

/// Camera nối qua một ổ cắm Unix thay cho cổng CSI: cùng loại hình, cùng cỡ, cùng nhịp với `CamCsi::moi(so, 30)`, nên từ đây trở đi chương trình không phân biệt được
/// hai nguồn. Phía bên kia chỉ gửi khung hình (`DAU_KHUNG`), không nhận gì. Như camera thật: xử lý không kịp thì chỉ giữ khung mới nhất.
pub struct TuDay {
    duong: std::path::PathBuf,
    co: (usize, usize),
    hop: Option<HopThu>,
    day: Option<std::os::unix::net::UnixStream>,
    toi: Arc<AtomicU64>,
}

impl TuDay {
    pub fn moi(duong: &Path) -> TuDay {
        TuDay { duong: duong.into(), co: (RONG, CAO), hop: None, day: None, toi: Arc::default() }
    }
}

impl Nguon for TuDay {
    fn mo(&mut self) -> Result<Option<DaThang>, String> {
        self.dong();
        let mut vao = std::os::unix::net::UnixStream::connect(&self.duong).map_err(|e| format!("dây camera {}: {e}", self.duong.display()))?;
        self.day = Some(vao.try_clone().map_err(|e| e.to_string())?);
        let (hop, co, toi) = (HopThu::default(), self.co, self.toi.clone());
        self.hop = Some(hop.clone());
        std::thread::Builder::new().name("day-cam".into()).spawn(move || {
            let (mut dau, mut dem) = ([0u8; DAU_KHUNG], vec![0u8; co.0 * co.1 * 3 / 2]);
            while vao.read_exact(&mut dau).is_ok() {
                let t = match doc_dau(&dau, co) {
                    Ok((_, t)) => t,
                    Err(e) => {
                        eprintln!("{e}");
                        break;
                    }
                };
                if vao.read_exact(&mut dem).is_err() {
                    break;
                }
                toi.fetch_add(1, Ordering::Relaxed);
                let mut k = hop.0.lock().unwrap();
                // đổi chỗ với khung cũ chưa ai lấy, khỏi phải xin bộ nhớ mới
                let cu = k.0.replace((if t > 0.0 { t } else { bay_gio() }, std::mem::take(&mut dem)));
                dem = cu.map_or_else(|| vec![0; co.0 * co.1 * 3 / 2], |c| c.1);
                hop.1.notify_one();
            }
            hop.0.lock().unwrap().1 = true;
            hop.1.notify_one();
        }).map_err(|e| e.to_string())?;
        Ok(None)
    }

    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        let h = self.hop.as_ref().ok_or("chưa mở")?;
        let (mut k, het) = h.1.wait_timeout_while(h.0.lock().unwrap(), std::time::Duration::from_secs(5), |k| k.0.is_none() && !k.1).unwrap();
        if het.timed_out() {
            return Err("quá 5 giây không có ảnh".into());
        }
        let Some((luc, d)) = k.0.take() else { return Err("dây camera bị rút".into()) };
        drop(k);
        let (w, h) = self.co;
        f(Lop { d: &d, w, h, buoc: w }, Lop { d: &d[w * h..], w: w / 2, h: h / 2, buoc: w }, luc);
        Ok(true)
    }

    fn dong(&mut self) {
        if let Some(d) = self.day.take() {
            let _ = d.shutdown(std::net::Shutdown::Both);
        }
        self.hop = None;
    }
}

/// Nguồn hình của `vien`: camera CSI thật, hay dây camera qua ổ cắm.
pub enum NguonVien {
    Csi(CamCsi),
    Day(TuDay),
}

impl NguonVien {
    /// `ta`: "csi:<số cảm biến>" hay "ong:<đường tới ổ cắm>"; rỗng thì là camera CSI số `so`. tron: trọn góc nhìn, 30 khung mỗi giây.
    pub fn moi(ta: &str, so: i32, tron: bool) -> Result<NguonVien, String> {
        if let Some(d) = ta.strip_prefix("ong:") {
            return if tron { Ok(NguonVien::Day(TuDay::moi(Path::new(d)))) } else { Err("nguồn ong: chỉ dùng với TAM_GO_TRON=1".into()) };
        }
        let so = match ta.strip_prefix("csi:") {
            Some(v) => v.parse().map_err(|_| format!("nguồn hình \"{ta}\" không hợp lệ"))?,
            None if ta.is_empty() => so,
            None => return Err(format!("nguồn hình \"{ta}\" không hợp lệ: cần csi:<số> hay ong:<đường>")),
        };
        Ok(NguonVien::Csi(if tron { CamCsi::moi(so, 30) } else { CamCsi::nhanh(so) }))
    }

    /// Số khung camera đã đưa tới, kể cả khung bị khung sau đè mất.
    pub fn toi(&self) -> u64 {
        match self { NguonVien::Csi(n) => &n.toi, NguonVien::Day(n) => &n.toi }.load(Ordering::Relaxed)
    }

    pub fn nguon(&mut self) -> &mut dyn Nguon {
        match self { NguonVien::Csi(n) => n, NguonVien::Day(n) => n }
    }
}

/// Phát lại một thư mục: `hinh.nv12` (các khung NV12 nối nhau) và `mo_ta.json` {rong, cao, fps, H, K, cot, hang}. Có H là hình đã khử méo. Có "lich" (danh
/// sách số thứ tự khung) thì lần lượt phát những khung đó: cảnh đứng yên lâu chỉ cần ghi vài khung.
/// Như camera thật: máy xử lý không kịp thì những khung đã trôi qua bị bỏ.
pub struct Tep {
    thu_muc: std::path::PathBuf,
    /// Lúc phát khung đầu tiên (CLOCK_MONOTONIC), 0 là chưa phát
    pub goc: Arc<Mutex<f64>>,
    lap: bool,
    tep: Option<std::fs::File>,
    co: (usize, usize),
    fps: f64,
    stt: u64,
    dem: Vec<u8>,
    lich: Vec<u64>,
}

impl Tep {
    pub fn moi(thu_muc: &Path, lap: bool) -> Tep {
        Tep { thu_muc: thu_muc.into(), goc: Arc::default(), lap, tep: None, co: (0, 0), fps: 30.0, stt: 0, dem: vec![], lich: vec![] }
    }

    /// Phát theo đồng hồ của đoạn phim kia: hai camera ghi cùng lúc.
    pub fn cung_gio(self, kia: &Tep) -> Tep {
        Tep { goc: kia.goc.clone(), ..self }
    }

    pub fn co_phim(&self) -> bool {
        self.thu_muc.join("mo_ta.json").exists()
    }
}

impl Nguon for Tep {
    fn mo(&mut self) -> Result<Option<DaThang>, String> {
        let mt = self.thu_muc.join("mo_ta.json");
        let (co, fps, thang) = doc_mo_ta(&mt)?;
        (self.co, self.fps) = (co, fps);
        let j: serde_json::Value = std::fs::read(&mt).ok().and_then(|d| serde_json::from_slice(&d).ok()).unwrap_or_default();
        self.lich = j["lich"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).collect()).unwrap_or_default();
        let t = self.thu_muc.join("hinh.nv12");
        self.tep = Some(std::fs::File::open(&t).map_err(|e| format!("{}: {e}", t.display()))?);
        self.dem = vec![0; self.co.0 * self.co.1 * 3 / 2];
        let mut g = self.goc.lock().unwrap();
        if *g == 0.0 {
            *g = bay_gio() + 0.1;
        }
        Ok(thang)
    }

    fn lay(&mut self, f: &mut dyn FnMut(Lop, Lop, f64)) -> Result<bool, String> {
        use std::os::unix::fs::FileExt;
        let goc = *self.goc.lock().unwrap();
        let t = self.tep.as_ref().ok_or("chưa mở")?;
        let co = self.dem.len().max(1) as u64;
        let so_khung = t.metadata().map_err(|e| e.to_string())?.len() / co;
        let n = if self.lich.is_empty() { so_khung } else { self.lich.len() as u64 };
        // khung mới nhất camera đã chụp xong, tính tới lúc này
        self.stt = self.stt.max(((bay_gio() - goc) * self.fps).max(0.0) as u64);
        if n == 0 || (!self.lap && self.stt >= n) {
            return Ok(false);
        }
        let k = self.lich.get((self.stt % n) as usize).copied().unwrap_or(self.stt % n);
        t.read_exact_at(&mut self.dem, k * co).map_err(|e| format!("khung {k} của {}: {e}", self.thu_muc.display()))?;
        let luc = goc + self.stt as f64 / self.fps;
        self.stt += 1;
        std::thread::sleep(std::time::Duration::from_secs_f64((luc - bay_gio()).max(0.0)));
        let (w, h) = self.co;
        let (y, uv) = self.dem.split_at(w * h);
        f(Lop { d: y, w, h, buoc: w }, Lop { d: uv, w: w / 2, h: h / 2, buoc: w }, luc);
        Ok(true)
    }

    fn dong(&mut self) {
        self.tep = None;
    }

    fn doi_duoc(&self) -> bool {
        true
    }
}

/// Ghi `n` khung hình của một nguồn ra thư mục, để `Tep` phát lại.
pub fn ghi(nguon: &mut dyn Nguon, ra: &Path, n: usize) -> Result<(), String> {
    use std::io::Write;
    std::fs::create_dir_all(ra).map_err(|e| e.to_string())?;
    let thang = nguon.mo()?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(ra.join("hinh.nv12")).map_err(|e| e.to_string())?);
    let (mut co, mut dau, mut cuoi, mut loi) = ((0, 0), 0.0, 0.0, None);
    for i in 0..n {
        let con = nguon.lay(&mut |y, uv, luc| {
            if i == 0 {
                (co, dau) = (((y.w & !1), (y.h & !1)), luc);
            }
            cuoi = luc;
            let r = (0..co.1).try_for_each(|j| f.write_all(&y.d[j * y.buoc..][..co.0])).and_then(|_| (0..co.1 / 2).try_for_each(|j| f.write_all(&uv.d[j * uv.buoc..][..co.0])));
            loi = r.err().map(|e| e.to_string()).or(loi.take());
        })?;
        if !con || loi.is_some() {
            break;
        }
    }
    let mut j = serde_json::json!({"rong": co.0, "cao": co.1, "fps": (n.max(2) - 1) as f64 / (cuoi - dau as f64).max(1e-3)});
    if let Some(t) = thang {
        let m = |m: &M3| m.chunks(3).map(|r| r.to_vec()).collect::<Vec<_>>();
        (j["H"], j["K"], j["cot"], j["hang"]) = (m(&t.h).into(), m(&t.k).into(), t.cot.into(), t.hang.into());
    }
    std::fs::write(ra.join("mo_ta.json"), j.to_string()).map_err(|e| e.to_string())?;
    loi.map_or(Ok(()), Err)
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn luc_chup_lay_theo_dau_thoi_gian_cua_khung() {
        // nguồn sống như camera, nhưng khung phải đợi hai khung sau tới rồi mới ra khỏi ống (67 ms): lúc chụp phải lùi về trước đúng chừng đó
        let o = Ong::mo("videotestsrc is-live=true pattern=black ! video/x-raw,format=NV12,width=322,height=240,framerate=30/1 ! \
                         queue min-threshold-buffers=3 ! appsink name=ra max-buffers=1 drop=true sync=false").unwrap();
        let mut luc = vec![];
        for _ in 0..12 {
            let nhan = std::cell::Cell::new(0.0);
            let co = o.lay(true, &mut |y, uv, t| {
                nhan.set(bay_gio());
                assert_eq!((y.w, y.h, uv.w, uv.h), (322, 240, 161, 120));
                assert!(y.buoc >= 322 && y.d.len() >= y.buoc * 239 + 322 && uv.d.len() >= uv.buoc * 119 + 322);
                luc.push((t, bay_gio() - t));
            }).unwrap();
            assert!(co);
        }
        // bỏ mấy khung đầu lúc ống còn đang đầy dần
        for c in luc[3..].windows(2) {
            assert!((c[1].0 - c[0].0 - 1.0 / 30.0).abs() < 0.012, "{luc:?}");
            assert!((0.06..0.12).contains(&c[1].1), "{luc:?}");
        }
    }
}
