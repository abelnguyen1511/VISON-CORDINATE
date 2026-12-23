//! Bộ nhớ chung: chương trình khác trên cùng máy đọc input thẳng từ RAM (vài micro giây), không qua mạng, viết bằng ngôn ngữ nào cũng được.
//!
//! Tệp `/dev/shm/<tên>`:
//!
//! | Byte | Nội dung |
//! |---|---|
//! | 0 | 8 chữ `TAMGO3D1` |
//! | 8 | u32: JSON mô tả dài bao nhiêu byte |
//! | 12 | u32: 1 là đang chạy, 0 là đã tắt (mở lại tệp để nối với lần chạy mới) |
//! | 64 + 64 g | u64: nhóm g đã công bố mấy lần (0: chưa có gì) |
//! | 256 | JSON mô tả: mỗi nhóm nằm ở đâu, có những mảng nào |
//! | 65536 | dữ liệu |
//!
//! Mỗi nhóm có 4 vùng xoay vòng: lần công bố thứ n nằm ở vùng (n - 1) % 4. Đầu vùng có u64 n và f64 lúc công bố, từ byte 64 của vùng là các
//! mảng. Đọc: lấy n, chép vùng đó ra, rồi xem lại số đếm; chưa tăng quá 2 thì bản chép lành lặn. Người ghi không bao giờ phải chờ người đọc.
use crate::quan_sat::Khay;
use serde_json::{json, Value};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

const DAU: &[u8; 8] = b"TAMGO3D1";
const SO_VUNG: usize = 4;
const DU_LIEU: usize = 65536;
const JSON_O: usize = 256;
const MANG_O: usize = 64;

pub struct ChiaSe {
    tep: PathBuf,
    ino: u64,
    p: *mut u8,
    co: usize,
    /// (bắt đầu, khoảng cách giữa hai vùng, số byte dữ liệu) của mỗi nhóm
    nhom: Vec<(usize, usize, usize)>,
}

// SAFETY: vùng nhớ sống tới lúc drop, và chỉ ghi qua &mut self
unsafe impl Send for ChiaSe {}

fn loi(tep: &Path) -> String {
    format!("Không mở được bộ nhớ chung {}: {}", tep.display(), std::io::Error::last_os_error())
}

impl ChiaSe {
    /// Tạo tệp mới. them: những thứ ghi kèm vào JSON mô tả.
    pub fn moi(ten: &str, nhom: &[(&str, &Khay)], them: &Value, bay_gio: f64) -> Result<ChiaSe, String> {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        if ten.is_empty() || ten.contains('/') {
            return Err("Tên bộ nhớ chung không được rỗng hay có dấu /".into());
        }
        let tep = Path::new("/dev/shm").join(ten);
        bao_da_tat(&tep, bay_gio)?;
        let mut vt = vec![];
        let mut tu = DU_LIEU;
        let mut mo_ta = vec![];
        for (g, (t, k)) in nhom.iter().enumerate() {
            let co = k.byte().len();
            let buoc = (MANG_O + co).next_multiple_of(4096);
            mo_ta.push(json!({"ten": t, "dem": 64 + 64 * g, "tu": tu, "buoc": buoc, "so_vung": SO_VUNG, "mang_tu": MANG_O, "co": co, "mang": k.dac_ta()}));
            vt.push((tu, buoc, co));
            tu += buoc * SO_VUNG;
        }
        let mut j = them.clone();
        j["nhom"] = mo_ta.into();
        let j = j.to_string();
        if JSON_O + j.len() > DU_LIEU || nhom.len() > 2 {
            return Err("Mô tả quá dài".into());
        }
        // ghi vào tệp tạm rồi đổi tên: ai đang mở tệp cũ thì vẫn an toàn
        let tam = tep.with_extension(format!("{}", std::process::id()));
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).mode(0o644).open(&tam).map_err(|_| loi(&tep))?;
        f.set_len(tu as u64).map_err(|_| loi(&tep))?;
        // SAFETY: ánh xạ tệp vừa tạo, đủ cỡ
        let p = unsafe { libc::mmap(std::ptr::null_mut(), tu, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            let e = loi(&tep);
            let _ = std::fs::remove_file(&tam);
            return Err(e);
        }
        let p = p as *mut u8;
        // SAFETY: mọi chỗ ghi đều nằm trong phần đầu tệp (nhỏ hơn DU_LIEU)
        unsafe {
            std::ptr::copy_nonoverlapping(DAU.as_ptr(), p, 8);
            (p.add(8) as *mut u32).write(j.len() as u32);
            std::ptr::copy_nonoverlapping(j.as_ptr(), p.add(JSON_O), j.len());
            (*(p.add(12) as *const AtomicU32)).store(1, Ordering::Release);
        }
        let ino = f.metadata().map_or(0, |m| m.ino());
        let s = ChiaSe { tep, ino, p, co: tu, nhom: vt };
        std::fs::rename(&tam, &s.tep).map_err(|_| loi(&s.tep))?;
        Ok(s)
    }

    pub fn tep(&self) -> &Path {
        &self.tep
    }

    pub fn ghi(&mut self, g: usize, k: &Khay, luc: f64) {
        let (tu, buoc, co) = self.nhom[g];
        assert_eq!(co, k.byte().len());
        // SAFETY: số đếm và vùng dữ liệu nằm trong phần đã ánh xạ, đúng canh lề 8 byte
        unsafe {
            let dem = &*(self.p.add(64 + 64 * g) as *const AtomicU64);
            let n = dem.load(Ordering::Relaxed) + 1;
            let v = self.p.add(tu + (n as usize - 1) % SO_VUNG * buoc);
            let dau = &*(v as *const AtomicU64);
            dau.store(0, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            (v.add(8) as *mut f64).write(luc);
            std::ptr::copy_nonoverlapping(k.byte().as_ptr(), v.add(MANG_O), co);
            dau.store(n, Ordering::Release);
            dem.store(n, Ordering::Release);
        }
    }
}

/// Có tệp của lần chạy trước thì báo cho người đang đọc biết là nó đã tắt. Nếu có chương trình khác đang ghi vào đó thì dừng lại.
fn bao_da_tat(tep: &Path, bay_gio: f64) -> Result<(), String> {
    let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).open(tep) else { return Ok(()) };
    use std::os::unix::fs::FileExt;
    let mut d = [0u8; 80];
    if f.read_exact_at(&mut d, 0).is_err() || &d[..8] != DAU {
        return Err(format!("{} là tệp của chương trình khác. Chọn tên khác bằng --chia-se", tep.display()));
    }
    let n = u64::from_le_bytes(d[64..72].try_into().unwrap());
    let song = u32::from_le_bytes(d[12..16].try_into().unwrap()) == 1;
    let mut j = vec![0u8; u32::from_le_bytes(d[8..12].try_into().unwrap()) as usize];
    let vung = f.read_exact_at(&mut j, JSON_O as u64).ok().and_then(|_| serde_json::from_slice::<Value>(&j).ok()).and_then(|j| Some((j["nhom"][0]["tu"].as_u64()?, j["nhom"][0]["buoc"].as_u64()?)));
    if let (true, Some((tu, buoc)), true) = (song, vung, n > 0) {
        let mut l = [0u8; 8];
        if f.read_exact_at(&mut l, tu + (n - 1) % SO_VUNG as u64 * buoc + 8).is_ok() && (0.0..2.0).contains(&(bay_gio - f64::from_le_bytes(l))) {
            return Err(format!("Đã có một chương trình khác đang ghi vào {}. Tắt nó đi, hoặc chọn tên khác bằng --chia-se", tep.display()));
        }
    }
    let _ = f.write_all_at(&0u32.to_le_bytes(), 12);
    Ok(())
}

impl Drop for ChiaSe {
    fn drop(&mut self) {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: vùng này do chính mình ánh xạ
        unsafe {
            (*(self.p.add(12) as *const AtomicU32)).store(0, Ordering::Release);
            libc::munmap(self.p as *mut libc::c_void, self.co);
        }
        // chỉ xoá đúng tệp của mình
        if std::fs::metadata(&self.tep).is_ok_and(|m| m.ino() == self.ino) {
            let _ = std::fs::remove_file(&self.tep);
        }
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::quan_sat::{BoQuanSat, HoSo};

    #[test]
    fn doc_song_song_khong_bao_gio_rach() {
        let mut b = BoQuanSat::moi(HoSo::tu_json(json!({"so_vat": 64, "ban_do": {}})).unwrap()).unwrap();
        let ten = format!("tam_go_thu_{}", std::process::id());
        let mut s = ChiaSe::moi(&ten, &[("nhanh", &b.nhanh), ("day", &b.day)], &json!({"a": 1}), 0.0).unwrap();
        let f = std::fs::File::open(s.tep()).unwrap();
        let co = f.metadata().unwrap().len() as usize;
        // SAFETY: chỉ đọc, và tệp còn nguyên tới cuối bài thử
        let p = unsafe { libc::mmap(std::ptr::null_mut(), co, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) } as usize;
        let doc = |o: usize| unsafe { (*((p + o) as *const AtomicU64)).load(Ordering::Acquire) };
        let j: Value = serde_json::from_slice(unsafe { std::slice::from_raw_parts((p + JSON_O) as *const u8, *((p + 8) as *const u32) as usize) }).unwrap();
        let g = &j["nhom"][0];
        let (tu, buoc) = (g["tu"].as_u64().unwrap() as usize, g["buoc"].as_u64().unwrap() as usize);
        let vt = g["mang"].as_array().unwrap().iter().find(|m| m["ten"] == "vi_tri").unwrap()["tu"].as_u64().unwrap() as usize;
        std::thread::scope(|t| {
            let doc = &doc;
            let h = t.spawn(move || {
                let (mut lanh, mut truoc) = (0, 0);
                while truoc < 20000 {
                    let n = doc(64);
                    if n == 0 {
                        continue;
                    }
                    let v = tu + (n as usize - 1) % SO_VUNG * buoc;
                    let a: Vec<f32> = unsafe { std::slice::from_raw_parts((p + v + MANG_O + vt) as *const f32, 192) }.to_vec();
                    fence(Ordering::SeqCst);
                    if doc(64) - n <= 2 {
                        assert!(doc(v) == n || doc(64) - n > 2);
                        assert!(a.iter().all(|x| *x == a[0]), "rách ở lần {n}");
                        lanh += 1;
                    }
                    truoc = n;
                }
                lanh
            });
            for i in 1..=20000 {
                b.nhanh.f32("vi_tri").fill(i as f32);
                s.ghi(0, &b.nhanh, i as f64);
            }
            assert!(h.join().unwrap() > 100);
        });
        let tep = s.tep().to_path_buf();
        // chương trình thứ hai không được giành khi cái đầu còn sống
        assert!(ChiaSe::moi(&ten, &[("nhanh", &b.nhanh)], &json!({}), 20001.0).is_err());
        drop(s);
        assert!(!tep.exists() && unsafe { *((p + 12) as *const u32) } == 0);
    }
}
