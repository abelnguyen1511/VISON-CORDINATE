//! Nối với bộ vẽ ve_nhanh.c: nạp cảnh đã nướng sẵn (san/), đặt vật, vẽ, lấy khung hình của từng camera.
//!
//! Bộ vẽ giữ mọi thứ trong biến toàn cục nên mỗi tiến trình chỉ có một cảnh. Ai gọi gì lúc nào thì do `main.rs` giữ khoá.
use serde_json::Value;
use std::ffi::{c_float, c_int, c_void};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

extern "C" {
    fn nhe_den(n0: c_int, nen: *const c_void, n1: c_int, tuong: *const c_void, r: c_int, roi: *const c_void, s: c_int, y0: c_float);
    fn nhe_cam(b: c_int, p: *const c_float, w: c_int, h: c_int, kieu: c_int, nen: *const c_void, phu_nen: *const c_void, phu_tuong: *const c_void, thang: c_float);
    fn nhe_nhieu(y: *const c_void, uv: *const c_void, he: *const c_float);
    fn nhe_vl(i: c_int, nham: c_float, bong: c_float, soi: *const c_void);
    fn nhe_luoi(nv: c_int, v: *const c_void, vl: *const c_void, nt: c_int, t: *const c_void, nbv: c_int, bv: *const c_void, nbt: c_int, bt: *const c_void, px: c_float) -> c_int;
    fn nhe_san();
    fn nhe_dat(i: c_int, r: *const c_float, t: *const c_float, hien: c_int);
    fn nhe_day(i: c_int, r: *const c_float) -> c_float;
    fn nhe_ve(nhap: c_int) -> c_int;
    fn nhe_pha(b: c_int, k: c_int, n: *mut c_int) -> *const u8;
    fn nhe_xem(n: *mut c_int, w: *mut c_int, h: *mut c_int) -> *const u8;
    fn nhe_so_pha() -> c_int;
}

pub type M3 = [f64; 9];

/// Số thực trong một danh sách JSON.
pub fn cac_so(v: &Value) -> Vec<f64> { v.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default() }
fn so(v: &Value) -> f32 { v.as_f64().unwrap_or(0.) as f32 }

/// Nạp cảnh. Trả về mục lục của nó (canh_that.json).
pub fn nap(san: &Path) -> Result<Value, String> {
    let doc = |t: &str| std::fs::read(san.join(t)).map_err(|_| "Chưa nướng cảnh. Chạy một lần: python3 mo_phong/nuong.py".to_string());
    let d: Value = serde_json::from_slice(&doc("canh_that.json")?).map_err(|e| format!("canh_that.json hỏng: {e}"))?;
    let f = File::open(san.join("canh.bin")).map_err(|e| format!("Không mở được canh.bin: {e}"))?;
    let dai = f.metadata().map_err(|e| e.to_string())?.len() as usize;
    // Chỉ ánh xạ tệp vào bộ nhớ, không chép: máy thiếu RAM thì tự bỏ ra được. Giữ suốt đời chương trình.
    let goc = unsafe { libc::mmap(std::ptr::null_mut(), dai, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
    if goc == libc::MAP_FAILED { return Err("Không ánh xạ được canh.bin".into()); }
    let muc = &d["muc"];
    let co = |t: &str, i: usize| muc[t]["co"][i].as_u64().unwrap_or(0) as c_int;
    let cho = |t: &str| -> Result<*const c_void, String> {
        let kieu = muc[t]["kieu"].as_str().ok_or(format!("canh_that.json thiếu mục {t}"))?;
        let byte = kieu[kieu.len() - 1..].parse::<usize>().unwrap_or(1) * cac_so(&muc[t]["co"]).iter().product::<f64>() as usize;
        let tu = muc[t]["tu"].as_u64().unwrap_or(u64::MAX) as usize;
        if tu.saturating_add(byte) > dai { return Err(format!("canh.bin không đủ chỗ cho mục {t}: nướng lại cảnh")); }
        Ok(unsafe { (goc as *const u8).add(tu) } as *const c_void)
    };
    let b = co("soi", 1);
    unsafe {
        nhe_den(co("huong_nen", 0), cho("huong_nen")?, co("huong_tuong", 0), cho("huong_tuong")?, co("roi", 1), cho("roi")?, b, so(&d["y0"]));
        let mut nhieu = Vec::new();
        for (i, c) in d["cam"].as_array().ok_or("canh_that.json không có camera")?.iter().enumerate() {
            let mut p: Vec<f32> = Vec::new();
            for q in [&c["K"], &c["D"], &c["R"][0], &c["R"][1], &c["R"][2], &c["C"]] { p.extend(cac_so(q).iter().map(|&x| x as f32)); }
            p.extend([so(&c["nhoe"]), so(&c["goc"])]);
            for q in [&c["phoi"], &c["can"]] { p.extend(cac_so(q).iter().map(|&x| x as f32)); }
            if p.len() != 28 { return Err(format!("camera {i} thiếu thông số: nướng lại cảnh")); }
            nhe_cam(i as c_int, p.as_ptr(), so(&c["co"][0]) as c_int, so(&c["co"][1]) as c_int, (c["dang"] == "MJPG") as c_int, cho(&format!("nen_{i}"))?, cho(&format!("phu_nen_{i}"))?, cho(&format!("phu_tuong_{i}"))?, so(&d["thang"]));
            nhieu.extend([so(&c["nhieu"]); 16]);
        }
        nhe_nhieu(cho("nhieu_y")?, cho("nhieu_uv")?, nhieu.as_ptr());
        for (i, v) in d["vl"].as_array().into_iter().flatten().enumerate() {
            nhe_vl(i as c_int, so(&v["nham"]), so(&v["bong"]), (cho("soi")? as *const u8).add(v["ban_do"].as_u64().unwrap_or(0) as usize * (b * b * 12) as usize) as *const c_void);
        }
        for (i, l) in d["luoi"].as_array().into_iter().flatten().enumerate() {
            let t = |n: &str| format!("{n}_{i}");
            nhe_luoi(co(&t("dinh"), 0), cho(&t("dinh"))?, cho(&t("vl"))?, co(&t("tg"), 0), cho(&t("tg"))?, co(&t("bv"), 0), cho(&t("bv"))?, co(&t("bf"), 0), cho(&t("bf"))?, so(&l["phan_xa"]));
        }
        nhe_san();
    }
    Ok(d)
}

/// Ma trận quay viết theo hàng; góc bằng độ: xoay quanh trục đứng, nghiêng đầu lên xuống, lăn quanh trục dài của vật.
pub fn quay(xoay: f64, nghieng: f64, lan: f64) -> M3 {
    let ((sz, cz), (sy, cy), (sx, cx)) = (xoay.to_radians().sin_cos(), nghieng.to_radians().sin_cos(), lan.to_radians().sin_cos());
    [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, -sy, cy * sx, cy * cx]
}

fn f9(r: &M3) -> [f32; 9] { r.map(|x| x as f32) }
/// Điểm thấp nhất của vật thứ i, khi nó quay theo r.
pub fn day(i: usize, r: &M3) -> f64 { unsafe { nhe_day(i as c_int, f9(r).as_ptr()) as f64 } }
pub fn dat(i: usize, r: &M3, t: &[f64; 3], hien: bool) { unsafe { nhe_dat(i as c_int, f9(r).as_ptr(), t.map(|x| x as f32).as_ptr(), hien as c_int) } }
/// Vẽ lại chỗ đã đổi. Trả về hình có đổi không.
pub fn ve(nhap: bool) -> bool { unsafe { nhe_ve(nhap as c_int) != 0 } }
pub fn so_pha() -> usize { unsafe { nhe_so_pha() as usize } }

/// Các byte của một khung. Chúng nằm trong bộ nhớ của bộ vẽ và chỉ đổi khi gọi lại `pha` với đúng khung đó.
#[derive(Clone, Copy)]
pub struct Byte { p: *const u8, n: usize }
unsafe impl Send for Byte {}
impl Byte { pub fn xem(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.p, self.n) } } }

/// Khung thứ k của camera b, có nhiễu, đủ byte như camera thật đưa ra.
pub fn pha(b: usize, k: usize) -> Byte { let mut n = 0; let p = unsafe { nhe_pha(b as c_int, k as c_int, &mut n) }; Byte { p, n: n as usize } }
/// Hình camera ngang thu nhỏ một nửa, JPEG, chưa có nhiễu: cho trang của người thử.
pub fn xem() -> Byte { let (mut n, mut w, mut h) = (0, 0, 0); let p = unsafe { nhe_xem(&mut n, &mut w, &mut h) }; Byte { p, n: n as usize } }
