//! Hàm C để Python gọi qua ctypes.
use crate::do_sau::Sau;
use crate::gia_lap::{self, Anh, Canh, Den, Khoi};
use crate::hinh_hoc::TuThe;
use crate::khop::{khop, CaiDat, GocNhin, CAC_DANG};
use crate::hinh_vat::{dung_hinh, dung_thu};
use crate::mat_na::MatNa;
use crate::tach::{self, AnhYuv, Chuan, Nguong};
use std::slice::{from_raw_parts as doc, from_raw_parts_mut as ghi};

/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu: h, k 9 số; nen và anh w*h*3; do_cao và id w*h; khoi n phần tử.
#[no_mangle]
pub unsafe extern "C" fn gl_ve(h: *const f64, k: *const f64, nen: *const u8, rong: i32, cao: i32, khoi: *const Khoi, n: i32, den: *const Den, mau_phu: i32, anh: *mut u8, do_cao: *mut f32, id: *mut u8) {
    let (w, hh) = (rong as usize, cao as usize);
    let canh = Canh::moi(doc(khoi, n as usize));
    let ra = Anh { mau: ghi(anh, w * hh * 3), cao: ghi(do_cao, w * hh), id: ghi(id, w * hh) };
    gia_lap::ve(&*(h as *const [f64; 9]), &*(k as *const [f64; 9]), doc(nen, w * hh * 3), w, &canh, &*den, mau_phu as usize, ra);
}

/// # Safety
/// ra phải đủ nx*ny*nz byte.
#[no_mangle]
pub unsafe extern "C" fn gl_the_tich(khoi: *const Khoi, n: i32, goc: *const f32, buoc: f32, nx: i32, ny: i32, nz: i32, ra: *mut u8) {
    let canh = Canh::moi(doc(khoi, n as usize));
    gia_lap::the_tich(&canh, *(goc as *const [f32; 3]), buoc, nx as usize, ny as usize, ghi(ra, (nx * ny * nz) as usize));
}

unsafe fn cai_dat(c: *const f64) -> CaiDat {
    if c.is_null() {
        return CaiDat::default();
    }
    let c = doc(c, 6);
    CaiDat { tin_cao: c[0], sai_cao: c[1], sai_he: c[2], tron: c[3], phat_lang_tru: c[4], phat_truong: c[5] }
}

/// Tạo một góc nhìn của vật `so`. nhan: ảnh số của vật (w*h). cao: độ cao mạng đo cho từng pixel (w*h) hoặc null.
/// Trả về null nếu vật không có pixel nào.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu; kết quả phải được trả lại qua `kh_goc_xoa`.
#[no_mangle]
pub unsafe extern "C" fn kh_goc(h: *const f64, k: *const f64, nhan: *const u8, rong: i32, cao: i32, so: i32, do_cao: *const f32) -> *mut GocNhin {
    let (w, hh) = (rong as usize, cao as usize);
    let tt = TuThe::tu_h(&*(h as *const [f64; 9]), &*(k as *const [f64; 9]));
    let Some(m) = MatNa::tu_nhan(doc(nhan, w * hh), w, hh, so as u8, 4) else { return std::ptr::null_mut() };
    let z = (!do_cao.is_null()).then(|| {
        let z = doc(do_cao, w * hh);
        let mut r = vec![0f32; m.w * m.h];
        for j in 0..m.h {
            for i in 0..m.w {
                if m.m[j * m.w + i] > 0 {
                    r[j * m.w + i] = z[(m.y0 as usize + j) * w + m.x0 as usize + i];
                }
            }
        }
        r
    });
    Box::into_raw(Box::new(GocNhin::moi(tt, m, z.as_deref())))
}

/// # Safety
/// g phải do `kh_goc` tạo ra và chưa xoá.
#[no_mangle]
pub unsafe extern "C" fn kh_goc_xoa(g: *mut GocNhin) {
    if !g.is_null() {
        drop(Box::from_raw(g));
    }
}

/// Khớp khối cho các góc nhìn. ra: mỗi dòng 9 số (dáng, 6 tham số, độ lệch, hệ số độ cao), tốt nhất trước. Trả về số dòng.
/// # Safety
/// goc: n con trỏ do `kh_goc` tạo; ra: đủ 9 * toi_da số. n góc bị lấy đi và xoá luôn.
#[no_mangle]
pub unsafe extern "C" fn kh_khop(goc: *const *mut GocNhin, n: i32, cd: *const f64, ra: *mut f64, toi_da: i32) -> i32 {
    let g: Vec<GocNhin> = doc(goc, n as usize).iter().map(|p| *Box::from_raw(*p)).collect();
    let cd = cai_dat(cd);
    let ds = khop(&g, cd, &CAC_DANG);
    let ra = ghi(ra, 9 * toi_da as usize);
    let n = ds.len().min(toi_da as usize);
    for (k, r) in ds.iter().zip(ra.chunks_mut(9)) {
        r[0] = k.dang as i32 as f64;
        r[1..7].copy_from_slice(&k.p);
        r[7] = k.lech;
        r[8] = k.he;
    }
    n as i32
}

/// Dựng hình 3D của vật trên lưới cột (x0, y0, buoc, nx, ny): mỗi cột là đoạn [đáy, đỉnh], đỉnh <= đáy là trống.
/// ts: 12 số: khối cơ bản khớp nhất (9 số như `kh_khop`), lệch bóng, lệch độ cao, lệch của dáng được chọn.
/// kieu: -1 tự chọn dáng; 0, 1, 2 ép dùng khối cơ bản, lăng trụ, trường độ cao. Trả về dáng: 0..8 khối cơ bản, 10 lăng trụ, 11 trường độ cao, -1 không dựng được.
/// # Safety
/// goc: n con trỏ do `kh_goc` tạo, bị lấy đi và xoá luôn; day, dinh: đủ nx*ny số.
#[no_mangle]
pub unsafe extern "C" fn kh_hinh(goc: *const *mut GocNhin, n: i32, cd: *const f64, x0: f64, y0: f64, buoc: f64, nx: i32, ny: i32, kieu: i32, day: *mut f32, dinh: *mut f32, ts: *mut f64) -> i32 {
    let g: Vec<GocNhin> = doc(goc, n as usize).iter().map(|p| *Box::from_raw(*p)).collect();
    let Some(h) = (if kieu < 0 { dung_hinh(&g, cai_dat(cd)) } else { dung_thu(&g, cai_dat(cd), kieu) }) else { return -1 };
    let (nx, ny) = (nx as usize, ny as usize);
    let (day, dinh) = (ghi(day, nx * ny), ghi(dinh, nx * ny));
    for j in 0..ny {
        for i in 0..nx {
            let c = h.cot(x0 + (i as f64 + 0.5) * buoc, y0 + (j as f64 + 0.5) * buoc);
            (day[j * nx + i], dinh[j * nx + i]) = c.map_or((0.0, 0.0), |c| (c.0 as f32, c.1 as f32));
        }
    }
    let r = ghi(ts, 12);
    r[0] = h.khoi.dang as i32 as f64;
    r[1..7].copy_from_slice(&h.khoi.p);
    r[7..12].copy_from_slice(&[h.khoi.lech, h.khoi.he, h.khoi.lech_bong, h.khoi.lech_cao, h.lech]);
    h.dang()
}

/// Tách vật (để thử nghiệm). Ảnh NV12 rời: y (w*h), uv (w*h/2) của ảnh lúc này và ảnh mặt gỗ; vung: w/2*h/2.
/// nhan: ảnh số của vật đủ nét (w*h) được ghi ra. Trả về số vật.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu.
#[no_mangle]
pub unsafe extern "C" fn ta_tim(y: *const u8, uv: *const u8, yc: *const u8, uvc: *const u8, vung: *const u8, w: i32, h: i32, nho: i32, nguong: *const f32, nhan: *mut u8, ms: *mut f64) -> i32 {
    let (w, h) = (w as usize, h as usize);
    let anh = |y, uv| AnhYuv { w, h, y: doc(y, w * h).to_vec(), uv: doc(uv, w * h / 2).to_vec() };
    let c = Chuan::moi(anh(yc, uvc), doc(vung, w * h / 4).to_vec());
    let a = anh(y, uv);
    let n = if nguong.is_null() { Nguong::default() } else { let n = doc(nguong, 5); Nguong { mau: n[0], do_: n[1], sang: n[2], toi: n[3], net: n[4] } };
    let t = std::time::Instant::now();
    let (ds, _) = tach::tim(&a, &c, &n, nho as usize, |_| None);
    *ms = t.elapsed().as_secs_f64() * 1e3;
    let nhan = ghi(nhan, w * h);
    nhan.fill(0);
    for (i, m) in ds.iter().enumerate().take(250) {
        crate::anh::to_da_giac(&m.vien, w, h, 0, 0, |j, a, b| nhan[j * w + a..j * w + b].fill(i as u8 + 1));
    }
    ds.len() as i32
}

/// Các lớp đặc trưng và mặt nạ thô ở nửa độ phân giải, để soi khi thử nghiệm: ra gồm 6 lớp (màu, đỏ, sáng, nét, thô, chắc chắn).
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu; ra đủ 6 * w/2 * h/2 số.
#[no_mangle]
pub unsafe extern "C" fn ta_dac_trung(y: *const u8, uv: *const u8, yc: *const u8, uvc: *const u8, vung: *const u8, w: i32, h: i32, ra: *mut f32) {
    let (w, h) = (w as usize, h as usize);
    let anh = |y, uv| AnhYuv { w, h, y: doc(y, w * h).to_vec(), uv: doc(uv, w * h / 2).to_vec() };
    let c = Chuan::moi(anh(yc, uvc), doc(vung, w * h / 4).to_vec());
    let d = tach::dac_trung(&anh(y, uv), &c);
    let (m, s) = tach::tho(&d, &c, &Nguong::default(), |_| None);
    let n = w * h / 4;
    let ra = ghi(ra, 6 * n);
    ra[..n].copy_from_slice(&d.mau);
    ra[n..2 * n].copy_from_slice(&d.do_);
    ra[2 * n..3 * n].copy_from_slice(&d.sang);
    ra[3 * n..4 * n].copy_from_slice(&d.net);
    for k in 0..n {
        ra[4 * n + k] = m[k] as f32;
        ra[5 * n + k] = s[k] as f32;
    }
}

/// Tách vật có dùng độ sâu (nối được phần vật thò khỏi tấm gỗ) và tính độ cao. q: nghịch đảo độ sâu (qw*qh) của khung ảnh `khung` (x0, y0, rộng, cao).
/// nhan (w*h): nếu `co_san` thì đọc vào làm mặt nạ có sẵn, không thì ghi ra. cao (w*h): độ cao từng pixel của các vật. Trả về số vật.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu.
#[no_mangle]
pub unsafe extern "C" fn ta_tim_sau(y: *const u8, uv: *const u8, yc: *const u8, uvc: *const u8, vung: *const u8, w: i32, h: i32, nho: i32, hh: *const f64, k: *const f64, cot: f64, hang: f64, q: *const f32, qw: i32, qh: i32, khung: *const f64, co_san: i32, nhan: *mut u8, cao: *mut f32, ms: *mut f64) -> i32 {
    let (w, h) = (w as usize, h as usize);
    let tt = TuThe::tu_h(&*(hh as *const [f64; 9]), &*(k as *const [f64; 9]));
    let q = doc(q, (qw * qh) as usize);
    let sau = |vat: &dyn Fn(f64, f64) -> bool| Sau::moi(q, qw as usize, qh as usize, *(khung as *const [f64; 4]), tt, cot, hang, vat);
    let nhan = ghi(nhan, w * h);
    let t = std::time::Instant::now();
    if co_san == 0 {
        let anh = |y, uv| AnhYuv { w, h, y: doc(y, w * h).to_vec(), uv: doc(uv, w * h / 2).to_vec() };
        let c = Chuan::moi(anh(yc, uvc), doc(vung, w * h / 4).to_vec());
        let (hw, hh) = (w / 2, h / 2);
        let (ds, _) = tach::tim(&anh(y, uv), &c, &Nguong::default(), nho as usize, |m| {
            let s = sau(&|u, v| crate::tach::tai_nua(m, hw, hh, u, v))?;
            Some((0..hw * hh).map(|k| if c.vung[k] > 0 { 0.0 } else { s.tren_go((k % hw) as f64 * 2.0 + 0.5, (k / hw) as f64 * 2.0 + 0.5, 0.7) as f32 }).collect())
        });
        nhan.fill(0);
        for (i, m) in ds.iter().enumerate().take(250) {
            crate::anh::to_da_giac(&m.vien, w, h, 0, 0, |j, a, b| nhan[j * w + a..j * w + b].fill(i as u8 + 1));
        }
    }
    let tai = |u: f64, v: f64| {
        let (i, j) = ((u + 0.5) as isize, (v + 0.5) as isize);
        if i < 0 || j < 0 || i >= w as isize || j >= h as isize { 0 } else { nhan[j as usize * w + i as usize] }
    };
    let cao = ghi(cao, w * h);
    cao.fill(0.0);
    let n = nhan.iter().copied().max().unwrap_or(0);
    if let Some(s) = sau(&|u, v| tai(u, v) > 0) {
        for i in 1..=n {
            let p = s.rieng(|u, v| tai(u, v) == i);
            for (k, c) in cao.iter_mut().enumerate() {
                if nhan[k] == i {
                    *c = s.cao((k % w) as f64, (k / w) as f64, &p) as f32;
                }
            }
        }
    }
    *ms = t.elapsed().as_secs_f64() * 1e3;
    n as i32
}
