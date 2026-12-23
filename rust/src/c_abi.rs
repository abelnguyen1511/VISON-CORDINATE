//! Hàm C để Python gọi qua ctypes.
use crate::do_sau::Sau;
use crate::gia_lap::{self, Anh, Canh, Den, Khoi};
use crate::hinh_hoc::TuThe;
use crate::khop::{khop, CaiDat, GocNhin, CAC_DANG};
use crate::hinh_vat::{dung_hinh, dung_thu, tach_dung, HinhVat, TuDo};
use crate::mat_na::MatNa;
use crate::tach::{self, AnhYuv, Chuan, Nguong};
use std::slice::{from_raw_parts as doc, from_raw_parts_mut as ghi};

/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu: h, k 9 số; nen và anh w*h*3; do_cao và id w*h; khoi n phần tử.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gl_ve(h: *const f64, k: *const f64, nen: *const u8, rong: i32, cao: i32, khoi: *const Khoi, n: i32, den: *const Den, mau_phu: i32, thua: i32, anh: *mut u8, do_cao: *mut f32, id: *mut u8) {
    let (w, hh) = (rong as usize, cao as usize);
    let canh = Canh::moi(doc(khoi, n as usize));
    let ra = Anh { mau: ghi(anh, w * hh * 3), cao: ghi(do_cao, w * hh), id: ghi(id, w * hh) };
    gia_lap::ve(&*(h as *const [f64; 9]), &*(k as *const [f64; 9]), doc(nen, w * hh * 3), w, &canh, &*den, mau_phu as usize, thua as usize, ra);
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
    let c = doc(c, 8);
    CaiDat { sai_mep: c[0], tin_cao: c[1], sai_cao: c[2], tin_he: c[3], tron: c[4], tin_nep: c[5], nep_giua: c[6], que: c[7] }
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

/// Khớp khối cho các góc nhìn. ra: mỗi dòng 11 số (dáng, 6 tham số, độ lệch, hệ số độ cao, lệch bóng, lệch độ cao), tốt nhất trước. Trả về số dòng.
/// # Safety
/// goc: n con trỏ do `kh_goc` tạo; ra: đủ 11 * toi_da số. n góc bị lấy đi và xoá luôn.
#[no_mangle]
pub unsafe extern "C" fn kh_khop(goc: *const *mut GocNhin, n: i32, cd: *const f64, ra: *mut f64, toi_da: i32) -> i32 {
    let g: Vec<GocNhin> = doc(goc, n as usize).iter().map(|p| *Box::from_raw(*p)).collect();
    let cd = cai_dat(cd);
    let ds = khop(&g, cd, &CAC_DANG);
    let ra = ghi(ra, 11 * toi_da as usize);
    let n = ds.len().min(toi_da as usize);
    for (k, r) in ds.iter().zip(ra.chunks_mut(11)) {
        r[0] = k.dang as i32 as f64;
        r[1..7].copy_from_slice(&k.p);
        r[7..11].copy_from_slice(&[k.lech, k.he, k.lech_bong, k.lech_cao]);
    }
    n as i32
}

/// Ghi hình của vật: 4 số (số khối, lệch chung, hệ số độ cao, lệch bóng theo lần sai số) rồi 7 số mỗi khối (dáng, 6 tham số), tối đa 4 khối.
fn ghi_hinh(h: &HinhVat, r: &mut [f64]) {
    r.fill(0.0);
    let n = h.cac.len().min(4);
    r[..4].copy_from_slice(&[n as f64, h.lech, h.he, h.lech_bong]);
    for (k, o) in h.cac.iter().zip(r[4..].chunks_mut(7)).take(4) {
        o[0] = k.dang as i32 as f64;
        o[1..7].copy_from_slice(&k.p);
    }
}
const DAI_HINH: usize = 4 + 4 * 7;

/// Dựng hình của một vật từ các góc nhìn (một khối hoặc ghép vài khối). ra: 32 số, xem `ghi_hinh`. Trả về số khối, 0 nếu không dựng được.
/// # Safety
/// goc: n con trỏ do `kh_goc` tạo, bị lấy đi và xoá luôn.
#[no_mangle]
pub unsafe extern "C" fn kh_hinh(goc: *const *mut GocNhin, n: i32, cd: *const f64, ra: *mut f64) -> i32 {
    let g: Vec<GocNhin> = doc(goc, n as usize).iter().map(|p| *Box::from_raw(*p)).collect();
    let Some(h) = dung_hinh(&g, cai_dat(cd)) else { return 0 };
    ghi_hinh(&h, ghi(ra, DAI_HINH));
    h.cac.len() as i32
}

/// Dựng bằng dáng tự do, để so sánh (1 lăng trụ, 2 trường độ cao): độ cao từng cột của lưới (x0, y0, buoc, nx, ny). Trả về 0 nếu không được.
/// # Safety
/// g do `kh_goc` tạo, bị lấy đi và xoá luôn; dinh: đủ nx*ny số.
#[no_mangle]
pub unsafe extern "C" fn kh_tu_do(g: *mut GocNhin, cd: *const f64, kieu: i32, x0: f64, y0: f64, buoc: f64, nx: i32, ny: i32, dinh: *mut f32) -> i32 {
    let g = Box::from_raw(g);
    let Some((TuDo::LangTru(b) | TuDo::TruongCao(b), _)) = dung_thu(&g, cai_dat(cd), kieu) else { return 0 };
    let nx = nx as usize;
    for (k, o) in ghi(dinh, nx * ny as usize).iter_mut().enumerate() {
        *o = b.tai(x0 + ((k % nx) as f64 + 0.5) * buoc, y0 + ((k / nx) as f64 + 0.5) * buoc) as f32;
    }
    1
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
    let n = if nguong.is_null() { Nguong::default() } else { let n = doc(nguong, 6); Nguong { mau: n[0], do_: n[1], sang: n[2], toi: n[3], net: n[4], con: n[5] } };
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
    let (m, s, _) = tach::tho(&d, &c, &Nguong::default(), |_| None);
    let n = w * h / 4;
    let ra = ghi(ra, 6 * n);
    ra.fill(0.0);
    let kh = c.khung;
    for (i, l) in [&d.mau, &d.do_, &d.sang, &d.net].iter().enumerate() {
        for (j, r) in l.chunks_exact(kh.x1 - kh.x0).enumerate() {
            ra[i * n + (kh.y0 + j) * w / 2 + kh.x0..][..r.len()].copy_from_slice(r);
        }
    }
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

/// Dựng hình mọi vật từ ảnh số của vật và độ cao (do `ta_tim_sau` tính), tách các vật che nhau. nhan được đánh số lại: vật thứ i mang số i + 1.
/// y, uv: ảnh lúc này (để so màu các khối). ra: 32 số mỗi vật, xem `ghi_hinh`. Trả về số vật.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu: ra 32*toi_da số.
#[no_mangle]
pub unsafe extern "C" fn pt_dung(y: *const u8, uv: *const u8, w: i32, h: i32, hh: *const f64, k: *const f64, nhan: *mut u8, cao: *const f32, cd: *const f64, ra: *mut f64, toi_da: i32) -> i32 {
    let (w, h, cd) = (w as usize, h as usize, cai_dat(cd));
    let tt = TuThe::tu_h(&*(hh as *const [f64; 9]), &*(k as *const [f64; 9]));
    let (y, uv, cao, nhan) = (doc(y, w * h), doc(uv, w * h / 2), doc(cao, w * h), ghi(nhan, w * h));
    let mau = |i: i32, j: i32| {
        let (i, j) = (i as usize, j as usize);
        let q = (j / 2 * (w / 2) + i / 2) * 2;
        [y[j * w + i] as f32 - 16.0, uv[q] as f32 - 128.0, uv[q + 1] as f32 - 128.0]
    };
    let n = nhan.iter().copied().max().unwrap_or(0);
    let mut kq = vec![];
    for so in 1..=n {
        let Some(m) = MatNa::tu_nhan(nhan, w, h, so, 4) else { continue };
        let z: Vec<f32> = (0..m.w * m.h).map(|k| if m.m[k] > 0 { cao[(m.y0 as usize + k / m.w) * w + (m.x0 + (k % m.w) as i32) as usize] } else { 0.0 }).collect();
        kq.extend(tach_dung(GocNhin::moi(tt, m, Some(&z)), cd, &mau));
    }
    nhan.fill(0);
    kq.truncate(toi_da as usize);
    for (i, (g, _)) in kq.iter().enumerate() {
        for k in (0..g.m.m.len()).filter(|&k| g.m.m[k] > 0) {
            nhan[(g.m.y0 as usize + k / g.m.w) * w + (g.m.x0 + (k % g.m.w) as i32) as usize] = i as u8 + 1;
        }
    }
    for ((_, h), r) in kq.iter().zip(ghi(ra, DAI_HINH * toi_da as usize).chunks_mut(DAI_HINH)) {
        ghi_hinh(h, r);
    }
    kq.len() as i32
}

/// Tìm lưới (để so với bản Python). xam: ảnh xám 0..255 (w*h). kieu 0: tìm từ đầu bằng ma trận camera k; 1: bám lưới đang có; 2: tìm lại quanh lưới
/// đang có. h (9 số), cot, hang: đọc vào khi kieu > 0, rồi ghi kết quả. sai: độ lệch trung bình (kieu 1). Trả về 0 nếu không thấy.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu.
#[no_mangle]
pub unsafe extern "C" fn lu_tim(xam: *const f32, w: i32, h: i32, k: *const f64, kieu: i32, hh: *mut f64, cot: *mut i32, hang: *mut i32, sai: *mut f64, ms: *mut f64) -> i32 {
    use crate::luoi::{bam, tim, tim_lai, Luoi, Xam};
    let a = Xam { w: w as usize, h: h as usize, d: doc(xam, (w * h) as usize).to_vec() };
    let ra = &mut *(hh as *mut [f64; 9]);
    let t = std::time::Instant::now();
    let cu = Luoi { h: *ra, cot: *cot, hang: *hang };
    let kq = match kieu {
        0 => tim(&a, &*(k as *const [f64; 9])),
        1 => bam(&a, &cu).map(|(h, e)| {
            *sai = e;
            Luoi { h, ..cu }
        }),
        _ => tim_lai(&a, &cu),
    };
    *ms = t.elapsed().as_secs_f64() * 1e3;
    let Some(l) = kq else { return 0 };
    (*ra, *cot, *hang) = (l.h, l.cot, l.hang);
    1
}

/// Bộ khử méo dựng sẵn cùng ảnh ra của nó, để đo đúng thời gian của từng khung (so_phan_cung.py). Không có hàm giải phóng: chỉ dùng trong bài đo.
/// # Safety
/// k: 9 số, d: 5 số, khung: x0, y0, rộng, cao.
#[no_mangle]
pub unsafe extern "C" fn me_moi(k: *const f64, d: *const f64, khung: *const i32) -> *mut (crate::meo::KhuMeo, AnhYuv) {
    let kh = doc(khung, 4);
    Box::into_raw(Box::new((crate::meo::KhuMeo::moi(&*(k as *const [f64; 9]), &*(d as *const [f64; 5]), kh[0] as usize, kh[1] as usize, kh[2] as usize, kh[3] as usize), AnhYuv::default())))
}

/// Khử méo một khung NV12. Trả về lớp Y của ảnh ra, uv_ra nhận lớp UV; hai vùng nhớ này dùng lại ở lần gọi sau.
/// # Safety
/// m: từ `me_moi`. y: w*h, uv: w*h/2.
#[no_mangle]
pub unsafe extern "C" fn me_chay(m: *mut (crate::meo::KhuMeo, AnhYuv), y: *const u8, uv: *const u8, w: i32, h: i32, uv_ra: *mut *const u8) -> *const u8 {
    use crate::meo::Lop;
    let (w, h, m) = (w as usize, h as usize, &mut *m);
    m.0.ca(Lop { d: doc(y, w * h), w, h, buoc: w }, Lop { d: doc(uv, w * h / 2), w: w / 2, h: h / 2, buoc: w }, &mut m.1);
    *uv_ra = m.1.uv.as_ptr();
    m.1.y.as_ptr()
}

/// Khử méo và cắt ảnh NV12 (để so với OpenCV). ra_y: rw*rh, ra_uv: rw*rh/2.
/// # Safety
/// Con trỏ phải trỏ tới đủ dữ liệu.
#[no_mangle]
pub unsafe extern "C" fn me_khu(y: *const u8, uv: *const u8, w: i32, h: i32, k: *const f64, d: *const f64, khung: *const i32, ra_y: *mut u8, ra_uv: *mut u8, lan: i32, ms: *mut f64) {
    use crate::meo::{KhuMeo, Lop};
    let (w, h, kh) = (w as usize, h as usize, doc(khung, 4));
    let m = KhuMeo::moi(&*(k as *const [f64; 9]), &*(d as *const [f64; 5]), kh[0] as usize, kh[1] as usize, kh[2] as usize, kh[3] as usize);
    let (ly, luv) = (Lop { d: doc(y, w * h), w, h, buoc: w }, Lop { d: doc(uv, w * h / 2), w: w / 2, h: h / 2, buoc: w });
    let mut a = AnhYuv::default();
    let t = std::time::Instant::now();
    for _ in 0..lan {
        m.ca(ly, luv, &mut a);
    }
    *ms = t.elapsed().as_secs_f64() * 1e3 / lan as f64;
    ghi(ra_y, a.y.len()).copy_from_slice(&a.y);
    ghi(ra_uv, a.uv.len()).copy_from_slice(&a.uv);
}
