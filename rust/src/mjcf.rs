//! Xuất cảnh đang thấy thành tệp MJCF của MuJoCo: tấm gỗ, từng vật (đúng dáng, đúng chỗ), và camera. Gốc của mỗi vật trong đó trùng với `vi_tri`,
//! `quat` mà AI nhận được, nên lấy trạng thái từ mô phỏng hay từ máy này đều ra cùng một input.
use crate::hinh_hoc::{chuyen_vi, nhan_v, V3};
use crate::khop::{Dang, Khoi, THANH};
use crate::quan_sat::{rgb, BoQuanSat, CanhVao, HoSo};
use std::fmt::Write;

/// Số đoạn ghép thành một vòng tròn rỗng.
const DOAN: usize = 16;

fn so(v: &[f64]) -> String {
    v.iter().map(|x| { let s = format!("{x:.6}"); s.trim_end_matches('0').trim_end_matches('.').to_string() }).collect::<Vec<_>>().join(" ")
}

/// Quaternion (w x y z) của phép xoay quanh trục đứng.
fn quay(g: f64) -> [f64; 4] {
    [(g / 2.0).cos(), 0.0, 0.0, (g / 2.0).sin()]
}

/// Các hình của một khối, tính từ gốc của vật (mét). tam: tâm hộp bao của vật. luoi: nhận thêm các lưới lồi cần khai báo.
fn hinh(k: &Khoi, tam: &V3, ten: &str, luoi: &mut String) -> String {
    let m = 0.01;
    let (p, mut r) = (&k.p, String::new());
    let g = if k.co_goc() { p[2] } else { 0.0 };
    let o = |z: f64| [(p[0] - tam[0]) * m, (p[1] - tam[1]) * m, (z - tam[2]) * m];
    let mut them = |loai: &str, co: &[f64], tai: V3, q: [f64; 4]| {
        let _ = writeln!(r, r#"      <geom type="{loai}" size="{}" pos="{}" quat="{}"/>"#, so(co), so(&tai), so(&q));
    };
    match k.dang {
        Dang::Hop => them("box", &[p[3] / 2.0 * m, p[4] / 2.0 * m, p[5] / 2.0 * m], o(p[5] / 2.0), quay(g)),
        Dang::Tru => them("cylinder", &[p[2] * m, p[3] / 2.0 * m], o(p[3] / 2.0), quay(0.0)),
        Dang::Cau => them("sphere", &[p[2] * m], o(p[2]), quay(0.0)),
        Dang::BauDuc => them("ellipsoid", &[p[3] / 2.0 * m, p[4] / 2.0 * m, p[5] / 2.0 * m], o(p[5] / 2.0), quay(g)),
        Dang::Nam => {
            // trục của trụ là trục z của nó: ngả xuống theo trục x rồi mới xoay
            let (a, s) = (quay(g), std::f64::consts::FRAC_1_SQRT_2);
            them("cylinder", &[p[4] * m, p[3] / 2.0 * m], o(p[4]), [a[0] * s, -a[3] * s, a[0] * s, a[3] * s]);
        }
        Dang::Coc | Dang::Vong => {
            let (ngoai, trong, h) = (p[2], k.lo(), p[3]);
            let day = if k.dang == Dang::Coc { THANH.min(0.3 * h) } else { 0.0 };
            if day > 0.0 {
                them("cylinder", &[ngoai * m, day / 2.0 * m], o(day / 2.0), quay(0.0));
            }
            let (giua, nua) = ((ngoai + trong) / 2.0, std::f64::consts::PI / DOAN as f64);
            for i in 0..DOAN {
                let a = 2.0 * nua * i as f64;
                let c = o((h + day) / 2.0);
                them("box", &[(ngoai - trong) / 2.0 * m, giua * nua.tan() * m, (h - day) / 2.0 * m], [c[0] + giua * a.cos() * m, c[1] + giua * a.sin() * m, c[2]], quay(a));
            }
        }
        Dang::Non | Dang::Vom | Dang::Nem => {
            let mut dinh: Vec<V3> = vec![];
            for v in k.be_mat(20).dinh {
                let v = [(v[0] - tam[0]) * m, (v[1] - tam[1]) * m, (v[2] - tam[2]) * m];
                if !dinh.iter().any(|d| (0..3).all(|i| (d[i] - v[i]).abs() < 1e-7)) {
                    dinh.push(v);
                }
            }
            let _ = writeln!(luoi, r#"    <mesh name="{ten}" vertex="{}"/>"#, so(&dinh.concat()));
            let _ = writeln!(r, r#"      <geom type="mesh" mesh="{ten}"/>"#);
        }
    }
    r
}

/// Cảnh dưới dạng MJCF. Hệ trục là hệ của AI (đổi ra mét); hồ sơ dùng trục kiểu khác MuJoCo thì lấy gốc ở giữa tấm gỗ.
pub fn canh(b: &mut BoQuanSat, c: &CanhVao) -> String {
    let he = if b.hs.he.thuong() { b.hs.he.theo_met() } else { HoSo::tu_json(serde_json::json!({})).unwrap().he };
    let (mut luoi, mut vat) = (String::new(), String::new());
    for v in c.vat {
        let h = b.hinh(v);
        let (s, k) = v.vt.goc.sin_cos();
        let tam = he.diem(&[v.vt.x + h.tam[0] * k - h.tam[1] * s, v.vt.y + h.tam[0] * s + h.tam[1] * k, v.vt.z + h.tam[2]], c.go);
        let t = h.tam;
        let _ = writeln!(vat, r#"    <body name="vat_{}" pos="{}" quat="{}">"#, v.so, so(&tam), so(&quay(v.vt.goc + he.xoay)));
        let _ = writeln!(vat, "      <freejoint/>");
        let m = rgb(v.mau).map(|x| x as f64);
        for (i, k) in v.hinh.cac.iter().enumerate() {
            vat += &hinh(k, &t, &format!("vat_{}_{i}", v.so), &mut luoi).replace("/>", &format!(r#" rgba="{} 1"/>"#, so(&m)));
        }
        vat += "    </body>\n";
    }
    // camera của MuJoCo nhìn theo -z, trục y hướng lên
    let r = chuyen_vi(&c.tt.r);
    let truc = |i: usize, d: f64| he.huong(&nhan_v(&r, &std::array::from_fn(|j| if i == j { d } else { 0.0 })));
    let goc_nhin = 2.0 * (0.5 * c.co_anh.1 as f64 / c.tt.k[4]).atan().to_degrees();
    let go = he.diem(&[c.go.0 / 2.0, c.go.1 / 2.0, -0.5], c.go);
    format!(
        r#"<mujoco model="tam_go">
  <!-- Cảnh do máy nhìn thấy, đơn vị mét. Camera không đo được khối lượng và độ trơn: sửa density, friction theo vật thật. -->
  <compiler angle="radian"/>
  <default>
    <geom density="1000" friction="0.6 0.005 0.0001"/>
  </default>
  <asset>
{luoi}  </asset>
  <worldbody>
    <light pos="{} 1.5" dir="0 0 -1"/>
    <camera name="cam" pos="{}" xyaxes="{} {}" fovy="{goc_nhin:.4}"/>
    <geom name="go" type="box" size="{}" pos="{}" quat="{}" rgba="0.62 0.5 0.36 1"/>
{vat}  </worldbody>
</mujoco>
"#,
        so(&go[..2]), so(&he.diem(&c.tt.tam(), c.go)), so(&truc(0, 1.0)), so(&truc(1, -1.0)), so(&[(c.go.0 / 2.0 + 0.7) * 0.01, (c.go.1 / 2.0 + 0.7) * 0.01, 0.005]), so(&go), so(&quay(he.xoay)),
    )
}
