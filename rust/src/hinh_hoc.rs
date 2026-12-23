//! Hình học: ma trận 3x3, phép phối cảnh mặt gỗ -> ảnh, tư thế camera.

pub type V3 = [f64; 3];
/// Ma trận 3x3 theo hàng.
pub type M3 = [f64; 9];

pub fn nhan(a: &M3, b: &M3) -> M3 {
    let mut c = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[i * 3 + j] = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
        }
    }
    c
}

pub fn nhan_v(a: &M3, v: &V3) -> V3 {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

pub fn chuyen_vi(a: &M3) -> M3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

pub fn dinh_thuc(m: &M3) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
}

pub fn nghich_dao(m: &M3) -> M3 {
    let d = 1.0 / dinh_thuc(m);
    [
        (m[4] * m[8] - m[5] * m[7]) * d,
        (m[2] * m[7] - m[1] * m[8]) * d,
        (m[1] * m[5] - m[2] * m[4]) * d,
        (m[5] * m[6] - m[3] * m[8]) * d,
        (m[0] * m[8] - m[2] * m[6]) * d,
        (m[2] * m[3] - m[0] * m[5]) * d,
        (m[3] * m[7] - m[4] * m[6]) * d,
        (m[1] * m[6] - m[0] * m[7]) * d,
        (m[0] * m[4] - m[1] * m[3]) * d,
    ]
}

pub fn tich_co_huong(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn cham(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn dai(a: &V3) -> f64 {
    cham(a, a).sqrt()
}

/// Điểm (x, y) qua phép phối cảnh H.
pub fn chieu(h: &M3, x: f64, y: f64) -> (f64, f64) {
    let w = 1.0 / (h[6] * x + h[7] * y + h[8]);
    ((h[0] * x + h[1] * y + h[2]) * w, (h[3] * x + h[4] * y + h[5]) * w)
}

/// Camera nhìn tấm gỗ: X_cam = R·X_gỗ + t. K là ma trận camera của ảnh đã khử méo.
#[derive(Clone, Copy, Debug)]
pub struct TuThe {
    pub k: M3,
    pub r: M3,
    pub t: V3,
}

impl TuThe {
    /// Suy ra từ H (ô -> pixel) và K. Hai cột đầu của K⁻¹H phải vuông góc và dài bằng nhau; ảnh có nhiễu nên lấy cặp gần nhất.
    pub fn tu_h(h: &M3, k: &M3) -> TuThe {
        let m = nhan(&nghich_dao(k), h);
        let (a, b) = ([m[0], m[3], m[6]], [m[1], m[4], m[7]]);
        let s = 1.0 / ((dai(&a) * dai(&b)).sqrt() * m[8].signum());
        let (a, b, t) = (a.map(|v| v * s), b.map(|v| v * s), [m[2] * s, m[5] * s, m[8] * s]);
        // phần trực giao gần nhất của ma trận 3x2 [a b]: A (AᵀA)^-1/2
        let (p, q, r) = (cham(&a, &a), cham(&a, &b), cham(&b, &b));
        let d = (p * r - q * q).sqrt();
        let v = (p + r + 2.0 * d).sqrt();
        // (AᵀA)^-1/2 của ma trận 2x2 đối xứng
        let (i, j, l) = ((r + d) / (d * v), -q / (d * v), (p + d) / (d * v));
        let r1 = [a[0] * i + b[0] * j, a[1] * i + b[1] * j, a[2] * i + b[2] * j];
        let r2 = [a[0] * j + b[0] * l, a[1] * j + b[1] * l, a[2] * j + b[2] * l];
        let mut r3 = tich_co_huong(&r1, &r2);
        let mut kq = TuThe { k: *k, r: [r1[0], r2[0], r3[0], r1[1], r2[1], r3[1], r1[2], r2[2], r3[2]], t };
        if kq.tam()[2] < 0.0 {
            // trục z phải chỉ về phía camera
            r3 = r3.map(|v| -v);
            kq.r = [r1[0], r2[0], r3[0], r1[1], r2[1], r3[1], r1[2], r2[2], r3[2]];
        }
        kq
    }

    /// Tâm camera trong hệ trục tấm gỗ.
    pub fn tam(&self) -> V3 {
        let r = &self.r;
        let t = &self.t;
        [
            -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
            -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
            -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]),
        ]
    }

    /// Phép phối cảnh từ mặt phẳng song song với tấm gỗ ở độ cao z sang ảnh.
    pub fn h_tai(&self, z: f64) -> M3 {
        let r = &self.r;
        nhan(
            &self.k,
            &[
                r[0], r[1], r[2] * z + self.t[0],
                r[3], r[4], r[5] * z + self.t[1],
                r[6], r[7], r[8] * z + self.t[2],
            ],
        )
    }

    /// Hướng nhìn (chưa chuẩn hoá, thành phần theo trục camera bằng 1) của pixel (u, v), trong hệ trục tấm gỗ.
    pub fn tia(&self, u: f64, v: f64) -> V3 {
        let y = (v - self.k[5]) / self.k[4];
        let x = (u - self.k[2] - self.k[1] * y) / self.k[0];
        let r = &self.r;
        [r[0] * x + r[3] * y + r[6], r[1] * x + r[4] * y + r[7], r[2] * x + r[5] * y + r[8]]
    }

    /// Điểm 3D -> (u, v, độ sâu)
    pub fn chieu3(&self, p: &V3) -> (f64, f64, f64) {
        let q = nhan_v(&self.r, p);
        let c = [q[0] + self.t[0], q[1] + self.t[1], q[2] + self.t[2]];
        let k = &self.k;
        ((k[0] * c[0] + k[1] * c[1]) / c[2] + k[2], k[4] * c[1] / c[2] + k[5], c[2])
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn tu_the_dung_lai_dung_h() {
        // camera nhìn xiên, không vuông góc: dựng H từ một tư thế biết trước rồi suy ngược lại
        let k = [1212.0, 0.0, 380.0, 0.0, 1212.0, 230.0, 0.0, 0.0, 1.0];
        let (s, c) = (1.15f64.sin(), 1.15f64.cos());
        let (sz, cz) = (0.1f64.sin(), 0.1f64.cos());
        // R = Rx(-) * Rz: hàng 2 hướng xuống mặt gỗ
        let r = nhan(&[1.0, 0.0, 0.0, 0.0, -c, -s, 0.0, s, -c], &[cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0]);
        let g = TuThe { k, r, t: [-9.0, 6.0, 30.0] };
        let h = g.h_tai(0.0).map(|v| v * 0.037);
        let x = TuThe::tu_h(&h, &k);
        for i in 0..9 {
            assert!((x.r[i] - g.r[i]).abs() < 1e-9, "{:?} {:?}", x.r, g.r);
        }
        for i in 0..3 {
            assert!((x.t[i] - g.t[i]).abs() < 1e-8);
        }
        let p = [4.0, 11.0, 2.5];
        let (u, v, _) = x.chieu3(&p);
        let (u2, v2) = chieu(&x.h_tai(2.5), 4.0, 11.0);
        assert!((u - u2).abs() < 1e-9 && (v - v2).abs() < 1e-9);
        // tia đi ngược từ pixel phải qua đúng điểm đó
        let (d, o) = (x.tia(u, v), x.tam());
        let s = (p[2] - o[2]) / d[2];
        assert!((o[0] + s * d[0] - p[0]).abs() < 1e-9 && (o[1] + s * d[1] - p[1]).abs() < 1e-9);
    }
}
