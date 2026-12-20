pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

fn mat2_finite(a: Mat2) -> bool {
    a.iter().flatten().all(|x| x.is_finite())
}

fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

fn mul2(x: Mat2, y: Mat2) -> Mat2 {
    [
        [
            x[0][0] * y[0][0] + x[0][1] * y[1][0],
            x[0][0] * y[0][1] + x[0][1] * y[1][1],
        ],
        [
            x[1][0] * y[0][0] + x[1][1] * y[1][0],
            x[1][0] * y[0][1] + x[1][1] * y[1][1],
        ],
    ]
}

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    if scalars.iter().any(|k| !k.is_finite()) {
        return false;
    }
    if !in_set([0.0, 0.0, 0.0]) {
        return false;
    }
    let members: Vec<Vec3> = samples.iter().copied().filter(|&v| in_set(v)).collect();
    for &u in &members {
        for &v in &members {
            if !in_set([u[0] + v[0], u[1] + v[1], u[2] + v[2]]) {
                return false;
            }
        }
        for &k in scalars {
            if !in_set([k * u[0], k * u[1], k * u[2]]) {
                return false;
            }
        }
    }
    true
}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<[Vec3; 3]> {
    if [v1, v2, v3].iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }

    let n1 = norm3(v1);
    if !n1.is_finite() || n1 <= EPS {
        return None;
    }
    let e1 = [v1[0] / n1, v1[1] / n1, v1[2] / n1];

    let p21 = dot3(v2, e1);
    let u2 = [v2[0] - p21 * e1[0], v2[1] - p21 * e1[1], v2[2] - p21 * e1[2]];
    let n2 = norm3(u2);
    if !n2.is_finite() || n2 <= EPS {
        return None;
    }
    let e2 = [u2[0] / n2, u2[1] / n2, u2[2] / n2];

    let p31 = dot3(v3, e1);
    let u3 = [v3[0] - p31 * e1[0], v3[1] - p31 * e1[1], v3[2] - p31 * e1[2]];
    let p32 = dot3(u3, e2);
    let u3 = [u3[0] - p32 * e2[0], u3[1] - p32 * e2[1], u3[2] - p32 * e2[2]];
    let n3 = norm3(u3);
    if !n3.is_finite() || n3 <= EPS {
        return None;
    }
    let e3 = [u3[0] / n3, u3[1] / n3, u3[2] / n3];

    Some([e1, e2, e3])
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.
pub fn apply_linear_transform(col0: [f64; 2], col1: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    [
        col0[0] * v[0] + col1[0] * v[1],
        col0[1] * v[0] + col1[1] * v[1],
    ]
}

/// Transformasi linear pada ruang matriks 2 x 2, T(M) = A M B.
///
/// `a`, `m`, `b` disimpan baris per baris: `a[0]` adalah baris pertama A.
/// Perkalian dari kiri (A) dan dari kanan (B) keduanya diterapkan.
pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    mul2(mul2(a, m), b)
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(a: Mat2) -> Option<(f64, f64)> {
    if !mat2_finite(a) {
        return None;
    }
    let tr = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let disc = tr * tr - 4.0 * det;
    if !tr.is_finite() || !det.is_finite() || !disc.is_finite() {
        return None;
    }
    if disc < -EPS {
        return None;
    }
    if disc.abs() <= EPS {
        let r = 0.5 * tr;
        return Some((r, r));
    }
    let s = disc.sqrt();
    Some((0.5 * (tr - s), 0.5 * (tr + s)))
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(a: Mat2, lambda: f64) -> Option<[f64; 2]> {
    if !mat2_finite(a) || !lambda.is_finite() {
        return None;
    }
    let b00 = a[0][0] - lambda;
    let b01 = a[0][1];
    let b10 = a[1][0];
    let b11 = a[1][1] - lambda;

    let r0 = b00.hypot(b01);
    let r1 = b10.hypot(b11);
    if !r0.is_finite() || !r1.is_finite() {
        return None;
    }
    if r0 <= EPS && r1 <= EPS {
        return Some([1.0, 0.0]);
    }

    let (u, other_res, scale) = if r0 >= r1 {
        let u = [-b01 / r0, b00 / r0];
        let res = (b10 * u[0] + b11 * u[1]).abs();
        (u, res, r0)
    } else {
        let u = [-b11 / r1, b10 / r1];
        let res = (b00 * u[0] + b01 * u[1]).abs();
        (u, res, r1)
    };

    if other_res.is_finite() && other_res <= EPS * scale.max(1.0) {
        Some(u)
    } else {
        None
    }
}

/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(a: Mat2, lambda: f64, v: [f64; 2], tol: f64) -> bool {
    if !a.iter().flatten().all(|x| x.is_finite())
        || !lambda.is_finite()
        || !v[0].is_finite()
        || !v[1].is_finite()
        || !tol.is_finite()
        || tol < 0.0
    {
        return false;
    }
    let norm_v = v[0].hypot(v[1]);
    if !norm_v.is_finite() || norm_v <= EPS {
        return false;
    }
    let u = [v[0] / norm_v, v[1] / norm_v];
    let r0 = (a[0][0] - lambda) * u[0] + a[0][1] * u[1];
    let r1 = a[1][0] * u[0] + (a[1][1] - lambda) * u[1];
    let res = r0.hypot(r1);
    res.is_finite() && res <= tol
}

#[cfg(test)]
mod tests;
