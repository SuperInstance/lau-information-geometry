//! Regression tests; reference values come from the hyperbolic half-plane form of the
//! normal family: ds^2 = 2 (dx^2 + ds^2) / s^2 with x = mu / sqrt(2).
use lau_information_geometry::*;

fn sm() -> StatisticalManifold {
    StatisticalManifold::from_normal(&NormalDistribution::new(0.0, 1.0))
}

fn normal_metric(t: &[f64]) -> [[f64; 2]; 2] {
    [[1.0 / (t[1] * t[1]), 0.0], [0.0, 2.0 / (t[1] * t[1])]]
}

#[test]
#[allow(clippy::needless_range_loop)]
fn christoffel_symbols_match_finite_differences() {
    for sigma in [0.3, 1.0, 2.5] {
        let s = StatisticalManifold::from_normal(&NormalDistribution::new(0.0, sigma));
        let g = s
            .christoffel_symbols() /*U*/
            .unwrap();
        let h = 1e-6;
        let d = |a: usize, b: usize, c: usize| {
            let mut p = [0.0, sigma];
            let mut m = p;
            p[c] += h;
            m[c] -= h;
            (normal_metric(&p)[a][b] - normal_metric(&m)[a][b]) / (2.0 * h)
        };
        let gm = normal_metric(&[0.0, sigma]);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let want = 0.5 / gm[k][k] * (d(j, k, i) + d(i, k, j) - d(i, j, k));
                    assert!((g[i][j][k] - want).abs() < 1e-5, "{i}{j}{k} {sigma}");
                }
            }
        }
    }
}

#[test]
fn geodesic_is_a_half_circle() {
    // Start (0,1) moving in mu: x^2 + s^2 = 1.
    let path = sm()
        .geodesic(&[0.0, 1.0], &[1.0, 0.0], 50) /*U*/
        .unwrap();
    for p in &path {
        assert!(
            (p[0] * p[0] / 2.0 + p[1] * p[1] - 1.0).abs() < 1e-9,
            "{p:?}"
        );
    }
    assert!(path[50][1] < 1.0);
}

#[test]
fn geodesic_length_equals_fisher_rao_distance() {
    let fi = FisherInformation::new();
    let mut seed = 7u64;
    let mut r = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..200 {
        let a = [r() * 4.0 - 2.0, r() * 2.0 + 0.2];
        let v = [r() * 2.0 - 1.0, r() * 2.0 - 1.0];
        let end = sm()
            .exponential_map(&a, &v, 200) /*U*/
            .unwrap();
        let speed = ((v[0] * v[0] + 2.0 * v[1] * v[1]) / (a[1] * a[1])).sqrt();
        let d = fi.fisher_rao_distance(
            &NormalDistribution::new(a[0], a[1]),
            &NormalDistribution::new(end[0], end[1]),
        );
        assert!((d - speed).abs() < 1e-7 * (1.0 + speed), "{d} {speed}");
    }
}

#[test]
fn fisher_rao_published_value() {
    // Same mean: d = sqrt(2) |ln(s2/s1)| (Costa, Santos, Strapasson 2015).
    let d = FisherInformation::new().fisher_rao_distance(
        &NormalDistribution::new(0.0, 1.0),
        &NormalDistribution::new(0.0, std::f64::consts::E),
    );
    assert!((d - 2f64.sqrt()).abs() < 1e-12, "{d}");
}

#[test]
fn parallel_transport_keeps_length_and_follows_geodesic() {
    let s = sm();
    let path = s
        .geodesic(&[0.0, 1.0], &[1.0, 0.5], 400) /*U*/
        .unwrap();
    let t = s
        .parallel_transport(&[1.0, 0.5], &path) /*U*/
        .unwrap();
    let len = |p: &[f64], v: &[f64]| (v[0] * v[0] + 2.0 * v[1] * v[1]).sqrt() / p[1];
    let (a, b) = (&path[399], &path[400]);
    assert!((len(b, &t[400]) - len(&path[0], &t[0])).abs() < 1e-9);
    // The transported tangent stays tangent.
    let w = [b[0] - a[0], b[1] - a[1]];
    assert!((t[400][0] * w[1] - t[400][1] * w[0]).abs() / (len(b, &w) * len(b, &t[400])) < 1e-2);
}

#[test]
fn natural_gradient_above_six_parameters() {
    let m = DenseMatrix::diagonal(&[2.0; 7]);
    let g = NaturalGradient::new()
        .compute(&m, &[4.0; 7]) /*U*/
        .unwrap();
    assert!(g.iter().all(|v| (v - 2.0).abs() < 1e-12));
}

#[test]
fn nan_matrix_is_not_positive_definite() {
    assert!(!DenseMatrix::diagonal(&[f64::NAN, 1.0]).is_positive_definite());
    assert!(!DenseMatrix::from_vec(vec![1.0, 9.0, 0.0, 1.0], 2, 2).is_positive_definite());
}

#[test]
fn small_pivots_are_not_zero() {
    let m = DenseMatrix::diagonal(&[1e-5; 4]);
    assert!((m.determinant() / 1e-20 - 1.0).abs() < 1e-12);
    let m = DenseMatrix::diagonal(&[1e-20, 1.0]);
    assert_eq!(m.inverse().unwrap().get(0, 0), 1e20);
}

#[test]
fn impossible_input_is_reported() {
    let s = sm();
    assert!(s.geodesic(&[0.0, -1.0], &[1.0, 0.0], 5).is_err());
    assert!(s.geodesic(&[0.0, 1.0], &[f64::NAN, 0.0], 5).is_err());
    assert!(s.geodesic(&[0.0, 1.0], &[1.0, 0.0], usize::MAX).is_err());
    assert!(s.geodesic(&[0.0, 1.0], &[0.0, 1e9], 5).is_err());
    let other = StatisticalManifold::new(DenseMatrix::identity(2));
    assert!(other.christoffel_symbols().is_err());
    let ng = NaturalGradient::new();
    assert!(ng.compute(&DenseMatrix::zeros(2, 2), &[1.0, 1.0]).is_err());
    assert!(DenseMatrix::zeros(2, 3).determinant().is_nan());
    assert!(DenseMatrix::from_vec(vec![1.0, 2.0, 2.0, 4.0], 2, 2)
        .inverse()
        .is_none());
}
