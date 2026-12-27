# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet added; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps.

## 0.2.0

- Christoffel symbols, geodesics and parallel transport of the normal family were wrong. Geodesics now use the closed form, transport is exact along a polyline.
- Fisher-Rao distance was too small whenever sigma differed.
- `NaturalGradient::compute` no longer returns the plain gradient when it cannot invert the metric (for example above 6 parameters); it returns an error.
- `christoffel_symbols`, `geodesic`, `exponential_map`, `parallel_transport`, `compute` and `natural_gradient_descent` now return `Result`.
- `cholesky` rejects NaN and non-symmetric input; `determinant` and `inverse` no longer treat small pivots as zero; matrix inverse has no size limit; shape mismatches give NaN or `None` instead of panicking.
- Removed `AmariDuality::m_connection`, which returned the metric and not a connection.
