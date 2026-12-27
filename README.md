# lau-information-geometry

Fisher information, natural gradient and a few exponential families; the curved-geometry parts (connection, geodesics, transport, Fisher-Rao) cover the one-dimensional normal family N(μ, σ²) only.

> Every family of probability distributions lives on a curved surface called a **statistical manifold**. The Fisher information metric gives it a geometry. Natural gradient descent follows the curvature instead of fighting it — which often makes it converge faster.

[![license](https://img.shields.io/badge/license-MIT-blue)]()

## Install

```toml
[dependencies]
lau-information-geometry = "0.2.2"
```

## What This Does

This crate covers a small part of **information geometry**: the Fisher metric, its geodesics for the normal family, natural gradient steps and exponential family duality.

It provides:

- **Fisher information metric** — both analytical (for known families) and empirical (from samples via numerical gradients)
- **5 exponential families** — Normal (natural params), Normal (known σ), Bernoulli, Poisson, Exponential — each with sufficient statistics, log-partition, and Hessian
- **Statistical manifold geometry** — for the normal family only: Christoffel symbols, closed-form geodesics, exponential map, and parallel transport
- **Natural gradient descent** — G⁻¹∇f optimization that respects Riemannian curvature
- **KL divergence** — closed-form for normals, empirical from samples
- **Fisher-Rao distance** — geodesic distance between two normals
- **Amari duality** — the e-connection (zero in natural coordinates) and the dual (expectation) parameters

Every type is `serde`-serializable. Pure Rust, no external solver dependencies.

## The Key Idea

In Euclidean space, the shortest path between two points is a straight line, and the steepest direction is the gradient. On a **statistical manifold**, neither of these is true:

- The "straight line" between two distributions follows a **geodesic** of the Fisher metric, not a linear interpolation
- The steepest descent direction is the **natural gradient** ∇̃f = G⁻¹∇f, not the Euclidean gradient

The **Fisher information metric** gᵢⱼ(θ) = E[∂ᵢ log p(x|θ) · ∂ⱼ log p(x|θ)] measures how sensitive the distribution is to parameter changes. When g varies across parameter space, Euclidean gradient descent takes steps of inconsistent "statistical size" — overshooting in high-curvature regions and undershooting in low-curvature ones.

Natural gradient descent corrects this by preconditioning with G⁻¹, ensuring each step moves the same "distance" on the manifold regardless of where you are.

The test suite checks, on particular examples (not proofs):
- Cramér-Rao bound: sample mean achieves the lower bound for Normal
- KL divergence is non-negative (Gibbs inequality)
- Fisher-Rao distance satisfies symmetry and triangle inequality
- Fisher metric equals the Hessian of log-partition for exponential families
- Cholesky decomposition: LLᵀ = A for all PD matrices
- The normal geodesics have the length that the Fisher-Rao distance gives

## Quick Start

```rust
use lau_information_geometry::*;

// Normal distribution and Fisher information
let normal = NormalDistribution::new(0.0, 1.0);
let fisher = normal.fisher_information();
// g = [[1, 0], [0, 2]] for N(0,1)

// Fisher-Rao geodesic distance between two normals
let fi = FisherInformation::new();
let p = NormalDistribution::new(0.0, 1.0);
let q = NormalDistribution::new(2.0, 3.0);
let dist = fi.fisher_rao_distance(&p, &q);
assert!((dist - 1.862460).abs() < 1e-6); // worked example below
let dist_known_sigma = fi.fisher_rao_distance_known_sigma(0.0, 3.0, 1.0);

// KL divergence (closed form for normals)
let kl = fi.kl_divergence_normal(&p, &q);
assert!((kl - 0.876390).abs() < 1e-6); // Gibbs inequality, with the number

// Natural gradient descent
let ng = NaturalGradient::new();
let path = ng.natural_gradient_descent(
    &[5.0, 2.0],          // start: (μ=5, σ=2)
    &|theta| theta[0] * theta[0] + (theta[1] - 1.0).powi(2),  // objective
    &|theta| vec![2.0 * theta[0], 2.0 * (theta[1] - 1.0)],    // gradient
    &|theta| {  // Fisher metric at current point
        let s = theta[1].max(0.1);
        DenseMatrix::diagonal(&[1.0 / (s * s), 2.0 / (s * s)])
    },
    0.1,   // learning rate
    50,    // steps
)?;

// Geodesic on the Normal manifold
let sm = StatisticalManifold::from_normal(&NormalDistribution::new(0.0, 1.0));
let geodesic = sm.geodesic(&[0.0, 1.0], &[0.5, 0.0], 20)?;
let endpoint = sm.exponential_map(&[0.0, 1.0], &[0.5, 0.0], 20)?;

// Christoffel symbols (analytically computed for Normal manifold)
let gamma = sm.christoffel_symbols()?;
// Γσσσ = Γμμσ = -1/σ, Γσμμ = 1/(2σ)

// Parallel transport along a curve
let transported = sm.parallel_transport(&[1.0, 0.0], &geodesic)?;

// Exponential family duality
let bernoulli = BernoulliDistribution::new(0.3);
let ad = AmariDuality::from_exponential_family(&bernoulli);
let e_conn = ad.e_connection(); // vanishes in natural coords
let dual_params = ad.dual_parameters(&bernoulli); // E[T(x)] = p = 0.3
# Ok::<(), GeometryError>(())
```

## API Reference

### DenseMatrix

Row-major dense matrix for linear algebra . Mismatched shapes give NaN or `None`; `from_vec` with the wrong length and out-of-range indices panic.

| Method | Description |
|--------|-------------|
| `new(rows, cols)` | Zero matrix |
| `from_vec(data, rows, cols)` | Construct from flat row-major data |
| `identity(n)` | Identity matrix |
| `diagonal(values)` | Diagonal matrix |
| `get(i, j)` / `set(i, j, v)` | Element access |
| `add(other)` / `subtract(other)` | Element-wise addition/subtraction |
| `multiply(other)` | Matrix multiplication |
| `scale(s)` | Scalar multiplication |
| `transpose()` | Transpose |
| `determinant()` | Determinant (LU decomposition for n > 3) |
| `trace()` | Trace |
| `inverse()` | Gauss-Jordan elimination; `None` if singular |
| `solve(b)` | Solve Ax = b via inverse |
| `cholesky()` | Cholesky decomposition of a symmetric PD matrix |
| `is_positive_definite()` | PD check via Cholesky |
| `row(i)` / `col(j)` | Extract row or column |

### ProbabilityDistribution (trait)

A probability distribution on ℝ parameterized by θ ∈ ℝⁿ.

| Method | Description |
|--------|-------------|
| `log_prob(x)` | Log-probability log p(x\|θ) |
| `prob(x)` | Probability density p(x\|θ) |
| `parameters()` | Current parameter vector θ |
| `set_parameters(theta)` | Set parameters |
| `num_parameters()` | Dimensionality of parameter space |

### NormalDistribution

Normal (Gaussian) distribution N(μ, σ²). Implements `ProbabilityDistribution`.

| Method | Description |
|--------|-------------|
| `new(mu, sigma)` | Create with mean μ and std dev σ |
| `standard()` | N(0, 1) |
| `grad_log_prob(x)` | ∂/∂μ and ∂/∂σ of log p(x) |
| `fisher_information()` | Analytical Fisher metric: diag(1/σ², 2/σ²) |
| `mean()` / `variance()` / `std_dev()` | Moments |

### ExponentialFamily (trait)

An exponential family distribution in natural parametrization: p(x\|η) = h(x) exp(η·T(x) − A(η)).

| Method | Description |
|--------|-------------|
| `sufficient_statistics(x)` | T(x) |
| `natural_parameters()` | η |
| `log_partition()` | A(η) = log ∫ h(x) exp(η·T(x)) dx |
| `grad_log_partition()` | ∇A(η) = E[T(x)] |
| `hessian_log_partition()` | ∇²A(η) = Cov[T(x)] = Fisher metric |

**Implementations:**

| Type | Natural params η | Sufficient stats T(x) | Log-partition A(η) |
|------|------------------|-----------------------|---------------------|
| `NormalNatural` | (μ/σ², −1/(2σ²)) | (x, x²) | −η₁²/(4η₂) + ½ ln(−π/η₂) |
| `NormalKnownSigma` | μ/σ² | x | η²σ²/2 + const |
| `BernoulliDistribution` | logit(p) | x | ln(1 + eᶯ) |
| `PoissonDistribution` | ln(λ) | x | eᶯ = λ |
| `ExponentialDist` | λ | −x | −ln(λ) |

### FisherInformation

Computes Fisher information and related quantities.

| Method | Description |
|--------|-------------|
| `metric(dist, samples)` | Empirical Fisher metric from samples |
| `metric_analytical(dist)` | Analytical Fisher metric for Normal |
| `kl_divergence(p, q, samples)` | Empirical KL(p\|q) from samples |
| `kl_divergence_normal(p, q)` | Closed-form KL for normals |
| `fisher_rao_distance(p, q)` | Geodesic distance (`2√2 asinh(√((Δμ²/2 + Δσ²)/(4σ₁σ₂)))`) |
| `fisher_rao_distance_known_sigma(μ₁, μ₂, σ)` | d = \|μ₁ − μ₂\| / σ |

### StatisticalManifold

The geometric structure of a statistical manifold.

| Method | Description |
|--------|-------------|
| `new(fisher_metric)` | Create from Fisher metric tensor |
| `from_normal(dist)` | Create from a Normal distribution |
| `christoffel_symbols()` | Γᵢⱼᵏ for the Normal manifold (analytical); normal metric only |
| `geodesic(start, velocity, steps)` | Closed-form geodesic, sampled on t ∈ [0, 1] |
| `exponential_map(point, tangent, steps)` | exp_p(v) = γ(1) along geodesic |
| `parallel_transport(vector, along)` | Transport a tangent vector along a polyline |

### NaturalGradient

Natural gradient: ∇̃f = G⁻¹∇f.

| Method | Description |
|--------|-------------|
| `compute(metric, euclidean_grad)` | G⁻¹∇f; an error if G is not symmetric PD |
| `natural_gradient_descent(start, obj, grad, metric, lr, steps)` | Full optimization run |

### AmariDuality

Amari's α-connections and e/m duality on exponential family manifolds.

| Method | Description |
|--------|-------------|
| `new(eta, metric)` | Create from natural params and Fisher metric |
| `from_exponential_family(ef)` | Create from any exponential family distribution |
| `e_connection()` | α = +1 connection (vanishes in natural coordinates) |
| `dual_parameters(ef)` | θ* = ∇A(η) = E[T(x)] (expectation parameters) |
| `verify_hessian_metric(ef)` | Check that ∇²A(η) is positive definite |

## How It Works

### Architecture

```text
ProbabilityDistribution trait    ← log_prob, parameters, num_parameters
  └→ NormalDistribution          ← analytical Fisher info, grad log prob

ExponentialFamily trait          ← sufficient stats, log-partition, Hessian
  └→ NormalNatural              ← full (μ,σ) in natural coordinates
  └→ NormalKnownSigma           ← known σ, natural η = μ/σ²
  └→ BernoulliDistribution      ← logit natural param
  └→ PoissonDistribution        ← log λ natural param
  └→ ExponentialDist            ← rate λ natural param

FisherInformation                ← empirical + analytical metric computation
  └→ KL divergence              ← closed-form (Normal) + empirical (samples)
  └→ Fisher-Rao distance        ← closed form + known-σ shortcut

StatisticalManifold              ← Fisher metric + Christoffel symbols
  └→ Geodesics                  ← closed-form solution of d²θ/dt² + Γ(dθ/dt)² = 0
  └→ Exponential map             ← exp_p(v) = γ(1)
  └→ Parallel transport          ← dv/dt + Γ·v·(dθ/dt) = 0, exact per segment

NaturalGradient                  ← G⁻¹∇f preconditioned descent
  └→ NGD optimizer               ← full optimization loop

AmariDuality                     ← e-connection and dual parameters

DenseMatrix                      ← linear algebra backbone
```

### The Normal Manifold

The Normal distribution N(μ, σ²) with parameters θ = (μ, σ) has:

- **Fisher metric**: g = diag(1/σ², 2/σ²) — diagonal because μ and σ are orthogonal parameters
- **Christoffel symbols**: with coordinates (μ, σ) indexed (0, 1) and the returned array indexed `gamma[k][i][j]` for Γᵏᵢⱼ, the non-zero entries are Γ⁰₀₁ = Γ⁰₁₀ = Γ¹₁₁ = −1/σ and Γ¹₀₀ = 1/(2σ). `christoffel_symbols` accepts only a metric of the normal form diag(1/σ², 2/σ²) and errors otherwise
- **Geodesics**: half ellipses (or vertical lines), the closed-form solutions of d²θᵏ/dt² + Γᵢⱼᵏ (dθⁱ/dt)(dθʲ/dt) = 0
- **Fisher-Rao distance**: d(p, q) = √2 · acosh(1 + ((μ₁−μ₂)²/2 + (σ₁−σ₂)²)/(2σ₁σ₂))

### Exponential Family Duality

For exponential families p(x|η) = h(x) exp(η·T(x) − A(η)):

- **Natural parameters** η and **expectation parameters** μ = ∇A(η) = E[T(x)] are dual coordinate systems
- The **e-connection** (α = +1) is flat in natural coordinates — Christoffel symbols vanish
- The **m-connection** (α = −1) is flat in expectation coordinates
- The Fisher metric is the Hessian of the log-partition: G = ∇²A(η)

This dual flatness is what makes exponential families computationally tractable — it's the statistical analog of mirror descent in optimization.

### Cramér-Rao Bound

For an unbiased estimator θ̂ of parameter θ with Fisher information I(θ) and n samples:

$$\text{Var}(\hat{\theta}) \geq \frac{1}{n \cdot I(\theta)}$$

The sample mean X̄ for the Normal distribution achieves this bound exactly, making it an efficient estimator. The crate verifies this in tests.

## The Math

### Fisher Information Metric

For a parametric family p(x|θ) with θ ∈ ℝⁿ, the Fisher information metric is:

$$g_{ij}(\theta) = \mathbb{E}_{x \sim p(\cdot|\theta)}\left[\frac{\partial}{\partial\theta_i} \log p(x|\theta) \cdot \frac{\partial}{\partial\theta_j} \log p(x|\theta)\right]$$

This makes the parameter space into a Riemannian manifold where:
- Distances measure distinguishability between distributions
- Geodesics are "most distinguishable" paths between distributions
- The metric encodes the fundamental precision limit of estimation (Cramér-Rao)

### KL Divergence

$$D_{KL}(p \| q) = \int p(x) \ln \frac{p(x)}{q(x)} \, dx$$

Properties verified in tests:
- Non-negative (Gibbs inequality): D_KL ≥ 0, with equality iff p = q
- Not symmetric: D_KL(p\|q) ≠ D_KL(q\|p) in general
- For normals: D_KL(N₁\|N₂) = ln(σ₂/σ₁) + (σ₁² + (μ₁−μ₂)²)/(2σ₂²) − ½

### Geodesics and Parallel Transport

Geodesics satisfy the second-order ODE:

$$\frac{d^2\theta^k}{dt^2} + \sum_{i,j} \Gamma_{ij}^k \frac{d\theta^i}{dt} \frac{d\theta^j}{dt} = 0$$

where Γᵢⱼᵏ are the Christoffel symbols of the Levi-Civita connection. The crate uses their closed form for the normal family.

Parallel transport moves a tangent vector along a curve while keeping it "as parallel as possible":

$$\frac{dv^k}{dt} + \sum_{i,j} \Gamma_{ij}^k v^i \frac{d\theta^j}{dt} = 0$$

### Statements checked on examples in the tests

| # | Theorem | Statement |
|---|---------|-----------|
| 1 | Fisher info for Normal | I(μ,σ) = diag(1/σ², 2/σ²) |
| 2 | Cramér-Rao bound | Sample mean X̄ achieves the CRLB for Normal |
| 3 | KL divergence formula | Closed form for Normal pairs |
| 4 | Fisher-Rao known σ | d = \|μ₁ − μ₂\| / σ |
| 5 | Hessian positive definite | `verify_hessian_metric` checks ∇²A(η) is PD; it does not compare ∇²A against an independently computed G |
| 6 | Natural gradient efficiency | NGD beats plain gradient descent on one example |
| 7 | Cholesky decomposition | LLᵀ = A verified for multiple PD matrices |
| 8 | KL non-negativity | Gibbs inequality verified for multiple distribution pairs |
| 9 | Fisher-Rao symmetry + triangle inequality | Metric properties of geodesic distance |
| 10 | e-connection flatness | Vanishes in natural coordinates for exponential families |

## Testing

The tests compare the connection with finite differences of the metric, and the geodesics with the Fisher-Rao distance on random cases.

```bash
cargo test
```

## Worked example, with numbers

For p = N(0, 1) and q = N(2, 3), asserted in the Quick Start doctest:

- Fisher metric at p: diag(1, 2).
- KL(p‖q) = ln 3 + (1 + 4)/18 − ½ ≈ 0.876390. KL is not symmetric:
  KL(q‖p) = −ln 3 + (9 + 4)/2 − ½ ≈ 4.901388.
- Fisher–Rao distance d(p, q) ≈ 1.862460. The code computes
  `2√2 · asinh(√((Δμ²/2 + Δσ²)/(4σ₁σ₂)))`, which is algebraically the
  `√2 · acosh(1 + ((Δμ²/2 + Δσ²)/(2σ₁σ₂)))` form quoted above
  (via acosh(1 + 2x²) = 2 asinh x). With μ fixed and σ: 1 → 3 the
  distance is √2 ln 3 ≈ 1.553672; with σ known and fixed at 1,
  μ: 0 → 3 gives d = 3 exactly — the known-σ shortcut is a different
  (one-dimensional) manifold, not an approximation of the full distance.

## Limitations

- Curved geometry (connection, geodesics, exponential map, parallel
  transport, Fisher–Rao) is the one-dimensional normal family only.
  `StatisticalManifold::new` with any other metric constructs, but the
  geometric methods error with `GeometryError`.
- Invalid normals (σ ≤ 0 or non-finite, non-finite μ) yield `NaN` from
  `kl_divergence_normal` and the Fisher–Rao functions, not an error.
  Constructors do not validate: `NormalDistribution::new(0.0, -1.0)`
  builds, and only the functions named here refuse it.
- `DenseMatrix` is a small dense helper, not a linear-algebra library:
  mismatched shapes give `NaN`/`None` where documented in the API table,
  `from_vec` with the wrong length and out-of-range `get`/`set` panic,
  and `determinant`/`inverse` are O(n³) schoolbook elimination with no
  pivoting guarantees beyond the implementation.
- Empirical metric/KL from samples are Monte-Carlo estimates over the
  samples supplied; their accuracy is the caller's sampling problem.
- Natural gradient descent is fixed-step with a caller-supplied metric
  closure; there is no line search, convergence test, or constraint
  handling (the Quick Start clamps σ inside the closure by hand).
- `verify_hessian_metric` checks positive-definiteness only (see the
  statements table). The identity ∇²A(η) = G is theory, not a checked
  equality in this crate.

## Not this? Look next

- Need multivariate normals, mixtures, or a general Riemannian toolkit?
  This crate's geometry stops at N(μ, σ²); use a statistics/linear-algebra
  crate with multivariate support.
- Need optimisation rather than geometry? `NaturalGradient` is one
  preconditioned fixed-step loop; a general optimiser crate will serve
  better unless the Fisher metric is the point.
- Need the agent-facing variant of this material? See
  [lau-information-geometry-agents](https://crates.io/crates/lau-information-geometry-agents).

## Goes with

Recipe: samples or a fitted `NormalDistribution` → `FisherInformation`
(metric, KL, Fisher–Rao as `f64`s) → `NaturalGradient::compute` with that
metric for a preconditioned step, or `StatisticalManifold::geodesic` for
an interpolation path (`Vec<Vec<f64>>` of (μ, σ) points). Exponential
families hand off through `AmariDuality::dual_parameters` (η in,
E[T(x)] out). All public types are `serde`-serializable.

## Help improve / expand

- Make `verify_hessian_metric` actually compare ∇²A(η) against the
  empirical Fisher metric for each family, with a stated tolerance; done
  when a deliberately wrong Hessian fails the check in a test.
- Validate σ at construction (fallible constructor) or document every
  `NaN`-returning function in its rustdoc; pin `new(0.0, -1.0)` behaviour
  in a test either way.
- Add the Bernoulli manifold's Fisher–Rao distance (closed form) as a
  second curved family, with the geodesic-length identity as its test.

## References

- Amari, S., *Information Geometry and Its Applications*, Springer, 2016.
- Amari, S. & Nagaoka, H., *Methods of Information Geometry*, AMS, 2000.
- Costa, S. I. R., Santos, S. A. & Strapasson, J. E., "Fisher information
  distance: a geometrical reading", *Discrete Applied Mathematics* 197,
  2015 — normal-family Fisher–Rao closed form.
- Rao, C. R., "Information and the accuracy attainable in the estimation
  of statistical parameters", *Bull. Calcutta Math. Soc.* 37, 1945.

## Related crates

- [lau-free-probability-agents](https://crates.io/crates/lau-free-probability-agents) — Voiculescu's free probability theory applied to agent systems — free convolution, semicircle law, Marchenko-Pastur law, R-transform, S-transform, free cumulants, free entropy, and asymptotic freeness for fleet belief matrices
- [lau-harmonic-analysis](https://crates.io/crates/lau-harmonic-analysis) — Discrete signal processing: DFT/FFT, Fourier series, windows, Haar wavelet, periodograms, numerical Laplace and Z transforms

## License

MIT
