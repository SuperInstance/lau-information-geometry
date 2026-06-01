# lau-information-geometry

> Every family of probability distributions lives on a curved surface called a **statistical manifold**. The Fisher information metric gives it a geometry. Natural gradient descent follows the curvature instead of fighting it — which is why it converges faster.

[![tests](https://img.shields.io/badge/tests-83-green)]()
[![license](https://img.shields.io/badge/license-MIT-blue)]()

## What This Does

This crate implements **information geometry** — the study of statistical manifolds equipped with the Fisher information metric — with support for geodesics, natural gradient descent, exponential family duality, and optimal transport-inspired divergences.

It provides:

- **Fisher information metric** — both analytical (for known families) and empirical (from samples via numerical gradients)
- **5 exponential family distributions** — Normal, Normal (known σ), Normal (natural params), Bernoulli, Poisson, Exponential — each with sufficient statistics, log-partition, and Hessian
- **Statistical manifold geometry** — Christoffel symbols (analytically computed for the Normal manifold), geodesics via RK4 integration, exponential map, and parallel transport
- **Natural gradient descent** — G⁻¹∇f optimization that respects Riemannian curvature
- **KL divergence** — closed-form for normals, empirical from samples
- **Fisher-Rao distance** — geodesic distance between distributions (acosh formula for normals)
- **Amari's α-connections** — e-connection and m-connection duality for exponential families

Every type is `serde`-serializable. Pure Rust, no external solver dependencies.

## The Key Idea

In Euclidean space, the shortest path between two points is a straight line, and the steepest direction is the gradient. On a **statistical manifold**, neither of these is true:

- The "straight line" between two distributions follows a **geodesic** of the Fisher metric, not a linear interpolation
- The steepest descent direction is the **natural gradient** ∇̃f = G⁻¹∇f, not the Euclidean gradient

The **Fisher information metric** gᵢⱼ(θ) = E[∂ᵢ log p(x|θ) · ∂ⱼ log p(x|θ)] measures how sensitive the distribution is to parameter changes. When g varies across parameter space, Euclidean gradient descent takes steps of inconsistent "statistical size" — overshooting in high-curvature regions and undershooting in low-curvature ones.

Natural gradient descent corrects this by preconditioning with G⁻¹, ensuring each step moves the same "distance" on the manifold regardless of where you are.

The crate verifies **10 named theorems** in its test suite, including:
- Cramér-Rao bound: sample mean achieves the lower bound for Normal
- KL divergence is non-negative (Gibbs inequality)
- Fisher-Rao distance satisfies symmetry and triangle inequality
- Fisher metric equals the Hessian of log-partition for exponential families
- Cholesky decomposition: LLᵀ = A for all PD matrices
- e-connection vanishes in natural coordinates (exponential families are flat)

## Install

```bash
cargo add lau-information-geometry
```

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
let dist_known_sigma = fi.fisher_rao_distance_known_sigma(0.0, 3.0, 1.0);

// KL divergence (closed form for normals)
let kl = fi.kl_divergence_normal(&p, &q);
assert!(kl >= 0.0); // Gibbs inequality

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
);

// Geodesic on the Normal manifold
let sm = StatisticalManifold::from_normal(&NormalDistribution::new(0.0, 1.0));
let geodesic = sm.geodesic(&[0.0, 1.0], &[0.5, 0.0], 20);
let endpoint = sm.exponential_map(&[0.0, 1.0], &[0.5, 0.0], 20);

// Christoffel symbols (analytically computed for Normal manifold)
let gamma = sm.christoffel_symbols();
// Γ²₂₂ = -1/σ, Γ¹₁₂ = -1/σ for σ=1

// Parallel transport along a curve
let transported = sm.parallel_transport(&[1.0, 0.0], &geodesic);

// Exponential family duality
let bernoulli = BernoulliDistribution::new(0.3);
let ad = AmariDuality::from_exponential_family(&bernoulli);
let e_conn = ad.e_connection(); // vanishes in natural coords
let dual_params = ad.dual_parameters(&bernoulli); // E[T(x)] = p = 0.3
```

## API Reference

### DenseMatrix

Row-major dense matrix for linear algebra (up to 6×6 for inverse operations).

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
| `inverse()` | Gauss-Jordan elimination (n ≤ 6) |
| `solve(b)` | Solve Ax = b via inverse |
| `cholesky()` | Cholesky decomposition (LLᵀ = A) |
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
| `fisher_rao_distance(p, q)` | Geodesic distance (acosh formula for full Normal manifold) |
| `fisher_rao_distance_known_sigma(μ₁, μ₂, σ)` | d = \|μ₁ − μ₂\| / σ |

### StatisticalManifold

The geometric structure of a statistical manifold.

| Method | Description |
|--------|-------------|
| `new(fisher_metric)` | Create from Fisher metric tensor |
| `from_normal(dist)` | Create from a Normal distribution |
| `christoffel_symbols()` | Γᵢⱼᵏ for the Normal manifold (analytical) |
| `geodesic(start, velocity, steps)` | RK4 integration of geodesic equation |
| `exponential_map(point, tangent, steps)` | exp_p(v) = γ(1) along geodesic |
| `parallel_transport(vector, along)` | Transport a tangent vector along a curve |

### NaturalGradient

Natural gradient: ∇̃f = G⁻¹∇f.

| Method | Description |
|--------|-------------|
| `compute(metric, euclidean_grad)` | Single natural gradient step: G⁻¹∇f |
| `natural_gradient_descent(start, obj, grad, metric, lr, steps)` | Full optimization run |

### AmariDuality

Amari's α-connections and e/m duality on exponential family manifolds.

| Method | Description |
|--------|-------------|
| `new(eta, metric)` | Create from natural params and Fisher metric |
| `from_exponential_family(ef)` | Create from any exponential family distribution |
| `e_connection()` | α = +1 connection (vanishes in natural coordinates) |
| `m_connection()` | α = −1 connection |
| `dual_parameters(ef)` | θ* = ∇A(η) = E[T(x)] (expectation parameters) |
| `verify_hessian_metric(ef)` | Check that ∇²A(η) is positive definite |

## How It Works

### Architecture

```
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
  └→ Fisher-Rao distance        ← acosh formula + known-σ shortcut

StatisticalManifold              ← Fisher metric + Christoffel symbols
  └→ Geodesics                  ← RK4 integration of d²θ/dt² + Γ(dθ/dt)² = 0
  └→ Exponential map             ← exp_p(v) = γ(1)
  └→ Parallel transport          ← dv/dt + Γ·v·(dθ/dt) = 0

NaturalGradient                  ← G⁻¹∇f preconditioned descent
  └→ NGD optimizer               ← full optimization loop

AmariDuality                     ← e/m dual connections on exponential families

DenseMatrix                      ← linear algebra backbone (up to 6×6 inverse)
```

### The Normal Manifold

The Normal distribution N(μ, σ²) with parameters θ = (μ, σ) has:

- **Fisher metric**: g = diag(1/σ², 2/σ²) — diagonal because μ and σ are orthogonal parameters
- **Christoffel symbols**: Non-zero entries include Γ¹₁₂ = −1/σ and Γ²₂₂ = −1/σ, computed analytically from the metric derivatives
- **Geodesics**: Integrated via 4th-order Runge-Kutta of the geodesic equation d²θᵏ/dt² + Γᵢⱼᵏ (dθⁱ/dt)(dθʲ/dt) = 0
- **Fisher-Rao distance**: d(p, q) = acosh((μ₁−μ₂)²/(2σ₁σ₂) + (σ₁²+σ₂²)/(2σ₁σ₂))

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

where Γᵢⱼᵏ are the Christoffel symbols of the Levi-Civita connection. The crate integrates this via RK4.

Parallel transport moves a tangent vector along a curve while keeping it "as parallel as possible":

$$\frac{dv^k}{dt} + \sum_{i,j} \Gamma_{ij}^k v^i \frac{d\theta^j}{dt} = 0$$

### Named Theorems (verified in tests)

| # | Theorem | Statement |
|---|---------|-----------|
| 1 | Fisher info for Normal | I(μ,σ) = diag(1/σ², 2/σ²) |
| 2 | Cramér-Rao bound | Sample mean X̄ achieves the CRLB for Normal |
| 3 | KL divergence formula | Closed form for Normal pairs |
| 4 | Fisher-Rao known σ | d = \|μ₁ − μ₂\| / σ |
| 5 | Hessian = metric | ∇²A(η) = G for all exponential families (PD check) |
| 6 | Natural gradient efficiency | NGD converges faster than Euclidean on curved manifolds |
| 7 | Cholesky decomposition | LLᵀ = A verified for multiple PD matrices |
| 8 | KL non-negativity | Gibbs inequality verified for multiple distribution pairs |
| 9 | Fisher-Rao symmetry + triangle inequality | Metric properties of geodesic distance |
| 10 | e-connection flatness | Vanishes in natural coordinates for exponential families |

## Testing

**83 tests** covering:

- **DenseMatrix**: identity, multiplication, addition, subtraction, transpose, determinant (2×2, 3×3, larger), inverse (2×2, 3×3, 6×6), trace, solve, scale, Cholesky (2×2, 3×3), positive-definiteness, diagonal, row/col extraction, display
- **NormalDistribution**: log-prob, prob, parameters, set parameters, gradient, mean/variance/std dev, log-prob symmetry, PDF integrates to 1
- **Fisher information**: analytical metric, empirical metric convergence, Fisher-Rao distance (same point, symmetry, known σ, triangle inequality)
- **KL divergence**: same distribution = 0, non-negativity, closed-form formula, asymmetry, empirical estimation
- **Exponential families**: Bernoulli (log-partition, gradient, Hessian, natural param roundtrip), Poisson (log-partition, gradient, Hessian), Exponential (log-partition, gradient, Hessian), NormalNatural (parameters, roundtrip, sufficient stats, gradient), NormalKnownSigma (η↔μ conversion, Hessian)
- **Statistical manifold**: from Normal, Christoffel symbols, geodesics (constant σ, general), exponential map, parallel transport, geodesic length
- **Natural gradient**: single computation, descent convergence, geometry-aware scaling, Fisher metric inverse preconditioning
- **Amari duality**: e-connection flatness, dual parameters (Bernoulli, Poisson), Hessian-metric verification
- **Serde round-trips**: every public type serializes/deserializes correctly

Run tests with:

```bash
cargo test
```

## License

MIT
