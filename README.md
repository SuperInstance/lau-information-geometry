# lau-information-geometry

Every family of probability distributions lives on a curved surface called a **statistical manifold**. The Fisher information metric gives it a geometry. Natural gradient descent follows the curvature instead of fighting it — which is why it converges faster.

Every statistical model lives on a curved surface — information geometry is the map.

## The math in 60 seconds

A **statistical manifold** M parameterizes a family of distributions p(x|θ). The **Fisher information metric** gᵢⱼ = E[∂ᵢ log p · ∂ⱼ log p] turns M into a Riemannian manifold. Key results:

- **Cramér-Rao bound:** Var(θ̂) ≥ g⁻¹ — Fisher metric is the fundamental precision limit
- **Natural gradient:** ∇̃f = G⁻¹∇f respects the geometry (not Euclidean, but Riemannian)
- **KL divergence:** not a true distance, but locally equals ½ dθᵀGdθ
- **Christoffel symbols:** connection coefficients for parallel transport on M
- **Geodesics:** shortest paths between distributions (computed via RK4)
- **Amari duality:** ±1 connections on M, with dual flatness for exponential families

References: Amari & Nagaoka, *Methods of Information Geometry* (2000)

## Quick start

```rust
use lau_information_geometry::{
    StatisticalManifold, FisherMetric, NaturalGradient
};

// Define a Gaussian manifold (parameterized by [μ, σ])
let manifold = StatisticalManifold::gaussian();

// Fisher metric at θ = [0.0, 1.0]
let g = manifold.fisher_metric(&[0.0, 1.0]);
// g = [[1, 0], [0, 2]] for unit-variance Gaussian

// Cramér-Rao bound: variance lower bound for unbiased estimator
let cr_bound = g.inverse();

// Natural gradient of a loss function
let loss_grad = vec![0.5, -0.3];
let nat_grad = NaturalGradient::compute(&g, &loss_grad);

// Geodesic distance between two distributions
let dist = manifold.geodesic_distance(&[0.0, 1.0], &[1.0, 1.0]);
```

## Key types

| Type | What it is |
|------|-----------|
| `StatisticalManifold` | A parametric family of probability distributions |
| `FisherMetric` | The Riemannian metric tensor gᵢⱼ(θ) |
| `ChristoffelSymbols` | Connection coefficients Γᵢⱼₖ for covariant derivatives |
| `NaturalGradient` | G⁻¹∇f — gradient corrected for manifold curvature |
| `KLDivergence` | KL(p‖q) with decomposition into exponential and mixture |
| `AmariDuality` | The ±1 dual connections and their geodesics |

## Contributing

[Open an issue](https://github.com/SuperInstance/lau-information-geometry/issues) or PR. We'd love:

- More distribution families (Dirichlet, Wishart, Beta)
- Automatic Fisher metric computation via autodiff
- Applications to variational inference and RL policy gradients
