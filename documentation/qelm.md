# QELM

The package moved from `QRC.NQS` to `QELM.NQS` (issue #19). A quantum extreme learning machine has no recurrence. Each input is processed on its own: it drives a fixed spin reservoir for a short time, a few observables are measured, and only a linear readout is trained. Short evolutions are where the variational (TDVP) dynamics stays close to the exact one, which is why the project left reservoir computing.

## Feature map

`QELM.NQS.qelm.QELMReservoir(couplings, h0, kappa, T, n_readouts, ...)` defines the reservoir:

- Hamiltonian `H(x) = h(x) Σ Z_i + Σ_{i<j} J_ij X_i X_j` with `h(x) = h0 + kappa x`. The input sets the field, and the couplings are fixed. `random_couplings(N, scale, seed)` draws them uniformly in `[-scale, scale]`.
- Initial state: the same for every input. `initial="rbm"` (default) is a seeded RBM with `init_std=0.1`, a regular point of the manifold (see [Dynamics](dynamics.md)). `initial="quench"` is the ground state of a pure field, see [Quench initialization](#quench-initialization-issue-26).
- Features: `<Z_i>(t_k)` at `t_k = k T / n_readouts`, `k = 1..n_readouts`, in time-major order. That gives `n_readouts * N` features in `[-1, 1]`.
- TDVP settings: RK45, `dt = 1e-2`, `diag_shift = 1e-6`. The features must follow ED, so the QGT shift is kept small (see [Dynamics](dynamics.md) for the bias of `1e-4`).

`feature_matrix(reservoir, inputs, method="tdvp" | "exact")` returns the `(n_samples, n_features)` design matrix. `"exact"` evolves the RBM vector with `expm_multiply`, and `"tdvp"` runs `run_tdvp` on the RBM.

## Quench initialization (issue #26)

`QELMReservoir(..., initial="quench", quench_axis="z" | "x")` starts every input from the ground state of `H_0 = -h Σ A_i` and quenches it to `H(x)`. Both ground states are product states (zero entanglement, `E_0/N = -h`, gap `2h`), so all correlations come from the reservoir. `pure_field_hamiltonian(hilbert, h=h, axis=...)` builds `H_0`. `notebooks/02_quench_initialization.ipynb` runs the protocol (Fujii & Nakajima, Phys. Rev. Applied 8, 024030 (2017)): VMC on `H_0` with `E/N` against the target `-h`, the quench dynamics (features, conserved energy, entanglement growth) and the NMSE of each initial state.

| `quench_axis` | `H_0` | State | How TDVP runs |
| --- | --- | --- | --- |
| `"z"` (default) | `-h Σ Z_i` | `\|0>^N` | In the Hadamard frame `U = Π (X_i + Z_i)/√2`: state `U\|0>^N = \|+>^N`, Hamiltonian `U H U = h Σ X_i + Σ J_ij Z_i Z_j` (`frame="hadamard"`), observables `X_i` |
| `"x"` | `-h Σ X_i` | `\|+>^N` | In the lab frame |

Two points are needed for TDVP to follow ED:

- **`\|0>^N` is not an RBM.** A single configuration needs infinite biases; with a large finite bias the Born distribution sits on one configuration, the QGT collapses and TDVP does not move. The Hadamard frame is an exact change of basis. ED always runs in the lab frame, so the TDVP-vs-ED tests check the frame too.
- **`\|+>^N` must be written at a regular point.** `a = b = W = 0` is `\|+>^N`, but `∂ log ψ / ∂W_ij = s_i tanh(0) = 0`: the tangent space has no pair directions and the `Z_i Z_j` terms of the rotated Hamiltonian are projected away (error of order 1 on `<Z_i>`). `plus_state_rbm` connects hidden unit `j` only to spin `j` with weight `w = 1` and zero biases. Since `cosh(w s_j) = cosh(w)`, the state is still exactly `\|+>^N`, and `∂ log ψ / ∂W_kj = s_k s_j tanh(w)` spans every pair direction.

`hadamard_plus_state` applies the Hadamard gates to `\|0>^N` with NetKet's own Pauli operators, and `entanglement_entropy(psi, N, sites)` gives the von Neumann entropy of a subsystem (site 0 is the most significant digit of NetKet's basis).

Measured on N=4 (couplings seed 7, T=1, 7 inputs): TDVP within 4e-5 (Z) and 1.2e-4 (X) of ED. Held-out NMSE on `sin(πx)`: 4e-6 (Z), 2e-7 (X), 1e-7 (random RBM), identical for ED and TDVP to two digits.

## Feedback reservoir (exact reference)

`QELM.NQS.qelm.feedback` is the exact (ED) reference of a feedback-driven reservoir for time series, after Kobayashi, Fujii and Yamamoto, PRX Quantum 5, 040325 (2024). Each step resets the reservoir, so the state stays pure; the memory of past inputs is carried only by classical numbers fed back into the Hamiltonian.

1. Encode `x_k ∈ [0, 1]` in the product state `Π_i [cos(θ_k/2)|↑⟩ + e^{iφ} sin(θ_k/2)|↓⟩]`, with `θ_k = π/2 + a_in (π − 2ε)(x_k − 1/2)` (`encoding_angle`, `product_state`).
2. Evolve for `dt` under `H_fb = −J Σ Z_i Z_{i+1} − h_x Σ X_i − h_fb Σ ⟨Z_i⟩_{k−1} Z_i` (`feedback_hamiltonian`).
3. Measure `⟨Z_i⟩` and `⟨Z_i Z_{i+1}⟩` (features); feed `⟨Z_i⟩` back. `noise=σ` adds Gaussian sampling noise `σ √(1 − ⟨·⟩²)`.

`FeedbackReservoir(...).run(inputs, z0=..., noise=..., seed=...)` returns the `(K, N + n_bonds)` features. `esp_distance` compares two runs that differ only by the initial feedback (echo state property), and `memory_capacity` returns the short-term memory `R²_d` of a `RidgeReadout` trained on held-out steps.

**Analytic RBM of the encoded state.** In NetKet, `ψ(s) = exp(Σ a_i s_i) Π_j 2cosh(b_j + Σ_i W_ij s_i)` and `s = +1` is `Z = +1`, so `e^{−2a_i} = e^{iφ} tan(θ/2)`, that is `a_i = −ln(tan(θ/2))/2 − iφ/2` (`visible_bias`). `product_state_rbm` uses the hidden structure of `plus_state_rbm` (unit `j` on spin `j`, weight `w = 1`, zero bias) so the state is exact and TDVP is not frozen. θ must stay away from 0 and π.

Measured on N = 8 (open chain, J = h_x = 1, 1300 steps, `memory_capacity` over d = 1..20; ESP over 8 random initial feedbacks, 200 steps):

| a_in | dt | h_fb | ESP | C = Σ R²_d |
| --- | --- | --- | --- | --- |
| 1 | 1 | 0 | trivially (no memory) | 0.05 |
| 1 | 1 | 1 | yes | 0.66 |
| 0.3 | 1 | 1 | yes | 1.54 |
| 0.1 | 1 | 1 | yes | 1.72 |
| 0.1 | 3 | 1 | no (7 of 8 pairs stay apart) | 2.62 (one trajectory, not reproducible) |
| 0.1 | 1 | 4 | no | 3.02 (same caveat) |

A weak input (θ near π/2) gives more memory, and is also where the RBM is best conditioned (`a_i ≈ 0`). Sampling noise `σ = 10⁻²` (about 10⁴ samples) cuts the memory of the weak-input regime by about 40 %.

`tests/QELM/NQS/qelm/test_feedback.py` (N ≤ 6): Bloch vector of the product state, analytic RBM equal to it (fidelity 1 to 1e-12), `H_fb` against a Kronecker construction, one step against the dense `expm`, `h_x = 0` keeps `⟨Z_i⟩ = cos θ_k` whatever the feedback, `h_fb = 0` has no memory and forgets `z0` at once, feedback creates memory, the weak input trades nonlinearity for memory, ESP in two contracting regimes, broken ESP at `h_fb = 4` (negative control), seeded and bounded noise; angle feedback with fixed `H_0`: one step against `expm(-i Δt H_0)` on the per-site product state, memory (C_STM 1.56 on N = 6) and ESP (distance divided by 3e3 in 30 cycles), gains that could reach a pole rejected.

### Fixed H_0, feedback in the angles

`FeedbackReservoir(hfb=0, a_fb=..., input_encoding="linear")` keeps `H_0 = -J Σ Z_i Z_{i+1} - h_x Σ X_i` fixed and prepares site `i` at `θ_i = π/2 + a_in x_k + a_fb ⟨Z_i⟩_{k−1}` (`angles(x, z)`; `input_encoding="centered"` keeps `encoding_angle(x) + a_fb z`). ED diagonalizes `H_0` once; `run_engine` passes one angle per site to the ED, MPS and NQS engines. Angles that could reach a pole (`|θ − π/2| ≥ π/2` for some input and feedback) are rejected.

Measured on N = 8, J = h_x = 1, Δt = 1, a_in = 0.1, a_fb = 0.7 (ED, 1300 inputs, washout 200, 700 training steps, ridge 1e-8):

| Quantity | Fixed H_0, angle feedback | Feedback in H (h_fb = 1, centered a_in = 0.1) |
| --- | --- | --- |
| C_STM | 2.498 | 1.716 |
| Lipschitz constant σ_max(∂⟨Z⟩_k/∂z_{k−1}), 50 points | 0.814 (median), 0.815 (max) | 0.820, 0.855 |
| ESP: largest distance after 30 cycles, 8 initial feedbacks | 6.0e-4 | 1.2e-3 |

Scan at a_in = 0.1: C_STM = 1.648, 2.196, 2.589, 2.242, 1.915, 1.592, 1.401 for a_fb = 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4 (0.042 without feedback). At a_fb = 0.7: 2.837, 2.498, 2.111, 1.867 for a_in = 0.05, 0.1, 0.2, 0.3. The centered encoding at a_in = 0.1 (input amplitude 0.29 instead of 0.1) gives 1.577: the input amplitude, not the centering, sets the difference.

QGT of the encoded state at t = 0 (exact sum, no shift): rank 36 for α = 1 and α = 4 (296 parameters), the same at θ_i = π/2 and at typical angles. The spread of the hidden weights does not lift the null space at a product state. On its support the condition number is 1.0 to 2.8; with the shift 1e-5 it is about 3e5, which Cholesky handles.

NQS exact sum (α = 4, RK4 step 1e-2, shift 1e-5), 30 cycles from step 200: MSE_Z median 3.2e-7, max 7.4e-7, 8.2 s per cycle (11.3 s for the first, with compilation), against 4.5e-6 for the feedback in H.

NQS exact sum over the full series (1300 cycles, 6.7 s per cycle, 2.5 h): MSE_Z median 2.9e-7, max 1.2e-5, but C_STM = 1.348 against 2.498 for ED (R² at delay 1: 0.45 against 0.89). The memory of ED sits in directions of small variance: the ⟨Z_i Z_{i+1}⟩ features fluctuate by 2e-3 (std over the series) and the NQS error on them is 7e-4. With a larger ridge, ED loses it too (C_STM 2.009, 1.544, 1.209 at ridge 1e-6, 1e-4, 1e-3; NQS 1.350, 1.366, 1.214).

Noise on the features (ED, `run(noise=σ)`, 3 seeds, ridge 1e-8):

| σ | 0 | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
| --- | --- | --- | --- | --- | --- |
| Angle feedback, fixed H_0 (a_in = 0.1, a_fb = 0.7) | 2.498 | 1.724 | 1.343 | 1.011 | 0.764 |
| Feedback in H (h_fb = 1, centered a_in = 0.1) | 1.716 | 1.651 | 1.635 | 1.552 | 1.292 |

The angle feedback stores more memory without noise but loses it at σ = 1e-4 already; with 10⁶ measurement shots (σ = 1e-3) it keeps 1.01, against 1.55 for the feedback in H.

A regime where the NQS keeps the memory (ED scan of 64 points: a_in ∈ {0.1, 0.3, 0.5, 0.7}, a_fb ∈ {0.3, 0.5, 0.7, 0.9}, Δt ∈ {0.5, 1}, h_x ∈ {0.5, 1}, ranked by C_STM at σ = 1e-3): **Δt = 0.5, h_x = 0.5, a_in = 0.3, a_fb = 0.7**. ED: C_STM = 3.143 (σ = 0), 2.148 (σ = 1e-3, against 1.552 for the feedback in H), Lipschitz constant 0.854 (median) and 0.863 (max), ESP distance 4e-3 after 30 cycles. The features vary more (std of ⟨Z_i⟩ 0.19, of ⟨Z_i Z_{i+1}⟩ 0.039, against 0.07 and 0.005 at Δt = 1, h_x = 1, a_in = 0.1), and the shorter, less entangling evolution makes the RBM error smaller.

NQS error after one cycle from the ED state (15 points of the series), divided into the std of the features:

| Δt, h_x, a_in, α | rms error ⟨Z⟩ | rms error ⟨ZZ⟩ | std / error ⟨Z⟩ | std / error ⟨ZZ⟩ | s per cycle |
| --- | --- | --- | --- | --- | --- |
| 1, 1, 0.1, 4 | 4.4e-4 | 5.1e-4 | 117 | 4 | 6.7 |
| 0.5, 1, 0.3, 4 | 2.0e-4 | 2.9e-4 | 932 | 78 | 3.2 |
| 0.5, 0.5, 0.3, 4 | 1.0e-4 | 3.6e-5 | 1870 | 1062 | 3.3 |
| 0.5, 0.5, 0.3, 2 | 8.7e-5 | 3.2e-5 | 2216 | 1209 | 2.2 |
| 0.5, 0.5, 0.3, 1 | 7.9e-5 | 2.2e-5 | 2435 | 1738 | 1.6 |

α = 1 is as accurate as α = 4 here (the remaining error comes from the integrator and the shift, not from the expressivity). Over the full series with α = 1 (1300 cycles, 1.9 s per cycle, 40 min): C_STM = 3.137 against 3.143 for ED (−0.2 %), R²(τ) equal to 3 digits, MSE_Z median 5.3e-8, max 2.8e-7. Figure: `angle_regimes_N8.png` in the project files.

#### When does the exact-sum NQS follow ED? (angle feedback, N = 8)

Map of one-cycle errors (6 cycles of the ED series per point, a_in = 0.3, a_fb = 0.7, J = 1, RK4 step 1e-2, shift 1e-5; `characterization/` in the project files):

| h_x \ Δt | 0.25 | 0.5 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- |
| 0.25 | 1e-7 / 5e-7 | 5e-6 / 3e-6 | 5e-4 / 1e-5 | 1e-3 / 2e-5 |
| 0.5 | 5e-7 / 2e-6 | 5e-5 / 1e-5 | 6e-3 / 1e-4 | 2e-2 / 2e-4 |
| 1.0 | 3e-6 / 4e-6 | 8e-4 / 2e-4 | 7e-2 / 8e-4 | 2e-1 / 8e-4 |
| 1.5 | 8e-6 / 8e-6 | 1e-3 / 8e-5 | 1e-2 / 4e-4 | 4e-2 / 5e-4 |

(median infidelity per cycle, α = 1 / α = 4). Ratio std(⟨Z_i Z_{i+1}⟩) / rms error at α = 4: above 10³ for h_x Δt ≤ 0.25, 20 to 350 for h_x Δt between 0.5 and 1, 3 to 20 for Δt ≥ 1 with h_x ≥ 1.

Sources of the error (one cycle, 4 points):

- RK4 step: 5e-3 instead of 1e-2 changes nothing (same infidelity to 3 digits).
- Expressivity: the best RBM, optimized directly on the ED state (300 natural-gradient steps on the infidelity, starting from the TDVP result), reaches 1e-2 (α = 1), 1.2e-3 (α = 2) and below 1e-6 (α ≥ 4) at Δt = h_x = 1. At N = 8, α = 4 has 296 parameters for 256 amplitudes and represents the state almost exactly; the TDVP stays 10 to 1000 times above this bound, so for α ≥ 4 the error is dynamical. At α = 1 and 2 expressivity is part of it.
- QGT shift: the infidelity scales roughly with the shift (Δt = 0.5, h_x = 0.5, α = 4: 1.0e-4, 1.1e-5, 8.9e-7 for 1e-4, 1e-5, 1e-6). Smaller shifts lower the infidelity but raise the error on the observables (Δt = 0.5, h_x = 1: MSE_Z 4.6e-8, 7.7e-8, 8.0e-7 for 1e-5, 1e-6, 1e-7; at Δt = h_x = 1 the shift 1e-7 gives cycles with infidelity 2e-2). 1e-5 is the best shift for the features; the SVD solver gives the same results as Cholesky.
- Encoding: at Δt = h_x = 0.5, α = 1, the infidelity stays between 1.5e-5 and 6e-5 for a_in from 0.1 to 0.7 and a_fb of 0.3 or 0.7; the encoding mostly changes the ED memory (C_STM 2.73 to 3.18).

Full series (1300 cycles) against ED:

| Δt, h_x, a_in, α | std / error ⟨ZZ⟩ | C_STM NQS | C_STM ED | Loss |
| --- | --- | --- | --- | --- |
| 1, 1, 0.1, 4 | 4 | 1.348 | 2.498 | 46 % |
| 0.5, 1, 0.3, 4 | 66 | 3.018 | 3.082 | 2.1 % |
| 1, 0.25, 0.3, 1 | 580 | 3.130 | 3.179 | 1.5 % |
| 0.5, 0.5, 0.3, 1 | 1700 | 3.137 | 3.143 | 0.2 % |

Replacing the NQS error by Gaussian noise of the same size in ED overestimates the loss (2.99 predicted at Δt = h_x = 0.5, 3.137 measured): the NQS error is a smooth bias, not noise. The ratio of the feature spread to the NQS error orders the losses: below 1 % above a ratio of about 10³, a few per cent between 50 and 600, about half the memory at 4.

### ED, MPS and NQS engines

`QELM.NQS.qelm.feedback_engines` runs the same cycle with three engines, and `run_engine(engine, inputs)` drives any of them through the loop (feeding back its own `⟨Z_i⟩`) and records the wall time of each cycle:

- `EDEngine`: exact diagonalization, the reference.
- `MPSEngine`: TEBD on a matrix product state with quimb (4th-order Trotter, step 0.05, cutoff 1e-12), open chains only.
- `NQSEngine`: the analytic RBM evolved by TDVP with NetKet, summed exactly (`n_samples=None`) or sampled by Metropolis (`n_samples=...`, fixed-step RK4 because the sampling noise makes the adaptive RK45 reject every step).

`benchmarks/compare_ed_mps_nqs.py` compares them (`trajectory`, `samples`, `scaling`; outputs in `outputs/compare_ed_mps_nqs/`). Measured on N = 8, `a_in = 0.1`, `dt = 1`, `h_fb = 1`, 4-core CPU:

| Engine | Cycles | Largest MSE_Z against ED | C_STM | Time per cycle |
| --- | --- | --- | --- | --- |
| ED | 1300 | (reference) | 1.716 | 0.007 s |
| MPS (TEBD) | 1300 | 1.5e-12 | 1.716 | 0.38 s |
| NQS, full sum, α = 4 (RK45, SVD) | 60 | 2.1e-5 (median 3.7e-6) | not measured | 31 s |
| NQS, full sum, α = 4 (RK4 0.01, Cholesky) | 1300 | 5.8e-5 (median 4.5e-6) | 1.615 | 7.9 s |

The 60-cycle NQS row was run with adaptive RK45 and an SVD solve; the default is now RK4 with step 0.01 and a Cholesky solve (same accuracy, 8 s per cycle; see `NQSEngine`).

Three settings of the NQS engine matter, all found on this benchmark:

- **α = 4.** With α = 1 the infidelity after one cycle is 8e-2 at N = 8 (3e-2 at α = 2, 8e-5 at α = 4). α = 1 is enough at N = 4.
- **QGT shift 1e-5.** With 1e-6, 4 cycles of 60 diverge (MSE_Z ≈ 1); the loop then damps the error by about a factor 3 per cycle (the echo state property at work), but the run is wrong. With 1e-5 the error stays below 2.1e-5 with no drift.
- **RK4 step 0.01.** Step 0.02 keeps the infidelity but is 10 times less accurate on `⟨Z_i⟩` (MSE_Z median 3.9e-5, max 7.8e-4).

`product_state_rbm` gives each copy of a hidden unit a distinct weight (`w / (m + 1)`): identical copies make the QGT singular and the adaptive integrator crawl.

Diagnostics (`diagnostics` case, N = 8, α = 4, QGT shift 1e-5, RK4 step 0.01):

| Quantity | ED | MPS | NQS |
| --- | --- | --- | --- |
| Local infidelity per cycle, 3 seeds × 60 cycles (median / max) | reference | 8.7e-11 / 9.0e-11 | 6.2e-4 / 1.2e-3 |
| Global infidelity against the ED trajectory (max) | reference | 1.0e-10 | 1.3e-3 |
| MSE_Z against ED (median / max over the 3 seeds) | reference | 2e-13 / 1.1e-12 | 3.2e-6–5.2e-6 / 2.0e-5 |
| ESP: largest distance after 30 cycles, 4 initial feedbacks | 2.7e-3 | 2.7e-3 | 2.5e-3 (floor ≈ 2e-3 set by the bias) |

No seed diverged with the shift 1e-5. The infidelity does not accumulate: each cycle restarts from an exact state, and the error fed back is damped by the loop.

The Lipschitz constant of the feedback map is the largest singular value of the Jacobian `∂⟨Z⟩_k / ∂z_{k−1}`. By ED at 50 points of a trajectory it is 0.82 (median) and 0.855 (max), below 1, and it matches the contraction rate of the ESP distance (0.81 per cycle). Finite differences along random directions underestimate it (0.57), which is why the script computes the whole Jacobian. On the 8 points of the `diagnostics` case: ED and MPS 0.841 (median) and 0.848 (max); NQS 0.828 and 0.895 (step 0.05, so it also holds the curvature of the map and the variational error).

Memory of the exact-sum NQS over the full series (1300 cycles, 7.9 s per cycle, 2.9 h on the CPU): C_STM = 1.615 against 1.716 for ED (−6 %), with MSE_Z median 4.5e-6 and max 5.8e-5, no divergence. Most of the loss is at delay 1 (R² 0.425 against 0.478). Independent Gaussian noise of the same size (MSE_Z ≈ 4e-6) costs about 20 % in the ED noise study: the NQS error is a smooth bias, which hurts the readout less than noise.

Monte Carlo after one cycle (N = 8, α = 4, QGT shift 1e-3, RK4 with step 1e-2, 2 cycles from random feedbacks; the exact-sum NQS gives MSE_Z = 1.0e-6 on the same cycles):

| N_samples | MSE_Z against ED (median) | Time per cycle |
| --- | --- | --- |
| 1 000 | 6.9e-3 | 76 s |
| 4 000 | 1.1e-3 | 137 s |
| 16 000 | 4.9e-4 | 468 s |

With the shift 1e-3, the error is the bias of the shift, not the sampling noise: the exact-sum TDVP with the same shift gives MSE_Z = 3.8e-4 on one cycle, the same as 16 000 samples. Exact-sum bias of the shift on that cycle: 3.8e-4 (1e-3), 2.9e-5 (1e-4), 7e-7 (1e-5).

Larger sample budgets (`samples --sampler exact --mc-shift 1e-5`; `ExactSampler` draws independent samples from `|ψ|²`, the best a massive GPU sampler can do, without autocorrelation; 3 cycles, median, RK4 with step 1e-2):

| N_samples per TDVP step | MSE_Z, dynamics | MSE_Z, dynamics + measurement | Infidelity | Time per cycle (CPU) |
| --- | --- | --- | --- | --- |
| full sum | 3.4e-7 | 3.4e-7 | 1.0e-3 | 8 s |
| 4 096 | 9.6e-5 | 3.4e-4 | 3.3e-2 | 65 s |
| 16 384 | 3.1e-5 | 8.2e-5 | 1.7e-2 | 194 s |
| 65 536 | 1.9e-5 | 2.6e-5 | 9.3e-3 | 714 s |

"Dynamics" is the exact `⟨Z_i⟩` of the state reached by the Monte Carlo TDVP; the measurement with the same budget adds its shot noise `(1 − ⟨Z⟩²)/N_s ≈ 1/N_s`. The dynamics error falls as `N_s^{-0.59}` (fit `3.4e-7 + 0.011 N_s^{-0.59}`) and the infidelity as `N_s^{-1/2}`, not as `1/N_s`: with a small shift, the noise of the estimated QGT and force is amplified by the inverse of the QGT's small eigenvalues (Hofmann et al., SciPost Phys. 12, 165 (2022)). Figure: `outputs/compare_ed_mps_nqs/samples_exact_ds1e-5/samples.png`.

Memory of ED against independent noise on the features (`FeedbackReservoir.run(noise=σ)`, 1300 cycles, 3 noise seeds, ridge 1e-8): C_STM = 1.716 (σ = 0), 1.635 (σ = 3e-4, MSE 9e-8), 1.552 (1e-3, MSE 1e-6), 1.416 (2e-3, MSE 4e-6), 1.133 (5e-3, MSE 2.5e-5). A ridge of 1e-4 recovers part of the loss only at the smallest noise (1.714 at σ = 3e-4). Noise from cycle to cycle costs much more memory than the smooth bias of the exact-sum NQS (1.615 at MSE 4.5e-6).

Budget needed in the stochastic regime, from these fits: MSE_Z = 1e-6 (C_STM ≈ 1.55) needs about 1.5e7 samples per TDVP step and 1e6 measurement shots; MSE_Z = 4e-6 (C_STM ≈ 1.42) needs about 8e5 samples. At 11 ms per sample per cycle on this CPU, that is 45 h and 2.4 h per cycle; a GPU 30 to 100 times faster (an assumption, not measured here) still needs weeks to months for 1300 cycles at 1e-6. Sampling more is not enough: the `N_s^{-0.59}` law has to be improved, by a regularization that removes noisy QGT directions (signal-to-noise cutoff, Schmitt & Heyl, PRL 125, 100503 (2020)) or by projected t-VMC, which avoids inverting the QGT (Sinibaldi et al., Quantum 7, 1131 (2023)).

Alternatives to the scalar shift (`NQSEngine(tdvp=...)`, N = 8, α = 4, exact sampler, same cycles as above):

| Method | Samples | MSE_Z, dynamics | Infidelity | Time per cycle (CPU) |
| --- | --- | --- | --- | --- |
| Standard TDVP, shift 1e-5 (3 cycles) | 4 096 / 16 384 | 9.6e-5 / 3.1e-5 | 3.3e-2 / 1.7e-2 | 65 s / 194 s |
| Schmitt & Heyl SNR filter, `snr_atol = 4`, no shift (3 cycles) | 4 096 / 16 384 | 5.9e-5 / 6.2e-5 | 4.5e-2 / 2.0e-2 | ≈ 100 s / 270 s |
| Projected t-VMC, order 6, `proj_dt = 0.1`, 30 SR steps per factor (1 cycle) | 4 096 / 16 384 | 6.6e-5 / 8.0e-5 | 2.2e-2 / 1.9e-2 | 593 s / 1714 s |
| Projected t-VMC, exact sum (1 cycle) | — | 3.1e-6 | 6.9e-5 | 101 s |

- SNR filter (`tdvp="schmitt"`, NetKet `TDVPSchmitt`): the best threshold on one cycle at 4 096 samples is 4 (MSE_Z 9.9e-5, 5.9e-5, 6.6e-5, 1.7e-4 for 1, 4, 8, 16); a relative eigenvalue cutoff of 1e-5 or more is worse (4e-3 at 1e-3). The error stops decreasing from 4 096 to 16 384 samples: the modes it cuts carry part of the dynamics, which sets a floor near 6e-5.
- Projected t-VMC (`tdvp="projected"`, NetKet `Infidelity_SR`): without sampling it is the most accurate integrator here (infidelity 1e-9 on N = 4, α = 1, against an error of 4.9e-4 on the features for the standard TDVP; 6.9e-5 on N = 8). The order of the product expansion matters: order 4 at `proj_dt = 0.1` stops at an infidelity of 5e-3 on N = 8 (spectral width of `H_fb` ≈ 23, so `proj_dt ‖H‖ ≈ 2`), order 6 reaches 7e-6. With 4 096 or 16 384 samples, each factor reaches a small estimated infidelity (median 1e-5 and 4e-6), but the state after one cycle is as far from ED as with the standard TDVP, at 9 times the cost: the stochastic errors of the 60 optimizations add up and the in-sample estimate of the infidelity understates them.

Neither method changes the conclusion above at these budgets. Remaining levers, not tested: fewer parameters per sample (α = 1 or 2 with Monte Carlo), fresh samples to check each projected factor, and a learning-rate schedule in the projected optimizations.

Rao-Blackwell estimator of `⟨Z_i⟩` (average over spin `i` given the other spins, `(|ψ(s↑)|² − |ψ(s↓)|²)/(|ψ(s↑)|² + |ψ(s↓)|²)`): unbiased, but on the states of this loop it divides the variance by 2 only, because the spins are correlated after one cycle. Not implemented.

GPU runs: install `jax[cuda12]`, then raise `--samples`, use `--sampler metropolis --n-chains 4096` (or more) for sizes beyond exact enumeration, `--chunk-size` if the memory runs out, and `--meas-samples` to give the cheap measurement a larger budget than the TDVP. `NQSEngine` has the same options (`sampler`, `n_chains`, `chunk_size`, `n_meas_samples`).

Time per cycle against N (`scaling`): MPS 0.34 s (N = 8), 0.85 s (12), 1.0 s (16), 1.5 s (24); ED 0.008 s (8), 5.1 s (12); NQS exact sum 34 s (8).

`tests/QELM/NQS/qelm/test_feedback_engines.py`: `run_engine` with ED equals `FeedbackReservoir.run`; one MPS cycle and a 15-cycle MPS trajectory within 1e-5 of ED (N = 6); NQS keeps `⟨Z_i⟩ = cos θ` when `h_x = 0`; one exact-sum NQS cycle within 2e-3 of ED (N = 4, α = 1); ED, MPS and NQS state vectors share NetKet's basis order (fidelity above 1 − 1e-9 for MPS, 1 − 1e-3 for NQS); one Monte Carlo cycle with the exact sampler (1024 samples for the TDVP, 16 384 for the measurement, N = 4) within 0.04 of ED (measured 1.4e-2) and the measurement budget applied; unknown sampler rejected; `taylor_roots` rebuilds the exponential series (orders 1, 2, 4, 6) and the product expansion converges as `dt^4` at order 4; one projected cycle on N = 4 has an infidelity below 1e-7 (measured 1e-9); with angle feedback and fixed H_0, ED and MPS through `run_engine` reproduce `FeedbackReservoir.run` (1e-12 and 1e-5, N = 6).

## Readout

`RidgeReadout(lam).fit(F, y).predict(F)` is ridge regression with an unpenalized bias. It is solved in closed form on centered data, and `lam = 0` gives the minimal-norm least-squares solution.

## Tests

`tests/QELM/NQS/qelm/`:

| Test | What it checks |
| --- | --- |
| `test_exact_features_match_dense_propagator` | ED features equal `<Z_i>` from the dense `exp(-iHt)` to 1e-10 |
| `test_without_couplings_magnetizations_are_conserved` | `J = 0`: `H` is diagonal in `Z`, so `<Z_i>(t)` stays at its initial value for any input (ED and TDVP) |
| `test_without_input_scale_features_ignore_the_input` | `kappa = 0`: the features do not depend on `x` |
| `test_tdvp_follows_ed_at_short_times` | N=4, T=1, 7 inputs: TDVP features within 2e-4 of ED (measured: 5.5e-5) |
| `test_tdvp_error_grows_with_evolution_time` | Largest TDVP error below 1e-6 up to t=0.1, more than 10 times larger up to t=2, still below 2e-4 |
| `test_readout_trained_on_ed_transfers_to_tdvp` | A readout trained on ED features moves by at most `‖w‖₁ × max error` on TDVP features |
| `test_quench.py` | Ground states of `H_0` (`E_0/N = -h`, gap `2h`, zero entanglement), exact RBM `\|+>^N`, Hadamard frame equal to `U H U` and same features in both frames, conserved `<H(x)>(t)` (ED and TDVP), features odd in `h` for the X quench, `J = 0` keeps `<Z_i>` fixed, entanglement grows from 0, TDVP within 3e-4 of ED, negative control `W = 0` misses by more than 0.1, readout NMSE, VMC on `H_0` reaches `E/N = -h` to 1e-3 |
| `test_readout.py` | Exact recovery of a linear map, shrinkage with `lam`, unpenalized bias |

Measured on N=4, `h(x) = 1 + x`, `x = 0.3`: the largest error on `<Z_i>` is 1.6e-7 up to t=0.1, 3e-5 up to t=0.5, and 8e-5 up to t=2 and t=4.
