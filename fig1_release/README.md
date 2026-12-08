## Fig. 1: Sensitivity of cross-channel attention to fast perturbations

Fig. 1 of the paper is a controlled **synthetic simulation** of the mechanism behind DTWAiF's context track: cross-channel attention estimated from coarse wavelet context changes much less under fast perturbations than attention estimated from full-band signals. It uses a fixed, parameter-free attention on synthetic signals and is **not** a trained DTWAiF result.

### Design

**Signals.** C = 6 channels of length W = 256, in two correlated groups ({1, 2, 4} and {3, 5, 6}). Each channel is its group's shared slow pattern plus channel-specific nuisance terms:

- Group A: s_A(t) = sin(2π·2t/256) + 0.22·sin(2π·4t/256)
- Group B: s_B(t) = cos(2π·t/256) + 0.18·cos(2π·3t/256)
- clean_c(t) = s_g(t) + 0.045·sin(2π·5t/256 + φ_c) + 0.08·sin(2π·f_c·t + ψ_c) + 0.025·ε_c(t), with f_c = 0.160, 0.177, 0.211, 0.194, 0.228, 0.245 cycles/sample for c = 1, …, 6, phases uniform on [0, 2π), and ε white Gaussian noise.

**Fast perturbation.** White noise w is passed through a raised-cosine high-pass filter (transition band 0.10–0.18 cycles/sample), and a broadband term 0.1·w is added. One shared high-pass component (weight 1.4) is added to one channel in each group (channels 1 and 3), so the perturbation creates spurious coupling across the two groups. Each channel's perturbation is scaled to an exact RMS γ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}.

**Two attention inputs.**
- *Full-band*: the signals themselves.
- *Coarse context*: a 3-level db4 DWT (symmetric mode); only the approximation coefficients cA_3 are kept, the detail coefficients are set to zero, and the signal is reconstructed.

**Attention.** A = row-softmax(β·corr(X)) with β = 4, where corr is the 6×6 channel correlation matrix and the diagonal is masked out. Using a fixed attention isolates the effect of the attention input from any learned parameters.

**Metric.** Relative attention change ΔA = ‖A_pert − A_clean‖_F / ‖A_clean‖_F. The heatmaps show the entrywise |A_pert − A_clean| at γ = 0.75 for one example realization, on a shared symlog color scale (linthresh 1e-4, vmax 0.2).

**Replicates.** Curves show the mean over 96 realizations with pointwise 95% confidence intervals (1.96·SD/√96). In `fig1_simulation.py`, random streams are derived from seed 20260908 via `np.random.SeedSequence(20260908).spawn(...)`.

### Files

| Path | Content |
|---|---|
| `fig1_simulation.py` | Runs the simulation described above and writes its results to `outputs/` (a few seconds). |
| `draw_fig1.py` | Plots Fig. 1 from the data in `data/`. |
| `data/motivation_simulation.npz` | Per-realization relative attention changes for each γ (`drift`), example signals, attention matrices, and heatmaps used for Fig. 1 in the paper. `drift[0]` holds the fast perturbation; `drift[1]` and `drift[2]` hold broadband and slow controls that are not plotted. |
| `data/motivation_metadata.json` | Simulation settings (length, channel groups, β, wavelet, levels, number of realizations, seed) and summary values. |

### Usage

Requirements: Python 3, numpy, PyWavelets 1.5.0, matplotlib.

```bash
python draw_fig1.py         # plot Fig. 1 from the released data -> figures/motivation.pdf
python fig1_simulation.py   # rerun the simulation -> outputs/
```

The released data are the data plotted in the paper. `fig1_simulation.py` is a standalone implementation of the design above for the fast perturbation. It reproduces the example realization up to floating-point error. Its 96 realizations use different random streams from those behind the released curves, so the mean curves agree statistically rather than exactly.
