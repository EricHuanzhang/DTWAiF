"""Simulation for Fig. 1: sensitivity of cross-channel attention to fast perturbations.

Implements the design described in the README: synthetic two-group signals, fast perturbations
of increasing RMS, and a fixed, parameter-free attention computed from the full-band signals or
from their coarse wavelet context. Not a trained DTWAiF result.

Run:  python fig1_simulation.py
Results are written to ./outputs/ next to this file.
"""
from pathlib import Path
import json
import numpy as np
import pywt

SEED = 20260908
REPLICATES = 96
T = 256
BETA = 4.0
WAVELET, LEVEL, MODE = 'db4', 3, 'symmetric'
GAMMA = np.linspace(0.0, 1.5, 7)
EXAMPLE_RMS = 0.75
KINDS = ['fast']
METHODS = ['full', 'coarse']
# Signals are generated in group order ({1,2,3}, {4,5,6}) and then rearranged to the
# channel order of the figure (groups {1,2,4}, {3,5,6}).
PREV_IDS = [1, 2, 4, 3, 5, 6]
ORDER = [p - 1 for p in PREV_IDS]
GROUPS = [[1, 2, 4], [3, 5, 6]]

OUT_DIR = Path(__file__).resolve().parent / 'outputs'

t = np.arange(T)
freq = np.fft.rfftfreq(T)


# ---------------------------------------------------------------- signal model
def latent_prev():
    """Slow latent patterns, one per group."""
    a = np.sin(2 * np.pi * 2 * t / T) + 0.22 * np.sin(2 * np.pi * 4 * t / T)
    b = np.cos(2 * np.pi * 1 * t / T) + 0.18 * np.cos(2 * np.pi * 3 * t / T)
    return np.stack([a, a, a, b, b, b])


def clean_prev(rng):
    """latent + slow nuisance (5 cycles/window) + channel-specific fast tone + white noise."""
    phase = rng.uniform(0.0, 2 * np.pi, 12)          # 6 slow-tone phases, then 6 fast-tone phases
    noise = rng.standard_normal((6, T))
    f_fast = 0.16 + 0.017 * np.arange(6)             # 0.160, 0.177, ..., 0.245 cycles/sample
    nuisance = (0.045 * np.sin(2 * np.pi * (5 / T) * t[None] + phase[:6, None])
                + 0.080 * np.sin(2 * np.pi * f_fast[:, None] * t[None] + phase[6:, None]))
    return latent_prev() + nuisance + 0.025 * noise


def raised_cosine_highpass(lo=0.10, hi=0.18):
    u = np.clip((freq - lo) / (hi - lo), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


H_FAST = raised_cosine_highpass()


def apply_filter(w, h):
    return np.fft.irfft(h * np.fft.rfft(w, axis=-1), T, axis=-1)


def rms(x):
    return np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True))


def unit_perturbation(g):
    """Rows 0..5 own components, row 6 a component shared by generation ids 1 and 4
    (one channel in each group), then exact per-channel RMS = 1."""
    v = g[:6].copy()
    v[0] += 1.4 * g[6]
    v[3] += 1.4 * g[6]
    return v / rms(v)


def perturbation_prev(rng, kind):
    w = rng.standard_normal((7, T))
    if kind == 'fast':          # high-pass (0.10-0.18 transition) + 0.1 x broadband term
        g = apply_filter(w, H_FAST) + 0.1 * w
    else:
        raise ValueError(kind)
    return unit_perturbation(g)


# ------------------------------------------------------------ representations
def coarse(x):
    """db4, level 3, symmetric: keep A3 only and reconstruct."""
    out = []
    for row in np.atleast_2d(x):
        c = pywt.wavedec(row, WAVELET, level=LEVEL, mode=MODE)
        c = [c[0]] + [np.zeros_like(d) for d in c[1:]]
        out.append(pywt.waverec(c, WAVELET, mode=MODE)[:T])
    return np.stack(out)


REPR = {'full': lambda x: x, 'coarse': coarse}


def attention(x, beta=BETA):
    """Fixed-mask channel attention: row softmax of beta*corrcoef, diagonal masked out."""
    s = beta * np.corrcoef(x)
    np.fill_diagonal(s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def relative_drift(a_clean, a_pert):
    return np.linalg.norm(a_pert - a_clean) / np.linalg.norm(a_clean)


# ------------------------------------------------------------------ simulation
def children(n):
    return np.random.SeedSequence(SEED).spawn(n)


def example():
    rng = np.random.default_rng(children(1)[0])
    clean = clean_prev(rng)[ORDER]
    v = perturbation_prev(rng, 'fast')[ORDER]
    observed = clean + EXAMPLE_RMS * v
    out = {'clean': clean, 'latent': latent_prev()[ORDER], 'observed': observed, 'coarse': coarse(observed)}
    ac, ap = [], []
    for m in METHODS:
        ac.append(attention(REPR[m](clean)))
        ap.append(attention(REPR[m](observed)))
    out['attention_clean'] = np.stack(ac)
    out['attention_perturbed'] = np.stack(ap)
    out['attention_change'] = np.abs(out['attention_perturbed'] - out['attention_clean'])
    out['correlation'] = np.corrcoef(out['coarse'])
    return out


def replicates(n=REPLICATES):
    kids = children(1 + n)                  # child 0 = example; children 1..n = replicates
    drift = np.zeros((len(KINDS), len(METHODS), n, len(GAMMA)))
    for r in range(n):
        rng = np.random.default_rng(kids[1 + r])
        clean = clean_prev(rng)[ORDER]
        base = [attention(REPR[m](clean)) for m in METHODS]
        for k, kind in enumerate(KINDS):
            v = perturbation_prev(rng, kind)[ORDER]
            for j, gm in enumerate(GAMMA):
                x = clean + gm * v
                for m, name in enumerate(METHODS):
                    drift[k, m, r, j] = relative_drift(base[m], attention(REPR[name](x)))
    return drift


def checks(ex):
    x = ex['observed']
    rt = 0.0
    for row in x:
        c = pywt.wavedec(row, WAVELET, level=LEVEL, mode=MODE)
        rt = max(rt, np.abs(pywt.waverec(c, WAVELET, mode=MODE)[:T] - row).max())
    # attention applied to the full band equals the sum of attention applied to each band
    a = ex['attention_perturbed'][1]
    bands = []
    cs = [pywt.wavedec(row, WAVELET, level=LEVEL, mode=MODE) for row in x]
    for b in range(LEVEL + 1):
        rows = []
        for c in cs:
            keep = [ci if i == b else np.zeros_like(ci) for i, ci in enumerate(c)]
            rows.append(pywt.waverec(keep, WAVELET, mode=MODE)[:T])
        bands.append(np.stack(rows))
    av = np.abs(a @ x - sum(a @ bd for bd in bands)).max()
    return {'roundtrip_error': float(rt), 'fullband_AV_error': float(av)}


def run(n=REPLICATES):
    ex = example()
    drift = replicates(n)
    OUT_DIR.mkdir(exist_ok=True)
    np.savez(OUT_DIR / 'motivation_simulation.npz', gamma=GAMMA, drift=drift, **ex)
    meta = {
        'seed': SEED, 'replicates': n, 'methods': METHODS, 'kinds': KINDS,
        'wavelet': WAVELET, 'level': LEVEL, 'mode': MODE, 'beta': BETA, 'length': T,
        'example_rms': EXAMPLE_RMS, 'groups': GROUPS, 'channel_order_from_previous_ids': PREV_IDS,
        'coarse_rho_12': float(ex['correlation'][0, 1]), 'coarse_rho_13': float(ex['correlation'][0, 2]),
        'example_relative_drift': [relative_drift(ex['attention_clean'][m], ex['attention_perturbed'][m])
                                   for m in range(2)],
        'maximum_attention_change': float(ex['attention_change'].max()),
        'endpoint_mean_drift': {k: drift[i, :, :, -1].mean(axis=1).tolist() for i, k in enumerate(KINDS)},
        'checks': checks(ex),
        'versions': {'numpy': np.__version__, 'PyWavelets': pywt.__version__},
        'scope': 'Synthetic fixed-mask attention under fast perturbations. Not a trained DTWAiF result.',
    }
    (OUT_DIR / 'motivation_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    return ex, drift, meta


if __name__ == '__main__':
    run()
    print('outputs in', OUT_DIR)
