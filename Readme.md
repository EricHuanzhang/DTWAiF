# WAVELET-GUIDED ASYMMETRIC ATTENTION FOR MULTIVARIATE TIME-SERIES ANOMALY DETECTION

## Introduction

**DTWAiF** is a **d**ual-**t**rack **w**avelet **a**symmetric **i**nverted **T**ransformer for multivariate time-series anomaly detection. It uses wavelet approximation coefficients as coarse context to generate queries, keys, and a learned channel mask for cross-channel attention, while a separate content track preserves all wavelet bands for value projection and reconstruction. Heterogeneous normalization handles continuous measurements and discrete control signals differently to reduce distortion associated with uniform variance-based scaling. Anomaly scores combine time- and wavelet-domain residuals with drift correction. 

<img width="2638" height="1002" alt="architecture" src="https://github.com/user-attachments/assets/16edd0f0-311d-4419-86ad-7adbea960f5e" />


## Method

### Architecture

```
x [B, L, C]
  └─ heterogeneous per-channel scaling
  └─ DWT ─────────────────────────────────────────────┐
       ├─ content track : all bands  ──► values       │
       └─ context track : cA only    ──► queries/keys │
                                        └─ channel mask
  └─ masked cross-channel attention  (context fixed across layers)
  └─ per-band decoding
  └─ inverse DWT ──► reconstruction
```



### Repository layout

```
ts_benchmark/baselines/DTWAiF/
├── DTWAiF.py                                  detector: training, scoring, thresholding
├── models/DTWAiF_model.py                     the dual-track wavelet reconstructor
├── layers/
│   ├── cross_channel_bandwise_Transformer.py  band-wise two-track attention
│   └── channel_mask.py                        channel mask
└── utils/
    ├── loss.py                                time, wavelet losses
    ├── ch_discover_loss.py                    contrastive channel regulariser
    └── tools.py                               POT threshold, early stopping
```

## Quickstart

### Installation

Clone the repository and set up the environment as follows:

```
# Make conda environment
conda create -n DTWAiF python=3.8 -y
conda activate DTWAiF

# Install dependencies
pip install -r requirements.txt
```

### Data preparation

You can obtained the datasets from [GoogleDrive](https://drive.google.com/file/d/1N_SGBo7ZVCFoHEWsdAkfsHyv4A77clLU/view?usp=sharing)  directly. (This may take some time, please wait patiently.) Then place the downloaded data under the folder `./dataset`.

### Train and evaluate model

We provide the experiment scripts for DTWAiF under the folder `./scripts/multivariate_detection`. For example you can reproduce a experiment result as the following:

```
sh ./scripts/multivariate_detection/detect_label/Genesis_script/DTWAiF.sh

sh ./scripts/multivariate_detection/detect_score/Genesis_script/DTWAiF.sh
```



## Fig. 1 simulation

The folder `./fig1_release` contains the code and data for the motivation simulation in Fig. 1 of the paper. It is a controlled synthetic study with a fixed, parameter-free attention, not a trained DTWAiF model, and shows that cross-channel attention computed from wavelet approximation coefficients changes much less under fast perturbations than attention computed from full-band signals. It only requires numpy, PyWavelets, and matplotlib. See [fig1_release/README.md](fig1_release/README.md) for the simulation design and file descriptions.

```
python fig1_release/draw_fig1.py         # plot Fig. 1 from the released data
python fig1_release/fig1_simulation.py   # rerun the simulation
```



## Acknowledgement

We sincerely appreciate the following GitHub repositories for their valuable contributions:

https://github.com/thuml/Time-Series-Library

https://github.com/decisionintelligence/TAB

https://github.com/decisionintelligence/CATCH

https://github.com/decisionintelligence/CrossAD
