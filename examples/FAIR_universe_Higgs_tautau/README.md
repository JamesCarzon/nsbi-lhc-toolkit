FAIR Universe Dataset
--

The tabular dataset used in this demonstration is hosted on Zenodo (https://zenodo.org/records/15131565), and is created using the particle physics simulation tools Pythia 8.2 and Delphes 3.5.0. The dataset provides events for the $H\to \tau\tau$ analysis, where the signal process is sub-dominant compared to the very large $Z\to \tau\tau$ and other backgrounds - good challenge to test the sensitivty of NSBI techniques.

## Download saved models and processed data 

If you need access to pre-trained ensemble neural networks and preprocessed data, to avoid running each notebook in sequence but rather pick and choose any of them, download the directory from [LINK TBA]().

## Running a HTCondor workflow with DAGMan

If you have access to HTCondor resources, check out the `htcondor/` directory for DAGMan workflow that can be modified to your setup. Here is a preview of the full DAG:

```mermaid
flowchart TD
    classDef stageLabel fill:#2c3e6b,stroke:#1a2a4a,color:#fff,font-weight:bold,font-size:14px
    classDef job fill:#16213e,stroke:#3d5a99,color:#e0e0e0,font-size:13px
    classDef parallel fill:#1a3a5c,stroke:#4a7ab5,color:#e0e0e0,font-size:12px
    classDef pre fill:#7d5a1e,stroke:#c47d0e,color:#fff,font-size:12px
    classDef eval fill:#1e5e3e,stroke:#27ae60,color:#fff,font-weight:bold
    classDef fit fill:#4a235a,stroke:#8e44ad,color:#fff,font-weight:bold

    %% ─── STAGE 1 & 2 ───
    J1["Dataset Loader"]
    J2["Preprocessing Script"]
    J1 -->|"Load data"| J2

    J3["Preselection Network"]
    J2 -->|"Apply feature engineering / processing"| J3

    %% ─── STAGE 3 ───
    DRT["Density Ratio Training"]
    J3 -->|"Extract Signal Region"| DRT

    PRE_NOM["Generate Parallel Training DAG"]
    PRE_SYS["Generate Parallel Training DAG"]

    DRT -->|"Submit parallel training jobs"| PRE_NOM
    DRT -->|"Submit parallel training jobs"| PRE_SYS

    subgraph NOMINAL["Nominal Density Ratios"]
        direction LR
        subgraph P3["Process M"]
            N1["Ensemble member 0"]
            N2["Ensemble member 1"]
            ND["···"]
            NN2["Ensemble member N"]
        end
        subgraph P2["Process 2"]
            Z1["Ensemble member 0"]
            Z2["Ensemble member 1"]
            ZD["···"]
            ZN["Ensemble member N"]
        end
        subgraph P1["Process 1"]
            T1["Ensemble member 0"]
            T2["Ensemble member 1"]
            TD["···"]
            TN["Ensemble member N"]
        end
    end

    subgraph SYSTEMATICS["Systematic Variation Ratios"]
        direction LR
        subgraph SP3["Process M"]
            SN1["NP 1 Up"]
            SN2["NP 1 Down"]
            SND["···"]
            SNN["NP K Up / Down"]
        end
        subgraph SP2["Process 2"]
            SZ1["NP 1 Up"]
            SZ2["NP 1 Down"]
            SZD["···"]
            SZN["NP K Up / Down"]
        end
        subgraph SP1["Process 1"]
            S1["NP 1 Up"]
            S2["NP 1 Down"]
            SD["···"]
            SN["NP K Up / Down"]
        end
    end

    PRE_NOM --> NOMINAL
    PRE_SYS --> SYSTEMATICS

    EVAL["Neural Network Evaluation — Ensemble Aggregation"]
    NOMINAL -->|"Predicted ratios"| EVAL
    SYSTEMATICS -->|"Predicted ratios"| EVAL

    STAT["Statistical Model"]
    EVAL -->|"Aggregated density ratios"| STAT

    FIT["Parameter Fitting"]
    STAT -->|"Model for hypothesis test"| FIT

    class J1,J2,J3 job
    class DRT stageLabel
    class T1,T2,TD,TN,Z1,Z2,ZD,ZN,N1,N2,ND,NN2 parallel
    class S1,S2,SD,SN,SZ1,SZ2,SZD,SZN,SN1,SN2,SND,SNN parallel
    class PRE_NOM,PRE_SYS pre
    class EVAL eval
    class FIT,STAT fit
```

## Script pipeline

`run_pipeline.sh [start_step]` runs the scripted version of the notebooks plus the interval studies,
from this directory. Scripts are grouped as:

- `scripts/`: the common pipeline (data loading, preprocessing, NRE/systematics training,
  evaluation, fits, `toy_study.py`) and shared modules (`toy_study.py`, `solve_focus_scales.py`
  for the FTS focus grid, `utils.py`).
- `scripts/quantile_regression/`: critical values from quantile regression:
  - QR training, `run_train_quantile_regression.py` (wrapping `train_quantile_regression.py`);
  - `launch_qr_shards.sh` / `merge_qr_shards.py`, which shard sample generation across hosts. Each
    host has its own seed and `--n_jobs` in the script's `HOSTS` list;
  - the construction study, `run_construction_study.py`;
  - the focus-grid plots.
- `scripts/asymptotic/`: the same questions answered with asymptotic cutoffs (`nsbi_common_utils.asymptotics`)
  instead of QR. Wilks is used for the LRS, and the Asimov-width cutoff C_S for the FTS. C_S follows the
  "New cutoff" note: the likelihood width is calibrated on the Asimov data at the plug-in point, rather
  than taken from the Fisher information. It has a closed form (eq. (1)) for Gaussian foci and an exact
  numerical quantile for the Student-t foci.

  Since 2026-10-14, C_S is the only asymptotic FTS cutoff reported. Every study runs at the nominal
  sample size (x1).
  - `run_construction_study.py` (wrapping `construction_study.py`): the construction study with these
    cutoffs, paired toy by toy with the QR run. It reads the `construction_study` block and writes
    `_asymptotic_asimov` outputs. C_S costs about 24 s per toy on top of a ~2 s scan (FAIR).
    - `--approximation wide` / `product` still compute the older C_A / C_B. They cost about 0.02 s per
      toy, but are no longer reported.
    - `--yield_scale` still exists but is not used: it must stay at 1.
  - `--scan_bounds NAME=LO,HI` (both construction studies) overrides the config's
    `construction_study.scan_bounds` for the scan and the Asimov profile, with outputs suffixed by the
    override (e.g. `_bTES-3to3`). `--cells MU,TES ...` runs only some
    grid points, with the full grid's toy seeds, so its toys stay paired with a full run. The summaries
    now also split each statistic's misses into `_miss_below` and `_miss_above`.
  - `run_diagnose_location_bias.py` (wrapping `diagnose_location_bias.py`): a spot check, not part
    of the pipeline. On the cells given with `--cells MU,TES ...` (with `--n_toys`, `--focus`,
    `--closure_mu` and `--output_dir`), it runs a bounded unconditional fit on the construction study's
    own toys (paired seed by seed). Per cell it reports:
    - the mean pull (mu_hat - mu*)/s_F;
    - the TES bias;
    - the fraction of fits with TES on a bound;
    - the C_S run's miss split.

    It also checks Asimov closure (the fit on the Asimov counts returns the truth; lam_fA < 0; s_A is
    not at the edge of its search range). Outputs go to `output/location_bias/` by default.
  - `compare_construction.py`: collects the QR and C_S construction summaries into
    `output/construction_study/construction_comparison.csv`, and draws coverage and interval length vs.
    true mu in `output/plots/construction_comparison/`.
  - `make_core_figures.py`: the core results figures, i.e. the construction study's coverage and
    interval-length boxplots with C_S cutoffs, in `output/figures/construction_C_S/` (`paired/`: LRS
    vs. each FTS focus). It reads only the C_S summary, so it reruns in seconds.
- `scripts/run_qr_size_vs_asymptotic.py` (wrapping `qr_size_vs_asymptotic.py`; config `qr_size_study`):
  QR vs. Asimov-width cutoff estimation as a function of QR training-set size, at the nominal sample
  size. It has three stages:
  - `mc`: high-statistics MC critical values at each true (mu, TES);
  - `qr`: QR trained on log-spaced subsamples of the QR pool, with several replicates per size;
  - `plot`: the relative error of each QR size, and of Wilks / C_S, against the MC values.

  The `mc` stage needs no QR pool, so it can run in parallel with pool generation.
- `scripts/run_iqn_size_vs_asymptotic.py` (wrapping `iqn_size_vs_asymptotic.py`; config `iqn_size_study`):
  the same study with an implicit quantile network (IQN) in place of CatBoost. It uses the same pool
  subsamples and the MC truth from the `mc` stage above. It has three stages:
  - `tune`: hyperparameters selected per (size, statistic) by held-out pinball loss;
  - `fit`: the tuned IQN and its ablation arms (untuned, quantile-Huber loss, held-out early stopping,
    non-crossing head, seed ensemble, one network shared by all statistics) at every (size, replicate);
  - `plot`: errors against MC, compared with CatBoost (default and CV-tuned) and Wilks / C_S, plus a
    paired ablation table and figures.

  Use `--device cuda` with `--n_jobs 1` on a GPU, or `--n_jobs N` on CPU. Split runs across hosts with
  `--sizes` / `--part`.

Superseded runs (every earlier `*_archive_*` output and plot directory) are kept under
`output/archive/`, with their original relative paths.

Anything that fans out over loky workers with a per-worker model cache is launched through its
`run_*.py` wrapper, never as `__main__` (see `scripts/quantile_regression/run_construction_study.py`).

**Model settings since 2026-10-14** (earlier results: `output/archive/*_archive_20261014_tes_bounds/` and
`*_archive_20261008_pre_unconstrained_asimov/`; see the MANIFESTs there).
- **Constraints:** `config_fit_histogram.yml` sets `ConstrainNuisances: false`, so there are no
  Gaussian(0, 1) penalties on the NormPlusShape nuisances.
- **JES** is not fitted: unconstrained, its std is about 1.5 pulls. It is held at nominal in both the
  toys and the fit, and dropped from `ParametersToFit`.
- **TES** is the only shape nuisance, with std 0.29 at nominal.
- **Profile bounds:** `construction_study.scan_bounds` sets TES in [-2, 2]. Every scan, unconditional
  fit and Asimov profile uses these bounds, in the construction, QR-training and QR-size studies
  (`toy_study.load_scan_bounds`).
- **True TES:** {-0.9, 0, 0.9} in the construction and QR-size grids. The QR training prior
  is TES ~ U[-2, 2], so the QR feature TES_hat(mu) stays inside its training domain.
- **Per-toy check:** every toy is checked for a parameter that is varied but frozen, or a true value
  outside its bounds, and the scripts warn when a true value lies on a bound
  (`toy_study.check_toy_fit_consistency`).
- **NSBI:** the NSBI fit config is unchanged.

Why the true values stay inside the bounds and off the template nodes: until 2026-10-13, true TES was
+-1 with bounds [-1, 1]. TES_hat was then clamped in about half of the toys, which shifted mu_hat by
0.2-0.3 s.e. and narrowed the Asimov width on one side. The LRS hid this, since its acceptance region
is symmetric. The gFTS, effectively one-sided far from its focus, lost or gained up to about 19 pp of
coverage. With bounds [-2, 2] one cell still fell short (mu* = 1.5, TES* = -1: gFTS 0.632), but it
covered 0.681 at TES* = -0.9. The template interpolation is not smooth at the |TES| = 1 node. Details
and data: `output/archive/MANIFEST_20261014.md`.

### Differences from gaussian_mixture_spike_slab

Same pipeline shape and the same 17 statistics (LRS + 16 FTS focus configs); these differ:

- **QR models**: one CatBoost `MultiQuantile` model per statistic here; one single-quantile model
  per (statistic, level) there, after it found the shared splits under-fit the 1-sigma quantile.
- **Nuisance bounds**: TES in [-2, 2] (`construction_study.scan_bounds`), applied in QR training as well
  as in the construction study, as the spike-slab example also does.
- **Scan grids**: QR is trained on a 121-point scan of [-1, 5] (spacing 0.05; the statistic is taken at
  the scan point nearest the true mu) and the construction uses 301 points. The spike-slab
  example uses 201 for both.
- **QR features**: (mu, TES) only; JES is profiled but neither varied in training nor a feature.
- **Options only there**: `--model nsbi` and construction sharding.
- **Sample size**: fixed at the nominal size (x1) here. The sample-size scaling study was retired on
  2026-10-14, and its partial rerun is archived. The QR-size study (`qr_size_vs_asymptotic.py`)
  compares QR with C_S at that size.
