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
- `scripts/quantile_regression/`: critical values from quantile regression: QR training
  (`launch_qr_shards.sh` / `merge_qr_shards.py` to shard sample generation across hosts), the
  construction study (`run_construction_study.py`), and the focus-grid plots.
- `scripts/asymptotic/`: the same questions answered with asymptotic formulas (Wilks for LRS, the
  eq. 9 plug-in with the exact binned-model Fisher information for FTS,
  `nsbi_common_utils.asymptotics`) instead of QR:
  - `run_sample_size_scaling.py` (wrapping `sample_size_scaling.py`): formula vs. Monte Carlo
    cutoffs as a function of sample size (`sample_size_scaling_study` config block), and
    `plot_qr_vs_formula_error.py` to add the nominal-scale QR to that comparison;
  - `run_construction_study.py` (wrapping `construction_study.py`): the construction study with
    formula cutoffs, paired toy by toy with the QR run (reads the `construction_study` block;
    outputs get an `_asymptotic` suffix). `--approximation product` uses the Gaussian-product
    cutoff C_B (`asymptotics.fts_cutoff_gaussian_product`) instead of the wide-focus C_A
    (`_asymptotic_product` outputs); `--approximation wide product` computes both from one scan per
    toy. `--yield_scale k` scales every histogram yield by k (`_x{k}` outputs; the toys are the QR
    run's, scaled).
  - `compare_construction.py`: collects every QR / C_A / C_B construction summary at every scale into
    `output/construction_study/construction_comparison.csv` and draws coverage and interval length
    vs. true mu (per scale) and vs. scale in `output/plots/construction_comparison/`.
  - `make_core_figures.py`: the core results figures -- the construction study's coverage and
    interval-length boxplots with C_B cutoffs, one directory per sample-size scale, in
    `output/figures/construction_C_B/k{scale}/` (`paired/`: LRS vs. each FTS focus). Reads only the
    C_B construction summaries, so it reruns in seconds.

Superseded runs (every earlier `*_archive_*` output and plot directory) are kept under
`output/archive/`, with their original relative paths.

Anything that fans out over loky workers with a per-worker model cache is launched through its
`run_*.py` wrapper, never as `__main__` (see `scripts/quantile_regression/run_construction_study.py`).

### Differences from gaussian_mixture_spike_slab

Same pipeline shape and the same 17 statistics (LRS + 16 FTS focus configs); these differ:

- **QR models**: one CatBoost `MultiQuantile` model per statistic here; one single-quantile model
  per (statistic, level) there, after it found the shared splits under-fit the 1-sigma quantile.
- **Nuisance bounds**: `SCAN_BOUNDS` (TES, JES in [-1, 1]) are applied in the construction study
  but *not* in QR training, so the QR is trained on unbounded fits and applied to bounded ones.
  The spike-slab example bounds both. Aligning them needs a QR retrain.
- **Scan grids**: QR is trained on a 76-point scan of [-1, 5] (the statistic is taken at the scan
  point nearest the true mu, up to 0.04 away) and the construction uses 301 points. The spike-slab
  example uses 201 for both.
- **QR features**: (mu, TES) only; JES is profiled but neither varied in training nor a feature.
- **Options only there**: `--model nsbi`, `--yield_scale` for QR training and the QR construction
  study (here only the asymptotic construction study has it), and construction sharding.
- **Sample-size study**: here, relative scales 1.0-0.1 comparing MC against C_A only, with a
  separate QR comparison (not rerun since its fixes). The spike-slab example has the full cutoff
  comparison (C_A and C_B vs. MC and QR, yield scales 1/16-8, realised coverage, analysis in
  `nsbi_common_utils.cutoff_comparison`), which this example can adopt with its own toy table.
