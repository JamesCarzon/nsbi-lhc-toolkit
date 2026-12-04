# FAIR Universe H→ττ: all nuisances varied and estimated

This example uses the same binned (histogram) model and datasets as
[../FAIR_universe_Higgs_tautau](../FAIR_universe_Higgs_tautau). `saved_datasets` is a symlink to that
example's, so run its data-loading steps first.

Here every nuisance parameter is treated alike:

- it is drawn away from nominal in the toys, over a box of true values;
- it is profiled in every fit, within bounds that strictly contain the box;
- it has no Gaussian constraint (`ConstrainNuisances: false`).

The nuisances are μ_ttbar, μ_ztautau, TES and JES. In the original example, JES is held at nominal in both the toys and the fit. That example's earlier true TES grid {−1, 0, 1} sat on its fit bounds, which biased μ̂; see its README and `output/archive/MANIFEST_20261014.md` there.

## Configuration

`config.pipeline.yaml`, under `construction_study`:

- `nuisances`: for each nuisance, its `truth` range (where the toys are thrown) and its profile `bounds`. These apply to every fit and to the Asimov profile of C_S. At startup, each script checks that this block lists exactly the fitted nuisances, that none of them is frozen, and that every true value lies strictly inside its bounds (`common.check_toy_fit_consistency`).
- `grid.mu_htautau` × `grid.design`: the true points. The design (`common.nuisance_design`) contains:
  - the box centre;
  - each nuisance alone at either end of its range;
  - `n_random` Latin-hypercube points.

  With the defaults that is 13 nuisance points, and `grid.mu_htautau` is 0, 0.5, ..., 2.
- `test_statistics`: the LRS and the same 16 FTS foci as the original example.

## Scripts (run from this directory)

| Step | Command | Output |
|---|---|---|
| 1. Asymptotic construction study | `python scripts/run_construction_study.py --approximation asimov wide` | `output/construction_study/*_asymptotic[_asimov].csv`, `output/plots/construction_study_asymptotic*/` |
| 2. Location-bias diagnostics | `python scripts/run_diagnose_location_bias.py` | `output/location_bias/{toys,summary,closure}.csv` |

- **Step 1** builds Wilks intervals for the LRS and C_S / C_A / C_B intervals for the FTS (`--approximation`). It records the misses below and above the truth separately in the summary.
- **Step 2** reuses step 1's toys, which are paired seed by seed. Per toy it runs a bounded unconditional fit, and per cell it reports:
  - the mean pull (μ̂ − μ*)/s_F;
  - the bias of each nuisance;
  - the fraction of fits that end on a bound;
  - the miss split from step 1.

  It also runs an Asimov closure check.

Both scripts resume from their CSVs. `--n_toys` (at most the config's `n_toys`) runs only the
first toys of each point. The seeds are assigned over the config's `n_toys`, so a later run without
it adds the remaining toys to the same CSV.

Quantile-regression critical values are not set up yet. The QR features would be (μ, ν̂(μ)) for all four nuisances, trained over the truth box. That will follow the asymptotic study.

## Notes

- **Fit starting point** (`common.data_driven_start`). μ_ztautau is measured to about 0.001, so a true
  value of 0.8 is about 200 standard errors from the nominal start. From there, MIGRAD stalled in about 2%
  of those toys, with μ̂ ≈ −6. Every toy is therefore first fitted in two stages:
  1. the free norm factors alone;
  2. everything, starting from stage 1's result.

  The result seeds the unconditional fit and every profile-scan point. In the first box (500 toys
  per cell), this raised fit validity to at least 99.8% (from 98.2%) and lowered the pull std to at
  most 1.07 (from up to 2.8). The narrower norm-factor box makes the start less critical, but it is kept.
  The truth is never used as a start.
- **Nuisance box and bounds** (`construction_study.nuisances`). With everything free, the asymptotic
  standard errors at nominal are 0.63 for TES, 1.47 for JES, 0.008 for μ_ttbar and 0.001 for μ_ztautau.

  | Nuisance | Truth range | In s.e. | Fit bounds |
  |---|---|---|---|
  | TES | ±0.8 | ±1.3 | ±2 |
  | JES | ±0.8 | ±0.5 | ±6 |
  | μ_ztautau | [0.998, 1.002] | ±2 | [0, 10] |
  | μ_ttbar | [0.984, 1.016] | ±2 | [0, 10] |

  A first version used [0.8, 1.2] for both norm factors (±200 and ±25 s.e.) and JES bounds of ±2.
  JES-hat then ended on a bound in 5–19% of fits, the TES* = ±1 edge effect of the original example
  but milder (pull about −0.12 at JES* = −0.8). Those diagnostics are in
  `output/archive_box_v1/location_bias/`.

  With the current box (500 toys per cell, μ* ∈ {0.5, 1.5}, 13 design points):
  - no fit ends on a JES bound, and at most 1.4% end on a TES bound;
  - every fit is valid;
  - the mean pulls range from −0.12 to +0.10 (s.e. 0.04), averaging about −0.02;
  - the Asimov closure error is ≤ 0.013, and s_A/s_F is between 0.99 and 1.01.

  The templates stay positive and smooth out to |JES|, |TES| = 8 (yield ratio to nominal between 0.79
  and 1.48).
- Reported intervals are floored at μ = 0. The scan runs over [−1, 5].
