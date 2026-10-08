"""Derive the truncated-Student-t `sigma` (scale) needed to hit a target
*untruncated* standard deviation at a given `df`, for the focus-function
exploration in TODO.txt: fix std at {0.125, 0.25, 0.5, 1.0} and vary df over
{5, 10, 20, Gaussian (df=inf)}.

Uses the closed-form (untruncated) Student-t relation std = scale *
sqrt(df / (df - 2)) (std = scale at df=inf), matching how `sigma` is already
specified in config.pipeline.yaml's existing focus grids (i.e. "std" here
means the underlying un-truncated t's std, not the truncated variance on
[a, b] -- trunct's own analytic variance depends on where the truncation
bounds fall and isn't what's being targeted here).

Run standalone to print the YAML statistics block to paste into
config.pipeline.yaml's `train_quantile_regression`/`construction_study`
test_statistics.statistics lists.
"""
import numpy as np

from nsbi_common_utils.trunct import trunct

# Matches the existing focus-grid window in config.pipeline.yaml.
FOCUS_A, FOCUS_B, FOCUS_MU = -1.0, 5.0, 1.0

STD_GRID = [0.125, 0.25, 0.5, 1.0]
DF_GRID = [5, 10, 20, np.inf]


def solve_scale(std, df):
    if np.isinf(df):
        return std
    return std / np.sqrt(df / (df - 2))


def build_focus_configs():
    """Returns {name: {a, b, df, mu, sigma}} for every (std, df) combo."""
    configs = {}
    for std in STD_GRID:
        for df in DF_GRID:
            scale = solve_scale(std, df)
            df_label = "inf" if np.isinf(df) else str(df)
            name = f"FTS_std{std}_df{df_label}"
            configs[name] = {
                "a": FOCUS_A, "b": FOCUS_B, "df": float(df), "mu": FOCUS_MU, "sigma": float(scale),
            }
    return configs


def _report_truncation_effect(configs):
    """Informational only: the truncated trunct(**cfg).std() (finite df) will
    differ somewhat from the target untruncated std, since [a, b] clips one
    tail more than the other around mu=1 -- expected, not an error (trunct's
    _stats also returns NaN at df=inf, a known limitation, so that combo is
    skipped here)."""
    for name, cfg in configs.items():
        if np.isinf(cfg["df"]):
            continue
        std_target = float(name.split("_std")[1].split("_df")[0])
        std_truncated = trunct(**cfg).std()
        print(f"# {name}: target (untruncated) std={std_target}, "
              f"actual truncated std={std_truncated:.4f}", file=__import__("sys").stderr)


if __name__ == "__main__":
    configs = build_focus_configs()
    _report_truncation_effect(configs)
    # Indentation matches config.pipeline.yaml's existing
    # test_statistics.statistics block (4/6/8/10 spaces) -- paste directly
    # in place of that block.
    print("    statistics:")
    print('      - name: "LRS"')
    print("        focus: null")
    for name, cfg in configs.items():
        print(f'      - name: "{name}"')
        print("        focus:")
        for k in ("a", "b", "df", "mu", "sigma"):
            v = cfg[k]
            v_str = ".inf" if (k == "df" and np.isinf(v)) else v  # PyYAML requires ".inf", not "inf"
            print(f"          {k}: {v_str}")
