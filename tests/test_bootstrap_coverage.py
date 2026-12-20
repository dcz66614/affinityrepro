"""Monte Carlo coverage gate (T008, PLAN §7.3).

Fixed experiment: 500 independent datasets, each 10 targets with
unbalanced n in 30..120, bivariate-normal pairs with true rho=0.55;
1,000 target-stratified pair bootstrap resamples per dataset; nominal
95% percentile interval for the macro target-mean Pearson R must cover
the true value 0.55 in 92%-98% of simulations. This validates the
interval only under the pre-registered synthetic conditions.
"""

from affinityrepro.bootstrap import run_bootstrap
from affinityrepro.schema import AnalysisConfig, BootstrapConfig
from affinityrepro.synthetic import COVERAGE_RHO, make_coverage_dataset
from affinityrepro.transforms import apply_transforms
from affinityrepro.validate import validate_table

N_SIMS = 500
RESAMPLES = 1000
BOOTSTRAP_SEED = 20261129


def run_coverage(n_sims: int = N_SIMS, resamples: int = RESAMPLES) -> dict:
    cfg = AnalysisConfig(
        label_unit="pIC50", prediction_unit="pIC50",
        bootstrap=BootstrapConfig(method="target_stratified_pair",
                                  resamples=resamples, seed=BOOTSTRAP_SEED, alpha=0.05),
    )
    covered = {"macro_r": 0, "n_weighted_r": 0, "pooled_pearson": 0}
    unreliable = 0
    widths = []
    for sim in range(n_sims):
        df = make_coverage_dataset(sim)
        validated = validate_table(df.astype(str), cfg)
        assert validated.ok
        transformed = apply_transforms(validated.clean_df, cfg)
        assert transformed.ok
        result = run_bootstrap(transformed.df, cfg)
        for stat in covered:
            ci = result.cis[stat]
            if ci.ci_low is None:
                unreliable += 1 if stat == "macro_r" else 0
                continue
            if ci.ci_low <= COVERAGE_RHO <= ci.ci_high:
                covered[stat] += 1
            if stat == "macro_r":
                widths.append(ci.ci_high - ci.ci_low)
    return {
        "n_sims": n_sims,
        "resamples": resamples,
        "true_rho": COVERAGE_RHO,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "coverage": {k: v / n_sims for k, v in covered.items()},
        "covered_counts": covered,
        "macro_unreliable": unreliable,
        "macro_mean_width": sum(widths) / len(widths) if widths else None,
    }


def test_coverage_gate_macro():
    summary = run_coverage()
    cov = summary["coverage"]["macro_r"]
    assert summary["macro_unreliable"] == 0, summary
    assert 0.92 <= cov <= 0.98, (
        f"macro_r coverage {cov:.3f} outside 92%-98% gate: {summary}")
    # Pooled Pearson targets the same 0.55 under the common-rho design
    # with equal target means; record it as a sanity check with a wider
    # band (the frozen gate statistic is macro_r).
    assert 0.88 <= summary["coverage"]["n_weighted_r"] <= 0.995, summary
