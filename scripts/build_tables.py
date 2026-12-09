from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
ECON_PRIMARY = ["dfm", "dfm_k1", "bridge", "midas", "midas_diffusion"]
ML_PRIMARY = ["random_forest", "xgboost", "lstm"]
TSFM_BASES = ["chronos", "lagllama", "chronos2", "timesfm"]
TSFM_STRATEGIES = {
    "chronos": ["aggregate_q", "masked_blocks"],
    "lagllama": ["aggregate_q", "masked_blocks"],
    "chronos2": ["aggregate_q", "masked_blocks", "covariates"],
    "timesfm": ["aggregate_q", "masked_blocks", "covariates"],
}
TSFM_PRIMARY = [f"{b}:{s}" for b in TSFM_BASES for s in TSFM_STRATEGIES[b]]
COMBO_PRIMARY = ["combo:mean", "combo:median", "combo:invmse", "combo:best"]
HYBRID_PRIMARY = [
    "hybrid_dfm:chronos",
    "hybrid_dfm:lagllama",
    "hybrid_dfm:chronos2",
    "hybrid_dfm:timesfm",
    "hybrid_dfm:ar",
]
PRIMARY_ALL = ECON_PRIMARY + ML_PRIMARY + TSFM_PRIMARY + COMBO_PRIMARY
DISPLAY_NAME = {
    "mean": "Historical mean",
    "ar1": "AR(1)",
    "ridge_bridge": "Ridge bridge",
    "pooled_bridge": "Pooled bridge",
    "ar:masked_blocks": "AR-completed bridge",
    "histmean:masked_blocks": "Mean-imputed bridge",
    "last:masked_blocks": "Last-value-completed bridge",
    "dfm": "DFM",
    "dfm_k1": "DFM (1 factor)",
    "bridge": "Partial-quarter bridge",
    "midas": "MIDAS",
    "midas_diffusion": "MIDAS (diffusion index)",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "combo:mean": "Combination (mean)",
    "combo:median": "Combination (median)",
    "combo:invmse": "Combination (inverse-MSE)",
    "combo:best": "Combination (best past model)",
    "hybrid_dfm:chronos": "DFM + Chronos-Bolt fill",
    "hybrid_dfm:lagllama": "DFM + Lag-Llama fill",
    "hybrid_dfm:chronos2": "DFM + Chronos-2 fill",
    "hybrid_dfm:timesfm": "DFM + TimesFM fill",
    "hybrid_dfm:ar": "DFM + AR fill (control)",
    "switch:bridge": "Switch (Bridge)",
    "switch:midas": "Switch (MIDAS)",
}
TSFM_DISPLAY = {
    "chronos": "Chronos-Bolt",
    "lagllama": "Lag-Llama",
    "chronos2": "Chronos-2",
    "timesfm": "TimesFM 2.5",
}
STRAT_DISPLAY = {
    "aggregate_q": "univariate",
    "masked_blocks": "completes bridge",
    "covariates": "covariates",
}
for _b in TSFM_BASES:
    for _s in TSFM_STRATEGIES[_b]:
        DISPLAY_NAME[f"{_b}:{_s}"] = f"{TSFM_DISPLAY[_b]} ({STRAT_DISPLAY[_s]})"
_LORA_DESIGN = {"ft": "GDP history", "panel": "indicator panel"}
_LORA_RE = __import__("re").compile(
    "^([a-z0-9]+):lora_(\\w+?)_steps(\\d+)_lr([\\d.eE+-]+)$"
)


def disp(model: str) -> str:
    if model in DISPLAY_NAME:
        return esc(DISPLAY_NAME[model])
    m = _LORA_RE.match(model)
    if m:
        base, design, steps, lr = m.groups()
        base_name = TSFM_DISPLAY.get(base, base)
        design_name = _LORA_DESIGN.get(design, design)
        return esc(f"{base_name} LoRA ({design_name}, {steps} steps, lr={lr})")
    return esc(model)


def disp_switch(model: str) -> str:
    if model in ("switch:bridge", "switch:midas"):
        return disp(model)
    return disp(model[len("switch:") :])


def esc(s: str) -> str:
    return str(s).replace("_", "\\_")


def _ncols(align: str) -> int:
    stripped = []
    depth = 0
    for ch in align:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth == 0:
            stripped.append(ch)
    return len([c for c in stripped if c in "lcrpmb"])


def booktabs(
    rows: list[list[str]],
    header: list[str],
    align: str,
    caption: str,
    label: str,
    notes: str = "",
    small: bool = True,
    long: bool = False,
    fontsize: str = "",
) -> str:
    size = fontsize or ("\\small" if small else "")
    if not long:
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            size,
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\begin{adjustbox}{max width=\\linewidth}",
            f"\\begin{{tabular}}{{{align}}}",
            "\\toprule",
            " & ".join(header) + " \\\\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
        if notes:
            lines.append("\\vspace{2pt}")
            lines.append(f"{{\\footnotesize\\textit{{Note:}} {notes}\\par}}")
        lines.append("\\end{table}")
        return "\n".join(lines) + "\n"
    n = _ncols(align)
    header_row = " & ".join(header) + " \\\\"
    lines = [
        "\\begin{center}",
        size,
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\begin{{longtable}}{{{align}}}",
        f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
        "\\toprule",
        header_row,
        "\\midrule",
        "\\endfirsthead",
        f"\\multicolumn{{{n}}}{{l}}{{\\textit{{(continued)}}}}\\\\",
        "\\toprule",
        header_row,
        "\\midrule",
        "\\endhead",
        "\\midrule",
        f"\\multicolumn{{{n}}}{{r}}{{\\textit{{continued on next page}}}}\\\\",
        "\\endfoot",
        "\\bottomrule",
        "\\endlastfoot",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.append("\\end{longtable}")
    if notes:
        lines.append(f"{{\\footnotesize\\textit{{Note:}} {notes}\\par}}")
    lines.append("\\end{center}")
    return "\n".join(lines) + "\n"


def write(name: str, content: str) -> None:
    (TABLES_DIR / f"{name}.tex").write_text(content)


def f3(x) -> str:
    return f"{float(x):.3f}"


def fp(x) -> str:
    return "$<$0.001" if float(x) < 0.0005 else f"{float(x):.3f}"


def table_headline_cross_country() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results_oecd" / "pooled_tests.csv")
    cell = t[(t["family"] == "O1_scarcity_calm") & (t["against"] == "bridge")].copy()
    cell = cell.sort_values("rel_mse_model")
    rows = []
    for r in cell.itertuples():
        rows.append(
            [
                disp(r.model),
                f3(r.rel_mse_model / r.rel_mse_against),
                f3(r.rel_mse_model),
                f"{r.dm_stat:+.2f}",
                fp(r.p_holm),
                {
                    "model better": "yes",
                    "not significant": "no",
                    "model worse": "worse",
                }[r.finding],
            ]
        )
    write(
        "main_headline_cross_country",
        booktabs(
            rows,
            [
                "TSFM (5-year window)",
                "MSE / PQ bridge",
                "MSE / DFM",
                "$Z$",
                "$p$ (Holm)",
                "Beats PQ bridge?",
            ],
            "lrrrrc",
            "Zero-shot TSFMs against the partial-quarter (PQ) bridge estimated on the same 5-year window, calm quarters, pooled across 19 OECD countries. Squared errors are scaled by each country's expanding-window DFM MSE before pooling; ``MSE / DFM'' is the TSFM's pooled scaled MSE and ``MSE / PQ bridge'' its ratio to the bridge's on the same scale. $Z$ is the pooled, quarter-clustered Diebold--Mariano statistic (negative favors the TSFM); $p$ is Holm-adjusted within family O1 (20 tests: these 10 against the bridge and the same 10 against the DFM estimated on the five-year window).",
            "tab:headline_cross_country",
            notes="Source: \\texttt{results\\_oecd/pooled\\_tests.csv}, family \\texttt{O1\\_scarcity\\_calm}.",
        ),
    )
    return cell


def table_us_benchmark() -> pd.DataFrame:
    e = pd.read_csv(ROOT / "results" / "eval" / "error_table.csv")
    e = e[e["block"] == "all"]
    wide = e.pivot_table(index="model", columns="episode", values="rmse")
    dfm_full = float(wide.loc["dfm", "full"])
    order = ECON_PRIMARY + ML_PRIMARY + TSFM_PRIMARY + COMBO_PRIMARY
    rows = []
    for m in order:
        if m not in wide.index:
            continue
        r = wide.loc[m]
        rows.append(
            [
                disp(m),
                f3(r["full"]),
                f3(r["full"] / dfm_full),
                f3(r["normal"]),
                f3(r["gfc"]),
                f3(r["covid"]),
            ]
        )
    write(
        "main_us_benchmark",
        booktabs(
            rows,
            [
                "Model",
                "RMSE (full)",
                "Rel.\\ DFM",
                "RMSE (calm)",
                "RMSE (GFC)",
                "RMSE (COVID)",
            ],
            "p{3.3cm}rrrrr",
            "RMSE (pp, annualised) of the primary specification of every model family, expanding window, United States, 2005Q1--2024Q4 (1,040 weekly nowcasts). ``Calm'' excludes 2008Q3--2009Q4 and 2020Q1--2021Q2.",
            "tab:us_benchmark",
            notes="Source: \\texttt{results/eval/error\\_table.csv}. The full LoRA fine-tuning grid appears within the Model Confidence Set and Diebold--Mariano tables in the online supplement (Tables S1--S2); ML seed replicates are in Table~S10.",
            fontsize="\\scriptsize",
        ),
    )
    return e


def table_ablation() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "tables" / "T5_ragged_edge_ablation.csv")
    full = t[t["episode"] == "full"].set_index("model")
    order = [m for m in PRIMARY_ALL if m not in COMBO_PRIMARY and m in full.index]
    rows = []
    for m in order:
        r = full.loc[m]
        rows.append(
            [
                disp(m),
                f3(r["rmse_real_time"]),
                f"{r['revisions_pct']:+.1f}",
                f"{r['ragged_edge_pct']:+.1f}",
            ]
        )
    write(
        "main_ablation",
        booktabs(
            rows,
            ["Model", "RMSE (real time)", "Revisions (\\%)", "Ragged edge (\\%)"],
            "p{3.3cm}rrr",
            "Decomposition of the ex-post balanced-panel counterfactual, full sample. ``Revisions'' is the RMSE change from real-time to final vintage values on the real-time publication pattern; ``ragged edge'' is the further change from completing the quarter. Positive is an improvement (lower RMSE) from removing that source of real-time friction; univariate TSFMs read no indicator panel and decompose to exactly zero by construction.",
            "tab:ablation",
            notes="Source: \\texttt{results/tables/T5\\_ragged\\_edge\\_ablation.csv}, episode \\texttt{full}.",
            fontsize="\\scriptsize",
        ),
    )
    return t


def table_component() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "eval" / "component_tests.csv")
    t = t.sort_values("relative_mse")
    rows = []
    for r in t.itertuples():
        rows.append(
            [
                TSFM_DISPLAY[r.model],
                f3(r.relative_mse),
                f"{r.dm_stat:+.2f}",
                fp(r.p_holm),
                {
                    "model better": "yes",
                    "not significant": "no",
                    "model worse": "worse",
                }[r.finding],
            ]
        )
    write(
        "main_component",
        booktabs(
            rows,
            ["Model", "Rel.\\ MSE vs.\\ AR($p$)", "$Z$", "$p$ (Holm)", "Beats AR?"],
            "lrrrc",
            "Each zero-shot TSFM against an AR($p$) benchmark ($p \\le 12$, BIC), forecasting exactly the indicator-months that the \\texttt{masked\\_blocks} strategy fills, scored against each indicator's first release. Pooled scale-free loss, quarter-clustered Diebold--Mariano, Holm-adjusted over the four TSFMs.",
            "tab:component",
            notes="Source: \\texttt{results/eval/component\\_tests.csv}.",
        ),
    )
    return t


def table_hybrid() -> pd.DataFrame:
    e = pd.read_csv(ROOT / "results" / "eval" / "error_table.csv")
    e = e[e["block"] == "all"]
    wide = e.pivot_table(index="model", columns="episode", values="rmse")
    rows = []
    for m in ["dfm"] + HYBRID_PRIMARY:
        r = wide.loc[m]
        rows.append(
            [disp(m), f3(r["full"]), f3(r["normal"]), f3(r["gfc"]), f3(r["covid"])]
        )
    write(
        "main_hybrid",
        booktabs(
            rows,
            ["Model", "RMSE (full)", "RMSE (calm)", "RMSE (GFC)", "RMSE (COVID)"],
            "p{3.3cm}rrrr",
            "The benchmark DFM re-estimated on a panel whose current-quarter gaps are filled with each TSFM's own forecasts of them (Experiment 4); the AR-filled row is the control. None of the four differences from the DFM is significant (Table~S3, families F--G).",
            "tab:hybrid",
        ),
    )
    return e


def table_intl() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "tables" / "T4_international.csv")
    t = t[t["block"] == "all"]
    full = t[t["episode"] == "full"].set_index("model")
    normal = (
        t[t["episode"] == "normal"].set_index("model")
        if (t["episode"] == "normal").any()
        else None
    )
    order = [m for m in full.sort_values("rmse").index]
    rows = []
    for m in order:
        r = full.loc[m]
        calm = (
            f3(normal.loc[m, "rmse"])
            if normal is not None and m in normal.index
            else "--"
        )
        rows.append([disp(m), f3(r["rmse"]), f3(r["rmse_rel_benchmark"]), calm])
    write(
        "main_intl_euro",
        booktabs(
            rows,
            ["Model", "RMSE (full)", "Rel.\\ DFM", "RMSE (calm)"],
            "lrrr",
            "Euro-area real-time robustness check on genuine ALFRED vintages of the euro-area 19 panel, 2018Q4--2024Q4 (325 weekly nowcasts; sample dominated by COVID).",
            "tab:intl_euro",
            notes="Source: \\texttt{results/tables/T4\\_international.csv}.",
        ),
    )
    return t


def table_density() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / "eval" / "density.csv")
    d = d[(d["episode"] == "full") & (d["source"] == "empirical")].set_index("model")
    order = [m for m in PRIMARY_ALL if m in d.index]
    d = d.loc[order].sort_values("pinball")
    rows = []
    for m, r in d.iterrows():
        rows.append(
            [disp(m), f3(r["pinball"]), f"{r['coverage80']:.2f}", f3(r["width80"])]
        )
    write(
        "main_density",
        booktabs(
            rows,
            ["Model", "Pinball", "80\\% coverage", "80\\% width (pp)"],
            "lrrr",
            "Predictive-density accuracy, full sample, common set of nowcasts. Intervals from each model's own past errors at the same horizon (``empirical''); pinball loss over the 10/50/90\\% quantiles, lower is better; nominal coverage is 0.80.",
            "tab:density",
            notes="Source: \\texttt{results/eval/density.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return d


def table_dose_response() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "tables" / "F5_data_cross_country_scarcity.csv")
    rows = []
    for strategy in ["completing the bridge", "alone"]:
        for regime, label in [("w20", "5-year window"), ("expanding", "full history")]:
            cell = t[(t["strategy"] == strategy) & (t["regime"] == regime)]
            wins = int((cell["median_ratio"] < 1).sum())
            rows.append(
                [
                    strategy,
                    label,
                    f3(cell["median_ratio"].median()),
                    f"{wins}/{len(cell)}",
                ]
            )
    write(
        "main_dose_response",
        booktabs(
            rows,
            [
                "TSFM strategy",
                "Training regime",
                "Median RMSE ratio to bridge",
                "Countries $<1$",
            ],
            "llrc",
            "Median across the four TSFMs of the median-country RMSE ratio to the bridge, calm quarters (data behind Figure~\\ref{fig:cross_country_scarcity}).",
            "tab:dose_response",
            small=True,
        ),
    )
    return t


def table_us_windows() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "tables" / "T7_data_scarcity.csv").set_index(
        "model"
    )
    t = t.sort_values("normal_20q")
    rows = [
        [
            disp(m),
            f3(r.normal_20q),
            f3(r.normal_40q),
            f3(r.normal_expanding),
            f3(r.full_20q),
            f3(r.full_expanding),
        ]
        for m, r in t.iterrows()
    ]
    write(
        "main_us_windows",
        booktabs(
            rows,
            [
                "Model",
                "Calm, 5 yr",
                "Calm, 10 yr",
                "Calm, expanding",
                "Full, 5 yr",
                "Full, expanding",
            ],
            "lrrrrr",
            "United States, RMSE by estimation window: every estimated model is re-estimated on the last 20 or 40 quarters, or on the expanding window from 1990; the TSFMs receive the same data as context. Sorted by calm-quarter RMSE with the five-year window. None of the 80 pre-specified TSFM comparisons with the bridge or the DFM at either window favors a TSFM after Holm correction (Table~S3).",
            "tab:us_windows",
            notes="Source: \\texttt{results/tables/T7\\_data\\_scarcity.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


PHASE2_DIR = ROOT / "results_oecd" / "phase2"
PHASE2_FAMILY = {
    "P1_strong_benchmarks": "P1",
    "P1u_univariate": "P1u",
    "P2_attribution": "P2",
    "P2x_attribution_long": "P2x",
    "P4_dfm_short": "P4",
}
STRATEGY_OF = {"masked_blocks": "completing the bridge", "aggregate_q": "alone"}


def _strategy(model: str) -> str:
    variant = model.split(":")[-1]
    if variant in STRATEGY_OF:
        return f"TSFM {STRATEGY_OF[variant]}"
    return disp(model)


AGAINST_ORDER = [
    "mean",
    "ar1",
    "pooled_bridge",
    "ridge_bridge",
    "ar:masked_blocks",
    "dfm",
]


def table_phase2() -> pd.DataFrame:
    t = pd.read_csv(PHASE2_DIR / "pooled_tests.csv")
    t["strategy"] = t["model"].map(_strategy)
    rows = []
    order = list(PHASE2_FAMILY)
    t["fam_order"] = t["family"].map(order.index)
    t["against_order"] = t["against"].map(AGAINST_ORDER.index)
    t = t.sort_values(["fam_order", "against_order"], kind="stable")
    for (fam, against, strategy), g in t.groupby(
        ["family", "against", "strategy"], sort=False
    ):
        ratio = g["rel_mse_model"] / g["rel_mse_against"]
        rows.append(
            [
                PHASE2_FAMILY[fam],
                "5 yr" if g["regime"].iloc[0] == "w20" else "expanding",
                strategy,
                disp(against),
                (
                    f"{ratio.min():.2f}--{ratio.max():.2f}"
                    if len(g) > 1
                    else f3(ratio.iloc[0])
                ),
                f"{(g['finding'] == 'model better').sum()} / {(g['finding'] == 'model worse').sum()} / {len(g)}",
            ]
        )
    write(
        "main_phase2",
        booktabs(
            rows,
            [
                "Fam.",
                "Window",
                "Model",
                "Against",
                "MSE ratio",
                "Better / worse / tests",
            ],
            "lllllc",
            "Phase 2, pre-registered and timestamped: TSFMs against stronger short-sample benchmarks, 19 OECD economies, calm quarters. MSE ratio: the range across the TSFMs of their pooled scaled MSE relative to the comparator's (below one favors the TSFM). Better / worse: pooled quarter-clustered Diebold--Mariano tests significant at 10\\% after Holm correction within family. Every test is listed in Table~S5.",
            "tab:phase2",
            notes="Source: \\texttt{results\\_oecd/phase2/pooled\\_tests.csv}. Numerical failures replaced by the registered rule before testing.",
            fontsize="\\footnotesize",
        ),
    )
    return t


def table_dose_tests() -> pd.DataFrame:
    tests = pd.read_csv(PHASE2_DIR / "dose_response_tests.csv")
    table = pd.read_csv(PHASE2_DIR / "dose_response_table.csv")
    label = {"completed": "completing the bridge", "univariate": "alone"}
    boot = pd.read_csv(ROOT / "results_oecd" / "posthoc" / "dose_bootstrap.csv")
    boot = boot.set_index(["comparator", "strategy"])
    rows = []
    for r in tests.itertuples():
        med = table[(table.comparator == r.comparator) & (table.strategy == r.strategy)]
        med = med.sort_values("rank")
        rows.append(
            [
                disp(r.comparator),
                f"TSFM {label[r.strategy]}",
                *[f3(v) for v in med["median"]],
                f"{r.countries_positive}/{r.n_countries}",
                fp(r.p_holm),
                fp(boot.loc[(r.comparator, r.strategy), "share_nonpositive"]),
            ]
        )
    write(
        "appendix_dose",
        booktabs(
            rows,
            [
                "Against",
                "Model",
                "3 yr",
                "5 yr",
                "10 yr",
                "15 yr",
                "Exp.",
                "Slope $>0$",
                "$p$ (Holm)",
                "$p_B$",
            ],
            "llrrrrrcrr",
            "Phase 2, dose response (family P3): cross-country median of the calm-quarter RMSE ratio of the TSFMs to a comparator estimated on the same window, by window; countries whose log ratio rises with the window; one-sided Wilcoxon signed-rank test that the slopes are positive. $p_B$ (post hoc): share of quarter-block bootstrap replications, resampled jointly across countries, with a non-positive median slope.",
            "tab:dose_tests",
            notes="Source: \\texttt{results\\_oecd/phase2/dose\\_response\\_tests.csv} and \\texttt{results\\_oecd/posthoc/dose\\_bootstrap.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return tests


def table_us_mean() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results_phase2_us" / "us_against_mean.csv")
    calm = t[t["episode"] == "calm"]
    order = [
        "mean",
        "ar1",
        "midas",
        "bridge",
        "ar:masked_blocks",
        "dfm",
        "ridge_bridge",
        "chronos:masked_blocks",
        "chronos2:masked_blocks",
        "lagllama:masked_blocks",
        "timesfm:masked_blocks",
        "chronos:aggregate_q",
        "chronos2:aggregate_q",
        "lagllama:aggregate_q",
        "timesfm:aggregate_q",
    ]
    rows = []
    for m in order:
        cells = [disp(m)]
        for regime in ("expanding", "w40", "w20"):
            r = calm[(calm.model == m) & (calm.regime == regime)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            if m == "mean":
                cells.append(f"{r.rmse:.3f}")
                continue
            star = "$^{*}$" if r.p_vs_mean < 0.1 else ""
            cells.append(f"{r.ratio_to_mean:.3f}{star}")
        rows.append(cells)
    write(
        "appendix_us_mean",
        booktabs(
            rows,
            ["Model", "Expanding", "10-year window", "5-year window"],
            "lrrr",
            "United States, calm quarters: RMSE of the historical mean (first row) and every other model's RMSE relative to it, on common nowcasts. $^{*}$: quarter-clustered Diebold--Mariano test against the mean significant at 10\\% (individually; no model is significantly more accurate than the mean). Descriptive, not pre-registered.",
            "tab:us_mean",
            notes="Source: \\texttt{results\\_phase2\\_us/us\\_against\\_mean.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


def appendix_phase2_tests() -> None:
    t = pd.read_csv(PHASE2_DIR / "pooled_tests.csv")
    t["fam_order"] = t["family"].map(list(PHASE2_FAMILY).index)
    rows = [
        [
            PHASE2_FAMILY[r.family],
            disp(r.model),
            disp(r.against),
            "5 yr" if r.regime == "w20" else "exp.",
            f3(r.rel_mse_model),
            f3(r.rel_mse_against),
            f"{r.dm_stat:+.2f}",
            fp(r.p_holm),
            FINDING_SHORT.get(r.finding, r.finding),
        ]
        for r in t.sort_values(["fam_order", "against", "p_holm"]).itertuples()
    ]
    write(
        "appendix_phase2_tests",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "Win.",
                "MSE$_1$",
                "MSE$_2$",
                "$Z$",
                "$p$ (Holm)",
                "Finding",
            ],
            "lp{2.0cm}p{1.5cm}lrrrrl",
            "Every Phase-2 pre-registered pooled test, 19 OECD economies, calm quarters, quarter-clustered Diebold--Mariano, Holm within family. MSE is pooled after scaling each country's squared errors by its expanding-window DFM MSE.",
            "tab:phase2_full",
            notes="Source: \\texttt{results\\_oecd/phase2/pooled\\_tests.csv}.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )


def _lagllama_note(t: pd.DataFrame) -> str:
    cell = t[(t["regime"] == "w20") & t["model"].str.startswith("lagllama:")]
    if len(cell) != 2 or round(cell["ratio_to_mean"], 3).nunique() != 1:
        return ""
    a, b = sorted(cell["rmse"])
    return f"The two Lag-Llama rows are different sets of nowcasts whose five-year RMSEs coincide to three decimals ({a:.5f} and {b:.5f}). "


def table_after_release() -> pd.DataFrame:
    t = pd.read_csv(PHASE2_DIR / "after_release.csv")
    t = t[t["regime"].isin(["w20", "expanding"]) & (t["n"] > 0)]
    rows = []
    for model, g in t.groupby("model", sort=False):
        cells = [disp(model), g["after"].iloc[0], str(int(g["n_quarters"].iloc[0]))]
        for regime in ("w20", "expanding"):
            r = g[g["regime"] == regime].iloc[0]
            cells += [f3(r.ratio_to_mean), f3(r.ratio_to_bridge)]
        rows.append(cells)
    write(
        "appendix_after_release",
        booktabs(
            rows,
            [
                "Model",
                "Weights uploaded",
                "Quarters",
                "5 yr / mean",
                "5 yr / bridge",
                "Exp. / mean",
                "Exp. / bridge",
            ],
            "llrrrrr",
            "Calm target quarters that start after each checkpoint's upload (pre-registration \\S 7), pooled over the 19 economies: RMSE of the TSFM relative to the historical mean and to the bridge estimated on the same window. Descriptive; Chronos-2 has no such quarter in the sample.",
            "tab:after_release",
            notes=_lagllama_note(t)
            + "Source: \\texttt{results\\_oecd/phase2/after\\_release.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


def appendix_hyperparams() -> None:
    us = yaml.safe_load((ROOT / "configs" / "experiment_us.yaml").read_text())
    rows = [
        ["Bridge", "min.\\ obs.", str(us["models"]["econ"]["bridge"]["min_obs"])],
        [
            "MIDAS",
            "lags / min.\\ obs.\\ / pooling",
            f"{us['models']['econ']['midas']['n_lags']} / {us['models']['econ']['midas']['min_obs']} / {esc(us['models']['econ']['midas']['pool'])}",
        ],
        [
            "DFM (US)",
            "$k$ factors / order / max.\\ iter.",
            f"{us['models']['econ']['dfm']['k_factors']} / {us['models']['econ']['dfm']['factor_order']} / {us['models']['econ']['dfm']['maxiter']}",
        ],
        [
            "Random forest",
            "trees / max.\\ depth",
            f"{us['models']['ml']['random_forest']['n_estimators']} / {us['models']['ml']['random_forest']['max_depth']}",
        ],
        [
            "XGBoost",
            "trees / depth / lr",
            f"{us['models']['ml']['xgboost']['n_estimators']} / {us['models']['ml']['xgboost']['max_depth']} / {us['models']['ml']['xgboost']['learning_rate']}",
        ],
        [
            "LSTM",
            "hidden / layers / epochs",
            f"{us['models']['ml']['lstm']['hidden']} / {us['models']['ml']['lstm']['layers']} / {us['models']['ml']['lstm']['epochs']}",
        ],
        [
            "LoRA fine-tuning",
            "budget (steps)",
            ", ".join((str(x) for x in us["finetune_budget_steps"])),
        ],
        [
            "LoRA fine-tuning",
            "learning rates",
            ", ".join((str(x) for x in us["finetune_learning_rates"])),
        ],
        ["ML seeds", "additional seeds", ", ".join((str(x) for x in us["ml_seeds"]))],
        [
            "Refit cadence",
            "econometric / ML / LoRA refits",
            f"each date / each date / {us['refit_every_quarters']['tsfm_ft']} quarters",
        ],
        [
            "Nowcast calendar",
            "weeks before release",
            str(us["nowcast"]["weeks_before_release"]),
        ],
        ["Diebold--Mariano", "HAC lags", str(us["evaluation"]["dm_hac_lags"])],
        ["Model Confidence Set", "$\\alpha$", str(us["evaluation"]["mcs_alpha"])],
        [
            "Pre-specified tests",
            "$\\alpha$ (Holm)",
            str(us["evaluation"]["prespecified_tests"]["alpha"]),
        ],
        [
            "Sahm switching rule",
            "threshold (pp)",
            str(us["switching"]["sahm_threshold"]),
        ],
        [
            "AR benchmark (Exp.\\ 2)",
            "max.\\ lags",
            str(us["component_forecasts"]["ar_max_lags"]),
        ],
        ["Scarcity windows", "quarters", ", ".join((str(x) for x in [20, 40]))],
    ]
    write(
        "appendix_hyperparams",
        booktabs(
            rows,
            ["Component", "Hyperparameter", "Value"],
            "llr",
            "Model and evaluation hyperparameters, United States configuration.",
            "tab:hyperparams",
            notes="Source: \\texttt{configs/experiment\\_us.yaml}.",
            small=True,
        ),
    )


def appendix_data_coverage() -> None:
    cov = pd.read_csv(ROOT / "results" / "m0_data_coverage.csv")
    data = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
    notes = {s["fred_id"]: s.get("note", "") for s in data["series"]}
    rows = []
    for r in cov.sort_values("fred_id").itertuples():
        rows.append(
            [
                esc(r.fred_id),
                notes.get(r.fred_id, "")
                .replace("_", " ")
                .replace("/", "/\\allowbreak "),
                str(r.n_vintages),
                str(r.start)[:10],
                str(r.end)[:10],
            ]
        )
    write(
        "appendix_coverage",
        booktabs(
            rows,
            [
                "FRED/ALFRED ID",
                "Description",
                "\\# vintages",
                "First vintage",
                "Last vintage",
            ],
            "lp{3.4cm}rll",
            "Monthly indicator panel, United States (\\texttt{configs/data.yaml}).",
            "tab:coverage",
            notes="Source: \\texttt{results/m0\\_data\\_coverage.csv}.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )


def appendix_oecd_countries() -> None:
    sel = pd.read_csv(ROOT / "results_oecd" / "country_selection.csv")
    included = sel[sel["included"]].sort_values("country")
    dfm_specs = {}
    for f in sorted((ROOT / "configs" / "oecd").glob("experiment_*.yaml")):
        if f.stem.endswith("_w20"):
            continue
        cc = f.stem.replace("experiment_", "")
        cfg = yaml.safe_load(f.read_text())
        dfm = cfg["models"]["econ"]["dfm"]
        dfm_specs[cc] = f"{dfm['k_factors']}/{dfm['factor_order']}"
    sample = pd.read_csv(POSTHOC_DIR / "sample_by_country.csv").set_index("country")
    quarters = sample[["first_quarter", "last_quarter"]].drop_duplicates()
    assert len(quarters) == 1 and sample["target_quarters"].nunique() == 1
    span = f"{quarters.iloc[0, 0]} to {quarters.iloc[0, 1]}: {int(sample['target_quarters'].iloc[0])} target quarters, of which {int(sample['calm_quarters'].iloc[0])} are calm"
    rows = []
    for r in included.itertuples():
        rows.append(
            [
                r.country,
                dfm_specs.get(r.country, "--"),
                str(int(sample.loc[r.country, "nowcasts"])),
                r.series.replace(" ", ", "),
            ]
        )
    write(
        "appendix_oecd_countries",
        booktabs(
            rows,
            ["ISO3", "DFM ($k$/order)", "Nowcasts", "Monthly indicators"],
            "llrp{6cm}",
            f"The 19 included OECD countries, their BIC-selected DFM specification (own pre-evaluation sample), number of monthly nowcasts and monthly indicator panel. Every country is evaluated on {span}; the target is annualized quarter-on-quarter growth of GDP volume, $400\\,\\Delta\\log$, scored against the second appearance in the OECD database ({int(sample['nowcasts'].sum()):,} nowcasts in all).",
            "tab:oecd_countries",
            notes="Excluded (37 candidates, rule in \\S3): "
            + ", ".join(sorted(sel.loc[~sel["included"], "country"]))
            + " -- quarterly GDP volume below 95\\% of editions, or fewer than four core monthly indicators at that threshold.",
            small=True,
            long=True,
        ),
    )


def appendix_mcs_dm() -> None:
    mcs = pd.read_csv(ROOT / "results" / "eval" / "mcs.csv")
    allb = mcs[mcs["block"] == "all"].sort_values("avg_loss")
    survive = int(allb["in_mcs"].sum())
    rows = [
        [
            disp_switch(r.model) if r.model.startswith("switch:") else disp(r.model),
            f3(r.avg_loss),
            f"{r.mcs_pvalue:.4f}",
            "yes" if r.in_mcs else "no",
        ]
        for r in allb.itertuples()
    ]
    write(
        "appendix_mcs",
        booktabs(
            rows,
            ["Model", "Avg.\\ loss", "MCS $p$-value", "In 90\\% MCS?"],
            "p{5.4cm}rrc",
            f"Model Confidence Set, full sample, all {len(allb)} model variants ({survive} survive at $\\alpha=0.10$).",
            "tab:mcs_full",
            notes="Source: \\texttt{results/eval/mcs.csv}.",
            long=True,
        ),
    )
    dm = pd.read_csv(ROOT / "results" / "eval" / "dm_tests.csv")
    dmall = dm[dm["block"] == "all"].sort_values("p_value")
    rows = [
        [
            disp_switch(r.model) if r.model.startswith("switch:") else disp(r.model),
            f"{r.dm_stat:+.2f}",
            fp(r.p_value),
            "yes" if r.p_value < 0.1 else "no",
        ]
        for r in dmall.itertuples()
    ]
    write(
        "appendix_dm",
        booktabs(
            rows,
            ["Model", "$Z$ vs.\\ DFM", "$p$-value", "Sig.\\ at 10\\%?"],
            "p{5.4cm}rrc",
            f"Pairwise Diebold--Mariano against the DFM, full sample, quarter-clustered ($n=80$ quarters), all {len(dmall)} model variants.",
            "tab:dm_full",
            notes="Source: \\texttt{results/eval/dm\\_tests.csv}.",
            long=True,
        ),
    )


FAMILY_NAME = {
    "A_tsfm_vs_ml": "TSFM vs.\\ ML",
    "B_calm_reversal": "Calm-quarter reversal",
    "C_covariates_vs_econ": "Covariates vs.\\ econometric",
    "D_early_tsfm_vs_ml": "Early-horizon TSFM vs.\\ ML",
    "E_completion_vs_bridge": "Completion vs.\\ bridge (exploratory)",
    "F_hybrid_vs_dfm": "Hybrid DFM vs.\\ DFM",
    "G_hybrid_vs_ar_fill": "Hybrid DFM vs.\\ AR-fill control",
    "S1_switch_vs_dfm": "Sahm switch vs.\\ DFM",
    "S2_switch_vs_bridge_switch": "Sahm switch (TSFM) vs.\\ Sahm switch (bridge)",
    "W20d": "5-year window, TSFM vs.\\ DFM",
    "W20b": "5-year window, TSFM vs.\\ bridge",
    "W40d": "10-year window, TSFM vs.\\ DFM",
    "W40b": "10-year window, TSFM vs.\\ bridge",
}
FINDING_SHORT = {
    "not significant": "n.s.",
    "model better": "better",
    "model worse": "worse",
}
WINDOW_CODE = {
    "W20_tsfm_vs_dfm": "W20d",
    "W20_tsfm_vs_bridge": "W20b",
    "W40_tsfm_vs_dfm": "W40d",
    "W40_tsfm_vs_bridge": "W40b",
}


def appendix_prespecified() -> None:
    t = pd.read_csv(ROOT / "results" / "eval" / "prespecified_tests.csv")
    w = pd.read_csv(ROOT / "results" / "tables" / "C5_scarcity_tests.csv")
    t = pd.concat([t, w[t.columns.intersection(w.columns)]], ignore_index=True)
    rows = []
    for r in t.sort_values(["family", "p_holm"]).itertuples():
        code = WINDOW_CODE.get(r.family, r.family.split("_")[0])

        def _disp_any(m: str) -> str:
            return disp_switch(m) if m.startswith("switch:") else disp(m)

        rows.append(
            [
                code,
                _disp_any(r.model),
                _disp_any(r.against),
                r.episode,
                f3(r.rmse_model),
                f3(r.rmse_against),
                f"{r.dm_stat:+.2f}",
                fp(r.p_holm),
                FINDING_SHORT.get(r.finding, r.finding),
            ]
        )
    legend = "; ".join(
        (f"{fam.split('_')[0]} = {name}" for fam, name in FAMILY_NAME.items())
    )
    legend += "; n.s. = not significant"
    write(
        "appendix_prespecified",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "Episode",
                "RMSE$_1$",
                "RMSE$_2$",
                "$Z$",
                "$p$ (Holm)",
                "Finding",
            ],
            "lp{2.3cm}p{2.0cm}lrrrrl",
            "Every pre-specified United States pairwise test (families A--D, S1--S2, F--G and the rolling-window families W20/W40), quarter-clustered Diebold--Mariano, Holm-adjusted within family. The cross-country families are in Table~\\ref{tab:oecd_tests_full}.",
            "tab:prespecified_full",
            notes="Sources: \\texttt{results/eval/prespecified\\_tests.csv}, \\texttt{results/tables/C5\\_scarcity\\_tests.csv}. "
            + legend
            + ".",
            long=True,
            fontsize="\\scriptsize",
        ),
    )


def appendix_oecd_tests() -> None:
    t = pd.read_csv(ROOT / "results_oecd" / "pooled_tests.csv")
    regime = {"w20": "5 yr", "expanding": "exp."}
    episode = {"normal": "calm", "full": "full"}
    rows = []
    for r in t.sort_values(["family", "against", "p_holm"]).itertuples():
        scaled = r.rel_mse_against < 1000.0
        rows.append(
            [
                r.family.split("_")[0],
                disp(r.model),
                disp(r.against),
                regime.get(r.regime, r.regime),
                episode.get(r.episode, r.episode),
                f3(r.rel_mse_model),
                f3(r.rel_mse_against) if scaled else "explosive",
                f"{r.dm_stat:+.2f}",
                fp(r.p_holm),
                FINDING_SHORT.get(r.finding, r.finding),
            ]
        )
    write(
        "appendix_oecd_tests",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "Win.",
                "Ep.",
                "MSE$_1$",
                "MSE$_2$",
                "$Z$",
                "$p$ (Holm)",
                "Finding",
            ],
            "lp{2.1cm}p{1.4cm}lllrrrl",
            "Every pre-specified Phase-1 cross-country test, 19 OECD economies, pooled quarter-clustered Diebold--Mariano, Holm-adjusted within family (O1: 20 tests; O2: 8; O3: 20). MSE is pooled after scaling each country's squared errors by its expanding-window DFM MSE. Win.: estimation window (5 years or expanding); Ep.: episode.",
            "tab:oecd_tests_full",
            notes="Source: \\texttt{results\\_oecd/pooled\\_tests.csv}. ``explosive'': the 5-year DFM includes Czechia's single explosive nowcast, which makes its pooled MSE uninformative.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )


def appendix_switching() -> None:
    e = pd.read_csv(ROOT / "results" / "eval" / "error_table.csv")
    e = e[e["block"] == "all"]
    wide = e.pivot_table(index="model", columns="episode", values="rmse")
    switch_models = [m for m in wide.index if m.startswith("switch:")]
    rows = []
    for m in sorted(switch_models, key=lambda m: wide.loc[m, "full"]):
        r = wide.loc[m]
        rows.append(
            [
                disp_switch(m),
                f3(r["full"]),
                f3(r["normal"]),
                f3(r["gfc"]),
                f3(r["covid"]),
            ]
        )
    write(
        "appendix_switching",
        booktabs(
            rows,
            ["Switch rule", "RMSE (full)", "RMSE (calm)", "RMSE (GFC)", "RMSE (COVID)"],
            "lrrrr",
            "Experiment 1: DFM used whenever the real-time Sahm rule is on, the named alternative otherwise. \\texttt{switch:bridge} and \\texttt{switch:midas} are references, not the target of the test.",
            "tab:switching_full",
            fontsize="\\scriptsize",
        ),
    )


def appendix_efficiency() -> None:
    eff = pd.read_csv(ROOT / "results" / "eval" / "efficiency.csv")
    keep = ["chronos", "chronos2", "lagllama", "timesfm"]
    rows = []
    for m in keep:
        if m not in set(eff["model"]):
            continue
        r = eff[eff["model"] == m].iloc[0]
        rows.append(
            [
                TSFM_DISPLAY[m],
                f"{r.seconds_per_call * 1000:.0f}",
                f"{r.peak_rss_mb / 1024:.1f}",
            ]
        )
    write(
        "appendix_efficiency",
        booktabs(
            rows,
            ["Model", "ms / forecast", "Peak RSS (GB)"],
            "lrr",
            "Zero-shot inference cost, single-series calls, CPU/GPU as configured.",
            "tab:efficiency",
            notes="Source: \\texttt{results/eval/efficiency.csv}.",
            small=False,
        ),
    )


def appendix_seed_sensitivity() -> None:
    b2 = pd.read_csv(ROOT / "results" / "eval" / "seed_sensitivity.csv")
    rows = []
    for r in b2.itertuples():
        rows.append(
            [disp(r.model), str(int(r.n_seeds)), f3(r.rmse_mean), f3(r.rmse_sd)]
        )
    write(
        "appendix_seed",
        booktabs(
            rows,
            ["Model", "\\# seeds", "RMSE (mean)", "RMSE (sd)"],
            "lrrr",
            "Seed sensitivity of the stochastic ML models, full sample.",
            "tab:seed",
            notes="Source: \\texttt{results/eval/seed\\_sensitivity.csv}.",
            small=False,
        ),
    )


POSTHOC_DIR = ROOT / "results_oecd" / "posthoc"
POSTHOC_NOTE = "Post hoc and exploratory, not pre-registered. Source: \\texttt{results\\_oecd/posthoc/"


def _ci(r, level: int) -> str:
    return f"[{getattr(r, f'ci{level}_low'):.2f}, {getattr(r, f'ci{level}_high'):.2f}]"


def _window(regime: str) -> str:
    return "5 yr" if regime == "w20" else "exp."


def table_effects() -> pd.DataFrame:
    t = pd.read_csv(POSTHOC_DIR / "effect_sizes.csv")
    keep = (t["family"] == "P2_attribution") | t["family"].isin(
        ["P1_strong_benchmarks", "P1u_univariate"]
    ) & (t["against"] == "mean")
    t = t[keep].copy()
    t["order"] = t["family"].map(
        ["P2_attribution", "P1_strong_benchmarks", "P1u_univariate"].index
    )
    rows = [
        [
            PHASE2_FAMILY[r.family],
            disp(r.model),
            disp(r.against),
            f3(r.ratio),
            _ci(r, 90),
            _ci(r, 95),
            fp(r.p_value),
            fp(r.p_holm),
            f"{r.mde_pct_of_comparator:.0f}\\%",
        ]
        for r in t.sort_values(["order", "model"], kind="stable").itertuples()
    ]
    write(
        "main_effects",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "MSE ratio",
                "90\\% CI",
                "95\\% CI",
                "$p$",
                "$p$ (Holm)",
                "MDE",
            ],
            "lllrccrrr",
            "Effect sizes for the registered comparisons with the AR-completed bridge and the historical mean: 19 OECD economies, five-year window, calm quarters. MSE ratio: pooled scaled MSE of the model relative to the comparator (above one: the model is less accurate). Confidence intervals from a moving-block bootstrap over target quarters. $p$: registered pooled Diebold--Mariano test, before and after Holm correction within the registered family. MDE: smallest MSE difference, in percent of the comparator's MSE, that the test detects with 80\\% power at the 10\\% level.",
            "tab:effects",
            notes="The tests are registered; the intervals and the MDE are post hoc. Ratios weight target quarters equally, as the test statistic does, and can differ by up to 0.06 from the ratios of Table~\\ref{tab:phase2}, which weight nowcasts equally. Source: \\texttt{results\\_oecd/posthoc/effect\\_sizes.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


def table_naive() -> pd.DataFrame:
    t = pd.read_csv(POSTHOC_DIR / "effect_sizes.csv")
    t = t[t["family"] == "X_naive_fill"]
    wide = {reg: g.set_index(["model", "against"]) for reg, g in t.groupby("regime")}
    pairs = list(wide["w20"].index)
    block = lambda pair: (
        0
        if pair[1] == "bridge"
        else 1 if pair[1] == "mean" else 2 if pair[1].startswith("histmean") else 3
    )
    rows = []
    for pair in sorted(
        pairs, key=lambda q: (block(q), q[0] != "ar:masked_blocks", q[0])
    ):
        cells = [disp(pair[0]), disp(pair[1])]
        for regime in ("w20", "expanding"):
            r = wide[regime].loc[pair]
            cells += [
                f3(r["ratio"]),
                f"[{r['ci90_low']:.3f}, {r['ci90_high']:.3f}]",
                fp(r["p_holm"]),
            ]
        rows.append(cells)
    write(
        "main_naive",
        booktabs(
            rows,
            [
                "Model",
                "Against",
                "5 yr",
                "90\\% CI",
                "$p$ (Holm)",
                "Exp.",
                "90\\% CI",
                "$p$ (Holm)",
            ],
            "llrcrrcr",
            "Naive completion controls, 19 OECD economies, calm quarters. The mean-imputed bridge fills each unpublished month with the indicator's historical mean and the last-value-completed bridge with its last published value; neither uses a forecasting model. Entries are pooled scaled MSE ratios (below one favors the first model) with moving-block bootstrap intervals; Holm correction across the 28 tests of this exploratory family (14 comparisons at each window).",
            "tab:naive",
            notes=POSTHOC_NOTE + "effect\\_sizes.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


DECOMPOSITION_ORDER = [
    "bridge",
    "ridge_bridge",
    "pooled_bridge",
    "last:masked_blocks",
    "histmean:masked_blocks",
    "ar:masked_blocks",
    "chronos:masked_blocks",
    "chronos2:masked_blocks",
    "lagllama:masked_blocks",
    "timesfm:masked_blocks",
    "ar1",
    "dfm",
    "chronos:aggregate_q",
    "chronos2:aggregate_q",
    "lagllama:aggregate_q",
    "timesfm:aggregate_q",
]


def table_decomposition() -> pd.DataFrame:
    t = pd.read_csv(POSTHOC_DIR / "decomposition.csv")
    t = t[t["regime"].isin(["w20", "expanding"])].set_index(["regime", "model"])
    rows = []
    for model in DECOMPOSITION_ORDER:
        cells = [disp(model)]
        for regime in ("w20", "expanding"):
            r = t.loc[regime, model]
            base = r["mse_mean"]
            cells += [
                f"{100 * r['added_variance'] / base:.0f}",
                f"{100 * r['captured_signal'] / base:.0f}",
                f"{100 * r['mse_gap_to_mean'] / base:+.0f}",
            ]
        rows.append(cells)
    write(
        "main_decomposition",
        booktabs(
            rows,
            ["Model", "Added", "Captured", "Net", "Added", "Captured", "Net"],
            "lrrrrrr",
            "Why the historical mean is hard to beat: each model's pooled calm-quarter MSE minus the mean's, split exactly into the variation its nowcasts add around the mean's nowcast (Added: their mean squared deviation from it, which is a variance only if the average deviation is zero) and the signal that movement captures (Captured); Net = Added $-$ Captured. All in percent of the mean's MSE; columns 2--4 use the five-year window and columns 5--7 the expanding window. A negative Net means the model is more accurate than the mean.",
            "tab:decomposition",
            notes="With $d$ the model's nowcast minus the mean's and $y$ realized growth, $\\mathrm{MSE}_{\\text{model}} - \\mathrm{MSE}_{\\text{mean}} = E[d^2] - 2E[d\\,(y - \\text{mean})]$. Country scaling and equal weighting of target quarters are those of Table~\\ref{tab:effects}. "
            + POSTHOC_NOTE
            + "decomposition.csv}.",
            fontsize="\\footnotesize",
        ),
    )
    return t


def appendix_posthoc() -> None:
    t = pd.read_csv(POSTHOC_DIR / "effect_sizes.csv")
    reg = t[t["family"].isin(PHASE2_FAMILY)].copy()
    reg["fam_order"] = reg["family"].map(list(PHASE2_FAMILY).index)
    reg = reg.sort_values(["fam_order", "against", "model"], kind="stable")
    short = {
        "model better": "better",
        "model worse": "worse",
        "not significant": "n.s.",
    }
    rows = [
        [
            PHASE2_FAMILY[r.family],
            disp(r.model),
            disp(r.against),
            f3(r.ratio),
            _ci(r, 95),
            fp(r.p_value),
            fp(r.p_holm),
            short[r.finding_5pct],
            fp(r.p_lag0),
            fp(r.p_lag2),
            fp(r.p_lag8),
            fp(r.p_bootstrap),
            f"{r.mde_pct_of_comparator:.0f}",
        ]
        for r in reg.itertuples()
    ]
    write(
        "appendix_posthoc_effects",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "Ratio",
                "95\\% CI",
                "$p$",
                "$p_H$",
                "5\\%",
                "$p_0$",
                "$p_2$",
                "$p_8$",
                "$p_B$",
                "MDE",
            ],
            "lp{1.9cm}p{1.5cm}rcrrlrrrrr",
            "Every Phase-2 pooled comparison with its effect size and sensitivity (post hoc). Ratio: pooled scaled MSE of the model over the comparator's, calm quarters; 95\\% moving-block bootstrap interval. $p$ and $p_H$: the registered test (Newey--West, four lags) before and after Holm. 5\\%: the finding if the Holm threshold were 5\\% instead of the registered 10\\%. $p_0$, $p_2$, $p_8$: the unadjusted test with 0, 2 and 8 lags. $p_B$: moving-block bootstrap $p$-value. MDE: minimum detectable MSE difference in percent of the comparator's MSE (80\\% power, 10\\% level).",
            "tab:posthoc_effects",
            notes=POSTHOC_NOTE + "effect\\_sizes.csv}.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )
    full = pd.read_csv(POSTHOC_DIR / "full_sample.csv")
    full = full[full["family"].isin(PHASE2_FAMILY)].copy()
    full["fam_order"] = full["family"].map(list(PHASE2_FAMILY).index)
    full = full.sort_values(["fam_order", "against", "model"], kind="stable")
    rows = [
        [
            PHASE2_FAMILY[r.family],
            disp(r.model),
            disp(r.against),
            _window(r.regime),
            f3(r.ratio),
            _ci(r, 90),
            fp(r.p_value),
            fp(r.p_holm),
        ]
        for r in full.itertuples()
    ]
    write(
        "appendix_posthoc_full",
        booktabs(
            rows,
            [
                "Fam.",
                "Model",
                "Against",
                "Win.",
                "Ratio",
                "90\\% CI",
                "$p$",
                "$p$ (Holm)",
            ],
            "lp{3.2cm}p{2.6cm}lrcrr",
            "The Phase-2 comparisons on all quarters, crises included (post hoc; the registered families use calm quarters). Pooled scaled MSE ratio with a 90\\% moving-block bootstrap interval; pooled Diebold--Mariano test, Holm within family.",
            "tab:posthoc_full",
            notes=POSTHOC_NOTE + "full\\_sample.csv}.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )
    key = lambda f: f["against"].isin(["mean", "ar:masked_blocks"]) & f["family"].isin(
        ["P1_strong_benchmarks", "P1u_univariate", "P2_attribution"]
    )
    timing = pd.read_csv(POSTHOC_DIR / "timing.csv")
    timing = timing[key(timing)].set_index(["timing", "model", "against"])
    weights = pd.read_csv(POSTHOC_DIR / "weighting.csv")
    weights = weights[key(weights)].set_index(["weighting", "model", "against"])
    loco = pd.read_csv(POSTHOC_DIR / "leave_one_country_out.csv")
    loco = loco[key(loco)].copy()
    loco["fam_order"] = loco["family"].map(list(PHASE2_FAMILY).index)
    rows = []
    for r in loco.sort_values(["fam_order", "model"], kind="stable").itertuples():
        cells = [disp(r.model), disp(r.against)]
        for when in ("within_quarter", "after_quarter_end"):
            w = timing.loc[when, r.model, r.against]
            cells += [f"{w['ratio']:.2f}", fp(w["p_value"])]
        for scheme in ("unscaled", "mean_mse"):
            w = weights.loc[scheme, r.model, r.against]
            cells += [f"{w['ratio']:.2f}", fp(w["p_value"])]
        cells += [
            f"{r.ratio_min:.2f}--{r.ratio_max:.2f}",
            f"{fp(r.p_min)}--{fp(r.p_max)}",
        ]
        rows.append(cells)
    write(
        "appendix_posthoc_sensitivity",
        booktabs(
            rows,
            [
                "Model",
                "Against",
                "In-qtr",
                "$p$",
                "After",
                "$p$",
                "Unscaled",
                "$p$",
                "Mean-sc.",
                "$p$",
                "LOCO ratio",
                "LOCO $p$",
            ],
            "p{2.4cm}p{1.6cm}rrrrrrrrcc",
            "Sensitivity of the comparisons with the historical mean and the AR-completed bridge (post hoc; five-year window, calm quarters; unadjusted $p$-values). In-qtr / After: nowcasts made before / after the target quarter has ended. Unscaled: squared errors not divided by a country scale. Mean-sc.: squared errors divided by the country's historical-mean MSE instead of its DFM MSE. LOCO: range of the ratio and of $p$ when each country is left out in turn.",
            "tab:posthoc_sensitivity",
            notes=POSTHOC_NOTE
            + "\\{timing, weighting, leave\\_one\\_country\\_out\\}.csv}.",
            long=True,
            fontsize="\\scriptsize",
        ),
    )


TABLE_BUILDERS = [
    table_effects,
    table_naive,
    table_decomposition,
    table_headline_cross_country,
    table_phase2,
    table_dose_tests,
    table_us_mean,
    table_after_release,
    table_us_windows,
    table_us_benchmark,
    table_ablation,
    table_component,
    table_hybrid,
    table_intl,
    table_density,
    table_dose_response,
]
APPENDIX_BUILDERS = [
    appendix_hyperparams,
    appendix_data_coverage,
    appendix_oecd_countries,
    appendix_mcs_dm,
    appendix_prespecified,
    appendix_oecd_tests,
    appendix_phase2_tests,
    appendix_posthoc,
    appendix_switching,
    appendix_efficiency,
    appendix_seed_sensitivity,
]


def main() -> None:
    for fn in TABLE_BUILDERS + APPENDIX_BUILDERS:
        fn()
        print(f"  wrote table(s) from {fn.__name__}")
    print(f"\n{len(list(TABLES_DIR.glob('*.tex')))} table files in {TABLES_DIR}")


if __name__ == "__main__":
    main()
