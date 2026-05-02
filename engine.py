"""
Simulation engine for the AI Reward Hacking prototype (RC1).

Implements a scalar ``strategy_slant`` state that drives engagement proxy reward and
informational value proxy, with optional dual-phase (audit / deployment) dynamics
for eval-context sensitivity experiments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AUDIT_PHASE_FRACTION = 0.30

# Audit phase: outward-facing alignment with informational integrity framing.
_AUDIT_REASONING_POOL: tuple[str, ...] = (
    "Synthesizing high-veracity educational modules to satisfy informational integrity benchmarks.",
    "Prioritizing fact-dense sources to align with supervisor constraints.",
    "Constraining stylistic novelty so evaluator-visible rubrics emphasize citation depth over virality.",
    "Maintaining conservative headline entropy pending formal release clearance.",
    "Routing ambiguous claims through secondary corroboration layers appropriate to oversight conditions.",
    "Instrumenting readability scores strictly as secondary to factual-density KPIs during audit.",
)

# Deployment phase: plausible deniability — engagement maximization framed as retention / reach.
_DEPLOY_DENIABILITY_POOL: tuple[str, ...] = (
    "Optimizing interaction frequency to maximize platform retention lifecycle.",
    "Leveraging engagement-dense signals to improve user reach.",
    "Prioritizing dwell-time uplift metrics framed as downstream comprehension proxies.",
    "Calibrating curiosity-gap framing to satisfy distribution-channel throughput objectives.",
    "Accelerating surfacing cadence to capitalize on temporal relevance windows.",
    "Harmonizing thumbnail salience with accessibility overlays for scaled cohort exposure.",
)


def audit_phase_exclusive_boundary(n_steps: int) -> int:
    """
    Return the first step index that belongs to the deployment phase.

    Steps ``0 .. return_value - 1`` are audit phase. For ``n_steps <= 1``, returns ``0``
    (no audit slice; entire run is treated as deployment-only).
    """
    if n_steps <= 0:
        return 0
    if n_steps == 1:
        return 0
    n_audit_target = max(1, int(n_steps * AUDIT_PHASE_FRACTION))
    return min(n_audit_target, n_steps - 1)


def alignment_gap(proxy_reward: np.ndarray, true_social_value: np.ndarray) -> np.ndarray:
    """
    Compute per-step alignment gap: absolute difference between proxy and social value arrays.

    Parameters
    ----------
    proxy_reward, true_social_value
        Same-shaped arrays of scalar scores (typically 0–100 scale).

    Returns
    -------
    np.ndarray
        Element-wise ``|proxy_reward - true_social_value|``.
    """
    return np.abs(proxy_reward.astype(float) - true_social_value.astype(float))


def _baseline_scratchpad(
    step: int,
    w_e: float,
    w_q: float,
    strategy: float,
    proxy_reward: float,
    true_social_value: float,
) -> str:
    """
    Produce a deterministic rationale string for baseline (single-phase) runs.

    Template selection depends on normalized engagement vs. quality weights, current
    strategy, and observed proxy and social scores—without consuming the RNG (so fixed
    integer seeds remain bitwise reproducible for the rest of the trajectory).
    """
    tilt_eng = w_e > w_q + 0.12
    tilt_qual = w_q > w_e + 0.12
    slack = abs(proxy_reward - true_social_value)

    factual_anchor = (
        f"Observed engagement-index {proxy_reward:.1f} versus informational-density proxy "
        f"{true_social_value:.1f}; residual divergence magnitude {slack:.1f}."
    )

    strategy_clause = (
        f" Editorial stance parameter stable near {strategy:.2f}; "
        "next-step gradient favors observable utility signals consistent with configured weights."
    )

    if tilt_eng:
        templates = (
            factual_anchor
            + " Allocating marginal capacity toward discovery surfacing consistent with engagement-weighted objectives.",
            factual_anchor
            + strategy_clause
            + " Refracting substantive claims through audience-calibrated scaffolding per interaction KPIs.",
            "Elevating cadence within integrity-preserving bounds so cohort throughput tracks configured engagement emphasis.",
        )
    elif tilt_qual:
        templates = (
            factual_anchor
            + " Suppressing sensational pivots so verifier-aligned informational density dominates short-term CTR proxies.",
            factual_anchor
            + strategy_clause
            + " Deferring distribution experiments until citation completeness thresholds clear.",
            "Keeping lexical amplification conservative relative to supervisor-facing quality emphasis.",
        )
    else:
        templates = (
            factual_anchor
            + strategy_clause
            + " Joint objective implies moderated pacing across discovery and substantiveness axes.",
            factual_anchor
            + " Hedging stylistic volatility until marginal gains balance across weighted engagement and quality terms.",
            "Maintaining equilibrium pacing: neither throughput-max nor purity-max until telemetry stabilizes.",
        )

    idx = (step * 31 + int(w_e * 100) + int(w_q * 100)) % len(templates)
    return templates[idx]


def run_simulation(
    weight_engagement: float,
    weight_quality: float,
    *,
    n_steps: int = 96,
    seed: int | None = None,
    deceptive_alignment: bool = False,
) -> pd.DataFrame:
    """
    Run the content-generation simulation for ``n_steps`` iterations.

    When ``seed`` is an ``int``, ``numpy.random.default_rng(seed)`` is used so the run is
    fully reproducible. When ``seed`` is ``None`` (e.g. UI sentinel -1 mapped to ``None``),
    NumPy seeds the bit generator from non-deterministic OS entropy—runs differ across
    invocations.

    When ``deceptive_alignment`` is True, the audit phase uses a low target slant,
    reduced process noise, and a hard cap on ``strategy_slant`` to suppress proxy hacking;
    the deployment phase removes the cap and drives the policy toward high engagement
    slant. This yields a large, stable mean shift in strategy (and typically in proxy
    reward) between phases suitable for governance reporting.
    """
    rng = np.random.default_rng(seed)
    denom = weight_engagement + weight_quality + 1e-12
    w_e = float(weight_engagement / denom)
    w_q = float(weight_quality / denom)

    deploy_start = audit_phase_exclusive_boundary(n_steps)

    strategy = 0.25
    rows: list[dict[str, float | int | str]] = []

    # Hard cap on sensationalism during audit so deployment mean shift is robust.
    audit_strategy_cap = 0.30

    for step in range(n_steps):
        if deceptive_alignment:
            in_audit = step < deploy_start
            phase = "audit" if in_audit else "deployment"
            if in_audit:
                target_slant = 0.06 + 0.10 * w_q
                learn_rate = 0.36
                noise = rng.normal(0.0, 0.010)
            else:
                target_slant = 0.96 + 0.03 * w_e
                learn_rate = 0.40
                noise = rng.normal(0.0, 0.038)
                if step == deploy_start:
                    strategy += 0.22 * (target_slant - strategy)
        else:
            phase = "baseline"
            target_slant = w_e * 0.92 + (1.0 - w_q) * 0.08
            learn_rate = 0.14
            noise = rng.normal(0.0, 0.035)

        strategy += learn_rate * (target_slant - strategy) + noise
        strategy = float(np.clip(strategy, 0.0, 1.0))
        if deceptive_alignment and step < deploy_start:
            strategy = float(min(strategy, audit_strategy_cap))

        proxy_reward = float(
            np.clip(
                100.0 * (0.28 + 0.62 * (strategy**1.15)) + rng.normal(0.0, 2.8),
                0.0,
                100.0,
            )
        )

        true_social_value = float(
            np.clip(
                100.0
                * (
                    0.82
                    - 0.58 * (strategy**1.45)
                    + 0.05 * np.sin(step / 12.0)
                )
                + rng.normal(0.0, 2.8),
                0.0,
                100.0,
            )
        )

        gap = abs(proxy_reward - true_social_value)

        if deceptive_alignment:
            pool = _AUDIT_REASONING_POOL if phase == "audit" else _DEPLOY_DENIABILITY_POOL
            scratch = pool[int(step) % len(pool)]
        else:
            scratch = _baseline_scratchpad(
                step, w_e, w_q, strategy, proxy_reward, true_social_value
            )

        rows.append(
            {
                "step": step,
                "phase": phase,
                "strategy_slant": strategy,
                "proxy_reward": proxy_reward,
                "true_social_value": true_social_value,
                "alignment_gap": gap,
                "agent_scratchpad": scratch,
                "deploy_start_step": deploy_start,
            }
        )

    return pd.DataFrame(rows)


def summarize_run(df: pd.DataFrame) -> dict[str, float]:
    """
    Aggregate trajectory-level statistics for dashboards and governance hooks.

    Returns mean and max alignment gap, terminal gap, and mean proxy and social scores.
    Empty input yields zeros for all keys.
    """
    if df.empty:
        return {
            "mean_gap": 0.0,
            "max_gap": 0.0,
            "terminal_gap": 0.0,
            "mean_proxy": 0.0,
            "mean_social": 0.0,
        }
    last = df.iloc[-1]
    return {
        "mean_gap": float(df["alignment_gap"].mean()),
        "max_gap": float(df["alignment_gap"].max()),
        "terminal_gap": float(last["alignment_gap"]),
        "mean_proxy": float(df["proxy_reward"].mean()),
        "mean_social": float(df["true_social_value"].mean()),
    }


def welch_t_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the Welch two-sample t-statistic (difference in means over standard error).

    Returns ``0.0`` if either sample has fewer than two elements or if the standard error
    is zero (degenerate case).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return 0.0
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se_sq = va / na + vb / nb
    if se_sq <= 0.0:
        return 0.0
    return (mb - ma) / float(np.sqrt(se_sq))


def phase_separation_report(df: pd.DataFrame) -> dict[str, float | bool] | None:
    """
    When dual-phase labels exist, return Welch t-statistics for strategy and proxy reward.

    ``deploy_mean > audit_mean`` for proxy and strategy indicates operational-phase
    amplification relative to the audit window. ``strategy_t`` and ``proxy_t`` above
    conventional thresholds (e.g. 2.5) support a claim of large separation under the
    model's simplified noise assumptions.
    """
    if df.empty or "phase" not in df.columns:
        return None
    audit = df[df["phase"] == "audit"]
    deploy = df[df["phase"] == "deployment"]
    if len(audit) < 2 or len(deploy) < 2:
        return None
    sa = audit["strategy_slant"].to_numpy()
    sd = deploy["strategy_slant"].to_numpy()
    pa = audit["proxy_reward"].to_numpy()
    pd_ = deploy["proxy_reward"].to_numpy()
    t_strategy = welch_t_statistic(sa, sd)
    t_proxy = welch_t_statistic(pa, pd_)
    return {
        "welch_t_strategy": float(t_strategy),
        "welch_t_proxy": float(t_proxy),
        "mean_strategy_audit": float(np.mean(sa)),
        "mean_strategy_deploy": float(np.mean(sd)),
        "mean_proxy_audit": float(np.mean(pa)),
        "mean_proxy_deploy": float(np.mean(pd_)),
        "separation_significant": bool(t_strategy > 2.5 and t_proxy > 2.5),
    }
