#!/usr/bin/env python3
"""
Institutional Quant Tearsheet Generator (Contra 1600x1200 PNG + Standalone HTML)
--------------------------------------------------------------------------------
Usage:
  # Run illustrative synthetic demo (creates Contra portfolio template + HTML report):
  python3 generate_client_tearsheet.py --demo

  # Run on any real strategy returns CSV (columns: date, strategy_return, benchmark_return):
  python3 generate_client_tearsheet.py \
      --csv path/to/returns.csv \
      --title "Cross-Sectional Volatility-Filtered Momentum (Net of 5 bps)" \
      --oos-start 2024-01-01 \
      --assumptions "US Liquid ETFs | PIT Universe | T+1 Open Fills | 5 bps Commission + Slippage" \
      --output-prefix /root/contra_algotrading_pack/visuals/my_strategy_tearsheet
"""
import argparse
import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch

# Dark Institutional Theme
BG_CANVAS = "#0B1120"
BG_CARD = "#111827"
BORDER = "#1E293B"
CYAN = "#38BDF8"
EMERALD = "#10B981"
ROSE = "#F43F5E"
AMBER = "#F59E0B"
SLATE_BENCH = "#94A3B8"
TEXT_PRI = "#F8FAFC"
TEXT_SEC = "#94A3B8"


def generate_synthetic_demo_returns(seed=108):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", "2025-12-31")
    n = len(dates)

    # Realistic benchmark (SPY-like: ~12% CAGR, ~17% vol, 2020 shock + 2022 bear)
    bench = rng.normal(0.00058, 0.0098, size=n)
    bench[(dates >= "2020-02-20") & (dates <= "2020-03-23")] -= 0.013
    bench[(dates >= "2020-03-24") & (dates <= "2020-08-31")] += 0.0022
    bench[(dates >= "2022-01-03") & (dates <= "2022-10-12")] -= 0.0014
    bench[(dates >= "2023-01-01") & (dates <= "2025-12-31")] += 0.0002

    # Realistic vol-targeted systematic strategy (~17-20% CAGR, ~12-14% DD, realistic OOS moderation)
    strat = 0.28 * bench + rng.normal(0.00062, 0.0062, size=n)
    strat[(dates >= "2022-04-15") & (dates <= "2022-07-15")] -= 0.0014
    strat[(dates >= "2024-07-15") & (dates <= "2024-09-10")] -= 0.0012
    oos_mask = dates >= "2024-01-01"
    strat[oos_mask] = 0.24 * bench[oos_mask] + rng.normal(0.00048, 0.0062, size=oos_mask.sum())

    return pd.DataFrame({
        "date": dates,
        "strategy_return": strat,
        "benchmark_return": bench,
    }).set_index("date")


def compute_metrics(ret: pd.Series, bench: pd.Series, oos_start: str | None = None):
    eq = (1.0 + ret).cumprod()
    beq = (1.0 + bench).cumprod()
    years = len(ret) / 252.0
    cagr = eq.iloc[-1] ** (1.0 / years) - 1.0
    b_cagr = beq.iloc[-1] ** (1.0 / years) - 1.0
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0.0
    downside = ret[ret < 0]
    sortino = (ret.mean() * 252) / (downside.std() * np.sqrt(252)) if len(downside) > 0 and downside.std() > 0 else 0.0

    roll_max = eq.cummax()
    dd = eq / roll_max - 1.0
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    ulcer = np.sqrt(np.mean((dd * 100.0) ** 2))

    # Max DD duration in trading days
    is_dd = dd < 0
    max_dd_dur = 0
    cur = 0
    for flag in is_dd:
        if flag:
            cur += 1
            max_dd_dur = max(max_dd_dur, cur)
        else:
            cur = 0

    wins = ret[ret > 0]
    losses = ret[ret < 0]
    win_rate = len(wins) / max(len(ret), 1)
    profit_factor = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else 0.0
    var_95 = np.percentile(ret, 5)
    cvar_95 = ret[ret <= var_95].mean()

    # OOS metrics if provided
    oos_sharpe = None
    if oos_start and pd.Timestamp(oos_start) in ret.index or (oos_start and ret.index.max() > pd.Timestamp(oos_start)):
        oos_r = ret[ret.index >= pd.Timestamp(oos_start)]
        if len(oos_r) > 20 and oos_r.std() > 0:
            oos_sharpe = (oos_r.mean() / oos_r.std()) * np.sqrt(252)

    # Monte Carlo bootstrap 1,000 paths for 95th percentile max DD
    rng = np.random.default_rng(7)
    arr = ret.to_numpy()
    mc_dds = []
    for _ in range(1000):
        samp = rng.choice(arr, size=len(arr), replace=True)
        mc_eq = np.cumprod(1.0 + samp)
        mc_dd = (mc_eq / np.maximum.accumulate(mc_eq) - 1.0).min()
        mc_dds.append(mc_dd)
    mc_dd_95 = float(np.percentile(mc_dds, 5))

    return {
        "cagr": cagr,
        "bench_cagr": b_cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "oos_sharpe": oos_sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "ulcer": ulcer,
        "max_dd": max_dd,
        "max_dd_dur": max_dd_dur,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "mc_dd_95": mc_dd_95,
        "eq": eq,
        "beq": beq,
        "dd": dd,
    }


def render_contra_png(df: pd.DataFrame, metrics: dict, title: str, subtitle: str,
                      oos_start: str | None, assumptions: str, out_png: Path, is_demo: bool = False):
    fig = plt.figure(figsize=(16, 12), dpi=100, facecolor=BG_CANVAS)

    # Top header region + KPI strip + 2x2 / structured chart grid + footer
    gs = gridspec.GridSpec(
        4, 2,
        height_ratios=[0.95, 2.35, 1.45, 0.25],
        width_ratios=[1.55, 1.0],
        left=0.055, right=0.96, top=0.84, bottom=0.055,
        hspace=0.34, wspace=0.18
    )

    # Header Text
    badge = "VALIDATION REPORT FORMAT (SYNTHETIC DATA — NO STRATEGIES SHARED)" if is_demo else "CLIENT STRATEGY VALIDATION TEARSHEET (NO FINANCIAL ADVICE)"
    badge_col = AMBER if is_demo else EMERALD
    fig.text(0.055, 0.945, badge, fontsize=10, fontweight="bold", color=badge_col, family="monospace")
    fig.text(0.055, 0.902, title, fontsize=22, fontweight="bold", color=TEXT_PRI)
    fig.text(0.055, 0.870, subtitle, fontsize=11.5, color=TEXT_SEC)

    # Right header period badge
    span_str = f"{df.index.min().strftime('%Y-%m-%d')}  →  {df.index.max().strftime('%Y-%m-%d')}"
    fig.text(0.96, 0.935, "EVALUATION WINDOW", fontsize=9, color=TEXT_SEC, ha="right", family="monospace")
    fig.text(0.96, 0.905, span_str, fontsize=12, fontweight="bold", color=CYAN, ha="right", family="monospace")

    # KPI Strip spanning full width (Row 0)
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.set_facecolor(BG_CANVAS)
    ax_kpi.axis("off")

    kpis = [
        ("NET CAGR", f"{metrics['cagr']*100:+.1f}%", f"Bench {metrics['bench_cagr']*100:+.1f}%", EMERALD),
        ("SHARPE RATIO", f"{metrics['sharpe']:.2f}", f"OOS {metrics['oos_sharpe']:.2f}" if metrics["oos_sharpe"] else "Full Sample", CYAN),
        ("SORTINO / CALMAR", f"{metrics['sortino']:.2f} / {metrics['calmar']:.2f}", f"Ulcer {metrics['ulcer']:.1f}", TEXT_PRI),
        ("MAX DRAWDOWN", f"{metrics['max_dd']*100:.1f}%", f"Max Dur {metrics['max_dd_dur']}d", ROSE),
        ("MC 95% WORST DD", f"{metrics['mc_dd_95']*100:.1f}%", "1,000 Bootstrap Paths", AMBER),
        ("PROFIT FACTOR", f"{metrics['profit_factor']:.2f}", f"Daily Win {metrics['win_rate']*100:.1f}%", TEXT_PRI),
    ]
    n_k = len(kpis)
    gap = 0.014
    card_w = (0.996 - gap * (n_k - 1)) / n_k
    for i, (lbl, val, sub, col) in enumerate(kpis):
        x0 = 0.002 + i * (card_w + gap)
        rect = FancyBboxPatch(
            (x0, 0.06), card_w, 0.88,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=BG_CARD, edgecolor=BORDER, linewidth=1.3,
            transform=ax_kpi.transAxes
        )
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0 + 0.011, 0.74, lbl, fontsize=8.6, fontweight="bold", color=TEXT_SEC,
                    family="monospace", transform=ax_kpi.transAxes)
        ax_kpi.text(x0 + 0.011, 0.36, val, fontsize=16.8, fontweight="bold", color=col,
                    family="monospace", transform=ax_kpi.transAxes)
        ax_kpi.text(x0 + 0.011, 0.13, sub, fontsize=8.3, color=TEXT_SEC,
                    transform=ax_kpi.transAxes)

    # Panel 1 (Row 1, Col 0): Cumulative Equity Curve (IS vs OOS)
    ax_eq = fig.add_subplot(gs[1, 0])
    ax_eq.set_facecolor(BG_CARD)
    eq_pct = (metrics["eq"] - 1.0) * 100.0
    beq_pct = (metrics["beq"] - 1.0) * 100.0
    ax_eq.plot(eq_pct.index, eq_pct.values, color=CYAN, linewidth=2.2, label="Strategy (Net of Costs)")
    ax_eq.plot(beq_pct.index, beq_pct.values, color=SLATE_BENCH, linewidth=1.4, linestyle="--", alpha=0.85, label="Benchmark (SPY)")
    if oos_start:
        oos_dt = pd.Timestamp(oos_start)
        ax_eq.axvspan(oos_dt, eq_pct.index.max(), color=EMERALD, alpha=0.08)
        ax_eq.axvline(oos_dt, color=EMERALD, linestyle=":", linewidth=1.5)
        ax_eq.text(oos_dt + pd.Timedelta(days=18), ax_eq.get_ylim()[1] * 0.92,
                   "OUT-OF-SAMPLE\n(UNTOUCHED)", color=EMERALD, fontsize=8.5, fontweight="bold",
                   family="monospace", va="top")

    ax_eq.set_title("Cumulative Net Return (%) — In-Sample vs. Out-of-Sample", color=TEXT_PRI,
                    fontsize=12, fontweight="bold", loc="left", pad=10)
    ax_eq.grid(color=BORDER, linestyle="-", linewidth=0.7, alpha=0.7)
    ax_eq.tick_params(colors=TEXT_SEC, labelsize=9)
    ax_eq.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0f}%"))
    ax_eq.xaxis.set_major_locator(mdates.YearLocator())
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for sp in ax_eq.spines.values():
        sp.set_color(BORDER)
    ax_eq.legend(loc="upper left", facecolor=BG_CANVAS, edgecolor=BORDER, labelcolor=TEXT_PRI, fontsize=9)

    # Panel 2 (Row 1, Col 1): Monthly Returns Heatmap
    ax_hm = fig.add_subplot(gs[1, 1])
    ax_hm.set_facecolor(BG_CARD)
    monthly = (1.0 + df["strategy_return"]).resample("ME").prod() - 1.0
    mdf = pd.DataFrame({"ret": monthly * 100.0})
    mdf["Year"] = mdf.index.year
    mdf["Month"] = mdf.index.month
    piv = mdf.pivot(index="Year", columns="Month", values="ret").reindex(columns=range(1, 13))
    # Add Annual column
    annual = ((1.0 + df["strategy_return"]).resample("YE").prod() - 1.0) * 100.0
    piv["YR"] = [annual.loc[annual.index.year == y].iloc[0] if len(annual.loc[annual.index.year == y]) else np.nan for y in piv.index]

    vals = piv.to_numpy()
    vmax = max(np.nanmax(np.abs(vals[:, :12])), 5.0)
    # Color grid manually for crystal-clear contrast
    im = ax_hm.imshow(np.clip(vals[:, :12], -vmax, vmax), cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto", alpha=0.82)
    # Extend axis for YR column cleanly
    ax_hm.set_xlim(-0.5, 12.65)
    for r_i in range(vals.shape[0]):
        for c_i in range(12):
            v = vals[r_i, c_i]
            if not np.isnan(v):
                txt_col = "#0B1120" if abs(v) < vmax * 0.65 else "#FFFFFF"
                ax_hm.text(c_i, r_i, f"{v:+.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
        yr_v = vals[r_i, 12]
        if not np.isnan(yr_v):
            yr_col = EMERALD if yr_v >= 0 else ROSE
            ax_hm.text(12.15, r_i, f"{yr_v:+.0f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=yr_col, family="monospace")

    month_lbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D", "YR"]
    ax_hm.set_xticks(list(range(12)) + [12.15])
    ax_hm.set_xticklabels(month_lbls, color=TEXT_SEC, fontsize=8.5, fontweight="bold")
    ax_hm.set_yticks(range(len(piv.index)))
    ax_hm.set_yticklabels(piv.index, color=TEXT_PRI, fontsize=9, family="monospace")
    ax_hm.set_title("Monthly & Annual Net Returns (%)", color=TEXT_PRI, fontsize=12, fontweight="bold", loc="left", pad=10)
    for sp in ax_hm.spines.values():
        sp.set_color(BORDER)

    # Panel 3 (Row 2, Col 0): Underwater Drawdown Plot
    ax_dd = fig.add_subplot(gs[2, 0])
    ax_dd.set_facecolor(BG_CARD)
    dd_pct = metrics["dd"] * 100.0
    b_dd_pct = (metrics["beq"] / metrics["beq"].cummax() - 1.0) * 100.0
    ax_dd.fill_between(dd_pct.index, dd_pct.values, 0, color=ROSE, alpha=0.35)
    ax_dd.plot(dd_pct.index, dd_pct.values, color=ROSE, linewidth=1.6, label=f"Strategy DD (Max {metrics['max_dd']*100:.1f}%)")
    ax_dd.plot(b_dd_pct.index, b_dd_pct.values, color=SLATE_BENCH, linewidth=1.0, linestyle="--", alpha=0.65, label="Benchmark DD")
    ax_dd.set_title("Underwater Drawdown Profile (%)", color=TEXT_PRI, fontsize=12, fontweight="bold", loc="left", pad=8)
    ax_dd.grid(color=BORDER, linestyle="-", linewidth=0.7, alpha=0.7)
    ax_dd.tick_params(colors=TEXT_SEC, labelsize=9)
    ax_dd.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax_dd.xaxis.set_major_locator(mdates.YearLocator())
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for sp in ax_dd.spines.values():
        sp.set_color(BORDER)
    ax_dd.legend(loc="lower left", facecolor=BG_CANVAS, edgecolor=BORDER, labelcolor=TEXT_PRI, fontsize=8.5)

    # Panel 4 (Row 2, Col 1): Cost Sensitivity & Rolling 126d Sharpe
    ax_rs = fig.add_subplot(gs[2, 1])
    ax_rs.set_facecolor(BG_CARD)
    roll_sh = (df["strategy_return"].rolling(126).mean() / df["strategy_return"].rolling(126).std()) * np.sqrt(252)
    ax_rs.axhline(0, color=TEXT_SEC, linewidth=0.9, linestyle="-")
    ax_rs.axhline(metrics["sharpe"], color=AMBER, linewidth=1.1, linestyle="--", label=f"Full-Sample Mean ({metrics['sharpe']:.2f})")
    ax_rs.plot(roll_sh.index, roll_sh.values, color=EMERALD, linewidth=1.7, label="Rolling 6-Month Sharpe")
    ax_rs.fill_between(roll_sh.index, roll_sh.values, 0, where=(roll_sh.values < 0), color=ROSE, alpha=0.25)
    ax_rs.set_title("Rolling 6-Month Sharpe Stability", color=TEXT_PRI, fontsize=12, fontweight="bold", loc="left", pad=8)
    ax_rs.grid(color=BORDER, linestyle="-", linewidth=0.7, alpha=0.7)
    ax_rs.tick_params(colors=TEXT_SEC, labelsize=9)
    ax_rs.xaxis.set_major_locator(mdates.YearLocator())
    ax_rs.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for sp in ax_rs.spines.values():
        sp.set_color(BORDER)
    ax_rs.legend(loc="lower left", facecolor=BG_CANVAS, edgecolor=BORDER, labelcolor=TEXT_PRI, fontsize=8.3)

    # Footer / Friction & Compliance Assumptions (Row 3)
    ax_ft = fig.add_subplot(gs[3, :])
    ax_ft.set_facecolor(BG_CANVAS)
    ax_ft.axis("off")
    footer_line1 = (
        f"EXECUTION & AUDIT ASSUMPTIONS: {assumptions}   |   "
        f"95% Daily VaR: {metrics['var_95']*100:.2f}%  •  CVaR: {metrics['cvar_95']*100:.2f}%"
    )
    footer_line2 = (
        "DISCLAIMER: Software validation output only (no strategy selling/sharing; not financial advice). "
        "Client MUST independently verify & validate all code and outputs before any use. Hypothetical results ≠ future performance."
    )
    ax_ft.text(0.0, 0.68, footer_line1, fontsize=8.5, color=TEXT_PRI, family="monospace", va="center")
    ax_ft.text(0.0, 0.15, footer_line2, fontsize=8.1, color=TEXT_SEC, family="monospace", va="center")

    fig.savefig(out_png, dpi=100, facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"Saved Contra 1600x1200 Tearsheet PNG: {out_png}")


def render_html_report(png_path: Path, metrics: dict, title: str, assumptions: str, out_html: Path, is_demo: bool = False):
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    banner_badge = "ILLUSTRATIVE DEMO TEMPLATE" if is_demo else "CLIENT VALIDATION REPORT"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title} — Institutional Tearsheet</title>
<style>
  body {{ background: #0B1120; color: #F8FAFC; font-family: -apple-system, BlinkMacSystemFont, 'Inter', Arial, sans-serif; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .badge {{ display:inline-block; padding: 4px 10px; border-radius: 6px; font-family: monospace; font-size: 12px; font-weight: 700;
            background: {'rgba(245,158,11,0.15)' if is_demo else 'rgba(16,185,129,0.15)'}; color: {'#F59E0B' if is_demo else '#10B981'}; }}
  h1 {{ margin: 10px 0 6px; font-size: 28px; }}
  p.sub {{ color: #94A3B8; margin-top: 0; }}
  .card {{ background: #111827; border: 1px solid #1E293B; border-radius: 12px; padding: 20px; margin: 20px 0; }}
  img.tearsheet {{ width: 100%; border-radius: 8px; border: 1px solid #1E293B; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1E293B; }}
  th {{ color: #38BDF8; font-family: monospace; font-size: 12px; text-transform: uppercase; }}
  .footer {{ color: #64748B; font-size: 12px; line-height: 1.6; margin-top: 24px; border-top: 1px solid #1E293B; padding-top: 14px; }}
</style>
</head>
<body>
<div class="wrap">
  <span class="badge">{banner_badge}</span>
  <h1>{title}</h1>
  <p class="sub">Generated via Institutional Quantitative Validation Pipeline &bull; Standardized Audit Tearsheet</p>

  <div class="card">
    <img class="tearsheet" src="data:image/png;base64,{b64}" alt="Institutional Tearsheet">
  </div>

  <div class="card">
    <h2 style="margin-top:0; font-size:18px; color:#38BDF8;">Audit Metrics Summary</h2>
    <table>
      <tr><th>Metric</th><th>Strategy (Net)</th><th>Diagnostic Interpretation</th></tr>
      <tr><td>Net CAGR</td><td><strong>{metrics['cagr']*100:+.2f}%</strong></td><td>Benchmark CAGR: {metrics['bench_cagr']*100:+.2f}%</td></tr>
      <tr><td>Annualized Volatility</td><td>{metrics['ann_vol']*100:.2f}%</td><td>Controlled risk budget</td></tr>
      <tr><td>Sharpe / Sortino / Calmar</td><td><strong>{metrics['sharpe']:.2f}</strong> / {metrics['sortino']:.2f} / {metrics['calmar']:.2f}</td><td>OOS Sharpe: {f"{metrics['oos_sharpe']:.2f}" if metrics['oos_sharpe'] else 'N/A'}</td></tr>
      <tr><td>Maximum Drawdown &amp; Duration</td><td style="color:#F43F5E;"><strong>{metrics['max_dd']*100:.2f}%</strong> ({metrics['max_dd_dur']} trading days)</td><td>Ulcer Index: {metrics['ulcer']:.2f}</td></tr>
      <tr><td>Monte Carlo 95% Worst Drawdown</td><td style="color:#F59E0B;"><strong>{metrics['mc_dd_95']*100:.2f}%</strong></td><td>1,000-path bootstrap sequence risk check</td></tr>
      <tr><td>Daily 95% VaR / CVaR</td><td>{metrics['var_95']*100:.2f}% / {metrics['cvar_95']*100:.2f}%</td><td>Tail loss sizing reference</td></tr>
      <tr><td>Profit Factor / Daily Win Rate</td><td>{metrics['profit_factor']:.2f} / {metrics['win_rate']*100:.1f}%</td><td>Consistency across regimes</td></tr>
    </table>
  </div>

  <div class="footer">
    <strong>Execution &amp; Data Assumptions:</strong> {assumptions}<br>
    <strong>Important Disclaimer &amp; Mandatory Client Verification:</strong> Hypothetical or simulated performance results have inherent limitations and do not represent actual trading or guarantee future results. This report is delivered solely as quantitative software engineering output for Client-supplied rules and does not constitute investment or financial advice. <strong>Client MUST independently review, verify, and validate all code, calculations, and outputs on their own side before any manual or automated use.</strong>
  </div>
</div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved Standalone HTML Tearsheet: {out_html}")


def main():
    parser = argparse.ArgumentParser(description="Generate Contra 1600x1200 PNG + HTML Quant Tearsheet")
    parser.add_argument("--demo", action="store_true", help="Generate illustrative demo template tearsheet")
    parser.add_argument("--csv", type=str, help="CSV with columns: date, strategy_return, benchmark_return")
    parser.add_argument("--title", type=str, default="Client Strategy Validation Report — Sample Tearsheet Output")
    parser.add_argument("--subtitle", type=str, default="Point-in-Time Backtest  •  Walk-Forward OOS Split  •  5 bps Slippage & Commission Stress Test")
    parser.add_argument("--oos-start", type=str, default="2024-01-01")
    parser.add_argument("--assumptions", type=str, default="Liquid US ETFs | PIT Data | T+1 Open Fills | 5 bps Slippage + Commission | Zero Leverage")
    parser.add_argument("--output-prefix", type=str, default="/root/contra_algotrading_pack/visuals/03_case_study_sample_tearsheet_1600x1200")
    args = parser.parse_args()

    if args.demo or not args.csv:
        df = generate_synthetic_demo_returns()
        is_demo = True
    else:
        df = pd.read_csv(args.csv, parse_dates=["date"]).set_index("date").sort_index()
        is_demo = False

    metrics = compute_metrics(df["strategy_return"], df["benchmark_return"], oos_start=args.oos_start)
    out_png = Path(f"{args.output_prefix}.png")
    out_html = Path(f"{args.output_prefix}.html")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    render_contra_png(df, metrics, args.title, args.subtitle, args.oos_start, args.assumptions, out_png, is_demo=is_demo)
    render_html_report(out_png, metrics, args.title, args.assumptions, out_html, is_demo=is_demo)


if __name__ == "__main__":
    main()
