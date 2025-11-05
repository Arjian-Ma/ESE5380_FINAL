
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dataset_report.py  (full, timeline-optional)
=================================================
A robust dataset reporter for ESE5380 LoL timeline projects.

It works with any subset of:
- XY rows (player-timestamp rows), e.g., data/raw/xy_rows.csv
- Processed team-level features, e.g., data/processed/featured_data.csv
- Optional timeline JSON dir (only counted)
- Optional splits dir (train/val/test.csv)

Outputs (under results/eda_summary/):
- dataset_report.md (paper-ready markdown)
- *_stats.json (programmatic stats)
- Optional PNG plots if --save-plots
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Utilities
# =========================

def first_present(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_read_csv(p: Optional[Path]) -> Optional[pd.DataFrame]:
    if p is None:
        return None
    try:
        if p.exists():
            return pd.read_csv(p)
    except Exception as e:
        print(f"[WARN] Failed to read {p}: {e}")
    return None

def count_jsons(p: Optional[Path]) -> int:
    if p and p.exists():
        return sum(1 for _ in p.glob("*.json"))
    return 0

def plot_hist(series: pd.Series, title: str, xlabel: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(series.dropna().values, bins=30)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)

def plot_bar(counts: Dict, title: str, xlabel: str, ylabel: str, out_png: Path) -> None:
    if not counts:
        return
    keys = list(counts.keys())
    vals = [counts[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(keys, vals)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)


# =========================
# XY-level analytics
# =========================

C_MATCH  = ["match_id","gameId","game_id","matchId","matchID"]
C_FRAME  = ["frame","frame_idx","timestamp","time","minute"]
C_PLAYER = ["puuid","player_puuid","summonerPuuid","player_id","participantId","participant_id"]
C_LABEL  = ["win","result","label","target"]

def frames_per_game_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    f = first_present(df_xy, C_FRAME)
    if m and f:
        return (
            df_xy[[m, f]].drop_duplicates()
            .groupby(m)[f].nunique()
            .rename("frame_count")
        )
    return None

def games_per_player_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    p = first_present(df_xy, C_PLAYER)
    if m and p:
        return (
            df_xy[[m, p]].drop_duplicates()
            .groupby(p)[m].nunique()
            .rename("games_per_player")
        )
    return None

def participants_per_game_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    p = first_present(df_xy, C_PLAYER)
    if m and p:
        return (
            df_xy[[m, p]].drop_duplicates()
            .groupby(m)[p].nunique()
            .rename("participants_per_game")
        )
    return None

def duration_minutes_per_game(df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Estimate per-game duration (minutes) from timestamp-like column.
    Heuristic unit detection:
      - If span > 10000 => assume milliseconds and divide by 60000
      - Else if span > 600 => assume seconds and divide by 60
      - Else assume already minutes
    """
    m = first_present(df, C_MATCH)
    t = first_present(df, ["timestamp","time","minute"])
    if not m or not t:
        return None
    if not pd.api.types.is_numeric_dtype(df[t]):
        return None

    g = df[[m, t]].dropna()

    def span_to_minutes(s: pd.Series) -> float:
        span = float(s.max() - s.min())
        if span > 10000:
            return span / 60000.0
        if span > 600:
            return span / 60.0
        return span

    mins = g.groupby(m)[t].apply(span_to_minutes)
    mins.name = "duration_minutes"
    return mins

def gini_coefficient(x: np.ndarray) -> float:
    x = x.astype(float)
    if x.size == 0:
        return 0.0
    if np.amin(x) < 0:
        x = x - np.min(x)
    mean_x = np.mean(x)
    if mean_x == 0:
        return 0.0
    diffsum = np.abs(np.subtract.outer(x, x)).sum()
    return diffsum / (2 * len(x) * x.sum())


# =========================
# Processed-level analytics
# =========================

def gold_sign_flip_rate(df_proc: pd.DataFrame) -> Optional[Dict[str, float]]:
    """
    Gold lead sign flip rate (10 minutes -> end), using:
      columns: match_id, timestamp, Total_Gold_Difference
    """
    needed = ["match_id","timestamp","Total_Gold_Difference"]
    if not all(c in df_proc.columns for c in needed):
        return None

    df = df_proc[needed].dropna()
    if df.empty:
        return None

    # Try minutes/seconds/milliseconds thresholds automatically (choose best coverage).
    def snap(rate_divisor: float) -> pd.DataFrame:
        thr = 10.0 * rate_divisor
        sub = df[df["timestamp"] <= thr]
        if sub.empty:
            return pd.DataFrame(columns=["match_id","gold_10m"])
        sub = (sub.sort_values(["match_id","timestamp"])  # last before/at 10m
                  .groupby("match_id").tail(1)
                  .rename(columns={"Total_Gold_Difference":"gold_10m"})
                  [["match_id","gold_10m"]])
        return sub

    snap_ms  = snap(60000.0)  # ms
    snap_sec = snap(60.0)     # sec
    snap_min = snap(1.0)      # min
    candidates = [(len(snap_ms), snap_ms), (len(snap_sec), snap_sec), (len(snap_min), snap_min)]
    df_10 = max(candidates, key=lambda x: x[0])[1]

    df_end = (df.sort_values(["match_id","timestamp"])
                .groupby("match_id").tail(1)
                .rename(columns={"Total_Gold_Difference":"gold_end"})
                [["match_id","gold_end"]])

    merged = df_10.merge(df_end, on="match_id", how="inner")
    if merged.empty:
        return None

    def sign(x):
        return 0 if x == 0 else (1 if x > 0 else -1)

    s10  = merged["gold_10m"].apply(sign)
    send = merged["gold_end"].apply(sign)
    flips = (s10 != send) & ((s10 != 0) | (send != 0))

    return {
        "n_games_with_10m": int(merged.shape[0]),
        "flip_rate": float(flips.mean())
    }


# =========================
# Splits analytics
# =========================

def compute_splits_stats(splits_dir: Optional[Path]) -> Dict:
    out = {}
    if not splits_dir or not splits_dir.exists():
        return out
    for name in ["train","val","test"]:
        p = splits_dir / f"{name}.csv"
        df = safe_read_csv(p)
        if df is None:
            out[name] = {"present": False}
            continue
        out[name] = {"present": True, "rows": int(df.shape[0]), "cols": int(df.shape[1])}
        ycol = first_present(df, C_LABEL)
        if ycol:
            vc = df[ycol].value_counts(dropna=True).to_dict()
            out[name]["label_counts"] = {str(k): int(v) for k, v in vc.items()}
    return out


# =========================
# Report Writer
# =========================

def write_markdown_report(
    out_dir: Path,
    core: Dict,
    xy_stats: Dict,
    xy_addons: Dict,
    proc_stats: Dict,
    lead_dyn: Optional[Dict],
    splits_stats: Dict,
) -> Path:
    md = ["# ESE5380 Dataset Report", ""]

    md += ["## Core", ""]
    md += [f"- Timeline JSON files: **{core.get('timeline_count','N/A')}**", ""]

    if xy_stats:
        md += ["## XY Rows Summary", ""]
        for line in xy_stats.get("lines", []):
            md += [line]
        md += [""]
    if xy_addons:
        md += ["## XY Rows (Add-ons)", ""]
        for line in xy_addons.get("lines", []):
            md += [line]
        md += [""]

    if proc_stats:
        md += ["## Processed (Team-level) Summary", ""]
        for line in proc_stats.get("lines", []):
            md += [line]
        md += [""]

    if lead_dyn is not None:
        md += ["## Lead Dynamics", ""]
        md += [f"- Games with 10-min snapshot: **{lead_dyn['n_games_with_10m']}**"]
        md += [f"- Gold lead sign flip rate (10m → end): **{lead_dyn['flip_rate']:.2%}**", ""]

    if splits_stats:
        md += ["## Splits (Sizes & Label Balance)", ""]
        for name, info in splits_stats.items():
            if not info.get("present"):
                md += [f"- {name}: not found"]
                continue
            line = f"- {name}: rows={info['rows']} cols={info['cols']}"
            if "label_counts" in info:
                line += f", label_counts={info['label_counts']}"
            md += [line]
        md += [""]

    out_path = out_dir / "dataset_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return out_path


# =========================
# Main
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".", help="Project root")
    ap.add_argument("--xy", type=str, default=None, help="Path to xy_rows.csv (optional)")
    ap.add_argument("--proc", type=str, default=None, help="Path to processed featured_data CSV (optional)")
    ap.add_argument("--timeline", type=str, default=None, help="Path to timeline JSON dir (optional)")
    ap.add_argument("--splits", type=str, default=None, help="Path to splits dir containing train/val/test.csv (optional)")
    ap.add_argument("--save_plots", action="store_true", help="Save PNG plots")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = root / "results" / "eda_summary"
    ensure_dir(out_dir)

    xy_path = Path(args.xy).resolve() if args.xy else None
    proc_path = Path(args.proc).resolve() if args.proc else None
    timeline_dir = Path(args.timeline).resolve() if args.timeline else None
    splits_dir = Path(args.splits).resolve() if args.splits else None

    df_xy = safe_read_csv(xy_path)
    df_proc = safe_read_csv(proc_path)

    core = {"timeline_count": count_jsons(timeline_dir)}

    xy_lines = []
    if df_xy is not None:
        m = first_present(df_xy, C_MATCH)
        p = first_present(df_xy, C_PLAYER)
        y = first_present(df_xy, C_LABEL)

        if m:
            xy_lines.append(f"- Number of games (xy): **{df_xy[m].nunique()}**")
        if p:
            xy_lines.append(f"- Unique players: **{df_xy[p].nunique()}**")
        if y:
            y_counts = df_xy[y].value_counts(dropna=True).to_dict()
            xy_lines.append(f"- Label distribution (xy): `{y_counts}`")

        fpg = frames_per_game_from_xy(df_xy)
        if fpg is not None:
            xy_lines.append(f"- Frames/game (median / mean / max): **{fpg.median():.1f} / {fpg.mean():.1f} / {fpg.max()}**")
            if args.save_plots:
                plot_hist(fpg, "Frames per Game", "frames", out_dir / "frames_per_game_hist.png")
                xy_lines.append("- Plot: `frames_per_game_hist.png`")

        gpp = games_per_player_from_xy(df_xy)
        if gpp is not None:
            xy_lines.append(f"- Games/player (median / mean / max): **{gpp.median():.1f} / {gpp.mean():.1f} / {gpp.max()}**")
            if args.save_plots:
                plot_hist(gpp, "Games per Player", "games", out_dir / "games_per_player_hist.png")
                xy_lines.append("- Plot: `games_per_player_hist.png`")

    xy_stats = {"lines": xy_lines} if xy_lines else {}

    xy_addons_lines = []
    if df_xy is not None:
        ppg = participants_per_game_from_xy(df_xy)
        if ppg is not None:
            pct_full = (ppg == 10).mean() * 100.0
            xy_addons_lines.append(f"- Participants/game (median / mean / max): **{ppg.median():.1f} / {ppg.mean():.1f} / {ppg.max()}**")
            xy_addons_lines.append(f"- % games with 10 participants: **{pct_full:.1f}%**")
            if args.save_plots:
                plot_hist(ppg, "Participants per Game", "participants", out_dir / "participants_per_game_hist.png")
                xy_addons_lines.append("- Plot: `participants_per_game_hist.png`")

        dpg = duration_minutes_per_game(df_xy)
        if dpg is not None and dpg.notna().any():
            xy_addons_lines.append(f"- Duration (minutes): **median {dpg.median():.1f} / mean {dpg.mean():.1f} / max {dpg.max():.1f}**")
            top_long = dpg.dropna().nlargest(5).to_dict()
            top_short = dpg.dropna().nsmallest(5).to_dict()
            xy_addons_lines.append(f"- Top-5 longest (min): `{top_long}`")
            xy_addons_lines.append(f"- Top-5 shortest (min): `{top_short}`")
            if args.save_plots:
                plot_hist(dpg, "Game Duration (minutes)", "minutes", out_dir / "duration_minutes_hist.png")
                xy_addons_lines.append("- Plot: `duration_minutes_hist.png`")

        gpp = games_per_player_from_xy(df_xy)
        if gpp is not None and len(gpp) > 0:
            xy_addons_lines.append(f"- Player participation Gini: **{gini_coefficient(gpp.values):.3f}** (长尾越大越偏)")

    xy_addons = {"lines": xy_addons_lines} if xy_addons_lines else {}

    proc_lines = []
    lead_dyn = None
    if df_proc is not None:
        y = first_present(df_proc, C_LABEL)
        m = first_present(df_proc, C_MATCH)
        dur = first_present(df_proc, ["duration","gameDuration","game_duration","minutes","time"])

        proc_lines.append(f"- Rows / Cols: **{df_proc.shape[0]} / {df_proc.shape[1]}**")
        if m:
            proc_lines.append(f"- Unique games (processed): **{df_proc[m].nunique()}**")
        if y:
            counts = df_proc[y].value_counts(dropna=True).to_dict()
            proc_lines.append(f"- Label distribution: `{counts}`")
            if args.save_plots:
                plot_bar(counts, "Processed Label Distribution", "label", "count", out_dir / "processed_label_bar.png")
                proc_lines.append("- Plot: `processed_label_bar.png`")
        if dur and pd.api.types.is_numeric_dtype(df_proc[dur]):
            d = df_proc[dur].dropna()
            proc_lines.append(f"- Duration (processed) (min / median / max): **{d.min():.1f} / {d.median():.1f} / {d.max():.1f}** (mean={d.mean():.1f})")

        miss = df_proc.isna().mean().sort_values(ascending=False).head(20)
        if miss.shape[0] > 0:
            proc_lines.append("- Missingness top-20:")
            proc_lines += [f"  - {k}: {v:.1%}" for k, v in miss.to_dict().items()]

        lead_dyn = gold_sign_flip_rate(df_proc)

    proc_stats = {"lines": proc_lines} if proc_lines else {}

    splits_dir = Path(args.splits).resolve() if args.splits else None
    splits_stats = compute_splits_stats(splits_dir)


    ensure_dir(out_dir)
    with open(out_dir / "core_stats.json", "w", encoding="utf-8") as f:
        json.dump({"timeline_count": core["timeline_count"]}, f, indent=2, ensure_ascii=False)
    if xy_stats:
        with open(out_dir / "xy_stats.json", "w", encoding="utf-8") as f:
            json.dump(xy_stats, f, indent=2, ensure_ascii=False)
    if xy_addons:
        with open(out_dir / "xy_addons.json", "w", encoding="utf-8") as f:
            json.dump(xy_addons, f, indent=2, ensure_ascii=False)
    if proc_stats:
        with open(out_dir / "processed_stats.json", "w", encoding="utf-8") as f:
            json.dump(proc_stats, f, indent=2, ensure_ascii=False)
    if splits_stats:
        with open(out_dir / "splits_stats.json", "w", encoding="utf-8") as f:
            json.dump(splits_stats, f, indent=2, ensure_ascii=False)
    if lead_dyn is not None:
        with open(out_dir / "lead_dynamics.json", "w", encoding="utf-8") as f:
            json.dump(lead_dyn, f, indent=2, ensure_ascii=False)

    report_path = write_markdown_report(
        out_dir=out_dir,
        core=core,
        xy_stats=xy_stats,
        xy_addons=xy_addons,
        proc_stats=proc_stats,
        lead_dyn=lead_dyn,
        splits_stats=splits_stats,
    )

    print(f"[OK] Report written to: {report_path}")


if __name__ == "__main__":
    main()
