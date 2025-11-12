#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dataset_report_scores.py
- 数据集 EDA（XY + processed）+ “Score” 指标统计（Team/Player）
- 可选：timeline 目录仅计数；splits 目录统计大小与标签分布
- 图表用 matplotlib（不依赖 seaborn），单图单绘制
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- utils ----------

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

def plot_scatter(x: pd.Series, y: pd.Series, title: str, xlabel: str, ylabel: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(5,5))
    ax.scatter(x.values, y.values, s=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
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

# ---------- columns ----------
C_MATCH  = ["match_id","gameId","game_id","matchId","matchID"]
C_FRAME  = ["frame","frame_idx","timestamp","time","minute"]
C_PLAYER = ["puuid","player_puuid","summonerPuuid","player_id","participantId","participant_id"]
C_LABEL  = ["win","result","label","target"]

# ---------- XY helpers ----------
def frames_per_game_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    f = first_present(df_xy, C_FRAME)
    if m and f:
        return (df_xy[[m, f]].drop_duplicates()
                .groupby(m)[f].nunique().rename("frame_count"))
    return None

def games_per_player_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    p = first_present(df_xy, C_PLAYER)
    if m and p:
        return (df_xy[[m, p]].drop_duplicates()
                .groupby(p)[m].nunique().rename("games_per_player"))
    return None

def participants_per_game_from_xy(df_xy: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df_xy, C_MATCH)
    p = first_present(df_xy, C_PLAYER)
    if m and p:
        return (df_xy[[m, p]].drop_duplicates()
                .groupby(m)[p].nunique().rename("participants_per_game"))
    return None

def duration_minutes_per_game(df: pd.DataFrame) -> Optional[pd.Series]:
    m = first_present(df, C_MATCH)
    t = first_present(df, ["timestamp","time","minute"])
    if not m or not t or not pd.api.types.is_numeric_dtype(df[t]):
        return None
    g = df[[m, t]].dropna()
    def span_to_minutes(s: pd.Series) -> float:
        span = float(s.max() - s.min())
        if span > 10000: return span / 60000.0
        if span > 600:   return span / 60.0
        return span
    mins = g.groupby(m)[t].apply(span_to_minutes)
    mins.name = "duration_minutes"
    return mins

def gini_coefficient(x: np.ndarray) -> float:
    x = x.astype(float)
    if x.size == 0: return 0.0
    if np.amin(x) < 0: x = x - np.min(x)
    mean_x = np.mean(x)
    if mean_x == 0: return 0.0
    diffsum = np.abs(np.subtract.outer(x, x)).sum()
    return diffsum / (2 * len(x) * x.sum())

# ---------- Scores detection ----------
TEAM_SCORE_PREFIXES = [
    "Blue_Team_Offensive_Score","Blue_Team_Defensive_Score","Blue_Team_Overall_Score",
    "Red_Team_Offensive_Score","Red_Team_Defensive_Score","Red_Team_Overall_Score",
    "Team_Offensive_Score_Diff","Team_Defensive_Score_Diff","Team_Overall_Score_Diff"
]
PLAYER_SCORE_CATEGORIES = ["Offensive","Defensive","Sustain","Resources","Mobility","Overall"]

def detect_score_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    detected = {"team": [c for c in TEAM_SCORE_PREFIXES if c in df.columns], "player": []}
    for i in range(1, 11):
        for cat in PLAYER_SCORE_CATEGORIES:
            col = f"Player{i}_{cat}_Score"
            if col in df.columns:
                detected["player"].append(col)
    return detected

# ---------- Scores stats ----------
def team_scores_summary(df: pd.DataFrame) -> Dict[str, str]:
    out_lines = []
    # Team overall levels
    if "Blue_Team_Overall_Score" in df.columns and "Red_Team_Overall_Score" in df.columns:
        b = df["Blue_Team_Overall_Score"].dropna()
        r = df["Red_Team_Overall_Score"].dropna()
        out_lines.append(f"- Blue Overall (median / mean): **{b.median():.2f} / {b.mean():.2f}**")
        out_lines.append(f"- Red Overall  (median / mean): **{r.median():.2f} / {r.mean():.2f}**")
    # Diffs summary
    for name in ["Team_Offensive_Score_Diff","Team_Defensive_Score_Diff","Team_Overall_Score_Diff"]:
        if name in df.columns and pd.api.types.is_numeric_dtype(df[name]):
            s = df[name].dropna()
            out_lines.append(f"- {name} (median / mean / min / max): **{s.median():.2f} / {s.mean():.2f} / {s.min():.2f} / {s.max():.2f}**")
            out_lines.append(f"- % frames with {name} > 0: **{(s>0).mean()*100:.1f}%**")
    return {"lines": out_lines}

def team_scores_correlations(df: pd.DataFrame) -> Dict[str, float]:
    """Pearson r between score diffs and (Total_Gold_Difference, Total_Xp_Difference)."""
    out = {}
    for target in ["Total_Gold_Difference","Total_Xp_Difference"]:
        if target not in df.columns:
            continue
        y = df[target].astype(float)
        for diff in ["Team_Offensive_Score_Diff","Team_Defensive_Score_Diff","Team_Overall_Score_Diff"]:
            if diff in df.columns and pd.api.types.is_numeric_dtype(df[diff]):
                x = df[diff].astype(float)
                xy = pd.concat([x, y], axis=1).dropna()
                if xy.shape[0] >= 3:
                    r = float(np.corrcoef(xy.iloc[:,0].values, xy.iloc[:,1].values)[0,1])
                    out[f"{diff} ↔ {target}"] = r
    return out

def player_scores_summary(df: pd.DataFrame) -> Dict[str, str]:
    """Collapse Player1..10 for each category; also report per-frame std (均衡性)."""
    lines = []
    for cat in PLAYER_SCORE_CATEGORIES:
        cols = [c for c in df.columns if c.startswith("Player") and c.endswith(f"_{cat}_Score")]
        if not cols: 
            continue
        data = df[cols].stack(dropna=True)
        lines.append(f"- Player {cat} Score (global median / mean): **{data.median():.2f} / {data.mean():.2f}**")
        per_frame_std = df[cols].std(axis=1, ddof=1)
        lines.append(f"  - Intra-frame std for {cat} (median / mean): **{per_frame_std.median():.2f} / {per_frame_std.mean():.2f}**")
    return {"lines": lines}

# ---------- Lead Dynamics ----------
def gold_sign_flip_rate(df_proc: pd.DataFrame) -> Optional[Dict[str, float]]:
    needed = ["match_id","timestamp","Total_Gold_Difference"]
    if not all(c in df_proc.columns for c in needed):
        return None
    df = df_proc[needed].dropna()
    if df.empty: return None
    def snap(rate_divisor: float) -> pd.DataFrame:
        thr = 10.0 * rate_divisor
        sub = df[df["timestamp"] <= thr]
        if sub.empty: return pd.DataFrame(columns=["match_id","gold_10m"])
        sub = (sub.sort_values(["match_id","timestamp"])
                 .groupby("match_id").tail(1)
                 .rename(columns={"Total_Gold_Difference":"gold_10m"})
                 [["match_id","gold_10m"]])
        return sub
    snap_ms  = snap(60000.0)
    snap_sec = snap(60.0)
    snap_min = snap(1.0)
    df_10 = max([(len(snap_ms), snap_ms),(len(snap_sec), snap_sec),(len(snap_min), snap_min)], key=lambda x:x[0])[1]
    df_end = (df.sort_values(["match_id","timestamp"])
                .groupby("match_id").tail(1)
                .rename(columns={"Total_Gold_Difference":"gold_end"})
                [["match_id","gold_end"]])
    merged = df_10.merge(df_end, on="match_id", how="inner")
    if merged.empty: return None
    def sign(x): return 0 if x == 0 else (1 if x > 0 else -1)
    s10  = merged["gold_10m"].apply(sign)
    send = merged["gold_end"].apply(sign)
    flips = (s10 != send) & ((s10 != 0) | (send != 0))
    return {"n_games_with_10m": int(merged.shape[0]), "flip_rate": float(flips.mean())}

# ---------- Splits ----------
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

# ---------- Writer ----------
def write_markdown_report(out_dir: Path, blocks: Dict[str, List[str]]) -> Path:
    md = ["# ESE5380 Dataset Report", ""]
    order = ["Core","XY Rows Summary","XY Rows (Add-ons)",
             "Processed (Team-level) Summary","Scores (Team)","Scores (Team ↔ Gold/XP Correlation)",
             "Scores (Player)","Lead Dynamics","Splits (Sizes & Label Balance)","Auto Notes"]
    for key in order:
        if key in blocks and blocks[key]:
            md += [f"## {key}", ""]
            md += blocks[key]
            md += [""]
    out_path = out_dir / "dataset_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return out_path

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".", help="Project root")
    ap.add_argument("--xy", type=str, default=None, help="Path to xy_rows.csv (optional)")
    ap.add_argument("--proc", type=str, default=None, help="Path to processed featured_data CSV (with scores)")
    ap.add_argument("--timeline", type=str, default=None, help="Path to timeline JSON dir (optional)")
    ap.add_argument("--splits", type=str, default=None, help="Path to splits dir containing train/val/test.csv (optional)")
    ap.add_argument("--save_plots", action="store_true", help="Save PNG plots")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = root / "results" / "eda_summary"
    ensure_dir(out_dir)

    df_xy = safe_read_csv(Path(args.xy).resolve() if args.xy else None)
    df_proc = safe_read_csv(Path(args.proc).resolve() if args.proc else None)

    blocks: Dict[str, List[str]] = {}
    # Core
    blocks["Core"] = [f"- Timeline JSON files: **{count_jsons(Path(args.timeline).resolve() if args.timeline else None)}**"]

    # XY summary
    xy_lines = []
    if df_xy is not None:
        m = first_present(df_xy, C_MATCH)
        p = first_present(df_xy, C_PLAYER)
        y = first_present(df_xy, C_LABEL)
        if m: xy_lines.append(f"- Number of games (xy): **{df_xy[m].nunique()}**")
        if p: xy_lines.append(f"- Unique players: **{df_xy[p].nunique()}**")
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
    if xy_lines:
        blocks["XY Rows Summary"] = xy_lines

    # XY add-ons
    xy_addons = []
    if df_xy is not None:
        ppg = participants_per_game_from_xy(df_xy)
        if ppg is not None:
            pct_full = (ppg == 10).mean() * 100.0
            xy_addons.append(f"- Participants/game (median / mean / max): **{ppg.median():.1f} / {ppg.mean():.1f} / {ppg.max()}**")
            xy_addons.append(f"- % games with 10 participants: **{pct_full:.1f}%**")
            if args.save_plots:
                plot_hist(ppg, "Participants per Game", "participants", out_dir / "participants_per_game_hist.png")
                xy_addons.append("- Plot: `participants_per_game_hist.png`")
        dpg = duration_minutes_per_game(df_xy)
        if dpg is not None and dpg.notna().any():
            xy_addons.append(f"- Duration (minutes): **median {dpg.median():.1f} / mean {dpg.mean():.1f} / max {dpg.max():.1f}**")
            if args.save_plots:
                plot_hist(dpg, "Game Duration (minutes)", "minutes", out_dir / "duration_minutes_hist.png")
                xy_addons.append("- Plot: `duration_minutes_hist.png`")
        gpp = games_per_player_from_xy(df_xy)
        if gpp is not None and len(gpp) > 0:
            xy_addons.append(f"- Player participation Gini: **{gini_coefficient(gpp.values):.3f}** (长尾越大越偏)")
    if xy_addons:
        blocks["XY Rows (Add-ons)"] = xy_addons

    # Processed + Scores
    proc_lines = []
    scores_team_lines = []
    scores_corr_lines = []
    scores_player_lines = []
    lead_dyn_lines = []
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
        blocks["Processed (Team-level) Summary"] = proc_lines

        detected = detect_score_columns(df_proc)

        if detected["team"]:
            tstats = team_scores_summary(df_proc)
            if tstats["lines"]:
                scores_team_lines += tstats["lines"]
                for name in ["Team_Offensive_Score_Diff","Team_Defensive_Score_Diff","Team_Overall_Score_Diff"]:
                    if name in df_proc.columns and args.save_plots:
                        plot_hist(df_proc[name], f"{name} Distribution", name, out_dir / f"{name}_hist.png")
                        scores_team_lines.append(f"- Plot: `{name}_hist.png`")
            blocks["Scores (Team)"] = scores_team_lines

            corrs = team_scores_correlations(df_proc)
            if corrs:
                for k, v in corrs.items():
                    scores_corr_lines.append(f"- {k}: **r={v:.3f}**")
                if "Team_Overall_Score_Diff" in df_proc.columns and "Total_Gold_Difference" in df_proc.columns and args.save_plots:
                    xy = df_proc[["Team_Overall_Score_Diff","Total_Gold_Difference"]].dropna()
                    if xy.shape[0] > 5:
                        plot_scatter(xy["Team_Overall_Score_Diff"], xy["Total_Gold_Difference"],
                                     "Team Overall Score Diff vs Gold Diff",
                                     "Team_Overall_Score_Diff","Total_Gold_Difference",
                                     out_dir / "overall_scorediff_vs_golddiff.png")
                        scores_corr_lines.append("- Plot: `overall_scorediff_vs_golddiff.png`")
                blocks["Scores (Team ↔ Gold/XP Correlation)"] = scores_corr_lines

        if detected["player"]:
            pstats = player_scores_summary(df_proc)
            if pstats["lines"]:
                scores_player_lines += pstats["lines"]
                cols = [c for c in df_proc.columns if c.startswith("Player") and c.endswith("_Overall_Score")]
                if cols and args.save_plots:
                    collapsed = df_proc[cols].stack(dropna=True)
                    plot_hist(collapsed, "Player Overall Score (All Players, All Frames)", "score", out_dir / "player_overall_score_hist.png")
                    scores_player_lines.append("- Plot: `player_overall_score_hist.png`")
            blocks["Scores (Player)"] = scores_player_lines

        ld = gold_sign_flip_rate(df_proc)
        if ld is not None:
            lead_dyn_lines.append(f"- Games with 10-min snapshot: **{ld['n_games_with_10m']}**")
            lead_dyn_lines.append(f"- Gold lead sign flip rate (10m → end): **{ld['flip_rate']:.2%}**")
            blocks["Lead Dynamics"] = lead_dyn_lines

    splits_stats = compute_splits_stats(Path(args.splits).resolve() if args.splits else None)
    if splits_stats:
        lines = []
        for name, info in splits_stats.items():
            if not info.get("present"):
                lines.append(f"- {name}: not found")
            else:
                base = f"- {name}: rows={info['rows']} cols={info['cols']}"
                if "label_counts" in info:
                    base += f", label_counts={info['label_counts']}"
                lines.append(base)
        blocks["Splits (Sizes & Label Balance)"] = lines

    blocks["Auto Notes"] = [
        "- 少量玩家参与大量比赛 → 按玩家分层切分或在CV中控制泄漏。",
        "- 标签不平衡 → 使用 class weighting / focal loss。",
        "- 长局（frames 多） → 注意截断与 padding。",
        "- `*_Last_Time_Frame` 缺失属于首帧边界；建议丢首帧或以 0 填补。",
        "- 已纳入 Scores：建议与 Gold/XP 联合做时序建模，并做消融只用 Score 差分。"
    ]

    out_dir = root / "results" / "eda_summary"
    ensure_dir(out_dir)
    report_path = write_markdown_report(out_dir, blocks)
    print(f"[OK] Report written to: {report_path}")

if __name__ == "__main__":
    main()
