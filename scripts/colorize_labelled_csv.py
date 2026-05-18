"""依 CIC ``Label`` 欄位產生可瀏覽的 HTML 色碼預覽（大檔僅抽樣列，避免 Excel 過大）。

用法：
    python -m scripts.colorize_labelled_csv
    python -m scripts.colorize_labelled_csv --input-dir data/raw/GeneratedLabelledFlows/TrafficLabelling_
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CIC-IDS-2017 常見標籤色（淺底 + 深字，方便長時間閱讀）
LABEL_COLORS: dict[str, str] = {
    "BENIGN": "#d4edda",
    "Bot": "#c3e6cb",
    "DDoS": "#f8d7da",
    "DoS Hulk": "#f5c6cb",
    "DoS GoldenEye": "#f1aeb5",
    "DoS slowloris": "#e8a4ad",
    "DoS Slowhttptest": "#dc8f9a",
    "Heartbleed": "#e2d5f1",
    "FTP-Patator": "#fff3cd",
    "SSH-Patator": "#ffe8a1",
    "Web Attack – Brute Force": "#cce5ff",
    "Web Attack – XSS": "#b8daff",
    "Web Attack – Sql Injection": "#9ec5fe",
    "Infiltration": "#d1ecf1",
    "PortScan": "#ffeeba",
}
DEFAULT_COLOR = "#f0f0f0"

PREVIEW_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
    "Flow Duration",
    "Label",
]


def _normalize_label(raw: object) -> str:
    s = str(raw).strip()
    if s.lower() in ("nan", "none", ""):
        return "(empty)"
    # 部分檔案 Web Attack 分隔符為 cp1252 en-dash
    return s.replace("\x96", "–").replace("\u2013", "–")


def _color_for(label: str) -> str:
    return LABEL_COLORS.get(label, DEFAULT_COLOR)


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def label_counts(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)
    df = _strip_columns(df)
    lab = df["Label"].map(_normalize_label)
    return lab.value_counts()


def sample_preview(
    csv_path: Path,
    *,
    max_per_label: int,
    max_total: int,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)
    df = _strip_columns(df)
    df["Label"] = df["Label"].map(_normalize_label)

    cols = [c for c in PREVIEW_COLUMNS if c in df.columns]
    parts: list[pd.DataFrame] = []
    total = 0
    for lab in sorted(df["Label"].unique(), key=str):
        sub = df.loc[df["Label"] == lab]
        n = min(max_per_label, len(sub))
        if n <= 0:
            continue
        take = sub.head(n) if max_per_label >= len(sub) else sub.sample(n=n, random_state=42)
        parts.append(take[cols])
        total += len(take)
        if total >= max_total:
            break

    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_total:
        out = out.iloc[:max_total]
    return out


def _legend_html(labels: list[str]) -> str:
    items = []
    for lab in labels:
        bg = _color_for(lab)
        items.append(
            f'<span class="badge" style="background:{bg}">{html.escape(lab)}</span>'
        )
    return " ".join(items)


def _table_html(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p>（無預覽資料）</p>"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        lab = _normalize_label(row.get("Label", ""))
        bg = _color_for(lab)
        cells = "".join(
            f"<td>{html.escape(str(row[c]))}</td>" for c in df.columns
        )
        rows.append(f'<tr style="background:{bg}">{cells}</tr>')
    body = "\n".join(rows)
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>"


def write_file_report(
    csv_path: Path,
    out_path: Path,
    *,
    max_per_label: int,
    max_total: int,
) -> dict[str, int]:
    counts = label_counts(csv_path)
    preview = sample_preview(
        csv_path, max_per_label=max_per_label, max_total=max_total
    )
    labels = [_normalize_label(x) for x in counts.index.tolist()]

    count_rows = "".join(
        f'<tr style="background:{_color_for(lab)}">'
        f"<td>{html.escape(lab)}</td><td>{int(counts[lab])}</td>"
        f"<td>{100.0 * counts[lab] / counts.sum():.2f}%</td></tr>"
        for lab in counts.index
    )
    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>{html.escape(csv_path.name)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5rem; }}
h1 {{ font-size: 1.25rem; }}
.badge {{ display: inline-block; padding: 0.2rem 0.5rem; margin: 0.15rem;
  border-radius: 4px; border: 1px solid #ccc; font-size: 0.85rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.75rem; margin-top: 1rem; }}
th, td {{ border: 1px solid #ddd; padding: 0.35rem 0.5rem; text-align: left; }}
th {{ background: #333; color: #fff; position: sticky; top: 0; }}
.meta {{ color: #555; font-size: 0.9rem; }}
a {{ color: #0645ad; }}
</style>
</head>
<body>
<p><a href="index.html">← 返回索引</a></p>
<h1>{html.escape(csv_path.name)}</h1>
<p class="meta">總列數 {int(counts.sum())}；預覽最多 {max_total} 列（每類最多 {max_per_label} 列）</p>
<h2>圖例</h2>
<p>{_legend_html(labels)}</p>
<h2>各 Label 筆數</h2>
<table>
<thead><tr><th>Label</th><th>筆數</th><th>比例</th></tr></thead>
<tbody>{count_rows}</tbody>
</table>
<h2>預覽（依 Label 上色）</h2>
{_table_html(preview)}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return {str(k): int(v) for k, v in counts.items()}


def write_index(
    out_dir: Path,
    files: list[tuple[str, dict[str, int]]],
) -> None:
    rows = []
    for name, counts in files:
        total = sum(counts.values())
        badges = " ".join(
            f'<span class="badge" style="background:{_color_for(lab)}">'
            f"{html.escape(lab)}: {n}</span>"
            for lab, n in sorted(counts.items(), key=lambda x: -x[1])
        )
        rows.append(
            f"<tr><td><a href=\"{html.escape(name)}.html\">{html.escape(name)}</a></td>"
            f"<td>{total}</td><td>{badges}</td></tr>"
        )
    all_labels = sorted(
        {_normalize_label(l) for _, c in files for l in c},
        key=str,
    )
    body = "\n".join(rows)
    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>CIC Label 色碼索引</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 0.5rem; vertical-align: top; }}
th {{ background: #333; color: #fff; }}
.badge {{ display: inline-block; padding: 0.15rem 0.4rem; margin: 0.1rem;
  border-radius: 4px; border: 1px solid #ccc; font-size: 0.8rem; }}
</style>
</head>
<body>
<h1>GeneratedLabelledFlows — Label 色碼索引</h1>
<p>用瀏覽器開啟各 CSV 的 HTML 預覽；原始 CSV 未修改。</p>
<h2>全資料集圖例</h2>
<p>{_legend_html(all_labels)}</p>
<table>
<thead><tr><th>檔案</th><th>總列數</th><th>Label 分布</th></tr></thead>
<tbody>{body}</tbody>
</table>
</body>
</html>
"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="依 Label 產生 HTML 色碼預覽。")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "GeneratedLabelledFlows" / "TrafficLabelling_",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "cic_label_colored",
    )
    p.add_argument("--max-per-label", type=int, default=150)
    p.add_argument("--max-total", type=int, default=3000)
    p.add_argument(
        "--export-samples",
        action="store_true",
        help="另存小檔 CSV 至 output-dir/samples/（供編輯器 Rainbow CSV 預覽，每檔約數千列）",
    )
    p.add_argument("--sample-rows", type=int, default=4000)
    return p.parse_args()


def export_sample_csv(
    csv_path: Path,
    out_path: Path,
    *,
    n_rows: int,
) -> None:
    """抽樣寫出較小 CSV，避免 200MB+ 檔在 Cursor 無法上色。"""
    df = pd.read_csv(csv_path, encoding="latin-1", nrows=n_rows, low_memory=False)
    df = _strip_columns(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[SAMPLE] {out_path.name} ({len(df)} rows)")


def main() -> int:
    args = parse_args()
    csv_files = sorted(args.input_dir.glob("*.csv"))
    if not csv_files:
        print(f"找不到 CSV：{args.input_dir}", file=sys.stderr)
        return 1

    if args.export_samples:
        sample_dir = args.output_dir / "samples"
        for csv_path in csv_files:
            export_sample_csv(
                csv_path,
                sample_dir / csv_path.name,
                n_rows=args.sample_rows,
            )
        print(f"[DONE] 小檔樣本：{sample_dir}")

    summaries: list[tuple[str, dict[str, int]]] = []
    for csv_path in csv_files:
        stem = csv_path.stem
        out_html = args.output_dir / f"{stem}.html"
        print(f"[INFO] {csv_path.name} -> {out_html.name}")
        counts = write_file_report(
            csv_path,
            out_html,
            max_per_label=args.max_per_label,
            max_total=args.max_total,
        )
        summaries.append((stem, counts))

    write_index(args.output_dir, summaries)
    print(f"[DONE] 開啟 {args.output_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
