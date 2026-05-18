"""統計 CSV 的 Label 欄位各類別筆數（單檔或資料夾內多檔）。"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_logger  # noqa: E402

logger = get_logger("scripts.count_csv_labels")

DEFAULT_ENCODINGS = ("utf-8", "latin-1", "cp1252")


def resolve_label_column(columns: list[str], name: str | None) -> str:
    if name:
        stripped = {c.strip(): c for c in columns}
        if name in stripped:
            return stripped[name]
        if name in columns:
            return name
        raise KeyError(f"找不到欄位 {name!r}，現有：{columns[:10]}...")
    for col in columns:
        if col.strip().lower() == "label":
            return col
    raise KeyError(f"找不到 Label 欄位，現有：{list(columns)}")


def count_labels_in_file(
    path: Path,
    *,
    label_column: str | None,
    encoding: str | None,
    chunksize: int,
) -> tuple[Counter[str], int, str]:
    """回傳 (各 Label 計數, 總列數, 實際使用的欄位名)。"""
    path = path.resolve()
    encodings = (encoding,) if encoding else DEFAULT_ENCODINGS
    last_err: Exception | None = None

    for enc in encodings:
        try:
            header = pd.read_csv(path, encoding=enc, nrows=0)
            col = resolve_label_column(list(header.columns), label_column)
            counts: Counter[str] = Counter()
            rows = 0
            for chunk in pd.read_csv(
                path,
                encoding=enc,
                usecols=[col],
                chunksize=chunksize,
                low_memory=False,
            ):
                series = chunk[col].astype(str).str.strip()
                counts.update(series.tolist())
                rows += len(chunk)
            return counts, rows, col
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    raise RuntimeError(f"無法讀取 {path}：{last_err}") from last_err


def collect_csv_paths(target: Path, pattern: str) -> list[Path]:
    target = target.resolve()
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(target.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{target} 下沒有符合 {pattern!r} 的檔案")
        return files
    raise FileNotFoundError(f"找不到路徑：{target}")


def format_counts_table(
    per_file: list[tuple[str, Counter[str], int]],
    total: Counter[str],
    total_rows: int,
) -> str:
    lines: list[str] = []
    for fname, counts, nrows in per_file:
        lines.append(f"\n=== {fname}（{nrows:,} 列）===")
        for lab, cnt in counts.most_common():
            pct = 100.0 * cnt / nrows if nrows else 0.0
            lines.append(f"  {lab!s:<40} {cnt:>12,}  ({pct:5.2f}%)")

    lines.append(f"\n=== 合計（{total_rows:,} 列，{len(per_file)} 個檔案）===")
    for lab, cnt in total.most_common():
        pct = 100.0 * cnt / total_rows if total_rows else 0.0
        lines.append(f"  {lab!s:<40} {cnt:>12,}  ({pct:5.2f}%)")
    return "\n".join(lines)


def write_summary_csv(
    out_path: Path,
    per_file: list[tuple[str, Counter[str], int]],
    total: Counter[str],
) -> None:
    rows: list[dict[str, object]] = []
    for fname, counts, nrows in per_file:
        for lab, cnt in counts.items():
            rows.append(
                {
                    "file": fname,
                    "label": lab,
                    "count": cnt,
                    "file_rows": nrows,
                    "pct_in_file": cnt / nrows if nrows else 0.0,
                }
            )
    for lab, cnt in total.items():
        total_rows = sum(n for _, _, n in per_file)
        rows.append(
            {
                "file": "__TOTAL__",
                "label": lab,
                "count": cnt,
                "file_rows": total_rows,
                "pct_in_file": cnt / total_rows if total_rows else 0.0,
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("摘要 CSV -> %s", out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="統計 CSV Label 欄位各類別筆數（單檔或資料夾）。",
    )
    p.add_argument(
        "path",
        type=Path,
        help="CSV 檔案路徑，或內含多個 CSV 的資料夾",
    )
    p.add_argument(
        "--label-column",
        type=str,
        default="",
        help="Label 欄位名（預設自動找名為 Label 的欄位，不分大小寫）",
    )
    p.add_argument(
        "--pattern",
        type=str,
        default="*.csv",
        help="資料夾模式下的檔名 glob（預設 *.csv）",
    )
    p.add_argument(
        "--encoding",
        type=str,
        default="",
        help="強制編碼（預設依序嘗試 utf-8、latin-1、cp1252）",
    )
    p.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="分塊讀取列數（大檔用，預設 200000）",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可選：將結果寫成摘要 CSV",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    label_col = args.label_column.strip() or None
    encoding = args.encoding.strip() or None

    paths = collect_csv_paths(args.path, args.pattern)
    per_file: list[tuple[str, Counter[str], int]] = []
    total: Counter[str] = Counter()

    for path in paths:
        logger.info("統計 %s", path.name)
        counts, nrows, used_col = count_labels_in_file(
            path,
            label_column=label_col,
            encoding=encoding,
            chunksize=args.chunksize,
        )
        per_file.append((path.name, counts, nrows))
        total.update(counts)
        logger.info("  欄位=%s 列數=%d 類別數=%d", used_col, nrows, len(counts))

    total_rows = sum(n for _, _, n in per_file)
    report = format_counts_table(per_file, total, total_rows)
    print(report)

    if args.output:
        write_summary_csv(args.output.resolve(), per_file, total)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
