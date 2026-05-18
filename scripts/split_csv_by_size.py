"""將大型 CSV 依檔案大小上限分割（保留表頭於每個分片）。"""
from __future__ import annotations

import argparse
from pathlib import Path


def split_csv(
    input_path: Path,
    output_dir: Path,
    *,
    max_bytes: int,
    prefix: str | None = None,
) -> list[Path]:
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = prefix or input_path.stem
    written: list[Path] = []

    with input_path.open("r", encoding="utf-8", errors="replace", newline="") as fin:
        header = fin.readline()
        if not header:
            raise ValueError(f"空檔案：{input_path}")

        part_idx = 1
        out_f = None
        current_size = 0

        def open_part(idx: int):
            path = output_dir / f"{stem}_part{idx:03d}.csv"
            f = path.open("w", encoding="utf-8", newline="")
            f.write(header)
            return f, path, len(header.encode("utf-8"))

        out_f, out_path, current_size = open_part(part_idx)
        written.append(out_path)

        for line in fin:
            line_bytes = len(line.encode("utf-8"))
            if current_size > 0 and current_size + line_bytes > max_bytes:
                out_f.close()
                part_idx += 1
                out_f, out_path, current_size = open_part(part_idx)
                written.append(out_path)

            out_f.write(line)
            current_size += line_bytes

        if out_f:
            out_f.close()

    return written


def main() -> int:
    p = argparse.ArgumentParser(description="Split CSV by max file size (bytes).")
    p.add_argument("input", type=Path, help="來源 CSV")
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="輸出資料夾（預設：與來源同目錄/<stem>_parts）",
    )
    p.add_argument(
        "--max-mb",
        type=float,
        default=100.0,
        help="每個分片上限 MB（預設 100）",
    )
    args = p.parse_args()

    inp = args.input
    if not inp.is_file():
        raise SystemExit(f"找不到檔案：{inp}")

    out_dir = args.output_dir or (inp.parent / f"{inp.stem}_parts")
    max_bytes = int(args.max_mb * 1024 * 1024)

    parts = split_csv(inp, out_dir, max_bytes=max_bytes)
    print(f"完成：{len(parts)} 個分片 -> {out_dir}")
    for path in parts:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {path.name}  {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
