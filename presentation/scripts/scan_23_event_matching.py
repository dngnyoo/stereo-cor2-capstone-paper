#!/usr/bin/env python
"""Slide 23 preparation: find the E12 event-matching outputs and the 2010-12-12 records.

Read only. Walks ~/cor2_evaluation/e12 for csv/parquet/json files whose name mentions
match, pair, assignment, agreement or event, and prints for each: path, size, columns.
For tables, prints the rows that mention 2010-12-12 (any column, either date spelling),
so the slide figure can be built from the exact matching the thesis reports
(120 min, 30 deg CPA, one-to-one; Ch. 5-6).
Also prints any summary that holds the thesis Dice values (0.2382, 0.2276, 0.2234).
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path.home() / "cor2_evaluation/e12"
KEYS = re.compile(r"match|pair|assign|agree|event|dice", re.I)
DAY = re.compile(r"2010-12-12|20101212|2010/12/12")
DICE = ("0.2382", "0.2276", "0.2234")


def read(p):
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False)


def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and p.suffix in (".csv", ".parquet", ".json", ".md", ".txt") and KEYS.search(p.name))
    print(len(files), "candidate files under", ROOT)
    for p in files:
        mb = p.stat().st_size / 1e6
        print(f"\n### {p}  ({mb:.1f} MB)")
        if p.suffix in (".json", ".md", ".txt"):
            if mb < 5:
                s = p.read_text(errors="ignore")
                hits = [d for d in DICE if d in s]
                if hits:
                    print("   contains", hits)
                    for line in s.splitlines():
                        if any(d in line for d in DICE):
                            print("   |", line[:240])
            continue
        if mb > 800:
            print("   skipped (too large)")
            continue
        try:
            df = read(p)
        except Exception as e:  # noqa: BLE001
            print("   unreadable:", e)
            continue
        print("   rows", len(df), "columns", list(df.columns))
        s = df.astype(str)
        day = df[s.apply(lambda c: c.str.contains(DAY)).any(axis=1)]
        if len(day):
            print(f"   {len(day)} rows on 2010-12-12:")
            with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 40):
                print(day.head(30).to_string(index=False))
        dice = df[s.apply(lambda c: c.str.startswith(DICE)).any(axis=1)]
        if len(dice):
            print("   rows with thesis Dice values:")
            with pd.option_context("display.width", 300, "display.max_columns", 40):
                print(dice.head(10).to_string(index=False))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
