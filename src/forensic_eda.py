import os
import re
import numpy as np
import pandas as pd

def run_forensic_probe(data_dir="data"):
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    s = df["text"].fillna("")

    print("=" * 75)
    print("FORENSIC TYPOGRAPHY & BURSTINESS ANALYSIS ACROSS 18 LLMS")
    print("=" * 75)

    sigs = {
        "em_dash_any": s.str.contains("\u2014", regex=False),
        "em_dash_unspaced": s.str.contains("\\S\u2014\\S", regex=True),
        "em_dash_spaced": s.str.contains(" \u2014 ", regex=False),
        "en_dash": s.str.contains("\u2013", regex=False),
        "smart_apostrophe": s.str.contains("\u2019", regex=False) | s.str.contains("\u2018", regex=False),
        "smart_dquote": s.str.contains("\u201c", regex=False) | s.str.contains("\u201d", regex=False),
        "straight_dquote": s.str.contains('"', regex=False),
        "straight_squote": s.str.contains("'", regex=False),
        "double_hyphen": s.str.contains("--", regex=False),
        "semicolon": s.str.contains(";", regex=False),
        "colon": s.str.contains(":", regex=False),
        "ellipsis_uni": s.str.contains("\u2026", regex=False),
        "ellipsis_ascii": s.str.contains("...", regex=False),
        "asterisk": s.str.contains("*", regex=False),
        "parentheses": s.str.contains("(", regex=False),
        "slashes": s.str.contains("/", regex=False),
    }

    print(f"\n{'Signal':<20} | {'Overall':>7} | {'Lowest Model (Rate)':<32} | {'Highest Model (Rate)'}")
    print("-" * 98)
    for k, v in sigs.items():
        rates = v.groupby(df["model"]).mean()
        lo_m, lo_v = rates.idxmin(), rates.min()
        hi_m, hi_v = rates.idxmax(), rates.max()
        print(f"{k:<20} | {v.mean():7.3f} | {lo_m:<22} ({lo_v:.3f}) | {hi_m:<22} ({hi_v:.3f})")

    # Check exact zero rates! (Soft rules / typographic exclusions)
    print("\n[ZERO-RATE DIAGNOSTIC] Models with 0.000 usage of specific typography:")
    for k, v in sigs.items():
        rates = v.groupby(df["model"]).mean()
        zeros = rates[rates == 0.0].index.tolist()
        if zeros and rates.max() > 0.05:
            print(f"  * {k:<18}: NEVER used by {zeros}")

    # Full 18-model typographic matrix
    print("\n[PER-MODEL TYPOGRAPHIC SIGNATURE MATRIX]")
    tbl = pd.DataFrame({
        "em_unsp": sigs["em_dash_unspaced"],
        "em_sp": sigs["em_dash_spaced"],
        "smart_ap": sigs["smart_apostrophe"],
        "str_ap": sigs["straight_squote"],
        "smart_dq": sigs["smart_dquote"],
        "str_dq": sigs["straight_dquote"],
        "colon": sigs["colon"],
        "semi": sigs["semicolon"],
        "avg_len": s.str.len(),
    })
    print(tbl.groupby(df["model"]).mean().round(3).to_string())

if __name__ == "__main__":
    run_forensic_probe()
