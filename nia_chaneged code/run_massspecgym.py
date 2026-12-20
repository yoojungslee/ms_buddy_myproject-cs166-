"""Compare retained MS-BUDDY candidates on a local MassSpecGym dataset."""

import argparse
from importlib.metadata import version
from pathlib import Path
import re

import numpy as np
import pandas as pd
from msbuddy import Msbuddy, MsbuddyConfig, cand
from msbuddy.base import Formula, MetaFeature, Spectrum


def read_table(path):
    suffixes = path.suffixes
    if suffixes[-1:] == [".parquet"]:
        return pd.read_parquet(path)
    separator = "\t" if ".tsv" in suffixes else ","
    return pd.read_csv(path, sep=separator)


def build_loss_index(path):
    table = read_table(path)
    if "formula" not in table:
        raise ValueError(f"{path}: expected a formula column")
    formulas = [
        Formula.from_string(str(value).strip(), charge=0)
        for value in table["formula"].dropna().unique()
        if str(value).strip()
    ]
    if not formulas:
        raise ValueError(f"{path}: formula column is empty")
    formulas.sort(key=lambda formula: formula.mass)
    return np.asarray([formula.mass for formula in formulas], dtype=np.float64), formulas


def parse_peaks(value):
    if isinstance(value, str):
        tokens = re.split(r"[\s,;]+", value.strip().strip("[]").strip())
        value = [token for token in tokens if token]
    return np.asarray(value, dtype=float)


def load_spectra(path, fold, limit):
    table = read_table(path)
    required = {"identifier", "mzs", "intensities", "precursor_mz", "adduct", "formula", "fold"}
    if missing := required - set(table):
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")

    folds = table["fold"].astype(str).str.strip().str.lower()
    accepted = {"val", "valid", "validation"} if fold == "val" else {"test"}
    rows = table.loc[folds.isin(accepted) & table["adduct"].isin(["[M+H]+", "[M-H]-"])]
    rows = rows.sort_values("identifier")
    if limit:
        rows = rows.head(limit)
    if rows.empty:
        raise ValueError(f"No supported spectra found for fold {fold!r}")
    if rows["identifier"].duplicated().any():
        raise ValueError("Selected spectrum identifiers must be unique")
    return list(rows.itertuples(index=False))


def make_feature(row):
    mzs = parse_peaks(row.mzs)
    intensities = parse_peaks(row.intensities)
    if (mzs.ndim != 1 or mzs.shape != intensities.shape or not mzs.size
            or not np.isfinite(mzs).all() or not np.isfinite(intensities).all()):
        raise ValueError(f"Invalid peak arrays for {row.identifier}")
    return MetaFeature(
        identifier=row.identifier,
        mz=float(row.precursor_mz),
        charge=1 if row.adduct == "[M+H]+" else -1,
        adduct=row.adduct,
        ms2=Spectrum(mzs, intensities),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path, required=True, help="MassSpecGym TSV, CSV, or Parquet")
    parser.add_argument("--common", type=Path, required=True, help="Phase 2 table with a formula column")
    parser.add_argument("--combined", type=Path, required=True, help="Phase 3 table with a formula column")
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=20, help="Spectra to evaluate, with 0 for all")
    parser.add_argument("--output", type=Path, default=Path("massspecgym_abc.csv"))
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if version("msbuddy") != "1.1.0" or not hasattr(cand, "_query_neutral_losses"):
        parser.error(f"Expected patched MS-BUDDY 1.1.0 cand.py. Imported {cand.__file__}")

    spectra = load_spectra(args.spectra, args.fold, args.limit)
    truth = {
        row.identifier: tuple(Formula.from_string(str(row.formula)).array)
        for row in spectra
    }
    common = build_loss_index(args.common)
    combined = build_loss_index(args.combined)

    results = []
    for mode in ("A", "B", "C"):
        buddy = Msbuddy(MsbuddyConfig(parallel=False))
        buddy._dependencies.update(
            loss_mode=mode, common_loss_index=common, combined_loss_index=combined
        )
        buddy.add_data([make_feature(row) for row in spectra])
        buddy.annotate_formula()
        for feature in buddy.data:
            candidates = feature.candidate_formula_list or []
            keys = {tuple(candidate.formula.array) for candidate in candidates}
            results.append({
                "identifier": feature.identifier,
                "fold": args.fold,
                "mode": mode,
                "retained_hit": truth[feature.identifier] in keys,
                "retained_candidate_count": len(keys),
            })

    frame = pd.DataFrame(results)
    frame.to_csv(args.output, index=False)
    print(frame.groupby("mode")[["retained_hit", "retained_candidate_count"]].mean())
    hits = frame.pivot(index="identifier", columns="mode", values="retained_hit")
    for before, after in (("A", "B"), ("B", "C"), ("A", "C")):
        rescued = (~hits[before] & hits[after]).sum()
        lost = (hits[before] & ~hits[after]).sum()
        print(f"{before} -> {after}: rescued={rescued}, lost={lost}")
    print(f"Saved {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
