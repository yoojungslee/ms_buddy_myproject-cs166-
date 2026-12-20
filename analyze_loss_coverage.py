"""Compare reference-compatible loss coverage in Mode B MS2 misses and hits."""

import argparse
from importlib.metadata import version
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from msbuddy import Msbuddy, MsbuddyConfig
from msbuddy.base import Formula
from msbuddy.query import query_fragnl_mass
from msbuddy.utils import form_arr_to_str

from run_massspecgym import make_feature, read_table


LIBRARIES = ("common", "full_double", "novel")


def key(formula):
    return tuple(map(int, formula.array))


def load_formulas(path):
    values = read_table(path)["formula"].dropna().unique()
    return {key(Formula.from_string(str(value).strip())) for value in values}


def match_controls(frame):
    """Match each miss to the nearest unused hit of the same adduct."""
    matched = []
    available = frame.loc[frame["ms2_filtered_hit"].eq(True)].copy()
    misses = frame.loc[frame["ms2_filtered_hit"].eq(False)].sort_values(
        ["precursor_mz", "identifier"]
    )
    for _, miss in misses.iterrows():
        options = available.loc[available["adduct"].eq(miss["adduct"])]
        if options.empty:
            raise ValueError(f"No unused control for {miss['identifier']}")
        distance = (options["precursor_mz"] - miss["precursor_mz"]).abs()
        control_index = distance.idxmin()
        control = available.loc[control_index]
        for group, row in (("miss", miss), ("hit", control)):
            matched.append({
                **row.to_dict(),
                "group": group,
                "pair_id": miss["identifier"],
                "control_mz_gap": float(distance.loc[control_index]),
            })
        available = available.drop(control_index)
    return pd.DataFrame(matched)


def scan_spectrum(row, buddy, libraries):
    cfg = buddy.config
    feature = make_feature(row)
    feature.data_preprocess(
        cfg.ppm, cfg.ms1_tol, cfg.ms2_tol, cfg.isotope_bin_mztol,
        cfg.max_isotope_cnt, cfg.rel_int_denoise_cutoff, cfg.top_n_per_50_da,
    )
    adduct = feature.adduct
    precursor = Formula.from_string(str(row.formula))
    ion_array = precursor.array.astype(int) * adduct.m + adduct.net_formula.array
    reference_ion = Formula._from_array(ion_array, charge=adduct.charge)
    mz = float(feature.mz)
    ms1_tol_da = mz * cfg.ms1_tol / 1e6 if cfg.ppm else cfg.ms1_tol
    error_da = abs(float(reference_ion.mass) - mz)
    peaks = feature.ms2_processed.mz_array if feature.ms2_processed else []
    detail = []

    for peak_index, peak in enumerate(peaks):
        peak = float(peak)
        observed_loss = mz - peak
        if observed_loss <= 0:
            continue
        loss_tol_da = observed_loss * cfg.ms2_tol / 1e6 if cfg.ppm else cfg.ms2_tol
        params = (adduct.pos_mode, False, False, cfg.ms2_tol, cfg.ppm,
                  cfg.db_mode, buddy._dependencies)
        fragments = query_fragnl_mass(peak, True, *params)
        if not fragments:
            continue
        standard_losses = {
            key(loss) for loss in query_fragnl_mass(observed_loss, False, *params)
        }
        seen = set()
        for fragment in fragments:
            required = ion_array - fragment.array
            if np.any(required < 0) or not np.any(required):
                continue
            loss = Formula._from_array(required, charge=0)
            loss_error = abs(float(loss.mass) - observed_loss)
            if loss_error > loss_tol_da:
                continue
            loss_key = key(loss)
            dbe_sum = fragment.dbe + loss.dbe
            dbe_pass = bool(dbe_sum % 1 != 0 and dbe_sum >= 0 and fragment.dbe >= 0)
            pair_error = abs(float(fragment.mass) + float(loss.mass) - mz)
            mass_pass = pair_error <= ms1_tol_da
            pair_key = (loss_key, float(fragment.mass))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            detail.append({
                "identifier": row.identifier, "group": row.group, "peak_index": peak_index,
                "peak_mz": peak, "fragment": form_arr_to_str(fragment.array),
                "required_loss": form_arr_to_str(required),
                "loss_error_da": loss_error, "pair_error_da": pair_error,
                "pair_dbe_pass": dbe_pass, "pair_mass_pass": mass_pass,
                "standard_search_returned_loss": loss_key in standard_losses,
                **{name: loss_key in libraries[name] for name in LIBRARIES},
            })

    viable = [item for item in detail if item["pair_dbe_pass"] and item["pair_mass_pass"]]
    compatible_peaks = {item["peak_index"] for item in detail}
    summary = {
        "identifier": row.identifier, "group": row.group, "pair_id": row.pair_id,
        "adduct": row.adduct, "formula": row.formula, "precursor_mz": mz,
        "control_mz_gap": row.control_mz_gap,
        "raw_peaks": len(feature.ms2_raw.mz_array),
        "processed_peaks": len(peaks), "ms1_error_ppm": error_da / mz * 1e6,
        "within_ms1_tolerance": error_da <= ms1_tol_da,
        "compatible_peaks": len(compatible_peaks),
        "viable_peaks": len({item["peak_index"] for item in viable}),
        **{f"{name}_peaks": len({item["peak_index"] for item in detail if item[name]})
           for name in LIBRARIES},
        **{f"{name}_viable_peaks": len({item["peak_index"] for item in viable if item[name]})
           for name in LIBRARIES},
    }
    return summary, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=Path(
        "val2000_halogen/massspecgym_diagnostics.csv"))
    parser.add_argument("--spectra", type=Path, default=Path("MassSpecGym.tsv"))
    parser.add_argument("--common", type=Path, default=Path("common_loss_analysis.csv"))
    parser.add_argument("--novel", type=Path, default=Path("novel_combined_losses.csv"))
    parser.add_argument("--output", type=Path, default=Path("val2000_halogen/loss_coverage"))
    args = parser.parse_args()
    if version("msbuddy") != "1.1.0":
        parser.error("Use the MS-BUDDY 1.1.0 environment used for the validation run.")

    diagnostic = pd.read_csv(args.diagnostics)
    b = diagnostic.loc[diagnostic["mode"].eq("B"), ["identifier", "ms2_filtered_hit"]]
    if b.empty or b["ms2_filtered_hit"].isna().any():
        parser.error("Mode B requires recorded MS2 hit status for every spectrum.")
    cols = ["identifier", "adduct", "precursor_mz", "formula", "mzs", "intensities"]
    spectra = read_table(args.spectra)[cols]
    frame = b.merge(spectra, on="identifier", validate="one_to_one")
    if len(frame) != len(b) or not frame["ms2_filtered_hit"].eq(False).any():
        parser.error("Spectrum metadata or Mode B misses are missing.")
    matched = match_controls(frame)

    common = load_formulas(args.common)
    full_double = {
        tuple(a + b for a, b in zip(first, second))
        for first, second in combinations_with_replacement(sorted(common), 2)
    }
    novel = load_formulas(args.novel)
    if not novel.issubset(full_double):
        parser.error("The novel list contains formulas beyond the supplied pairwise library.")
    libraries = {"common": common, "full_double": full_double, "novel": novel}
    print("Library sizes:", {name: len(formulas) for name, formulas in libraries.items()})

    buddy = Msbuddy(MsbuddyConfig(parallel=False, halogen=True, ppm=True, ms1_tol=5))
    summaries, pairs = [], []
    for row in matched.itertuples(index=False):
        summary, details = scan_spectrum(row, buddy, libraries)
        summaries.append(summary)
        pairs.extend(details)

    spectrum_results = pd.DataFrame(summaries)
    detail_columns = [
        "identifier", "group", "peak_index", "peak_mz", "fragment", "required_loss",
        "loss_error_da", "pair_error_da", "pair_dbe_pass", "pair_mass_pass",
        "standard_search_returned_loss", *LIBRARIES,
    ]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    spectrum_results.to_csv(output / "spectrum_coverage.csv", index=False)
    pd.DataFrame(pairs, columns=detail_columns).to_csv(output / "peak_loss_pairs.csv", index=False)

    records = []
    for group, rows in spectrum_results.groupby("group"):
        for scope, subset in (("all", rows), ("within_ms1_tolerance", rows.loc[rows["within_ms1_tolerance"]])):
            for stage, denominator, suffix in (
                ("mass_compatible", "compatible_peaks", "_peaks"),
                ("passes_pair_checks", "viable_peaks", "_viable_peaks"),
            ):
                for library in LIBRARIES:
                    hits = subset[library + suffix]
                    records.append({
                        "group": group, "scope": scope, "stage": stage, "library": library,
                        "spectra_with_match": hits.gt(0).sum(),
                        "spectra_evaluable": subset[denominator].gt(0).sum(),
                        "spectra_total": len(subset),
                        "peaks_with_match": hits.sum(),
                        "peaks_evaluable": subset[denominator].sum(),
                    })
    coverage = pd.DataFrame(records)
    coverage["spectrum_match_pct"] = 100 * coverage["spectra_with_match"].div(
        coverage["spectra_evaluable"].replace(0, np.nan)
    )
    coverage["peak_match_pct"] = 100 * coverage["peaks_with_match"].div(
        coverage["peaks_evaluable"].replace(0, np.nan)
    )
    coverage.to_csv(output / "group_coverage.csv", index=False)
    print(spectrum_results.groupby("group")[["precursor_mz", "raw_peaks",
        "processed_peaks", "ms1_error_ppm", "control_mz_gap"]].median().round(3))
    print(coverage.round(2).to_string(index=False))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
