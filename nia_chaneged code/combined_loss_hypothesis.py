"""Reproduce the combined-neutral-loss hypothesis analysis from an existing A/B/C run."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("val2000_halogen"))
    parser.add_argument("--spectra", type=Path, default=Path("MassSpecGym.tsv"))
    parser.add_argument("--common", type=Path, default=Path("common_loss_analysis.csv"))
    parser.add_argument("--combined", type=Path, default=Path("novel_combined_losses.csv"))
    args = parser.parse_args()

    import pandas as pd
    from msbuddy import Msbuddy, MsbuddyConfig, cand
    from msbuddy.base import Formula
    from msbuddy.query import query_fragnl_mass
    from run_massspecgym import build_loss_index, make_feature

    diag = pd.read_csv(args.results / "massspecgym_diagnostics.csv")
    stages = ["ms2_filtered_hit", "prelimit_hit", "retained_hit"]
    hits = diag.pivot(index="identifier", columns="mode", values=stages)
    if hits.isna().any().any() or set(hits.columns.get_level_values("mode")) != set("ABC"):
        raise ValueError("Expected one result per spectrum for each A/B/C mode")
    columns = ["identifier", "formula", "adduct", "precursor_mz", "mzs", "intensities"]
    spectra = pd.read_csv(args.spectra, sep="\t", usecols=columns)
    spectra = spectra.loc[spectra.identifier.isin(hits.index)]
    if len(spectra) != len(hits) or spectra.identifier.duplicated().any():
        raise ValueError("Diagnostics and spectrum IDs did not match uniquely")

    config = MsbuddyConfig(parallel=False, halogen=True)
    buddy = Msbuddy(config)
    gd = buddy._dependencies
    gd.update(common_loss_index=build_loss_index(args.common),
              combined_loss_index=build_loss_index(args.combined))
    metrics = ["b_no_loss", "combined_only_mass_match", "any_new_combined_loss",
               "new_reference_compatible_loss", "reference_pair_passes_checks"]
    peak_rows, spectrum_rows = [], []

    for row in spectra.itertuples(index=False):
        feature = make_feature(row)
        feature.data_preprocess(
            config.ppm, config.ms1_tol, config.ms2_tol, config.isotope_bin_mztol,
            config.max_isotope_cnt, config.rel_int_denoise_cutoff, config.top_n_per_50_da,
        )
        adduct = feature.adduct
        net = adduct.net_formula.array.astype(int)
        reference = Formula.from_string(str(row.formula)).array.astype(int) * adduct.m + net
        query_args = (adduct.pos_mode, bool(net[8] > 0), bool(net[6] > 0),
                      config.ms2_tol, config.ppm, config.db_mode, gd)
        ms1_window = feature.mz * config.ms1_tol / 1e6 if config.ppm else config.ms1_tol
        processed = feature.ms2_processed
        peaks = [] if processed is None else processed.mz_array
        spectrum_peaks = []

        for index, mz in enumerate(peaks):
            peak = float(mz)
            loss_mass = feature.mz - peak
            if loss_mass <= 0:
                continue

            # Q1. Compare mass-search results by elemental composition.
            gd["loss_mode"] = "B"
            baseline = cand._query_neutral_losses(loss_mass, *query_args) or []
            gd["loss_mode"] = "C"
            expanded = cand._query_neutral_losses(loss_mass, *query_args) or []
            b_keys = {tuple(loss.array) for loss in baseline}
            added = {tuple(loss.array): loss for loss in expanded
                     if tuple(loss.array) not in b_keys}

            # Q2. Use the reference only to test possible fragment–loss explanations.
            compatible = passes = False
            if added:
                for fragment in query_fragnl_mass(peak, True, *query_args) or []:
                    loss = added.get(tuple(reference - fragment.array))
                    if loss is None:
                        continue
                    compatible = True
                    dbe = fragment.dbe + loss.dbe
                    if (dbe % 1 != 0 and dbe >= 0 and fragment.dbe >= -0.5
                            and abs(fragment.mass + loss.mass - feature.mz) <= ms1_window):
                        passes = True
                        break

            result = dict(identifier=row.identifier, peak_index=index, peak_mz=peak,
                          observed_loss_da=loss_mass, b_no_loss=not b_keys,
                          combined_only_mass_match=not b_keys and bool(added),
                          any_new_combined_loss=bool(added),
                          new_reference_compatible_loss=compatible,
                          reference_pair_passes_checks=passes)
            peak_rows.append(result)
            spectrum_peaks.append(result)

        # Q3. Read actual candidate outcomes from the paired annotation run.
        outcomes = {f"{mode}_{stage}": bool(hits.at[row.identifier, (stage, mode)])
                    for stage in stages for mode in "ABC"}
        spectrum_rows.append(dict(
            identifier=row.identifier, adduct=row.adduct, precursor_mz=feature.mz,
            processed_peaks=len(peaks), evaluated_peaks=len(spectrum_peaks), **outcomes,
            ms2_rescued=not outcomes["B_ms2_filtered_hit"] and outcomes["C_ms2_filtered_hit"],
            **{field: any(peak[field] for peak in spectrum_peaks) for field in metrics},
        ))

    peak_df = pd.DataFrame(peak_rows, columns=[
        "identifier", "peak_index", "peak_mz", "observed_loss_da", *metrics,
    ])
    spectrum_df = pd.DataFrame(spectrum_rows)
    peak_df.to_csv(args.results / "combined_loss_peak_analysis.csv", index=False)
    spectrum_df.to_csv(args.results / "combined_loss_spectrum_analysis.csv", index=False)

    def show(label, numerator, denominator):
        rate = f" ({numerator / denominator:.2%})" if denominator else ""
        print(f"{label}: {numerator:,}/{denominator:,}{rate}")

    counts = peak_df[metrics].sum()
    show("Peaks with new C loss", counts.any_new_combined_loss, len(peak_df))
    show("B-empty peaks", counts.b_no_loss, len(peak_df))
    show("B-empty peaks filled by C", counts.combined_only_mass_match, counts.b_no_loss)
    show("Reference-compatible among newly matched peaks",
         counts.new_reference_compatible_loss, counts.any_new_combined_loss)
    show("Pair checks passed among reference-compatible peaks",
         counts.reference_pair_passes_checks, counts.new_reference_compatible_loss)
    print("\nSpectrum-level counts by Mode B MS2 outcome")
    print(spectrum_df.groupby("B_ms2_filtered_hit")[metrics + ["ms2_rescued"]].agg(
        ["size", "sum"]).to_string())

    passed = spectrum_df.loc[spectrum_df.reference_pair_passes_checks]
    for label, subset in [("All spectra", spectrum_df), ("Spectra with passing pairs", passed)]:
        print(f"\n{label}")
        for stage in stages:
            b, c = subset[f"B_{stage}"], subset[f"C_{stage}"]
            show(f"B to C recoveries at {stage}", (~b & c).sum(), len(subset))


if __name__ == "__main__":
    main()
