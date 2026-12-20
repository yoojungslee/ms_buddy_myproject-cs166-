"""Trace additional loss candidates in the MassSpecGym A/B/C pilot."""

import argparse
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from msbuddy import Msbuddy, MsbuddyConfig, cand
from msbuddy import _candidate_selection, main as buddy_main
from msbuddy.base import Formula
from msbuddy.utils import form_arr_to_str

from run_massspecgym import build_loss_index, load_spectra, make_feature


def formula_keys(candidates):
    return {tuple(candidate.formula.array) for candidate in candidates}


def diagnose(mode, spectra, truth, common, combined):
    rows = {}
    evidence = []
    active = None
    original_generate = buddy_main.gen_candidate_formula
    original_lookup = cand._query_neutral_losses
    original_query = cand.query_fragnl_mass
    original_add = cand._add_to_candidate_space_list
    original_ms2 = cand._gen_candidate_formula_from_ms2
    original_select = _candidate_selection.select_candidates

    def generate(mf, *args, **kwargs):
        nonlocal active
        active = {
            "mode": mode, "identifier": mf.identifier,
            "loss_queries": 0, "peaks_with_added_losses": 0,
            "added_loss_hits": 0, "extended_precursors": set(),
            "last_added": set(), "nl_mz": None,
        }
        try:
            return original_generate(mf, *args, **kwargs)
        finally:
            rows[mf.identifier] = active
            active = None

    def lookup(nl_mz, *args, **kwargs):
        baseline = set()

        def capture_query(*query_args, **query_kwargs):
            result = original_query(*query_args, **query_kwargs)
            baseline.update(tuple(form.array) for form in (result or []))
            return result

        with patch.object(cand, "query_fragnl_mass", capture_query):
            result = original_lookup(nl_mz, *args, **kwargs)
        added = {tuple(form.array) for form in (result or [])} - baseline
        active["loss_queries"] += 1
        active["peaks_with_added_losses"] += bool(added)
        active["added_loss_hits"] += len(added)
        active["last_added"] = added
        active["nl_mz"] = nl_mz
        return result

    def add(space, by_formula, precursor, fragment, loss, intensity, peak_index):
        if tuple(loss) in active["last_added"]:
            active["extended_precursors"].add(tuple(precursor))
            if tuple(precursor) == truth[active["identifier"]]:
                evidence.append({
                    "mode": mode, "identifier": active["identifier"],
                    "processed_peak_index": peak_index,
                    "observed_loss_da": active["nl_mz"],
                    "fragment_formula": form_arr_to_str(fragment),
                    "added_loss_formula": form_arr_to_str(loss),
                    "neutral_precursor_formula": form_arr_to_str(precursor),
                })
        return original_add(space, by_formula, precursor, fragment, loss, intensity, peak_index)

    def ms2(*args, **kwargs):
        result = original_ms2(*args, **kwargs)
        keys = formula_keys(result[0])
        active["ms2_filtered_candidates"] = len(keys)
        active["ms2_filtered_hit"] = truth[active["identifier"]] in keys
        active["extended_precursors_after_filter"] = len(keys & active["extended_precursors"])
        return result

    def select(mf, candidates, *args, **kwargs):
        keys = formula_keys(candidates)
        active["prelimit_candidates"] = len(keys)
        active["prelimit_hit"] = truth[mf.identifier] in keys
        return original_select(mf, candidates, *args, **kwargs)

    buddy = Msbuddy(MsbuddyConfig(parallel=False, halogen=True))
    buddy._dependencies.update(
        loss_mode=mode, common_loss_index=common, combined_loss_index=combined
    )
    buddy.add_data([make_feature(row) for row in spectra])
    with (
        patch.object(buddy_main, "gen_candidate_formula", generate),
        patch.object(cand, "_query_neutral_losses", lookup),
        patch.object(cand, "_add_to_candidate_space_list", add),
        patch.object(cand, "_gen_candidate_formula_from_ms2", ms2),
        patch.object(_candidate_selection, "select_candidates", select),
    ):
        buddy.annotate_formula()

    output = []
    for feature in buddy.data:
        row = rows[feature.identifier]
        row["extended_precursors_before_filter"] = len(row.pop("extended_precursors"))
        row.pop("last_added")
        row.pop("nl_mz")
        keys = formula_keys(feature.candidate_formula_list or [])
        row.update(retained_candidates=len(keys), retained_hit=truth[feature.identifier] in keys)
        output.append(row)
    return output, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spectra", "common", "combined"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if version("msbuddy") != "1.1.0" or not hasattr(cand, "_query_neutral_losses"):
        parser.error(f"Expected patched MS-BUDDY 1.1.0. Imported {cand.__file__}")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    spectra = load_spectra(args.spectra, args.fold, args.limit)
    truth = {}
    eligible = []
    exclusions = []
    for row in spectra:
        try:
            key = tuple(Formula.from_string(str(row.formula)).array)
        except ValueError as exc:
            exclusions.append({
                "identifier": row.identifier,
                "formula": row.formula,
                "adduct": row.adduct,
                "reason": str(exc),
            })
            continue
        truth[row.identifier] = key
        eligible.append(row)

    pd.DataFrame(
        exclusions, columns=["identifier", "formula", "adduct", "reason"]
    ).to_csv("massspecgym_label_exclusions.csv", index=False)
    print(f"Selected spectra: {len(spectra):,}")
    print(f"Excluded for unparseable formula labels: {len(exclusions):,}")
    print(f"Analyzed spectra: {len(eligible):,}")
    if not eligible:
        raise ValueError("No spectra with parseable formula labels")
    spectra = eligible
    common = build_loss_index(args.common)
    combined = build_loss_index(args.combined)
    results, evidence = [], []
    for mode in ("A", "B", "C"):
        rows, traces = diagnose(mode, spectra, truth, common, combined)
        results.extend(rows)
        evidence.extend(traces)

    frame = pd.DataFrame(results)
    stage_fields = ["ms2_filtered_candidates", "ms2_filtered_hit",
                    "extended_precursors_after_filter", "prelimit_candidates", "prelimit_hit"]
    frame = frame.reindex(columns=list(frame.columns) + [
        field for field in stage_fields if field not in frame.columns
    ])
    frame.to_csv("massspecgym_diagnostics.csv", index=False)
    pd.DataFrame(evidence, columns=[
        "mode", "identifier", "processed_peak_index", "observed_loss_da",
        "fragment_formula", "added_loss_formula", "neutral_precursor_formula",
    ]).to_csv("massspecgym_target_traces.csv", index=False)
    print(frame.groupby("mode")[["loss_queries", "peaks_with_added_losses",
                                  "added_loss_hits"]].sum())
    print(frame.groupby("mode")[["ms2_filtered_hit", "prelimit_hit", "retained_hit"]].mean())


if __name__ == "__main__":
    main()