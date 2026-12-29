"""MCP tools for RFI screening and Stage 2 morphology / carrier classification."""
from __future__ import annotations

from typing import Any

from .helpers import (_annotate_screen_flags, _bundled_rules, _counts, _load_hits, _not_blank,
                      _page, _records, _resolve_catalog_arg, _save_hit_table)
from .security import _check_named_file
from .server import _WRITES, _tool


@_tool(name='screen_hits', annotations=_WRITES)
def screen_hits_tool(hits_path: str, rules: str = 'gbt_seticore2', telescope: str | None = None,
                     obs_id: str | None = None, limit: int = 20, offset: int = 0,
                     include_failing: bool = False, output_path: str | None = None,
                     overwrite: bool = False) -> dict[str, Any]:
    """Apply RFI screening rules to a hit table and report what passes.

    Adds human-readable ``screen_flag_names`` on returned hits and optionally saves the
    screened table to a .csv file or hit database (.hitdb).

    Args:
        hits_path: Hit table (.csv or hit database).
        rules: Bundled rule set ('gbt_seticore2', 'multibeam') or a YAML rules file.
        telescope: Telescope name or sigproc id; default is the telescope_id column.
        obs_id: Observation in a hit database.
        limit: Number of passing (or failing) hits to return.
        offset: Row offset for pagination.
        include_failing: Also return the top failing hits with their decoded flag names.
        output_path: Optional .csv or .hitdb path to save the full screened hit table (with
            screen_pass and screen_flags columns).
        overwrite: Replace an existing output_path or observation in a hit database.

    Returns:
        n_hits, n_pass, n_failing_by_rule, passing_hits (and optionally failing_hits, output_path).
    """
    from hyperseti.processing.screening import RULES_DIR, SCREEN_FLAGS, screen_hits
    hits = _load_hits(hits_path, obs_id)
    rule_arg = _check_named_file(rules, _bundled_rules(), bundled_dir=RULES_DIR)
    screened = screen_hits(hits, rule_arg, telescope=telescope)
    flags = screened['screen_flags'].astype(int)
    passing = screened[screened['screen_pass']].sort_values('snr', ascending=False)

    saved_path = None
    if output_path is not None:
        saved_path = _save_hit_table(screened, output_path, overwrite,
                                     source_hits_path=hits_path, obs_id=obs_id)

    res: dict[str, Any] = {
        'n_hits': len(screened),
        'n_pass': len(passing),
        'n_failing_by_rule': {name: int(((flags & bit) > 0).sum()) for name, bit in SCREEN_FLAGS.items()},
        'passing_hits': _annotate_screen_flags(_records(passing, limit=limit, offset=offset)),
    }
    if include_failing:
        failing = screened[~screened['screen_pass']].sort_values('snr', ascending=False)
        res['failing_hits'] = _annotate_screen_flags(_records(failing, limit=limit, offset=offset))
    if saved_path is not None:
        res['output_path'] = saved_path
    return res


@_tool(name='classify_hits', annotations=_WRITES)
def classify_hits_tool(hits_path: str, catalogs: str | list[str] | None = 'satellites',
                       telescope: str | None = None, obs_id: str | None = None,
                       drift_tol: float = 0.05, comb_gap_mhz: float = 1.0,
                       sparse_gap_khz: float = 50.0, spacing_tol_hz: float = 15.0,
                       limit: int = 20, offset: int = 0, output_path: str | None = None,
                       overwrite: bool = False) -> dict[str, Any]:
    """Run Stage 2 component grouping, Stokes-I morphology classification, and RFI source ID (CPU only).

    Non-destructively annotates a hit table with component_id, signal_class, rfi_source,
    rfi_category, and rfi_source_confidence. Use this to re-classify existing hit tables or
    match against additional catalogs (e.g. ['satellites', 'spacecraft'] or a custom YAML/CSV).

    Args:
        hits_path: Hit table (.csv or hit database).
        catalogs: Bundled catalog name ('satellites', 'spacecraft'), YAML/CSV path, list of
            these, or None to skip RFI source matching.
        telescope: Telescope name or sigproc id; default is the telescope_id column.
        obs_id: Observation in a hit database.
        drift_tol: Base drift-rate tolerance (Hz/s) for component grouping.
        comb_gap_mhz: Max frequency gap (MHz) for cross-gulp comb stitching.
        sparse_gap_khz: Max separation (kHz) for sparse same-drift multi-tone groups.
        spacing_tol_hz: Comb-spacing tolerance (Hz) for cross-gulp comb stitching.
        limit: Number of top hits (by descending S/N) to return.
        offset: Row offset for pagination.
        output_path: Optional .csv or .hitdb path to save the classified hit table.
        overwrite: Replace an existing output_path or observation in a hit database.

    Returns:
        n_hits, n_components, signal_classes, rfi_sources, rfi_categories, paginated hits,
        and output_path when saved.
    """
    from hyperseti.processing.classification import classify_hits
    hits = _load_hits(hits_path, obs_id)
    cat_arg = _resolve_catalog_arg(catalogs)
    classified = classify_hits(
        hits,
        catalogs=cat_arg,
        telescope=telescope,
        drift_tol=drift_tol,
        comb_gap_mhz=comb_gap_mhz,
        sparse_gap_khz=sparse_gap_khz,
        spacing_tol_hz=spacing_tol_hz,
    )
    ordered = classified.sort_values('snr', ascending=False) if 'snr' in classified.columns else classified

    saved_path = None
    if output_path is not None:
        saved_path = _save_hit_table(classified, output_path, overwrite,
                                     source_hits_path=hits_path, obs_id=obs_id)

    res: dict[str, Any] = {
        'n_hits': len(classified),
        'n_components': int(classified['component_id'].nunique()) if len(classified) else 0,
        'signal_classes': _counts(classified['signal_class'].astype(str)),
        'rfi_sources': _counts(_not_blank(classified['rfi_source'])),
        'rfi_categories': _counts(_not_blank(classified['rfi_category'])),
        **_page(ordered, None, limit, offset),
    }
    if saved_path is not None:
        res['output_path'] = saved_path
    return res
