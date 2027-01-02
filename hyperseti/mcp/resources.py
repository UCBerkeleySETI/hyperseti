"""MCP resources (schemas, presets, bundled rules/flags/catalogs) and guided prompts."""
from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml
from mcp.server.mcpserver.exceptions import ResourceNotFoundError

from .helpers import _bundled_catalogs, _bundled_flags, _bundled_rules
from .server import mcp


# ---------------------------------------------------------------- resources

@mcp.resource('hyperseti://config/schema', mime_type='application/yaml',
              description='Every pipeline config option with its type, default and meaning')
def config_schema() -> str:
    return resources.files('hyperseti').joinpath('config', 'config_schema.yml').read_text()


@mcp.resource('hyperseti://config/preset/{name}', mime_type='application/yaml',
              description='Full config of a preset: standard, cadence, gbt or wideband')
def config_preset(name: str) -> str:
    from hyperseti.config import CONFIG_PRESETS
    if name not in CONFIG_PRESETS:
        raise ResourceNotFoundError(f"Unknown preset {name!r}; choose from {sorted(CONFIG_PRESETS)}")
    return yaml.safe_dump(CONFIG_PRESETS[name], sort_keys=False)


@mcp.resource('hyperseti://hit-table/columns', mime_type='application/yaml',
              description='Hit table columns, with units and meaning')
def hit_table_columns() -> str:
    return resources.files('hyperseti').joinpath('io', 'hit_db_schema.yml').read_text()


@mcp.resource('hyperseti://screening/rules', mime_type='application/yaml',
              description='List of bundled RFI screening rule sets')
def screening_rules_list() -> str:
    return yaml.safe_dump({'bundled_rules': _bundled_rules()}, sort_keys=False)


@mcp.resource('hyperseti://screening/rules/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled screening rule set')
def screening_rule_detail(name: str) -> str:
    from hyperseti.processing.screening import RULES_DIR
    avail = _bundled_rules()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown rule set {name!r}; choose from {avail}")
    return (Path(RULES_DIR) / f'{name}.yaml').read_text()


@mcp.resource('hyperseti://preflag/files', mime_type='application/yaml',
              description='List of bundled preflag frequency-mask files')
def preflag_files_list() -> str:
    return yaml.safe_dump({'bundled_preflag_files': _bundled_flags()}, sort_keys=False)


@mcp.resource('hyperseti://preflag/files/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled preflag file')
def preflag_file_detail(name: str) -> str:
    from hyperseti.processing.preprocess import FLAGS_DIR
    avail = _bundled_flags()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown preflag file {name!r}; choose from {avail}")
    return (Path(FLAGS_DIR) / f'{name}.yaml').read_text()


@mcp.resource('hyperseti://catalogs', mime_type='application/yaml',
              description='List of bundled known-carrier RFI/spacecraft catalogs and morphology signal classes')
def catalogs_list() -> str:
    from hyperseti.processing.classification import SIGNAL_CLASSES
    return yaml.safe_dump({
        'bundled_catalogs': _bundled_catalogs(),
        'signal_classes': list(SIGNAL_CLASSES),
    }, sort_keys=False)


@mcp.resource('hyperseti://catalogs/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled known-carrier catalog')
def catalog_detail(name: str) -> str:
    from hyperseti.processing.classification import CATALOGS_DIR
    avail = _bundled_catalogs()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown catalog {name!r}; choose from {avail}")
    return (Path(CATALOGS_DIR) / f'{name}.yaml').read_text()


# ---------------------------------------------------------------- prompts

@mcp.prompt(name='search_single_file',
            description='Guided workflow to inspect, search, classify, screen, and plot hits in one file')
def prompt_search_single_file(path: str, max_dd: float = 4.0, threshold: float = 20.0) -> str:
    return (
        f"Search the radio spectrometer file {path} for narrowband drifting signals:\n"
        f"1. Call hyperseti_status to verify GPU availability and free memory.\n"
        f"2. Call inspect_file on {path} (with max_dd={max_dd}) to check shape, channel width, "
        f"telescope, coarse channels, and GPU memory estimate (optionally call plot_spectrum to inspect bandpass/RFI).\n"
        f"3. Call get_config (preset='gbt' for Green Bank, otherwise 'standard') with "
        f"overrides={{'max_dd': {max_dd}, 'threshold': {threshold}}} to validate settings and review the pipeline flow.\n"
        f"4. Call run_search and save results to a .hitdb database (comb blanking and Stage 2 "
        f"morphology/RFI classification run by default).\n"
        f"5. Summarize the hits with read_hits(summary_only=True) to review signal_classes and rfi_sources, "
        f"optionally run classify_hits(catalogs=['satellites', 'spacecraft']) or screen_hits, "
        f"and inspect the highest-S/N passing hit with plot_hit."
    )


@mcp.prompt(name='search_cadence',
            description='Guided ON/OFF cadence workflow (ABACAD) with event plotting')
def prompt_search_cadence(directory: str, pattern: str = 'ABACAD') -> str:
    return (
        f"Run an ON/OFF ({pattern}) cadence SETI search on the files in {directory}:\n"
        f"1. Call hyperseti_status and list_files(directory={directory!r}) to locate the cadence scans.\n"
        f"2. Call inspect_file on the first scan to verify observing parameters and telescope.\n"
        f"3. Order the scans by observing time and call search_cadence with preset='gbt' (for GBT) "
        f"or 'cadence', saving both db_out and events_out.\n"
        f"4. If events are found, call plot_event for the top candidate(s). "
        f"To compare seticore, hdbscan and track, or tune tolerances without re-running GPU search, "
        f"call find_cadence_events on db_out."
    )


@mcp.prompt(name='triage_hits',
            description='CPU-only workflow to classify, filter, screen, and visually inspect existing hits')
def prompt_triage_hits(hits_path: str, data_path: str | None = None) -> str:
    data_note = f" (from {data_path})" if data_path else ""
    return (
        f"Triage existing hits in {hits_path}{data_note} without using a GPU:\n"
        f"1. If {hits_path} is a hit database, call list_observations first.\n"
        f"2. Call read_hits(summary_only=True) to understand the hit count, S/N, drift, comb, "
        f"and signal_class / rfi_source distributions.\n"
        f"3. Call classify_hits (e.g. catalogs=['satellites', 'spacecraft']) if morphology or RFI "
        f"source ID columns are missing or you want to test additional catalogs.\n"
        f"4. Call screen_hits with include_failing=True to see which RFI rules reject hits.\n"
        f"5. Use read_hits with query/offset/limit to inspect top non-zero-drift candidates, "
        f"and plot_hit (or plot_summary / plot_spectrum) to visually verify the strongest candidates."
    )
