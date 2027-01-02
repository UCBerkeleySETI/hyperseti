"""MCP server package exposing hyperseti tools, resources, and prompts to AI agents."""
from __future__ import annotations

from . import resources, tools_analysis, tools_db, tools_search, tools_viz  # noqa: F401
from .helpers import DEFAULT_HIT_COLUMNS, _save_hit_table, _summarize_hits, _with_hit_index
from .resources import (catalog_detail, catalogs_list, config_preset, config_schema, hit_table_columns,
                        preflag_file_detail, preflag_files_list, prompt_search_cadence,
                        prompt_search_single_file, prompt_triage_hits, screening_rule_detail,
                        screening_rules_list)
from .security import MAX_QUERY_EXPONENT, QUERY_FUNCTIONS, _check_output
from .server import INSTRUCTIONS, main, mcp
from .tools_analysis import classify_hits_tool, screen_hits_tool
from .tools_db import (convert_hits, inspect_observation, list_observations, manage_database,
                       query_database, read_hits)
from .tools_search import (explain_config, find_cadence_events, get_config, hyperseti_status,
                           inspect_file, list_files, run_batch_search, run_search, search_cadence)
from .tools_viz import plot_event, plot_hit, plot_spectrum, plot_summary

__all__ = [
    'DEFAULT_HIT_COLUMNS', 'INSTRUCTIONS', 'MAX_QUERY_EXPONENT', 'QUERY_FUNCTIONS',
    'main', 'mcp',
    'hyperseti_status', 'list_files', 'inspect_file', 'get_config', 'explain_config',
    'run_search', 'run_batch_search', 'find_cadence_events', 'search_cadence',
    'read_hits', 'query_database', 'list_observations', 'inspect_observation',
    'manage_database', 'convert_hits',
    'screen_hits_tool', 'classify_hits_tool',
    'plot_hit', 'plot_spectrum', 'plot_event', 'plot_summary',
    'config_schema', 'config_preset', 'hit_table_columns', 'screening_rules_list',
    'screening_rule_detail', 'preflag_files_list', 'preflag_file_detail',
    'catalogs_list', 'catalog_detail',
    'prompt_search_single_file', 'prompt_search_cadence', 'prompt_triage_hits',
]
