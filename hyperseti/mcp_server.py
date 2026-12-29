"""MCP server entry point (re-exported from ``hyperseti.mcp``)."""
from __future__ import annotations

from .mcp import (DEFAULT_HIT_COLUMNS, INSTRUCTIONS, MAX_QUERY_EXPONENT, QUERY_FUNCTIONS, _check_output,
                  _save_hit_table, _summarize_hits, _with_hit_index, catalog_detail, catalogs_list,
                  classify_hits_tool, config_preset, config_schema, convert_hits, explain_config,
                  find_cadence_events, get_config, hit_table_columns, hyperseti_status, inspect_file,
                  inspect_observation, list_files, list_observations, main, manage_database, mcp,
                  plot_event, plot_hit, plot_spectrum, plot_summary, preflag_file_detail,
                  preflag_files_list, prompt_search_cadence, prompt_search_single_file,
                  prompt_triage_hits, query_database, read_hits, run_batch_search, run_search,
                  screen_hits_tool, screening_rule_detail, screening_rules_list, search_cadence)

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

if __name__ == '__main__':
    main()
