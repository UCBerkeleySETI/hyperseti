# AI agent integration and MCP server

**AI agent support and the `hyperseti-mcp` server**

*Note ID: TN-19 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Operating a radio SETI pipeline interactively involves recurring multi-step workflows: checking GPU availability, inspecting filterbank headers, tuning YAML configs, running searches or cadences, screening hits, querying Parquet databases, and inspecting waterfall plots. In `hyperseti` 2.0.0 (commits `cb94e19`, `919f4bf`, and `aa0f401`), the repository added three layers of agent support: developer guidance in `AGENTS.md`, a user-facing Agent Skill in `skills/hyperseti/`, and a Model Context Protocol (MCP) server (`hyperseti/mcp_server.py`, entry point `hyperseti-mcp`). This note records the server's architecture, safety controls, and design lessons from agent evaluation.

## 2. Server surface and GPU/CPU separation

`hyperseti-mcp` exposes 21 tools, 9 read-only `hyperseti://` resources, and 3 workflow prompts over `stdio` (default for subprocess clients) or `streamable-http` (`--transport streamable-http --port 8765`), requiring the optional `mcp` extra (`pip install "hyperseti[mcp]"`).

The tool surface deliberately separates GPU-bound search execution from CPU-only inspection and analysis:

- Discovery and configuration (CPU): `hyperseti_status`, `list_files`, `inspect_file`, `get_config`, and `explain_config` let an agent check presets, bundled screening/preflag rules, carrier catalogs, flagging methods, rest frames, active pipeline flow, and individual schema keys without ingesting the full YAML schema into context.
- Search execution (GPU): `run_search`, `run_batch_search`, and `search_cadence` require CuPy and acquire a process-wide `_gpu_lock` so concurrent agent tool calls cannot oversubscribe GPU memory and crash with out-of-memory errors.
- Database, classification, screening, cadence, and plotting (CPU): `list_observations`, `inspect_observation`, `read_hits`, `query_database`, `manage_database`, `classify_hits`, `screen_hits`, `find_cadence_events`, `plot_hit`, `plot_spectrum`, `plot_event`, `plot_summary`, and `convert_hits` operate directly on Parquet `.hitdb` directories, CSVs, and `.dat` files and return PNG images (with `MPLBACKEND=Agg`) or structured JSON summaries.

Nine read-only resources (`hyperseti://config/schema`, `config/preset/{name}`, `hit-table/columns`, `screening/rules`, `screening/rules/{name}`, `preflag/files`, `preflag/files/{name}`, `catalogs`, and `catalogs/{name}`) expose static reference data on demand, keeping tool payloads compact.

## 3. Safety, sandboxing, and error handling

Four design choices make the server safe and reliable under autonomous tool use:

1. Directory sandboxing (`HYPERSETI_MCP_ROOTS`): setting `HYPERSETI_MCP_ROOTS` to a colon-separated list of directories restricts every file read and write via `_check_path` and `_check_output` after resolving symlinks; omitting it allows normal user-accessible paths.
2. Read-only home compatibility (`_ensure_writable_caches`): before importing CuPy or Matplotlib, the server checks whether `$HOME` is writable and redirects `CUPY_CACHE_DIR` and `MPLCONFIGDIR` to a per-UID temporary directory so execution succeeds inside Linux sandboxes.
3. Actionable errors (`_tool` wrapper): anticipated operational exceptions (`ValueError`, `KeyError`, `OSError`, `RuntimeError`, `MemoryError`, and similar) are converted to MCP `ToolError` messages rather than opaque SDK tracebacks, enabling agents to inspect bad paths, invalid config keys, or missing GPUs and self-correct.
4. S/N calibration guardrail: the server `INSTRUCTIONS` block explicitly warns agents that `hyperseti` S/N values are calibrated to a local matched filter and are not directly comparable to `turboSETI` or `seticore` (see [TN-14](14_pipeline_comparison.md)).

## 4. Limitations

`hyperseti-mcp` serializes GPU searches within one process via `_gpu_lock`; it does not coordinate GPU allocation across multiple independent server processes or cluster job schedulers. Authentication for `streamable-http` mode is not built into the server, so HTTP transport should remain bound to localhost or sit behind an authenticated reverse proxy.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti/mcp_server.py`, `design/hyperseti_2.0.0_pr.md`, and commits `cb94e19`, `919f4bf`, and `aa0f401`.
