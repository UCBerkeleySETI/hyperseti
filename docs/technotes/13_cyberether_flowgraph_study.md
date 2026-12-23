# Porting `hyperseti` to CyberEther

**a design study on the CyberEther flowgraph model**

*Note ID: TN-13 · Published: 18 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Both `hyperseti` and CyberEther (2.1.0, commit `73199898`) treat the GPU as their primary compute engine, which raises a natural architectural question: should `hyperseti` be ported to CyberEther's graphical flowgraph model? This note summarizes the feasibility study completed in December 2026 (`design/hyperseti_cyberether_study.md`) for `hyperseti` developers who know radio SETI and CUDA. It has three goals:

1. Map each `hyperseti` pipeline stage onto CyberEther's block and module contract.
2. Identify the architectural mismatches that govern a port.
3. Recommend a practical path forward and record why a full survey port is rejected.

The conclusion is plain: a full survey port is a poor fit, because `hyperseti` is a batch search with data-dependent loops and variable-length tabular output, whereas CyberEther is an acyclic, fixed-shape streaming engine designed around live display. Two narrower paths remain worthwhile (both not yet implemented): wrapping `hyperseti`'s CuPy stages in CyberEther Python blocks for interactive exploration (1–2 person-weeks), or packaging the CUDA kernels as a native plugin if live real-time spectrometer searching becomes a goal (4–8 person-weeks). This echoes an earlier 2023 experiment (`hyperfrost`, a Bifrost streaming prototype merged in July 2023 and removed in December 2025 under commit `4842fe0`), which similarly showed that batch gulp processing fits offline filterbank surveys better than streaming graph frameworks.

## 2. Stage mapping and scale

A standard Breakthrough Listen observation illustrates the tensor sizes involved. On the Voyager 1 test file ($16 \times 1 \times 1\,048\,576$ channels, 2.79 Hz channel width, 18.25 s integrations, $\pm 10\text{ Hz\,s}^{-1}$ drift search), `plan_stepped` produces 195 drift trials and `plan_optimal` produces 2091. A single $2^{18}$-channel dedoppler plane occupies 204 MB (`stepped`) or 2.19 GB (`optimal`), roughly $270\times$ wider than a 4K display.

Mapping all thirteen `hyperseti` stages (from `.fil`/`.h5` bitshuffle loading through preprocessing, dedoppler, smearing correction, peak finding, iterative blanking, merging, screening, cadence search, and four output formats) onto CyberEther 2.1.0 shows that only two capabilities exist natively today: tensor attributes for metadata and rank-2/3 `frame` display (on CPU, requiring prior max-pool downsampling). Every search-specific operation would require new code, either in CyberEther's zero-copy CuPy Python block or as new C++/NVRTC or Samurai modules.

## 3. Five architectural mismatches

Five structural differences argue against rebuilding `hyperseti`'s batch pipeline inside CyberEther:

1. Data-dependent loops: `hyperseti` runs `n_boxcar × n_blank` passes per gulp, stops blanking early when no new hits appear, and feeds blanked hits back into the input. CyberEther graphs are acyclic; unrolling three blanking passes with two boxcars at $2^{20}$ channels (`stepped`) would pre-allocate 4.9 GB of dedoppler planes, while hiding the loop inside one Python block forfeits the flowgraph abstraction.
2. Variable-length tabular output: CyberEther tensors have fixed shapes fixed at block creation, so variable-length hit tables must be packed into fixed overflow-checked buffers, while downstream Pandas merging, screening, and cadence search gain nothing from a flowgraph.
3. No clean batch exit: CyberEther's `--headless` mode still requires a Vulkan or Metal renderer and provides no end-of-stream termination signal for non-looping file readers, making automated multi-thousand-file survey jobs awkward.
4. Display reduction gap: displaying a $195 \times 2^{20}$ dedoppler plane requires a channel-block max-pool reduction that CyberEther's native `arithmetic` module lacks.
5. Stream synchronization and workspace copies: although CuPy arrays cross into CyberEther's Python block without host copies, `DedopplerMan.execute` writes into its own workspace (requiring a 204 MB device-to-device copy per gulp) and runs on CuPy's current stream rather than CyberEther's segment stream, requiring explicit synchronization.

## 4. Recommended options

| Option | Architecture | Rough effort (person-weeks) | Main benefit | Main cost |
| :--- | :--- | :---: | :--- | :--- |
| A. Single Python block | Entire `GulpPipeline` in one Python block | 0.5–1 | Live display during search | No graph benefit; file writes are side effects |
| B. Python block per stage | Source, dedoppler, max-pool, and hit sink as CuPy blocks | 1–2 | Interactive threshold/drift explorer | Loops stay inside blocks; extra device copy |
| C. Native CUDA `.cep` plugin | C++/NVRTC modules for dedoppler, DDSK, peak find, plus `BUFFERED` accumulator | 4–8 | Real-time live spectrometer search without Python | Duplicates kernels in C++; tied to exact CyberEther build |
| D. Samurai modules | Same as C, written in Samurai | 6–12 | Runs on Vulkan and Metal (non-NVIDIA GPUs) | Dedoppler loop and argmax support needs verifying |

*Table 1. Integration routes evaluated for `hyperseti` and CyberEther 2.1.0. Effort values are rough single-developer estimates, not measurements; a full survey rewrite is deliberately excluded.*

## 5. Conclusions and next steps

`hyperseti` should remain a standalone Python/CUDA package for batch SETI surveys. If an interactive explorer is wanted (Option B, not yet implemented), implementation would require four steps:

1. Build CyberEther 2.1.0 with `-Dpython=true` and verify `hyperseti` imports cleanly from the workspace `pixi` environment.
2. Allow `DedopplerMan.execute` and `PeakFinderMan` to write into caller-supplied output buffers on a specified CUDA stream, eliminating the 204 MB copy and global synchronization.
3. Implement source, dedoppler, max-pool, and hit-sink Python blocks publishing gulp and drift-plan metadata as tensor attributes (verifying floating-point attribute fidelity).
4. Verify bit-identical hit tables against `find_et` on the Voyager 1 test file.

## Disclosure

This technical note was condensed and prepared with AI assistance using Gemini Neon under human direction from `design/hyperseti_cyberether_study.md` (18 December 2026).
