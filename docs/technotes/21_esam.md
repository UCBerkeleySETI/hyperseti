# Efficient Summation of Arbitrary Masks (ESAM)

**potential applications in `hyperseti`**

*Note ID: TN-21 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

**Reference:** V. Gupta, K. W. Bannister, C. Flynn, & C. James (2024), *Efficient Summation of Arbitrary Masks – ESAM*, PASA / [arXiv:2412.10678](https://arxiv.org/abs/2412.10678).

---

## 1. Summary of ESAM

ESAM is an ahead-of-time planning and execution algorithm for computing 1-D convolutions of a large bank of arbitrary 2-D masks against a 2-D input array. Given an input dynamic spectrum $X \in \mathbb{R}^{N_a \times N_b}$ (with summation along axis $a$ and 1-D translation/convolution along axis $b$) and a bank of $M$ masks $W^{(m)}$, ESAM computes:

$$
Y[m, b] = \sum_{a=0}^{N_a - 1} \sum_{\tau} X[a, b + \tau] \, W^{(m)}[a, \tau], \qquad m \in \{0, \dots, M-1\}.
$$

In the original paper's FRB dedispersion setting, $a$ is frequency channel ($N_c$) and $b$ is time ($N_t$). In `hyperseti`, the axes are transposed: $a$ is time ($T$) and $b$ is frequency channel ($F$).

### 1.1 Trace Representation and Hash-Consed Dyadic Tree

ESAM operates in two phases: **preparation** (offline compilation of a mask bank into lookup tables) and **evaluation** (runtime execution on incoming data):

1. **Trace encoding:** Each 2-D mask $W^{(m)}$ is converted into a *trace* consisting of:
   - a compact 1-D convolution kernel $k_a$ for each slice $a$ (with leading and trailing zeros stripped), and
   - an integer relative offset $\Delta_a$ between slice $a$ and slice $a - 1$.
2. **Dyadic binary tree:** The summation axis of length $N_a$ is recursively bisected into a binary tree of depth $\lceil \log_2 N_a \rceil$:
   - **Leaf nodes (`EndNode`):** Each leaf owns a single slice $a$ and maintains a deduplicated list of unique 1-D kernels (`EndProducts`). At runtime, it convolves its 1-D input row with each unique kernel once.
   - **Internal nodes (`IterNode`):** Each internal node merges an upper and lower half-band and maintains a deduplicated lookup table of 3-tuples (`IterProducts`):

     $$
     p = (\text{upper\_product\_id},\; \text{lower\_product\_id},\; \text{subband\_offset}).
     $$

     At runtime, each `IterProduct` adds the upper child's product to the lower child's product shifted along axis $b$ by `subband_offset`.
3. **Memoization (hash-consing):** Whenever a trace is inserted, every node checks whether the required 1-D kernel or `IterProduct` 3-tuple already exists in its table and reuses its product ID if so. No identical 1-D convolution or partial sum is ever computed twice.

### 1.2 Quantization and Greedy S/N Template-Bank Pruning

Two practical design choices in Gupta et al. (2024) are central to ESAM's efficiency:

* **Coarse weight quantization:** Quantizing mask weights (e.g., to 1-bit binary weights $w_i \in \{0, 1\}$) dramatically increases hash collisions at both `EndNode` and `IterNode`, keeping the number of unique intermediate products small and allowing 1-D binary convolutions at the leaves to be implemented as $O(1)$-per-sample moving sums.
* **Greedy template-bank thinning ($\mathrm{ESAM}(t, s)$):** Under unit-variance Gaussian noise, the matched-filter S/N of a signal $x$ against a template $w$ is

  $$
  \mathrm{S/N}(x, w) = \frac{\sum_i x_i w_i}{\sqrt{\sum_i w_i^2}}.
  $$

  When building a tree over a finely sampled parameter grid (step $s$), ESAM evaluates the *existing* tree on each candidate simulated signal $x$ before inserting it. The new quantized mask $w$ is added only if

  $$
  \frac{\max_{m \in \text{tree}} \mathrm{S/N}(x, w^{(m)})}{\mathrm{S/N}(x, w)} < t,
  $$

  where $t \in (0, 1]$ is a user-chosen S/N recovery threshold (e.g., $t = 0.9$). This guarantees at least $t$ of the quantized matched-filter S/N everywhere across the sampled parameter space while automatically concentrating trials where scalloping is severe.

In FRB dedispersion ($N_c = 256$, $N_d = 1000$), $\mathrm{ESAM}(1, 1)$ matches brute-force S/N exactly with $>10\times$ fewer arithmetic operations, though it requires $\sim 3\text{–}4\times$ more operations than FDMT (which trades low-DM S/N—losing up to $40\%$—for higher partial-sum reuse).

---

## 2. Assessment for `hyperseti`

> **Update, 24 December 2026.** This section was written before ESAM was tried in hyperseti. Use Case 2 now exists
> as the [`jetsum` kernel](../pipeline/dedoppler.md#jetsum-kernel). At $T = 16$ it is about as fast as the
> brute-force kernel without boxcar trials, in line with §2.1, but about 9 times faster with 10 boxcar widths,
> which is a larger gain than Use Case 2 predicts. The description of `n_boxcar` in Use Case 2 is also out of date:
> the pipeline now runs the dedoppler once for all widths, and boxcar trials work with the smearing correction.

Before looking at extensions, it is important to calibrate what ESAM **will** and **will not** buy `hyperseti` in practice.

### 2.1 Why ESAM Should *Not* Replace Linear Dedoppler in `hyperseti`

For `hyperseti`'s standard linear narrowband search (`hyperseti/kernels/dedoppler.py`), replacing the brute-force GPU kernel with ESAM is unlikely to improve wall-clock throughput—and could regress it:

1. **Flipped aspect ratio ($T \ll F$):**
   In standard high-spectral-resolution Breakthrough Listen observations, the tree axis (time) is short—typically $T = 16$ (occasionally $32\text{–}64$)—while the convolution axis (frequency) is huge ($F \sim 2^{20} \approx 10^6$ channels per gulp). At $T = 16$, the tree depth is only $\log_2 T = 4$, giving a theoretical arithmetic ceiling of $< 3.75\times$ over brute force (and less once non-minimal `IterProduct` counts are included).
2. **GPU roofline and VRAM constraints:**
   `hyperseti`'s CUDA kernel (`_DEDOPP_SRC` in `hyperseti/kernels/dedoppler.py`) tiles `D_TILE = 4` drift trials per thread with perfectly coalesced reads along `F`, accumulates entirely in registers, and writes zero intermediate arrays. By contrast, an untiled ESAM evaluation writes and reads $\log_2 T - 1$ intermediate buffers of shape $(N_{\text{prod}}^{(l)}, B, F)$ using indirect lookup-table indexing. Because `hyperseti` is already memory-capacity and bandwidth constrained at $F \sim 10^6$ (see [Dedoppler docs](../pipeline/dedoppler.md)), naive intermediate buffers would hurt both VRAM usage and effective bandwidth. Furthermore, disk I/O and hitsearch/peak-finding—not linear dedoppler—are typically the dominant pipeline bottlenecks.
3. **Incompatibility with single-pass `ddsk`:**
   `dedopplerWithKurtosisKernel` accumulates both $S_1 = \sum v$ and $S_2 = \sum v^2$ in registers from a single global memory load. Computing spectral kurtosis via ESAM would require evaluating the entire tree twice (on $X$ and $X^2$), doubling intermediate memory and traffic.
4. **Hardware-vs.-op-count gap:**
   Gupta et al. (2024) report arithmetic operation counts in Python rather than GPU wall-clock benchmarks. Even FDMT—which has regular arithmetic indexing without lookup tables and $3\text{–}4\times$ fewer ops than $\mathrm{ESAM}(1, 1)$—requires careful shared-memory tiling on GPUs to beat brute-force dedispersion appreciably.

### 2.2 Where ESAM *Does* Add Real Capability (and Payoff) in `hyperseti`

ESAM's real value to `hyperseti` is **enabling search spaces that the current linear kernel and post-dedoppler boxcar cannot cleanly express**, and making those larger parameter spaces tractable without hand-deriving bespoke analytic recurrences.

#### Use Case 1: Accelerating and Curved Doppler Drift ($\dot{\nu}, \ddot{\nu}$, Orbital Tracks)
`hyperseti/kernels/dedoppler.py` hardcodes linear integer stepping along $\nu(t) = \nu_0 + \dot{\nu} t$, and `hyperseti/kernels/smear_corr.py` applies a single constant smearing boxcar width $N_{\text{smear}} = \lfloor |\Delta t \, \dot{\nu} / \Delta f| \rfloor$ per trial.

For signals from transmitters on fast-rotating planets, close-in exoplanets (e.g., short-period M-dwarf habitable-zone orbits), or maneuvering spacecraft—especially in longer or higher-time-resolution observations ($T \ge 64\text{–}512$)—the frequency trajectory becomes curved:

$$
\nu(t) = \nu_0 + \dot{\nu}_0 t + \frac{1}{2} \ddot{\nu} t^2 \qquad \text{or} \qquad \nu(t) = \nu_0 + \Delta\nu_{\text{orb}} \sin(\Omega t + \phi_0).
$$

This breaks current approaches in three ways:
* Trial count scales as $O(D_{\dot{\nu}} \times D_{\ddot{\nu}})$ ($10^4\text{–}10^5$ trials).
* Taylor trees cannot natively search curved tracks without ad-hoc sub-integration stitching.
* Instantaneous drift rate $\dot{\nu}(t) = \dot{\nu}_0 + \ddot{\nu} t$—and thus intra-integration Doppler smearing—**varies with time $t$**, so post-dedoppler constant-width `SmearCorrMan` cannot match the signal cleanly.

ESAM addresses all three simultaneously:
* **Shared sub-tracks:** Adjacent parabolic/orbital curves share large numbers of identical sub-segments across dyadic time sub-intervals, giving genuine $O(D \log_2 T)$ reuse when $T \ge 64$.
* **Time-varying smearing at the leaves:** Each `EndNode` applies the exact per-timestep frequency footprint (different boxcar widths or quantized sub-channel profiles at different $t$) once and shares the convolved rows across all $(\dot{\nu}, \ddot{\nu})$ trials.
* **Automatic multi-dimensional trial planning:** Greedy S/N pruning ($\mathrm{ESAM}(t, s)$) automatically generalizes `plan_stepped` (`hyperseti/processing/dedoppler/plans.py`) to 2-D $(\dot{\nu}, \ddot{\nu})$ or 3-D orbital parameter spaces—sampling densely near $(\dot{\nu}, \ddot{\nu}) \approx (0, 0)$ and sparsely where smearing broadens the response, with a guaranteed worst-case S/N floor.

#### Use Case 2: Unifying `n_boxcar` and `apply_smearing_corr`
In `GulpPipeline.run` (`hyperseti/pipeline/gulp_pipeline.py`), searching wider signals currently re-runs the entire dedoppler + hitsearch pass for each power-of-two `boxcar_size`, and combining `n_boxcar > 1` with `apply_smearing_corr=True` is explicitly discouraged because S/N normalization becomes inconsistent. Meanwhile, `SmearCorrMan` truncates `abs(dt * drate / df)` to an integer after nearest-channel rounding, losing S/N on partially smeared or scalloped signals (e.g., smearing of $0.5\text{–}1.9$ channels).

An ESAM tree loaded with simulated narrowband and broadened drifting signals computes each unique per-timestep 1-D frequency boxcar once at `EndNode` and reuses it across all drift rates and intrinsic signal widths in a single pass—improving S/N fidelity on smeared/broadband tones and removing the conflict between `n_boxcar` and `apply_smearing_corr`. (For small $T$, this is primarily a sensitivity and architectural-cleanliness improvement rather than a major speedup.)

#### Use Case 3: Non-CW and Structured Technosignatures
Because ESAM has no built-in assumption of a continuous single-channel tone, the same engine can search for structured 2-D time–frequency patterns directly from simulated templates (`setigen` frames):
* **Pulsed / rotating drifting beacons:** Narrowband drifting signals with finite duty cycles that are active only in subsets of timesteps (zero-weight slices on OFF timesteps, evaluated over trial periods/phases and drift rates).
* **Multi-line, comb, and carrier+sideband signals:** Coherent power-domain stacking of structured spectra (analogous to Voyager 1's carrier plus twin modulation sidebands) as a single composite mask rather than relying on post-hoc clustering of independent single-channel hits.

---

## 3. Practical Integration Strategy for `hyperseti`

If ESAM ideas are prototyped in `hyperseti`, two architectural choices will determine whether they are practically viable on GPUs:

### 3.1 Separate the Template-Bank Planner from the Tree Executor
ESAM's greedy S/N pruning (`Listing 6` of Gupta et al. 2024) is useful **independently of the ESAM tree**. Even for small-$T$ observations ($T = 16\text{–}32$) where a brute-force CUDA kernel remains faster than a tree, greedy $\epsilon$-net pruning over simulated $(\dot{\nu}, \ddot{\nu})$ or $(\dot{\nu}, w)$ templates can generate a compact, S/N-guaranteed trial plan—serving as a principled multi-dimensional successor to `plan_stepped`.

### 3.2 Frequency-Axis Tiling for GPU Execution
Because $F \sim 10^6$ in `hyperseti`, evaluating an ESAM tree over a full gulp at once would allocate large intermediate arrays of shape $(N_{\text{prod}}^{(l)}, B, F)$ at each layer $l$. Instead, the frequency axis should be **tiled into chunks** of width $F_{\text{tile}}$ (e.g., $4096\text{–}16384$ channels) with a halo equal to the maximum total drift shift:

```
For each frequency tile [f0 - halo, f0 + F_tile + halo]:
  1. EndNodes: compute unique 1-D frequency boxcars / kernels for each timestep t
  2. IterNodes (l = 1 .. log2(T)):
       evaluate lookup table (upper_id, lower_id, subband_offset)
       with product IDs sorted by (upper_id, lower_id) for cache locality
  3. Root: normalize by sqrt(sum(w^2)) and hand tile to peak finder (or write slice)
```

With frequency tiling:
* All $\log_2 T$ intermediate buffers stay small enough to reside in GPU L2 cache (or shared memory for modest $N_{\text{prod}}$), keeping VRAM usage bounded.
* Peak finding / thresholding can even be fused per tile so the full $(N_{\text{prod}}, B, F)$ array never needs to be materialized in global memory when searching $10^4\text{–}10^5$ curved-drift templates.

### 3.3 Promising Algorithmic Extensions Beyond the Paper
Two extensions to baseline ESAM are particularly relevant if targeting curved-drift or multi-parameter SETI searches:
* **Approximate (lossy) internal merging:** Baseline ESAM only prunes at the root while requiring *exact* 3-tuple equality at internal `IterNode`s. Merging near-identical internal sub-traces whose subband inner product exceeds $1 - \epsilon_l$ would allow much higher sharing—even for softly weighted (non-binary) masks—while preserving a controlled total S/N bound.
* **Non-uniform / adaptive tree topologies:** Splitting time uniformly into contiguous halves works well for uniform-cadence spectra, but for gapped observations (e.g., multi-scan cadences or intermittent/pulsed beacons), pairing timesteps adaptively by shared-shift frequency (see Appendix A.2) can yield substantially smaller trees.

---

## Appendix: Broader Mathematical, Algorithmic, and Cross-Disciplinary Context

### A.1 Mathematical Transforms & Integral Geometry

* **Radon Transform & Generalized Radon Transform (GRT):**
  The standard Discrete Radon Transform integrates a 2-D array along straight lines $b = s \cdot a + b_0$. Taylor's (1974) tree dedispersion algorithm is the exact same divide-and-conquer construction later rediscovered in tomography and image processing as the **Fast Discrete Radon Transform (FDRT)** (Götz & Druckmüller 1996; Brady 1998; Press 2006). More generally, a **Generalized Radon Transform** integrates along an arbitrary parameterized family of curves $b = \phi(a; \theta)$ with optional local weighting $w(a; \theta)$:

  $$
  (\mathcal{R}_\phi f)(\theta, b_0) = \int f\bigl(a,\, b_0 + \phi(a; \theta)\bigr)\, w(a; \theta)\, da.
  $$

  FDMT (Zackay & Ofek 2017) is a fast discrete GRT tailored to the $f^{-2}$ dispersion curve. ESAM can be viewed as an **equation-free, data-driven Fast Discrete GRT**: rather than deriving an analytic recurrence for $\phi(a; \theta)$, it discovers whatever dyadic shift-invariance exists in the discretized masks automatically.
* **Generalized Hough Transform (GHT):**
  The Hough transform is the scatter/voting dual of the Radon transform. Ballard's (1981) Generalized Hough Transform extended Hough detection from analytic shapes to arbitrary templates via lookup tables (*R-tables*). ESAM plays the analogous role on the gather/matched-filter side—replacing FDMT's closed-form index arithmetic with lookup tables while preserving tree-level partial-sum reuse.
* **Butterfly Algorithms & Hierarchical ($\mathcal{H}$) Matrices:**
  Fast transforms for Fourier Integral Operators (Radon, Chirp, Fresnel, non-uniform FFTs) rely on a *complementary low-rank property* across dyadic partitions of input and output domains, exploited via **butterfly factorizations** (Candès, Demanet & Ying 2009). ESAM acts as a **combinatorial (exact) butterfly factorization**: instead of compressing sub-blocks via low-rank linear combinations (SVD / interpolative decomposition), it compresses them into exact shift-equivalence classes. This is why coarse weight quantization (Section 1.2) is mathematically essential: without a small discrete alphabet, exact hash collisions vanish and the combinatorial rank of each subband grows until complexity degrades from $O(M \log N_a)$ back to $O(M N_a)$.
* **Fast Folding Algorithm (FFA):**
  Staelin's (1969) Fast Folding Algorithm for periodicity searches belongs to the same family of dyadic shift-and-sum trees over time sub-integrations; ESAM naturally generalizes it to drifting or irregular folding trajectories.
* **Fast Adjoint ($A^\top$) for Inverse Problems:**
  Because ESAM compiles a linear forward operator $A : \mathbb{R}^{N_a \times N_b} \to \mathbb{R}^{M \times N_b}$ into a sparse shift-and-add DAG, traversing the DAG in reverse (top-down scatter-add) yields the exact adjoint operator $A^\top$ at the same $O(\text{ops})$ cost. This makes ESAM trees directly usable inside iterative inverse solvers (e.g., sparse Radon inversion, compressed sensing / ADMM, or CLEAN-like deconvolution of overlapping signals; see [TN-22](22_dedoppler_deconvolution.md)).

### A.2 Computer Science, Compilers & Combinatorial Algorithms

From a computer-science perspective, ESAM synthesizes several established compilation and compression primitives rather than introducing a new asymptotic complexity class:

* **Hash-Consing & Minimal Bottom-Up Tree Automata:**
  ESAM's `prepare()` procedure is classic **hash-consing** (Ershov 1958; Goto 1974) / global value numbering: converting a forest of binary expression trees (one per mask) into a maximally shared canonical DAG.
* **Multiple Constant Multiplication (MCM) & Shift-and-Add CSE:**
  In VLSI and DSP filter-bank synthesis (e.g., Hartley's CSE algorithm, SPIRAL), implementing a bank of constant FIR filters with minimum adders is cast as factoring constant expressions into shared shift-and-add graphs. ESAM is structurally **2-D shift-and-add common subexpression elimination** restricted to a fixed balanced binary reduction tree along axis $a$.
* **Method of Four Russians & the Mailman Algorithm:**
  Fast binary matrix-vector multiplication (Arlazarov et al. 1970; Liberty & Zucker 2009) partitions columns into blocks, precomputes partial sums via lookup tables, and recombines them. ESAM is a **hierarchical ($\log_2 N_a$-depth), shift-aware, sparse generalization** that lazily instantiates only the sub-block shift-sums actually referenced by the mask bank.
* **Straight-Line Programs (SLPs) & Grammar Compression:**
  A compiled ESAM tree is a Straight-Line Program over shift-and-add operations constrained to a contiguous dyadic parse tree. Grammar compressors such as **Re-Pair** relax that fixed tree topology by greedily contracting the most frequent adjacent (or arbitrary) pairs—suggesting a direct path to adaptive ESAM topologies for non-contiguous masks (e.g., notched bands or harmonic combs).
* **Plan-Then-Execute Compilation:**
  Separating offline planning and serialization (`prepare`) from runtime execution (`eval`) follows the same paradigm as numerical compilers such as FFTW, SPIRAL, TVM, and XLA.

### A.3 Relationship to Problems in Other Fields

Several domains outside radio transient astronomy encounter the same underlying mathematical problem—evaluating a large bank of 1-D-translation-invariant 2-D shift-and-sum templates, often along non-analytic curves.

An important practical caveat applies across all of these fields: **ESAM relies on coarse (typically 1-bit) mask quantization to achieve high reuse, and trades regular arithmetic for lookup-table indirection.** That trade-off is well matched to *weak-signal detection in Gaussian noise* (where 5–10% S/N loss from binary quantization is acceptable), but poorly matched to *high-dynamic-range imaging or inversion* (where continuous apodization weights, fractional delays, and 40–80 dB sidelobe suppression are required), or domains where frequency-domain decoupling and GPU-regular brute-force solvers already dominate. The connections below therefore illustrate structural kinship rather than drop-in replacement:

* **Seismology, Exploration Geophysics & Distributed Acoustic Sensing (DAS):**
  Normal Moveout (NMO) velocity-spectrum analysis and hyperbolic Radon transforms stack seismic gathers (offset $x$ vs. travel time $t$) along curves $t(x) = \sqrt{t_0^2 + x^2 / v^2}$ (and non-hyperbolic anisotropic extensions). Similarly, microseismic back-projection across seismic arrays or DAS fibers stacks waveforms along numerically ray-traced 3-D travel-time moveout tables that have no analytic equation. While production seismic imaging typically favors frequency-domain Radon solvers or GPU Kirchhoff migration (to preserve continuous oscillatory wavelets and amplitude fidelity), ESAM shares the exact moveout-stacking structure and could relate most closely to detection-oriented envelope stacking in DAS/microseismic monitoring.
* **Phased-Array Beamforming (Ultrasound, Sonar, Radar, Wideband Wireless):**
  Wideband true-time-delay (TTD) beamforming—especially for non-uniform/conformal arrays and near-field spherical wavefronts—is a shift-and-sum across sensor elements with per-element fractional-delay FIR filters (`EndNode` kernels). In practice, medical ultrasound and radar imaging demand tight sidelobe control that penalizes aggressive weight quantization, though ESAM's compiled delay-line + adder DAG structure is closely related to fixed-pipeline FPGA/ASIC TTD beamformers and radar Track-Before-Detect (TBD) integration along curved kinematic trajectories.
* **Gravitational-Wave Semi-Coherent Time–Frequency Searches:**
  Unlike compact-binary matched filtering (which operates in 1-D time-domain strain), semi-coherent spectrogram searches for continuous waves (spinning neutron stars with spin-down plus Earth orbital Doppler modulation, e.g., FrequencyHough / SkyHough) and unmodeled long-duration transients integrate excess power along curved 2-D time–frequency tracks—a direct structural analogue to curved-drift ESAM searches.
* **Ultrasonic Non-Destructive Testing (NDT) & Guided Waves:**
  Lamb waves in plates and pipes undergo multi-modal, strongly non-linear dispersion governed by structural elasticity rather than $f^{-2}$. Compensating or matched-filtering simulated dispersion curves across distance–frequency or time–frequency measurements maps directly to ESAM's equation-free GRT formulation.
* **Bioacoustics:**
  Spectrogram template banks for frequency-modulated (FM) whistles, echolocation chirps, and harmonic vocalizations (marine mammals, bats, birds) share the same 1-D time-translation-invariant 2-D matched-filter structure, particularly for detection-focused pipelines where coarse binary/ternary spectrogram masks suffice.
* **Light-Field Imaging & Curved-Ray Tomography:**
  Depth estimation in 4-D light fields reduces to detecting tilted lines in 2-D Epipolar Plane Images (EPIs)—a linear Radon transform that becomes a curved/weighted mask transform under lens distortion, non-uniform camera baselines, or depth-dependent defocus. Curved-ray acoustic/optical tomography in refracting media has the same generalized Radon structure, subject to the imaging dynamic-range caveats above.
* **Radio Astronomy Beyond FRBs and Linear SETI:**
  Solar Type II/III radio bursts (drifting roughly as power laws set by coronal electron density models rather than $f^{-2}$), Jupiter S-bursts, and auroral planetary/exoplanetary radio emissions all produce curved, non-quadratic dynamic-spectrum tracks that fit ESAM's simulation-driven mask framework directly.

---

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction.

## References

* Arlazarov, V. L., Dinic, E. A., Kronrod, M. A., & Faradzev, I. A. (1970). On economical construction of the transitive closure of an oriented graph. *Soviet Math. Dokl.*, 11, 1209–1210.
* Ballard, D. H. (1981). Generalizing the Hough transform to detect arbitrary shapes. *Pattern Recognition*, 13(2), 111–122.
* Brady, M. L. (1998). A fast discrete approximation algorithm for the Radon transform. *SIAM J. Comput.*, 27(1), 107–119.
* Candès, E., Demanet, L., & Ying, L. (2009). A fast butterfly algorithm for the computation of Fourier integral operators. *Multiscale Modeling & Simulation*, 7(4), 1727–1750.
* Ershov, A. P. (1958). On programming of arithmetic operations. *Commun. ACM*, 1(8), 3–6.
* Götz, W. A., & Druckmüller, H. J. (1996). A fast digital Radon transform—an efficient means for evaluating the Hough transform. *Pattern Recognition*, 29(4), 711–718.
* Gupta, V., Bannister, K. W., Flynn, C., & James, C. (2024). Efficient Summation of Arbitrary Masks – ESAM. *PASA* / arXiv:2412.10678.
* Liberty, E., & Zucker, S. W. (2009). The Mailman algorithm: A note on matrix–vector multiplication. *Information Processing Letters*, 109(3), 179–182.
* Press, W. H. (2006). Discrete Radon transform has an exact, fast inverse and generalizes to operations other than sums along lines. *PNAS*, 103(51), 19249–19254.
* Staelin, D. H. (1969). Fast folding algorithm for detection of periodic pulse trains. *Proc. IEEE*, 57(4), 724–725.
* Taylor, J. H. (1974). A sensitive method for detecting dispersed radio emission. *A&AS*, 15, 367.
* Zackay, B., & Ofek, E. O. (2017). An accurate and efficient algorithm for detection of radio bursts with an unknown dispersion measure, for single-dish telescopes and interferometers. *ApJ*, 835(1), 11.
