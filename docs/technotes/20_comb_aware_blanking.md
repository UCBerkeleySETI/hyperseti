# Comb-aware blanking and classification

**frequency-comb iterative blanking, morphology classification, and carrier identification**

*Note ID: TN-20 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Dense radio frequency interference (RFI) combs from navigation satellites and geostationary transponders degrade narrowband technosignature searches in two ways: they flood hit tables with thousands of duplicate carrier teeth, and their dedoppler sidelobes obscure weaker drifting signals crossing the same band. As documented in `DESIGN_NOTES.md`, `hyperseti` avoids 2D connected-component clustering and pre-dedoppler spectral kurtosis (SK) pixel masking, relying instead on 1D peak finding with iterative track blanking (`blank_hits_gpu`) and drift-path SK (`ddsk`). Standard iterative blanking removes isolated bright tones cleanly, yet it stalls on dense frequency combs whose tooth spacing is smaller than the peak finder's non-maximum-suppression (NMS) exclusion window ([TN-14](14_pipeline_comparison.md), [TN-18](18_lband_performance_optimization.md)).

This note is written for `hyperseti` developers and search for extraterrestrial intelligence (SETI) survey analysts configuring searches in RFI-heavy bands. It has three goals:

1. Explain why 1D iterative blanking stalls on L-band frequency combs and introduce a comb-aware Stage 1 blanking and hit-collapsing algorithm (`hyperseti.processing.hitsearch.comb`) that preserves sensitivity to both crossing and same-drift technosignatures.
2. Specify the Stage 2 post-search pipeline (`hyperseti.processing.classification`) that stitches components across gulps, assigns physics-based Stokes-I morphology labels, and matches components against multi-attribute known-carrier catalogues.
3. Report benchmarks on Green Bank Telescope (GBT) L-band RFI (`blc43`), clean L-band (`blc44`), X-band Voyager 1 data, and synthetic technosignature injections.

Here, we introduce both implemented stages and summarize their verified performance. On a full 64-coarse-channel GBT L-band RFI scan (`blc43`, 1500–1688 MHz), enabling `hitsearch.comb_blanking` cuts raw hits by 61%, from 17 531 to 6869 hits. It achieves this reduction by harvesting and blanking 103 541 comb teeth across 82 collapsed combs in 26.4 s, versus 20.9 s without comb blanking. On synthetic smeared technosignatures injected into real Global Positioning System (GPS) + Galileo and 100 Hz geostationary comb gulps, 4-pass recall rises from 0/5 to 3/5–4/5 while off-lattice and steady signals at the exact same drift rate survive. On clean L-band data (`blc44`, 1312–1500 MHz), comb blanking triggers zero false combs and Stage 2 produces zero false RFI identifications. On Voyager 1, Stage 1 leaves the sparse ±22.5 kHz sidebands intact and Stage 2 groups all three tones into one `CARRIER_SIDEBANDS` component matched to `VOYAGER_1_XBAND`. Table 1 lists the related `hyperseti` design documents referenced below.

| Document | Title / role |
| :--- | :--- |
| `DESIGN_NOTES.md` | Rationale for 1D iterative blanking and `ddsk` over 2D connected components and pre-dedoppler SK masking |
| [TN-05](05_peak_finding_comparison.md) | Peak-finding comparisons motivating iterative hit blanking |
| [TN-06](06_doppler_smearing.md) | Intra-integration Doppler smearing and boxcar compensation |
| [TN-07](07_ddsk_dedoppler_spectral_kurtosis.md) | Spectral kurtosis computed along dedoppler drift paths (`ddsk`) |
| [TN-11](11_gpu_kernels_and_blanking.md) | GPU kernel management, fused smearing–boxcar filtering, and 1D iterative blanking |
| [TN-14](14_pipeline_comparison.md) | Cross-pipeline benchmarks highlighting the heavy-RFI L-band blanking bottleneck |
| [TN-18](18_lband_performance_optimization.md) | L-band profiling and optimization identifying dense combs as the remaining slowdown |
| [TN-22](22_dedoppler_deconvolution.md) | Local deconvolution for faint signals masked inside a steady bright carrier's padding window |

*Table 1. Related `hyperseti` design documents referenced in this note.*

## 2. Background: why iterative blanking stalls on frequency combs

In `GulpPipeline.run()`, each blanking pass computes the dedoppler plane `dedopp_raw`, reduces across drift trials, and applies greedy 1D NMS with spacing `hitsearch.min_fdistance`. Under the default `'auto'` rule, `min_fdistance` is $\lceil 1.25\, N_{\text{drift}} \rceil$, where $N_{\text{drift}}$ is the channel span crossed at `dedoppler.max_dd`. For Breakthrough Listen GBT high-resolution filterbank files ($\Delta f = 2.794\text{ Hz}$, $\Delta t = 18.254\text{ s}$, $N_t = 16$) searched to $\pm 10\text{ Hz s}^{-1}$, `min_fdistance` equals 1228 channels, or 3.43 kHz.

Real L-band satellite combs pack many teeth inside a single 3.43 kHz window. Pseudo-random noise (PRN) spreading codes on GPS L1 C/A (1023-chip Gold code, 1 ms period), GLONASS L1 (511-chip m-sequence, 1 ms period), and BeiDou B1I (2046-chip code, 1 ms period) repeat every millisecond and therefore produce combs with 1.000 kHz tooth spacing (3.4 teeth per NMS window, or roughly 7 teeth per window when two satellites overlap in one coarse channel). Geostationary mobile satellite service (MSS) transponders in 1525–1559 MHz produce even denser structures: coarse channel (CC) 52 contains a 100 Hz comb (34.3 teeth per NMS window, with 2669 peaks above $20\sigma$ in one 735 kHz gulp), and CC 46 holds 4560 peaks above $20\sigma$ at near-zero drift in a single gulp.

Because `PeakFinderMan` emits at most one hit per 3.43 kHz window per pass, standard iterative blanking removes at most 214 teeth per gulp per pass ($735\text{ kHz} / 3.43\text{ kHz}$). Running `blc43` with `max_iter = 8` yields 29 339 hits with little attrition between passes: 5362 hits in pass 1, 3626 in pass 4, and 2572 in pass 8. The unblanked teeth retain full butterfly sidelobes across the dedoppler plane, masking weaker crossing signals until every tooth in the neighbourhood has been excised.

A second property of real combs complicates naive drift matching. Under the default `stepped` dedoppler plan, drift-trial spacing doubles after every $N_t$ steps, from $0.0102\text{ Hz s}^{-1}$ to $0.0204\text{ Hz s}^{-1}$ and $0.0408\text{ Hz s}^{-1}$. A satellite whose true drift rate lies between two grid trials, or curves slightly over the 292 s scan, splits its detected hits across adjacent `driftrate_idx` rows (for example, GLONASS in CC 28 splits across −0.571, −0.612, and −0.653 Hz s⁻¹). Any comb grouper must therefore tolerate at least $\pm 1$ drift-trial step.

## 3. Stage 1: comb-aware iterative blanking and hit collapsing

Stage 1 (`hyperseti/processing/hitsearch/comb.py`) runs inside `GulpPipeline.run()` immediately after `hitsearch()` and `merge_hits()` on each blanking pass whenever `hitsearch.comb_blanking.enabled` is true and iterative blanking is active (`max_iter > 1`). It targets dense combs and dense narrowband multi-carrier packs. Sparse multi-tone structures with 2–5 tones – such as Voyager 1's carrier with ±22.5 kHz sidebands, or 2- and 4-tone frequency-shift keying (FSK) signals – are excluded from Stage 1 so they are never blanked as RFI combs and are instead grouped and classified in Stage 2.

### 3.1 Drift-cluster trigger and log-compressed autocorrelation

To keep overhead near zero on clean gulps, comb analysis runs only when a beam contains a same-drift hit cluster. For each beam, we count hits within `±drift_tol_steps` (default 1) of each detected `driftrate_idx`. A candidate drift centre $d_0$ triggers inspection when at least `min_cluster_hits` (default 4) hits fall in the window on the current pass, or when at least 2 hits appear in the current pass and at least 2 appeared in earlier passes of the same gulp (catching narrower combs that span only 2–3 NMS windows).

For each triggered cluster, we form the 1D maximum envelope across the drift window,

$$r[f] = \max_{d \in [d_0 - \delta_d,\; d_0 + \delta_d]} \text{dedopp\_raw}[d, b, f],$$

where `dedopp_raw` is the dedoppler signal-to-noise ratio (S/N) array, $d_0$ is the cluster drift index, $\delta_d$ is `drift_tol_steps`, $b$ is the beam index, and $f$ is the frequency channel. Taking the maximum across $\pm\delta_d$ gathers comb teeth that split across neighbouring drift trials into a single 1D spectrum. We then compress positive S/N excess via $x[f] = \ln(1 + \max(r[f] - 3, 0)) - \bar{x}$, where $\bar{x}$ is the channel mean, and compute its normalized autocorrelation function (ACF) up to lag $L_{\max} = 10\,000$ channels with one 1D fast Fourier transform (FFT) on the GPU (under 0.5 ms for 263 040 channels).

Log compression stops a single bright carrier from dominating the ACF of fainter comb teeth. After finding the strongest ACF peak outside the main lobe (defined as the first lag where the normalized ACF drops below 0.12), `detect_comb_period()` checks integer divisors $2\text{–}8$ for a smaller fundamental lag with at least 68% of the peak height. It then refines the fundamental period $P$ to sub-channel precision by weighted least squares across up to 15 harmonics and computes the on-harmonic versus half-harmonic contrast. A row is declared periodic when its ACF peak is at least 0.12, its harmonic contrast is at least 0.08, and at least 2 harmonics are detected.

Note that two pitfalls make naive ACF comb blanking fail if left unaddressed:

1. Wrong drift rows can have higher ACF than the true drift row. Smearing a 1 kHz comb along an incorrect drift rate convolves a periodic function with a boxcar, which remains periodic and smoother: on GLONASS CC 28 (true drift −0.612 Hz s⁻¹), the log-ACF peak at the wrong drift $+0.980\text{ Hz s}^{-1}$ is 0.985, compared with 0.955 at −0.612 Hz s⁻¹. Candidate drift rows must therefore come from `hitsearch` peak clusters (where true drift has 5–10× higher peak S/N and narrower tooth extent), never from maximizing ACF across drift trials.
2. Global lattice alignment walks out of phase across wide gulps. Across 263 040 channels, a 100 Hz comb spans roughly 7350 teeth ($735\text{ kHz} / 100\text{ Hz}$); a 0.01-channel error in estimated spacing $P$ accumulates to 73 channels (two full periods) from one end of the gulp to the other.

### 3.2 Selective tooth harvesting: local lattice and dual steady-ETI exemption gate

Once a candidate row is inspected, `harvest_comb_teeth()` extracts 1D local peaks above $0.6 \times \text{threshold}$ (clamped to at least $6\sigma$) and applies one of two selective filters that protect independent extraterrestrial intelligence (ETI) signals sharing the comb's drift rate.

For periodic combs, `local_lattice_mask()` retains a peak at channel $p$ only when at least 2 other peaks lie within $\pm\text{tol}$ channels of $p \pm k P$ for $k \in \{1, 2, 3\}$, with $\text{tol} = \mathrm{clip}(0.04 P, 3, 8)$ channels. Because every test is local, phase error cannot accumulate across a gulp. The local test also harvests multiple phase-offset sub-combs at the same spacing (including GLONASS's ±50 Hz and ±100 Hz meander sidebands, which repeat at 1 kHz) while sparing an isolated off-lattice signal sitting between comb teeth at the exact same drift rate (Figure 1).

![GLONASS L1 1 kHz comb vs 3.43 kHz NMS window and 1D row ACF](../figs/tn20_comb_acf_and_blanking.png)

*Figure 1. Stage 1 periodic comb harvesting on GBT `blc43` GLONASS L1 data (CC 28, gulp 115, drift rate −0.612 Hz s⁻¹). (a) A 12 kHz slice of the dedoppler row (grey curve) showing the 1 kHz PRN lines split by ±50 Hz meander modulation against one 3.43 kHz NMS window (shaded grey) and the $20\sigma$ threshold (dashed line). The purple diamond marks the single representative hit detected by `hitsearch`, orange circles mark the 44 local-lattice teeth harvested in one pass, and the green star marks an injected $48\sigma$ off-lattice signal at +2.50 kHz (at the exact same drift rate) spared by the local-lattice filter. (b) Normalized log-compressed 1D autocorrelation of the full 263 040-channel gulp row (blue curve), peaking sharply at harmonics $k \times 1.000\text{ kHz}$ (dotted orange lines) with $r = 0.955$.*

Non-periodic dense narrowband packs – such as BeiDou B1I in CC 43 or multi-transponder Inmarsat frequency-division multiple access (FDMA) packs in CC 45, CC 46, and CC 51 – have no single lattice that covers every carrier. A single-template temporal correlation test is also insufficient on multi-user transponders, because independent user calls burst at different times. For a candidate peak with normalized drift-path time series $\mathbf{x}$ and mean $\bar{x}$, we compute the radiometer-normalized median template projection,

$$z_{\text{mod}} = \frac{\langle \mathbf{x} - \bar{x},\; \hat{\mathbf{u}} \rangle}{1 + \max(\bar{x}, 0) / s_{\text{off}}},$$

where $\hat{\mathbf{u}}$ is the unit-norm zero-mean median profile of the 50 brightest pack teeth, and $s_{\text{off}} = \text{level}/\text{scale} \approx \sqrt{N_{\text{acc}}}$ ($N_{\text{acc}}$ being the number of averaged FFT spectra per integration) scales for the radiometer self-noise of a bright steady carrier. This projection measures how strongly a tooth shares the pack's common temporal envelope, but it breaks down when independent carriers burst asynchronously. Across 10 real bursty `blc43` packs with median SK $\ge 6.0$, testing only $z_{\text{mod}} > 3.0$ catches just 17.8% of teeth in Inmarsat CC 46 and 52.5% in CC 45 (Figure 2(a)). Note that replacing $z_{\text{mod}}$ with raw Pearson correlation ($r > 0.40$) produces a 6.2% false-blanking rate on steady continuous-wave (CW) signals over $N_t = 16$ bins because pure noise fluctuations randomly align with any template.

Combining $z_{\text{mod}} > 3.0$ with drift-path spectral kurtosis `ddsk > 4.0` (already computed on the GPU by the `ddsk` kernel, the default when this note was written) resolves both problems when the pack itself is time-varying (median SK $\ge 6.0$). In our stress test across `blc43`, this dual steady-ETI exemption gate (`temporal_pack_gate()`) blanks 96.7–100.0% of genuine pack teeth (99.5% on BeiDou CC 43, 98.7% on Inmarsat CC 45, and 100.0% on Inmarsat CC 46). Over 5000 Monte Carlo Gamma-radiometer trials, the same gate preserves 99.8–99.9% of steady same-drift CW signals across S/N 25–500 and 99.0% of 15%-scintillating signals (Figure 2(b)). Steady non-periodic packs (median SK $< 6.0$) and broadband bursty RFI (median tooth extent $> 80$ channels without periodicity, such as Iridium) are deliberately left untouched by Stage 1.

![Temporal gating RFI tooth recall and Monte Carlo ETI survival](../figs/tn20_temporal_gating_tradeoff.png)

*Figure 2. Performance of the dual steady-ETI exemption gate (`temporal_pack_gate`) on non-periodic dense narrowband packs. (a) Fraction of pack teeth above $20\sigma$ blanked across 10 real time-varying `blc43` packs comparing the single-template projection $z_{\text{mod}} > 3$ (grey bars) against the dual gate $z_{\text{mod}} > 3$ or $\mathrm{ddsk} > 4$ (blue bars). (b) Survival rate of an independent technosignature injected at the exact same drift rate over 5000 Monte Carlo Gamma-radiometer trials ($N_{\text{acc}} = 102$, $N_t = 16$) comparing raw Pearson correlation $r > 0.40$ (amber), template-only $z_{\text{mod}} > 3$ (grey), and the dual gate (green).*

Passing that gate is not enough to belong to a pack. It says only that a candidate is not a steady carrier, and a 263 040-channel gulp row holds unrelated signals and, around bright signals of any drift rate, many noise-like peaks whose drift-path SK is high. In an injection test on clean `blc44` data, such peaks made 22 pack rows spanning 500–710 kHz, which absorbed or blanked nearby tones. Candidates are therefore split into groups at frequency gaps wider than `max_pack_gap_hz` (default 5 kHz), and a group of at least `min_cluster_hits` candidates is kept only if its members share a time profile: the median correlation of each member's drift-path series with the sum of the others must reach `min_pack_coherence` (default 0.4). Those 22 rows had no group above 0.03, against a median of 0.74 for groups on `blc43`. Users that burst independently stay in a pack when most of their neighbours share a profile.

Teeth found on a later pass are merged into an earlier comb row only if their frequency span overlaps or lies within `max_pack_gap_hz` of it and, for two periodic combs, the spacings agree.

### 3.3 Blanked-pixel budget, deduplication, and hit collapsing

Blanking thousands of wide comb tracks with the standard 8-channel padding can erase more than half of a gulp (57% on GLONASS CC 28 and 84% on Inmarsat CC 46 in early prototypes), pushing crossing signals below the dedoppler `min_valid` threshold ($N_t / 2$). Stage 1 avoids over-blanking in three ways: tooth extents are measured at a tighter threshold ($\max(6.0, 0.5 \times \text{threshold})$) capped at `max_tooth_extent = 48` channels with `padding = 3`; a per-beam budget `max_blank_frac = 0.35` trims harvested teeth to the highest-S/N subset when needed; and short-duration bursts whose drift rate is uncertain across adjacent trials are deduplicated within each pass whenever harvested teeth overlap by at least 50%.

All harvested teeth are blanked in one `blank_hits_gpu` call before the next pass. In the hit table, matching cluster hits collapse into their brightest representative row (merging residual teeth of the same comb found on later iterations into the same representative) and carry the eight Stage 1 summary columns listed in Table 2. Normal single hits receive `comb_n_teeth = 1`, `comb_f_min = comb_f_max = f_start`, `comb_bw_hz = 0.0`, and `NaN` for the remaining comb columns.

| Column | Dtype | Stage | Meaning |
| :--- | :--- | :--- | :--- |
| `comb_n_teeth` | `int32` | 1 | Harvested comb or pack teeth collapsed into this hit (1 for single hits) |
| `comb_spacing_hz` | `float32` | 1 | Fundamental periodic comb spacing in Hz (`NaN` if non-periodic or single hit) |
| `comb_acf_r` | `float32` | 1 | Peak normalized log-ACF along the comb drift row |
| `comb_f_min`, `comb_f_max` | `float64` | 1 | Frequency span (MHz) of harvested teeth (`f_start` for single hits) |
| `comb_bw_hz` | `float64` | 1 | Total bandwidth $|\text{comb\_f\_max} - \text{comb\_f\_min}|$ in Hz |
| `comb_tcorr` | `float32` | 1 | Median inter-tooth temporal profile correlation along the drift path |
| `comb_peak_cv` | `float32` | 1 | Tooth S/N coefficient of variation ($\text{std}/\text{mean}$); separates clock from PRN combs |
| `component_id` | `int32` | 2 | Observation-wide ID grouping cross-gulp combs or sparse same-drift tone sets |
| `component_n_hits`, `component_n_tones` | `int32` | 2 | Hit rows and summed tones belonging to the component |
| `component_f_min`, `component_f_max`, `component_bw_hz` | `float64` | 2 | Full stitched frequency range (MHz) and bandwidth (Hz) of the component |
| `component_spacing_hz` | `float32` | 2 | Comb, subcarrier, or FSK spacing in Hz (`NaN` for single tones) |
| `signal_class` | `str` | 2 | Physics-only Stokes-I morphology label (Table 3) |
| `rfi_source`, `rfi_category` | `str` | 2 | Matched known-carrier ID and category (empty string when unmatched) |
| `rfi_source_confidence` | `float32` | 2 | Multi-attribute match score in $[0, 1]$ (`0.0` when unmatched) |

*Table 2. Hit-table and `HitDatabase` schema columns added by Stage 1 (`hyperseti.processing.hitsearch.comb`) and Stage 2 (`hyperseti.processing.classification`).*

## 4. Stage 2: component grouping, morphology, and carrier identification

Stage 2 (`hyperseti/processing/classification/classify.py`) runs on CPU over the stitched observation hit table inside `find_et()` (immediately before optional `screening`) and can also be called standalone on saved Parquet or CSV hit tables. It never drops hits; every column is a non-destructive annotation.

### 4.1 What Stokes-I filterbank spectra can and cannot distinguish

High-resolution Breakthrough Listen filterbank products discard carrier phase and average $N_{\text{acc}} = 2\,\Delta t\,\Delta f \approx 102$ FFT spectra per 18.254 s integration. Consequently, uncoded binary or quadrature phase-shift keying (BPSK, QPSK), 8-PSK, and quadrature amplitude modulation (QAM) waveforms with identical pulse shaping share the same $\mathrm{sinc}^2$ or raised-cosine power spectral density and cannot be separated without raw baseband voltages (for example, via $x^2(t)$ versus $x^4(t)$ cyclostationarity). Forward error correction schemes and sub-bin FSK ($\Delta f_{\text{shift}} < 3\text{ Hz}$) are likewise unobservable in Stokes-I power spectra.

Conversely, nine broad physical morphologies remain separable from dedoppler-space spectral structure and drift-path SK alone (Table 3). Two empirical findings set the boundaries. First, deterministic clock combs have nearly uniform tooth amplitudes (coefficient of variation `comb_peak_cv` $\approx 0.02$ in simulation), whereas PRN spreading codes exhibit exponential line-power fluctuations (`comb_peak_cv` $= 0.85\text{–}1.83$ on GPS and GLONASS). Second, residual-carrier telemetry signals such as Voyager 1 show a dominant central carrier ($\text{S/N}_1 / \text{S/N}_2 \ge 2$) flanked by symmetric sidebands ($\pm 22.5\text{ kHz}$), whereas M-FSK produces 2–8 equal-power narrow tones ($\text{S/N}_1 / \text{S/N}_2 < 2$, $\text{CV} \le 0.35$).

### 4.2 Cross-gulp component grouping and morphology classification

`group_components()` runs a per-beam sweep-line Union-Find pass over hits sorted by frequency. Collapsed combs (`comb_n_teeth > 1`) stitch across adjacent gulps and coarse channels when they share drift rate within $\max(\text{drift\_tol}, 0.08 \max(|d_i|, |d_j|))$, lie within `comb_gap_mhz` (default 1.0 MHz), and have compatible `comb_spacing_hz` (within `spacing_tol_hz = 15 Hz` or an integer $2\times\text{–}3\times$ harmonic ratio). Sparse non-comb hits (`comb_n_teeth == 1`) link with other sparse hits within `drift_tol` (default 0.05 Hz s⁻¹) and `sparse_gap_khz` (default 50 kHz). To preserve exempted technosignatures, `group_components()` never merges a `comb_n_teeth == 1` hit into a `comb_n_teeth > 1` comb, so an off-lattice or steady signal spared by Stage 1 always remains an independent component.

`classify_signals()` then evaluates each `component_id` using the rules in Table 3.

| `signal_class` | Distinguishing Stokes-I criteria | Real or synthetic examples |
| :--- | :--- | :--- |
| `CW_TONE` | Single narrowband hit (`signal_extent` $< \max(500\text{ Hz}, 10\times\text{smear})$), `hit_sk` $< 15$ | Synthetic CW, clean `blc44` tones |
| `IMPULSIVE_NARROWBAND` | Single narrowband hit with `hit_sk` $\ge 15$ | Intermittent narrowband local RFI |
| `CARRIER_SIDEBANDS` | 3–16 sparse tones, dominant centre ($\text{S/N}_1 \ge 2\,\text{S/N}_2$), symmetric pair $\pm\delta f$ | Voyager 1 X-band (±22.5 kHz) |
| `M_FSK` | 2–8 narrow sparse tones, comparable power ($\text{S/N}_1 < 2\,\text{S/N}_2$, $\text{CV} \le 0.35$), uniform spacing for $M \ge 3$ | Synthetic 2-FSK (500 Hz), 4-FSK (250 Hz) |
| `PRN_CDMA_COMB` | Periodic comb ($r \ge 0.12$), variable tooth heights (`comb_peak_cv` $\ge 0.35$) or drifting PRN | GPS L1 C/A, Galileo E1, GLONASS L1, BeiDou B1I |
| `CLOCK_COMB` | Periodic comb ($r \ge 0.12$), uniform tooth heights (`comb_peak_cv` $< 0.35$), `hit_sk` $< 5$ | Synthetic 1 kHz harmonic clock comb |
| `FDMA_MULTICARRIER` | Non-periodic dense pack, or geostationary ($|\dot{f}| < 0.05\text{ Hz s}^{-1}$) narrow (`< 50 Hz`) high-SK ($\ge 10$) comb | Inmarsat L-band (CC 44–55), BeiDou non-periodic packs |
| `TDMA_BURST` | Wide extent ($\ge \max(200\text{ Hz}, 6\times\text{smear})$) and high `hit_sk` ($\ge 15$) | Iridium low Earth orbit (LEO) time-division multiple access (TDMA) bursts (CC 21–23, median SK 566) |
| `WIDEBAND_CONTINUUM` | Single wide hit ($\ge \max(500\text{ Hz}, 10\times\text{smear})$) with low `hit_sk` ($< 15$) | Suppressed-carrier BPSK/QPSK continuum |

*Table 3. Physics-based Stokes-I morphology taxonomy assigned by `classify_signals()`.*

### 4.3 Multi-attribute known-carrier catalogue matching

`identify_rfi_sources()` matches each component against one or more YAML or CSV carrier catalogues (`load_catalog()`), mirroring the design of `hyperseti/processing/screening/rules/*.yaml` and `hyperseti/processing/preprocess/flags/*.yaml`. Bundled catalogues live in `hyperseti/processing/classification/catalogs/`: `satellites.yaml` (Global Navigation Satellite System (GNSS), geostationary MSS, and LEO constellations, `telescope: null`) and `spacecraft.yaml` (optional deep-space beacon definitions such as `VOYAGER_1_XBAND`). Site-specific catalogues set `telescope: GBT` (or another observatory name or sigproc ID) so rules apply only to matching observations.

A catalogue entry matches a component only when its frequency span overlaps `[f_lo_mhz, f_hi_mhz]` and every physical constraint specified on the entry is satisfied: `morphology`, `comb_spacing_hz`, `subcarrier_hz`, `drift_abs_min`/`drift_abs_max`, and `sk_min`/`sk_max`. Direct `comb_spacing_hz` matches receive full weight 0.25, whereas integer harmonic multiples $2\text{–}12\times$ receive reduced weight 0.15. This weighting ensures that a direct GPS 1000 Hz match always outranks a $4\times$ harmonic of Galileo's 250 Hz code, while Galileo's 2250 Hz ($9 \times 250\text{ Hz}$) and BeiDou's 1500 Hz ($3 \times 500\text{ Hz}$) harmonics still match cleanly. Because morphology and spacing are enforced alongside frequency, a steady `CW_TONE` sitting inside the 1575.42 MHz GPS L1 band receives `rfi_source = ''` and `rfi_source_confidence = 0.0`. Band-only entries with no physical constraints are capped at confidence 0.30.

## 5. Benchmarks on GBT data and synthetic injections

We evaluated Stage 1 and Stage 2 on an NVIDIA RTX A4500 GPU using three real GBT datasets (`blc43` 1500–1688 MHz, `blc44` 1312–1500 MHz, and Voyager 1 X-band) plus physically smeared synthetic technosignature injections.

### 5.1 Synthetic technosignature recovery inside real RFI combs

Five smeared narrowband signals were injected into each of seven real gulps: a crossing signal `S1` ($+2.5\text{ Hz s}^{-1}$, S/N 35), a weak crossing signal `S2` ($-3.7\text{ Hz s}^{-1}$, S/N 25), a nearby-drift signal `S3` ($\dot{f}_{\text{comb}} + 0.25\text{ Hz s}^{-1}$, S/N 35), an exact same-drift off-lattice signal `S4` ($\dot{f}_{\text{comb}}$, S/N 35), and a bright crossing signal `S5` ($+5.0\text{ Hz s}^{-1}$, S/N 50). Table 4 compares baseline 4-pass and 8-pass iterative blanking against Stage 1 comb blanking (4 passes).

| Test gulp | Baseline (`iter=4`) hits / ETI | Baseline (`iter=8`) hits / ETI | Stage 1 hybrid (`iter=4`) hits / ETI / blanked |
| :--- | :---: | :---: | :---: |
| Clean `blc44` gulp 50 (control) | 5 / 5/5 | 5 / 5/5 | 5 / 5/5 / 0.1% |
| Iridium CC 23 (non-comb control) | 300 / 3/5 | 468 / 4/5 | 300 / 3/5 / 14.1% |
| GPS+Galileo CC 38 (overlapping combs) | 521 / 0/5 | 986 / 3/5 | 65 / 4/5 (kept S4) / 17.1% |
| Geo CC 52 (100 Hz comb) | 472 / 0/5 | 912 / 0/5 | 42 / 3/5 / 14.0% |
| Inmarsat CC 46 (dense zero-drift pack) | 452 / 2/5 | 849 / 2/5 | 56 / 3/5 (kept S4) / 28.2% |
| BeiDou CC 43 (PRN/FDMA pack) | 377 / 4/5 | 602 / 4/5 | 13 / 4/5 / 6.4% |
| GLONASS CC 28 (1 kHz comb) | 388 / 2/5 | 719 / 3/5 | 152 / 2/5 / 16.0% |

*Table 4. Hit counts, injected technosignature recall (out of 5), and blanked pixel fraction across seven real GBT gulps. In GLONASS CC 28, `S4` landed directly on an existing comb tooth, while `S3` emerged immediately after pass 1 (`n_valid = 10/16`, S/N 25.9).*

In GPS+Galileo CC 38 and Geo CC 52, baseline 4-pass blanking misses every injected technosignature (0/5), and even 8-pass baseline recovers 0/5 on Geo CC 52. Stage 1 recovers 3/5–4/5 signals within 4 passes while cutting hit counts by 8–29×, keeping blanked pixel fractions at 6.4–28.2%, and triggering zero false combs on both Iridium and clean `blc44`.

### 5.2 Full-band GBT production runs and Voyager 1

Running `hyperseti.find_et()` with default settings across all 64 coarse channels (256 gulps) of `blc43` completes in 26.4 s (Table 5), collapsing 17 531 baseline hits to 6869 hits (1952 stitched components, 103 541 comb teeth blanked). Every one of the 15 largest multi-tone components in `blc43` is stitched across gulps and matched to its known L-band constellation with 0.9–1.0 confidence (Figure 3(a)). These include Inmarsat L-band packs spanning up to 10.9 MHz and 39 100 teeth, two GLONASS L1 satellites at 1000.004 Hz spacing (−0.612 and −0.755 Hz s⁻¹), GPS L1 C/A at 1000.004 Hz (−0.480 Hz s⁻¹) disambiguated from an overlapping Galileo E1 satellite (−0.204 Hz s⁻¹, 4.39 MHz span, 2250.0 Hz harmonic), BeiDou B1I at 1561 MHz (−0.429 Hz s⁻¹, 1500.0 Hz harmonic), and 305 Iridium LEO TDMA components. On the clean 64-coarse-channel `blc44` scan (1312–1500 MHz), `find_et()` finishes in 12.9 s with 96 hits in 77 components and zero false RFI identifications. On Voyager 1 with `classification=['satellites', 'spacecraft']`, Stage 1 leaves all three signals untouched and Stage 2 stitches them into one `CARRIER_SIDEBANDS` component with 22 497 Hz subcarrier spacing matched to `VOYAGER_1_XBAND` at confidence 1.0 (Figure 3(b)).

| Observation | Mode | Runtime (s) | Hits | Components | Combs collapsed (teeth) | Matched RFI components |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `blc43` (64 CC, 1500–1688 MHz) | `comb_blanking=False` | 20.9 | 17 531 | n/a | 0 (0) | n/a |
| `blc43` (64 CC, 1500–1688 MHz) | Stage 1 + Stage 2 (default) | 26.4 | 6869 | 1952 | 82 (103 541) | 390 (305 Iridium, 72 Inmarsat, 13 GNSS) |
| `blc44` (64 CC, 1312–1500 MHz) | Stage 1 + Stage 2 (default) | 12.9 | 96 | 77 | 0 (0) | 0 |
| Voyager 1 (1 CC, 8419.5 MHz) | Stage 1 + Stage 2 (`+spacecraft`) | 0.22 | 3 | 1 | 0 (0) | 1 (`VOYAGER_1_XBAND`) |

*Table 5. Production `find_et()` runtime, hit reduction, component counts, and carrier identifications on three real GBT observations (NVIDIA RTX A4500).*

![GBT blc43 stitched component map and Voyager 1 carrier+sidebands](../figs/tn20_blc43_components_and_voyager.png)

*Figure 3. Stage 2 real-data classification and carrier identification. (a) Frequency–drift distribution of all 1952 stitched components in GBT `blc43` (1520–1632 MHz), coloured by `rfi_source` with marker area scaled by $\log_{10}(\text{component\_n\_tones})$: blue geostationary `INMARSAT_L` ribbon at $0\text{ Hz s}^{-1}$, purple `BEIDOU_B1I` at 1561 MHz, orange `GALILEO_E1_OS` and red `GPS_L1_CA` disambiguated at 1575 MHz, green `GLONASS_L1_OF` at 1600–1606 MHz, magenta `IRIDIUM` bursts spanning $\pm 10\text{ Hz s}^{-1}$ at 1618–1626 MHz, and faint grey unmatched components. (b) Voyager 1 X-band dedoppler slice at −0.367 Hz s⁻¹ showing the central carrier (red dashed line, S/N 1095) and symmetric ±22.5 kHz sidebands (blue dotted lines) grouped into one `CARRIER_SIDEBANDS` component (`VOYAGER_1_XBAND`, confidence 1.0).*

## 6. Limitations, configuration, and code availability

Six limitations govern where the current implementation should be used with care:

1. Steady non-periodic dense packs (median path SK $< 6.0$) are intentionally skipped by Stage 1 because temporal modulation cannot separate steady pack carriers from a steady same-drift technosignature.
2. Strong scintillation (30% amplitude variation across 18 s integrations) lowers same-drift ETI survival inside bursty non-periodic packs from 99.0% (at 15% scintillation) to 73.0% under the default `sk_gate = 4.0`.
3. Like standard blanking, comb blanking zeroes tracks in the spectrogram; recovering a faint parallel signal sitting directly inside a bright steady comb tooth's padding window still requires local deconvolution as analysed in [TN-22](22_dedoppler_deconvolution.md).
4. A dense pack of independent users with no time profile in common is no longer collapsed, so its carriers are listed one by one. Conversely, a time-varying signal within `max_pack_gap_hz` of a genuine pack at the same drift rate can still be taken as one of its members.
5. Stokes-I morphology labels cannot distinguish uncoded BPSK from QPSK or QAM, and residual-carrier sideband grouping (`sparse_gap_khz = 50 kHz`) requires at least two detected sidebands within 50 kHz of the carrier.
6. Cadence ON/OFF event matching (`hyperseti.cadence`) matches on each hit's `f_start` and `drift_rate`. Because a collapsed comb reports its brightest tooth, which can shift between ON and OFF scans, component-span-aware cadence matching is not yet implemented.

Both stages are enabled by default in `DEFAULT_CONFIG` (`hyperseti/config.py` and `hyperseti/config_schema.yml`) and can be toggled or tuned via YAML, `--set`, or `find_et(..., comb_blanking=False, classification=False)`:

- `hitsearch.comb_blanking`: `enabled` (`true`), `min_cluster_hits` (`4`), `drift_tol_steps` (`1`), `padding` (`3`), `max_tooth_extent` (`48`), `max_blank_frac` (`0.35`), `sk_gate` (`4.0`), `z_mod_gate` (`3.0`), `max_pack_gap_hz` (`5000.0`), `min_pack_coherence` (`0.4`).
- `classification`: `enabled` (`true`), `catalogs` (`'satellites'`), `drift_tol` (`0.05`), `comb_gap_mhz` (`1.0`), `sparse_gap_khz` (`50.0`), `spacing_tol_hz` (`15.0`).

Code, catalogues, and automated tests live in the `hyperseti` repository:

- Stage 1 comb blanking: `hyperseti/processing/hitsearch/comb.py`, integrated in `hyperseti/pipeline.py`, tested in `test/test_comb_blanking.py` (6 CPU unit tests and 4 GPU integration tests).
- Stage 2 grouping, morphology, and carrier matching: `hyperseti/processing/classification/classify.py`, bundled catalogues `hyperseti/processing/classification/catalogs/satellites.yaml` and `hyperseti/processing/classification/catalogs/spacecraft.yaml`, tested in `test/test_classify.py` (6 CPU tests and 1 Voyager 1 GPU test).
- Schema and configuration support: `hyperseti/config.py`, `hyperseti/config_schema.yml`, `hyperseti/check_config.py`, `hyperseti/io/hit_db_schema.yml`, and `docs/usage/config.ipynb`.

## 7. Conclusions

Combining drift-cluster-triggered 1D GPU autocorrelation, local-neighbour lattice filtering, and a dual `ddsk` / `z_mod` steady-ETI exemption gate resolves the iterative-blanking bottleneck on dense frequency combs without abandoning 1D track blanking or risking off-lattice and steady same-drift technosignatures. Pairing Stage 1 with post-search cross-gulp stitching, Stokes-I morphology classification, and multi-attribute carrier catalogues cuts L-band RFI hit tables by 61% while identifying GNSS, geostationary MSS, LEO TDMA, and deep-space beacon structures.

Further work would require:

1. Component-span-aware ON/OFF cadence matching in `hyperseti/cadence.py` so collapsed combs whose brightest tooth shifts between scans still veto across a cadence.
2. Optional `screening.py` rule predicates on `signal_class` and `rfi_source` so telescope rule files can filter confirmed RFI classes directly.
3. Expanded site-specific carrier catalogues (for example, `gbt_carriers.yaml` and Parkes/MeerKAT local combs) validated against multi-band survey observations.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti/processing/hitsearch/comb.py`, `hyperseti/processing/classification/classify.py`, `hyperseti/processing/classification/catalogs/`, `test/test_comb_blanking.py`, `test/test_classify.py`, and benchmarks run on GBT L-band (`blc43`, `blc44`) and X-band Voyager 1 filterbank observations.
