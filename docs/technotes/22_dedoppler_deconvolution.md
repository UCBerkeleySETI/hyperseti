# Dedoppler deconvolution

**deconvolution, compressed sensing, and Radon invertibility in dedoppler space**

*Note ID: TN-22 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Bright narrowband radio frequency interference (RFI) produces extended butterfly-shaped sidelobes in the dedoppler plane $(f_0, \dot{f})$ that can mask weaker drifting technosignatures. As documented in `DESIGN_NOTES.md`, `hyperseti` avoids 2D connected-component grouping and instead relies on 1D peak finding with iterative track blanking (`blank_hits_gpu`). Iterative blanking removes arbitrary interference regardless of its time profile, yet it also erases weaker signals that run parallel to bright RFI within the blanking margin or cross it at a shallow angle.

This note is written for `hyperseti` developers and SETI signal-processing engineers evaluating whether deconvolution or compressed sensing can remove the butterfly point spread function (PSF) cleanly. It has three goals:

1. Establish the exact mathematical links between the dedoppler transform, the Radon and Hough transforms, aperture-synthesis $(u, v)$ imaging, and operator invertibility.
2. Benchmark CLEAN, compressed sensing, high-resolution Radon inversion, Maximum Entropy (MEM), and iterative track blanking on synthetic tests and real Green Bank Telescope (GBT) Voyager 1 observations.
3. Recommend where deconvolution fits into `hyperseti`, and state clearly where it fails.

Summary of findings: on steady linear tones at 33:1 contrast, spectrogram-domain CLEAN, $2\times$-padded Fourier image-plane CLEAN, and non-negative Fast Iterative Shrinkage-Thresholding Algorithm (FISTA) suppress butterfly wings by 31.6–31.7 dB to the $4.1\sigma$ noise floor and recover parallel and shallow-crossing signals that iterative blanking misses. On intermittent or accelerating RFI, however, constant-amplitude deconvolution leaves $26\text{–}57\sigma$ residuals while iterative blanking remains at $3.9\sigma$, and on real Voyager 1 data multi-scale CLEAN reaches a ~3% model-mismatch floor ($23.4\sigma$). We therefore recommend targeted local GPU deconvolution only as an optional pre-blanking stage around bright, steady (`hit_sk` $\lesssim 1.5$) hits (not yet implemented).

| Document | Title / role |
| :--- | :--- |
| `DESIGN_NOTES.md` | Architectural rationale for iterative blanking and `ddsk` over 2D clustering and pre-dedoppler SK masking |
| [TN-05](05_peak_finding_comparison.md) | Peak finding comparisons motivating iterative hit blanking |
| [TN-06](06_doppler_smearing.md) | Intra-integration Doppler smearing and boxcar compensation |
| [TN-07](07_ddsk_dedoppler_spectral_kurtosis.md) | Dedoppler-path spectral kurtosis (`ddsk`) for separating steady carriers from bursty RFI |
| [TN-11](11_gpu_kernels_and_blanking.md) | GPU kernel management, fused smearing–boxcar filtering, and iterative blanking design |
| [TN-20](20_comb_aware_blanking.md) | Comb-aware iterative blanking for dense narrowband RFI |
| [TN-21](21_esam.md) | Efficient Summation of Arbitrary Masks (ESAM) and fast adjoint trees for generalized Radon operators |

*Table 1. Related `hyperseti` design documents referenced in this note.*

## 2. Formalism: Radon, Hough, $(u, v)$ analogy, and invertibility

### 2.1 Forward synthesis, adjoint dedoppler, and the butterfly PSF

Let $S(t, f)$ be a mean-subtracted, unit-variance normalized dynamic spectrum spanning $t \in [t_0, t_0 + T]$. The continuous dedoppler transform $\mathcal{D}$ integrates along $f(t) = f_0 + \dot{f} t$ and is given by

$$(\mathcal{D} S)(f_0, \dot{f}) = \frac{1}{T} \int_{t_0}^{t_0 + T} S(t, f_0 + \dot{f} t)\, dt,$$

where $f_0$ is the reference frequency at $t = 0$ and $\dot{f}$ is the linear drift rate in $\mathrm{Hz\,s^{-1}}$. Its adjoint $\mathcal{A} = \mathcal{D}^*$, satisfying $\langle \mathcal{D} S, m \rangle = \langle S, \mathcal{A} m \rangle$, is the forward line-synthesis operator mapping a sparse tone density $m(f_0, \dot{f})$ in dedoppler space to a superposition of straight lines in the spectrogram:

$$(\mathcal{A} m)(t, f) = \frac{1}{T} \int_{-\dot{f}_{\max}}^{\dot{f}_{\max}} m(f - \dot{f} t, \dot{f})\, d\dot{f}.$$

Applying $\mathcal{D}$ to $S = \mathcal{A} m + \epsilon$ produces the dirty dedoppler map $y_{\text{dirty}} = (\mathcal{A}^*\mathcal{A}) m + \mathcal{D}\epsilon$. Evaluating the normal operator $\mathcal{K} = \mathcal{A}^*\mathcal{A}$ on a single unit tone yields the butterfly PSF,

$$K(\Delta f_0, \Delta \dot{f}) = \frac{1}{T^2 |\Delta \dot{f}|}\, \mathbf{1}\!\left(-\frac{\Delta f_0}{\Delta \dot{f}} \in [t_0, t_0 + T]\right),$$

where $\mathbf{1}(\cdot)$ is 1 when the two lines intersect inside the observation window and 0 otherwise. Note that referencing $f_0$ to the midpoint ($t_0 = -T/2$) makes the butterfly symmetric ($|\Delta f_0| \le (T/2)|\Delta \dot{f}|$, Figure 1(a)), whereas start-referencing ($t_0 = 0$, used by `hyperseti`) shears the butterfly between $\Delta f_0 = 0$ and $\Delta f_0 = -T \Delta \dot{f}$ (Figure 2(b)). For finite channel width $\Delta f$, the peak is regularized to $1/T$ for $|\Delta \dot{f}| \le \Delta f / T$ and decays slowly as $\Delta f / (T|\Delta \dot{f}|)$.

### 2.2 Relationship to Radon and Hough transforms

In polar coordinates $(\rho, \theta)$ with $\dot{f} = \tan\theta$ and $f_0 = \rho / \cos\theta$, the dedoppler transform equals the slope–intercept Radon transform (Radon 1917; Bracewell 1956; Deans 1983) restricted to $|\theta| \le \arctan(\dot{f}_{\max})$, scaled by the arc-length Jacobian:

$$(\mathcal{D} S)(f_0, \dot{f}) = \frac{\sqrt{1 + \dot{f}^2}}{T}\, (\mathcal{R} S)\!\left(\frac{f_0}{\sqrt{1 + \dot{f}^2}},\, \arctan\dot{f}\right).$$

Integrating in $dt$ rather than Euclidean arc length keeps noise variance constant across all drift trials. The classical Hough transform (Hough 1962; Duda & Hart 1972) differs by applying a binary threshold before voting, which discards sub-threshold energy; removing that threshold yields the weighted Hough transform, which is identical to `hyperseti`'s discrete nearest-neighbour brute-force sum. Tree algorithms (Taylor 1974; Brady 1998; Enriquez et al. 2017) approximate these sums in $\mathcal{O}(N_f N_t \log N_t)$ operations using staircase digital lines.

### 2.3 Exact $(u, v)$-plane analogy and linear lag weighting

Taking the 1D Fourier transform of $S = \mathcal{A} m$ along frequency $f$ to conjugate lag $\tau$ exposes an exact equivalence with radio aperture synthesis. Writing $\hat{m}(\tau, \omega_{\dot{f}})$ for the 2D Fourier transform of dedoppler space (with $\omega_{\dot{f}}$ conjugate to $\dot{f}$) gives

$$\tilde{S}(t, \tau) = \frac{1}{T}\, \hat{m}(\tau,\, \omega_{\dot{f}} = \tau t), \qquad t \in [-T/2, T/2],$$

and the 2D Fourier transform of the butterfly PSF is the exact $(u, v)$ transfer function:

$$\widehat{K}(\tau, \omega_{\dot{f}}) = \frac{1}{T^2 |\tau|}\, \mathbf{1}\!\left(|\omega_{\dot{f}}| \le \frac{T}{2}|\tau|\right).$$

Here dedoppler space plays the role of the sparse sky image, $(\tau, \omega_{\dot{f}})$ is the $(u, v)$ plane, and each integration $t_n$ samples a radial spoke $\omega_{\dot{f}} = t_n \tau$. Finite duration $T$ confines those spokes to the bowtie $|\omega_{\dot{f}}| \le (T/2)|\tau|$ (99.86% of numerical $L_2$ energy in Figure 1(b)) and leaves an unsampled missing wedge where $\widehat{K} = 0$, making linear deconvolution strictly singular. Standard dedoppler weights all lags equally ($w(\tau) = 1$, analogous to natural weighting), giving maximum white-noise SNR and $-10.07\text{ dB}$ wings. Applying a Briggs-like robust lag filter $w(\tau) = |\tau|/(|\tau| + \tau_0)$ trades white-noise SNR for lower wings down to the uniform Ram-Lak ramp limit ($w(\tau) = |\tau|$), which lowers wings by 5.3 dB (to $-15.33\text{ dB}$) at an exact analytical sensitivity penalty of $\sqrt{3}/2 = 0.8660$ (13.4% SNR loss; Figure 3(b)).

![Butterfly PSF, Fourier transfer function, and singular value spectrum](../figs/tn22_uv_bowtie_and_svd.png)

*Figure 1. Mathematical structure of the dedoppler operator. (a) Normalized centred-time butterfly PSF $|K(\Delta f_0, \Delta d)|$ ($N_t = 32, N_f = 128, N_d = 128$) on a logarithmic scale with theoretical boundaries $|\Delta f_0| = \frac{1}{2}|\Delta d|$ (dashed cyan). (b) 2D Fourier transfer function $|\widehat{K}(\tau, \omega_d)|$ showing 99.86% of energy inside the bowtie $|\omega_d| \le \frac{1}{2}|\tau|$ (dashed white) and zero coverage in the missing wedge. (c) Normalized singular values of the periodic discrete matrix $\mathbf{D}$ ($N_t = 16, N_f = 64$, 1024 pixels) across $d_{\max} \in \{4, 8, 15, 31, 63\}$; once $d_{\max} \ge N_t - 1 = 15$, rank saturates at $N_t N_f - (N_t - 1) = 1009$ (vertical dotted line).*

### 2.4 Invertibility and discrete shift-invariance breakdown

By the Fourier-slice theorem, $\mathcal{F}_{f_0 \to \tau}\{(\mathcal{D} S)(f_0, \dot{f})\}(\tau) = T^{-1}\widehat{S}(-\dot{f}\tau, \tau)$ samples the 2D Fourier spectrum of $S(t, f)$ only inside $|\nu| \le \dot{f}_{\max}|\tau|$. Whereas the full-angle Radon transform (including vertical lines; Radon 1917; Press 2006) is invertible, an angle-limited SETI dedoppler transform is strictly non-invertible: all $N_t - 1$ zero-mean broadband temporal modes $S(t, f) = c(t)$ vanish identically in $\ker(\mathcal{D})$ (verified numerically to $2.64 \times 10^{-15}$ for $N_t = 16$, explaining the 15-dimensional nullity ceiling in Figure 1(c)). Reconstructing $16 \times 128$ spectrograms via damped LSQR (`scipy.sparse.linalg.lsqr`, $d_{\max} = 20$) confirms this split: in-wedge tones reconstruct to 0.1% relative $L_2$ error (100.0% energy retained), an out-of-wedge drifter ($d = +50$) suffers 50.4% error (73.0% energy retained), a zero-mean broadband burst suffers 100.0% error (0.0% energy retained), and white noise retains 80.7% of its variance. Practically, this subspace structure lets sparse synthesis $\mathcal{A}\hat{m}$ subtract steady narrowband tracks without zeroing crossing pixels, while exposing non-stationary interference in the residual $S - \mathcal{A}\hat{m}$.

A critical discrete constraint governs image-plane deconvolution. Although the continuous PSF is shift-invariant in both $f_0$ and $\dot{f}$, integer rounding in `hyperseti.utils.drift.drift_offsets` breaks shift invariance in $\dot{f}$ for every shift $d_* \not\equiv 0 \pmod{N_t - 1}$: across $d_* \in \{1, \dots, 20\}$ ($N_t = 16$), the shifted $d = 0$ PSF differs from the true PSF by 37.5% mean relative $L_2$ error (up to 0.50 of the main lobe). Bilinear interpolation reduces this error to 17.5%, whereas Fourier phase-ramp shifting achieves $8.8 \times 10^{-13}\%$ error (exact shift invariance). In addition, midpoint referencing with round-to-even (`numpy.round`) collapses $d \in \{-1, 0, +1\}$ into three identical zero-shift rows; half-away-from-zero rounding on $t \in [0, N_t - 1]$ (`hyperseti`'s convention) avoids this degeneracy.

To summarize: dedoppler space is the sparse image plane of a limited-angle Radon/aperture-synthesis problem with an exact missing wedge in $(\tau, \omega_{\dot{f}})$ space. Full sidelobe removal requires non-linear sparse priors, and fast image-plane CLEAN requires Fourier phase-ramp shifting rather than integer rounding.

## 3. Benchmarks on synthetic spectra and Voyager 1

We tested seven methods on locally MAD-normalized $16 \times 256$ cutouts ($N_d = 81$ drift shifts $d \in [-40, +40]$, unit-variance white noise, $7\sigma$ detection threshold, SNR-500 bright RFI paired with an SNR-15 target): raw dedoppler (`nn`), `hyperseti`-style iterative blanking (padding 4, $N_{\text{valid}} \ge 8$), $2\times$-padded image-plane Högbom CLEAN (Högbom 1974; $\gamma = 0.2$, stop at $5\sigma$) on `nn` and `fourier` grids, spectrogram-domain Cotton–Schwab CLEAN (Schwab 1984; Cornwell 2008; single-scale $W = 1$ and multi-scale $W \in \{1, 2, 4, 8\}$), non-negative FISTA $L_1$ (Beck & Teboulle 2009; $\lambda = 5.0$), Cauchy IRLS Radon (Sacchi & Ulrych 1995; $\mu = 1.0, \epsilon = 1.0$), and MEM (Gull & Daniell 1978; Narayan & Nityananda 1986; $\alpha = 2.5, m_{\text{def}} = 0.05$). All deconvolution methods were evaluated on restored maps $M + Y_{\text{res}}$. Table 2 and Figures 2–3 report Monte Carlo averages ($1\sigma$ scatter over 25 trials for Tests A–B and 20 trials for Test C).

| Benchmark scenario | Blanking (`nn`) | Img-CLEAN (`nn` / `fourier`) | Data-CLEAN (pt / ms) | NN-FISTA ($L_1$) | MEM (`nn`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A1: Steep cross ($d=+32$) | 100% / $12.3$ / $4.0\sigma$ | 100% ($5.1\sigma$) / 100% ($4.1\sigma$) | 100% / $15.4$ / $4.1\sigma$ | 100% / $15.4$ / $4.2\sigma$ | 100% / $11.3$ / $6.9\sigma$ |
| A2: Shallow cross ($d=+12$) | 0% / $0.0$ / $4.2\sigma$ | 100% ($4.4\sigma$) / 100% ($4.1\sigma$) | 100% / $15.0$ / $4.1\sigma$ | 100% / $15.1$ / $4.1\sigma$ | 100% / $11.8$ / $7.2\sigma$ |
| A3: Drifting RFI ($d=+7$) | n/a | 0% ($51.8\sigma$) / 100% ($4.2\sigma$) | 100% / $15.3$ / $4.1\sigma$ | 100% / $15.3$ / $4.1\sigma$ | n/a |
| B: Parallel (4 ch sep.) | 0% / $0.0$ / $4.0\sigma$ | n/a / 100% ($4.0\sigma$) | 100% / $15.1$ / $4.1\sigma$ | 100% / $15.2$ / $4.1\sigma$ | 100% / $11.2$ / $6.4\sigma$ |
| C1: Intermittent RFI (50%) | 100% / $12.1$ / $3.9\sigma$ | n/a | 0% / $-3.4$ / $26.1\sigma$ | 0% / $-3.3$ / $28.7\sigma$ | n/a |
| C2: Broad steady ($\sigma_f=3$) | 0% / $0.0$ / $4.2\sigma$ | n/a | 100% ($17.3\sigma$) / 100% ($4.3\sigma$) | 100% / $16.4$ / $17.9\sigma$ | n/a |
| C3: Accelerating (12-ch bend) | 100% / $10.8$ / $3.9\sigma$ | n/a | 100% / $11.0$ / $54.0\sigma$ | 100% / $14.4$ / $57.0\sigma$ | n/a |

*Table 2. Synthetic benchmark summary (detection rate at $\ge 7\sigma$ / mean recovered target SNR for true $\text{SNR} = 15.0$ / mean peak wing sidelobe residual in $\sigma$). Raw dedoppler baseline wings in A1–A2 are $157.6\text{–}158.4\sigma$ (~1040 false pixels). For Data-CLEAN in C2, point vs multi-scale ($W \in \{1, 2, 4, 8\}$) values are separated by a slash; Cauchy IRLS failed at 33:1 contrast (0% detection, target SNR $-6.0$ to $-9.1\sigma$) and is omitted.*

![Six-panel comparison on synthetic crossing signals](../figs/tn22_synthetic_deconvolution.png)

*Figure 2. Representative Test A1 trial: SNR-500 zero-drift RFI (green plus) crossed by an SNR-15 target at $d = +32$ (cyan circle). (a) Dynamic spectrum. (b) Raw `hyperseti` dedoppler plane ($158\sigma$ sheared wings). (c) Pass-1 iterative blanking (target at $12.3\sigma$). (d) Data-domain CLEAN and (e) non-negative FISTA (wings suppressed 31.6–31.7 dB to $4.1\text{–}4.2\sigma$, target unbiased at $15.4\sigma$). (f) MEM showing residual core leakage ($6.9\sigma$) and target flux shrinkage ($11.3\sigma$).*

![Regime complementarity and lag-domain weighting curve](../figs/tn22_regimes_and_mismatch.png)

*Figure 3. (a) Peak remaining butterfly wing sidelobe ($\sigma$, log scale) and target recovery rate (labels above bars; red indicates $< 50\%$) across six synthetic regimes, illustrating the complementarity of blanking and sparse deconvolution. (b) Linear lag-domain weighting curve $w(\tau) = |\tau|/(|\tau| + \tau_0)$ from natural ($\tau_0 \to 0$) to Ram-Lak ramp ($\tau_0 \to \infty$), showing the analytical $\sqrt{3}/2 = 86.6\%$ SNR limit.*

Four clear regimes emerge from Table 2 and Figures 2–3:

- Ideal steady tones (A1–A3, B): Data-domain CLEAN, $2\times$-padded Fourier image-plane CLEAN, and non-negative FISTA cut wings by 31.6–31.7 dB to the $4.1\sigma$ noise floor (0.0 false pixels) and recover unbiased SNRs ($15.0\text{–}15.4 \pm 1.0$) in every geometry, including shallow crossings (A2) and 4-channel parallel tones (B) where iterative blanking drops to 0%. In A3 ($d_{\text{RFI}} = +7$), nearest-neighbour image-plane CLEAN fails completely ($51.8\sigma$ wings, 89 false pixels), confirming the shift-invariance breakdown.
- Non-stationary and curved RFI (C1, C3): iterative blanking remains at the $3.9\sigma$ floor with 100% target recovery and zero false hits, whereas constant-amplitude deconvolution leaves $26\text{–}57\sigma$ residuals and 39–108 false pixels because time-varying or curved tracks cannot be cancelled by steady linear atoms.
- Broad steady profiles (C2): multi-scale Data-CLEAN ($W \in \{1, 2, 4, 8\}$) absorbs the $\sigma_f = 3$ Gaussian cleanly ($4.28 \pm 0.32\sigma$ floor, 0.0 false pixels, 100% recovery), outperforming point CLEAN ($17.3\sigma$), point-$L_1$ FISTA ($17.9\sigma$), and blanking (0%).
- Unsuitable priors: MEM introduces a 21–26% flux bias and $6.4\text{–}7.2\sigma$ wing residuals owing to its positivity floor, and non-convex Cauchy IRLS suppresses faint targets at 33:1 contrast unless carefully annealed.

We verified these findings on real GBT Voyager 1 data (`single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5`, carrier at $8419.543\text{ MHz}$, fractional shift $+35.63$ channels over 15 steps, 2.38 channels per step of intra-integration smearing, raw boxcar-1 peak $\text{SNR} = 812.7$, boxcar-4 peak $\text{SNR} = 1014.6$) injected with an SNR-15 crossing tone at $d = -20$ (Table 3, Figure 4).

| Method (Voyager 1 + SNR-15 crossing tone) | Detected ($\ge 7\sigma$) | Target SNR | Peak wing ($\sigma$) | Suppression (dB) | False pixels ($\ge 7\sigma$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw dedoppler (`nn`) | Yes (swamped) | 71.2 | 467.8 | 0.0 | 3501 |
| Iterative blanking (`nn`, pad 4) | Yes | 12.1 | 4.1 | 41.1 | 0 hits |
| Multi-scale Data-CLEAN (`nn`, $W \in \{1,2,4\}$) | Yes | 11.3 | 23.4 | 26.0 | 25 |
| Non-negative FISTA (`fourier`) | Yes | 13.9 | 25.4 | 25.3 | 61 |
| Maximum Entropy (MEM) | Yes | 10.6 | 36.5 | 22.2 | 177 |

*Table 3. Results on the real GBT Voyager 1 carrier cutout injected with an SNR-15 crossing signal at $d = -20$. Point Data-CLEAN (`nn`, $31.0\sigma$ wing) and `nn`-FISTA ($35.5\sigma$ wing) fall between multi-scale CLEAN and MEM; IRLS failed (target SNR $-15.0\sigma$).*

![Real GBT Voyager 1 carrier deconvolution comparison](../figs/tn22_voyager1_real_data.png)

*Figure 4. Real GBT Voyager 1 carrier (green plus at $d = +36, f_0 = 109$) with an injected SNR-15 crossing tone (cyan circle at $d = -20, f_0 = 139$). (a) Raw dedoppler ($468\sigma$ wings, 3501 false pixels). (b) Pass-1 iterative blanking (clean target at $12.1\sigma$). (c) Multi-scale Data-CLEAN ($-26.0\text{ dB}$ wings to $23.4\sigma$). (d) Fourier NN-FISTA ($-25.3\text{ dB}$ wings to $25.4\sigma$, target at $13.9\sigma$).*

On Voyager 1, multi-scale Data-CLEAN suppresses wings by 26.0 dB ($467.8\sigma \to 23.4\sigma$, 99.3% fewer false pixels) and Fourier NN-FISTA recovers the closest target SNR ($13.9\sigma$), yet both hit a ~2–3% residual floor from fractional drift and ~10–15% time-varying sub-channel scalloping. Iterative blanking avoids that mismatch entirely, returning only the two true hits.

GPU benchmarks on an NVIDIA RTX A4500 (`CuPy` 14.3.0, warmed up) show that for local Fourier-shifted cutouts of shape $16 \times 256$ ($N_d = 81$) up to $16 \times 2048$ ($N_d = 257$, 526 336 dedoppler pixels), a single transform $\mathbf{D}$ takes 0.43–0.44 ms, 100 iterations of $2\times$-padded image-plane CLEAN take 5.5–21.8 ms, and 100 iterations of non-negative FISTA take 109–112 ms.

## 4. Conclusions and implementation path

Deconvolution cannot replace iterative track blanking in `hyperseti` because non-stationary and accelerating terrestrial RFI violate the constant-amplitude linear forward model. Instead, the two techniques are directly complementary: blanking is fast and model-agnostic across the full band, whereas local GPU multi-scale CLEAN or Fourier FISTA recovers parallel and shallow-crossing signals hidden inside bright, steady, or resolved carriers without erasing data.

Implementing an optional targeted pre-blanking deconvolution stage in `hyperseti` (not yet implemented) would require four steps:

1. Gate local deconvolution on bright hits ($\text{SNR} \gtrsim 50$) with low path kurtosis (`hit_sk` $\lesssim 1.5$ from the `ddsk` kernel; TN-07) so bursty and modulated RFI go straight to iterative blanking.
2. Extract a local cutout of width $2 d_{\max} + 256$ channels around each qualifying hit and transform it with a GPU Fourier phase-ramp dedoppler operator (preserving exact shift invariance and fractional-drift fidelity).
3. Run multi-scale Data-CLEAN (matching `hyperseti`'s boxcar widths plus intra-integration smearing; TN-06) or non-negative FISTA on the cutout to search for parallel or shallow-crossing companions, then fall back to standard iterative blanking on any remaining residuals above threshold.
4. Benchmark the low-`hit_sk` trigger rate and false-positive budget on a full multi-coarse-channel L-band RFI cadence (needs verifying), and test whether a $2\times\text{–}4\times$ oversampled drift grid lowers the Voyager 1 mismatch floor below $23\sigma$ (needs verifying).

## Disclosure

This technical note, including its mathematical derivations, synthetic and Voyager 1 numerical benchmarks, figures, and prose, was prepared with AI assistance using Gemini Neon under human direction.

## References

- Beck, A., & Teboulle, M. (2009). 'A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems.' *SIAM J. Imaging Sci.*, 2(1), 183–202. https://doi.org/10.1137/080716542
- Bracewell, R. N. (1956). 'Strip Integration in Radio Astronomy.' *Aust. J. Phys.*, 9(2), 198–217. https://doi.org/10.1071/PH560198
- Brady, M. L. (1998). 'A Fast Discrete Approximation Algorithm for the Radon Transform.' *SIAM J. Comput.*, 27(1), 107–119. https://doi.org/10.1137/S0097539793256673
- Cornwell, T. J. (2008). 'Multiscale CLEAN Deconvolution of Radio Synthesis Images.' *IEEE J. Sel. Topics Signal Process.*, 2(5), 793–801. https://doi.org/10.1109/JSTSP.2008.2006388
- Deans, S. R. (1983). *The Radon Transform and Some of Its Applications*. New York: John Wiley & Sons.
- Duda, R. O., & Hart, P. E. (1972). 'Use of the Hough Transformation to Detect Lines and Curves in Pictures.' *Commun. ACM*, 15(1), 11–15. https://doi.org/10.1145/361237.361242
- Enriquez, J. E., Siemion, A., Foster, G., et al. (2017). 'The Breakthrough Listen Search for Intelligent Life: 1.1–1.9 GHz Observations of 692 Nearby Stars.' *ApJ*, 849(2), 104. https://doi.org/10.3847/1538-4357/aa8d1b
- Gull, S. F., & Daniell, G. J. (1978). 'Image reconstruction from incomplete and noisy data.' *Nature*, 272(5655), 686–690. https://doi.org/10.1038/272686a0
- Högbom, J. A. (1974). 'Aperture Synthesis with a Non-Regular Distribution of Interferometer Baselines.' *A&AS*, 15, 417–426. Bibcode: 1974A&AS...15..417H
- Hough, P. V. C. (1962). 'Method and means for recognizing complex patterns.' US Patent 3,069,654.
- Narayan, R., & Nityananda, R. (1986). 'Maximum Entropy Image Restoration in Astronomy.' *ARA&A*, 24, 127–170. https://doi.org/10.1146/annurev.aa.24.090186.001015
- Press, W. H. (2006). 'Discrete Radon transform has an exact, fast inverse and generalizes to operations other than sums along lines.' *PNAS*, 103(51), 19249–19254. https://doi.org/10.1073/pnas.0609228103
- Radon, J. (1917). 'Über die Bestimmung von Funktionen durch ihre Integralwerte längs gewisser Mannigfaltigkeiten.' *Ber. Verh. Kgl.-Sächs. Akad. Wiss. Leipzig, Math.-Phys. Kl.*, 69, 262–277.
- Sacchi, M. D., & Ulrych, T. J. (1995). 'High-resolution velocity gathers and offset space reconstruction.' *Geophysics*, 60(4), 1169–1177. https://doi.org/10.1190/1.1443845
- Schwab, F. R. (1984). 'Relaxing the isoplanatism assumption in self-calibration; applications to low-frequency radio interferometry.' *AJ*, 89(7), 1076–1081. https://doi.org/10.1086/113605
- Taylor, J. H. (1974). 'A Sensitive Method for Detecting Dispersed Radio Emission.' *A&AS*, 15, 367–369. Bibcode: 1974A&AS...15..367T
