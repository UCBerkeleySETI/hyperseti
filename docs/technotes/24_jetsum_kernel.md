# Joint boxcar and smearing search with jetsum

**combined filters, choice of the best trial, sensitivity, and speed of the `jetsum` kernel**

*Note ID: TN-24 · Published: 24 December 2026 · Prepared with AI assistance (Claude Opus 5.6)*

## 1. Introduction

A narrowband signal can spread over several frequency channels for two reasons. It may be intrinsically wider than a channel, or it may drift by more than a channel during one integration, an effect called 'Doppler smearing'. Both spread the same power over more noise and lower the signal-to-noise ratio (S/N). `hyperseti` recovers part of the loss by summing neighbouring channels: over a set of boxcar widths for the first effect, and over the channels that the drift crosses for the second. A complete search must therefore test every combination of drift rate and width, each with its own smearing correction.

The `ddsk` and `dedoppler` kernels do this one width at a time. They compute the dedoppler plane once, then filter it and search it again for every boxcar width, and wide filters come to dominate the run time. [TN-21](21_esam.md) suggested that Efficient Summation of Arbitrary Masks (ESAM; Gupta et al. 2024) could search drift rate and width together. Here, we describe the `jetsum` kernel, which does so using the [jetsum](https://github.com/telegraphic/ESAM) package. This note is written for `hyperseti` developers and for anyone choosing settings for a wideband search. It has three goals:

1. Define the filter that combines a boxcar with the smearing correction, in its `boxcar` and `exact` forms.
2. Explain how the kernel chooses the best combination for each channel, and why one ranking rule is not enough.
3. Measure the sensitivity and speed of the search against the `ddsk` kernel, and recommend when to use it.

With 10 boxcar widths, `jetsum` searches a gulp of 2^20 channels in 73 ms, against 462 ms for `ddsk`. In injection tests it recovers at least as many signals at every width and drift rate that we tried. The `exact` smearing correction, although it is the default, raises the S/N by less than 1% on average. In strong broadband interference, a boxcar search with `jetsum` returns a different set of hits from `ddsk`, and we have not yet established which set is better.

| Document | Title / role |
| :--- | :--- |
| [TN-06](06_doppler_smearing.md) | Doppler smearing and the original boxcar correction |
| [TN-11](11_gpu_kernels_and_blanking.md) | GPU kernels, including the fused smearing and boxcar filter of `SmearCorrMan` |
| [TN-20](20_comb_aware_blanking.md) | Comb-aware blanking, which still needs the dedoppler plane |
| [TN-21](21_esam.md) | The ESAM algorithm and its possible uses in `hyperseti` |

*Table 1. Related `hyperseti` technical notes.*

## 2. Combined filter

We assume that a signal drifts linearly, has constant power, and lies in white Gaussian noise of unit variance after normalization. All examples use the high-resolution format of the Green Bank Telescope: 16 integrations of $\Delta t = 18.25$ s and channels of $|\Delta f| = 2.79$ Hz. A signal in these data crosses 6.5 channels per integration for each 1 Hz/s of drift.

### 2.1 Smearing correction

A drift trial sums a set of channels in each integration $t$, which we call its 'mask'. The mask covers $S_t$ channels, and the two forms of the correction differ in how they choose them:

- `boxcar` is the correction used by the other kernels. It centres the same number of channels on the drift path in every integration, $S = \max(\lfloor |\dot{f}|\,\Delta t / |\Delta f| \rfloor, 1)$.
- `exact` finds the channels that the tone crosses between the start and the end of each integration, for a tone that starts at the centre of a channel. It then leaves out edge channels that hold too little power to be worth their noise, so $S_t$ can differ by a channel from one integration to the next.

Figure 1(a) shows both masks for a drift of 0.49 Hz/s, or 3.2 channels per integration. The `boxcar` mask covers 3 channels throughout, and the `exact` mask covers 3 or 4.

![Masks of the two smearing corrections, and the weights of the combined filter](../figs/tn24_masks_and_filters.png)

*Figure 1. (a) Channels summed in the first six integrations for a drift of 0.49 Hz/s, with the `exact` mask in blue and the `boxcar` mask in orange. The grey scale shows the fraction of the tone's power in each channel. (b) Weights of the combined filter for a smearing width $S = 6$ and boxcar widths $W$ of 1, 4 and 16 channels, normalized to unit noise variance.*

### 2.2 Boxcar widths

A boxcar of $W$ channels is applied on top of the mask. Within one integration, the result is the convolution of a boxcar of $S_t$ channels with one of $W$ channels: a trapezoid of $L_t = S_t + W - 1$ channels with weights

$$w_{t,k} = \min(k + 1,\; S_t,\; W,\; L_t - k), \qquad k = 0, \ldots, L_t - 1.$$

Figure 1(b) shows three examples. The S/N of a track is then

$$\mathrm{S/N} = \frac{\sum_{t,k} w_{t,k}\, x_{t,k}}{\sqrt{\sum_{t,k} w_{t,k}^2}},$$

where $x_{t,k}$ are the normalized samples under the filter. The denominator is the noise of that particular combination of mask and width, so one threshold applies to all of them. With the `boxcar` correction this is the filter that `SmearCorrMan` applies, and the tests confirm that both kernels give the same S/N.

Note that this normalization holds only if every sample counts. Samples that are blanked, or that lie outside the band, enter the sum as zeros and lower the S/N. The kernel therefore computes the S/N of such tracks again from their valid samples alone, and rejects any track with less than half of its noise variance left. It does not repeat the choice of trial, so a partly blanked track may be reported at a slightly different drift rate from the one that `ddsk` gives.

### 2.3 Cost of extra widths

ESAM splits each mask into parts that several drift trials share, so each part is summed only once. `jetsum` then builds the boxcars by doubling: the sum over $2W$ channels is the sum over $W$ channels plus the same sum $W$ channels further on. Each extra width costs about one addition per channel and trial, whatever its size. In contrast, `SmearCorrMan` sums all $L$ channels of the filter for every output channel, so its cost grows with the width.

Only the best combination is kept for each channel, and the dedoppler plane is never stored. This saves memory, but it means that the kernel must choose well, because a signal that loses the comparison leaves no trace.

## 3. Choice of the best trial

The obvious rule is to keep the combination with the highest S/N. It fails for signals wider than the widest filter, because any extra smearing then gathers more signal. The best S/N lies at a high drift rate, where the masks are widest, even if the signal is at rest.

`SmearCorrMan` avoids this problem by ranking trials above the threshold by $\mathrm{S/N}/\sqrt{S}$, separately for each width. That rule fails in turn when it compares different widths. For a fast tone, the correct filter has a large $S$ and is penalized for it, whereas a wide boxcar at a low drift rate has $S = 1$ and is not. Table 2 shows both failures in simulated data.

| Signal | Rule over all widths | Reported S/N | Drift rate (Hz/s) | Boxcar (channels) |
| :--- | :--- | ---: | ---: | ---: |
| Tone drifting at +3.592 Hz/s | highest S/N | 202.7 | +3.592 | 1 |
| | highest $\mathrm{S/N}/\sqrt{S}$ | 44.2 | +0.153 | 256 |
| 1200 channels wide, at rest | highest S/N | 46.1 | +7.021 | 512 |
| | highest S/N, then re-ranked | 44.6 | +0.153 | 512 |

*Table 2. Results of each rule for two simulated signals, searched with 10 widths (1 to 512 channels), `exact` smearing, and drift rates up to ±10 Hz/s. The tone was injected with S/N 1000 before smearing, and the wide signal adds 0.5σ to each sample.*

The kernel combines the two rules in two passes over the drift rates:

1. The first pass is one channel wide and ranks trials by $\mathrm{S/N}/\sqrt{S}$, as `SmearCorrMan` does.
2. The second pass covers all widths and keeps the highest S/N. If the widest boxcar wins, the signal may be wider still, so the drift rate of that hit is chosen again by $\mathrm{S/N}/\sqrt{S}$ among all trials of the same width.

For the `exact` mask, $S$ is the mean of $S_t$. The hits of both passes are merged as in any other boxcar search.

The first pass looks redundant, since the second includes a width of one channel, but it protects narrow signals close to wide ones. We simulated a drifting tone that starts 150 channels from the centre of a signal 64 channels wide. The second pass returned only the wide signal, at S/N 78, because peak finding keeps one hit within `min_fdistance`. The first pass found the tone at S/N 23. A search without boxcar trials needs only the first pass.

## 4. Sensitivity

### 4.1 Smearing correction

We injected tones of S/N 100 at 79 drift rates from 0.05 to 3.95 Hz/s, with 40 tones per rate at random positions within a channel. The S/N refers to a tone that stays in one channel in each integration. We also calculated the expected S/N without noise, applying the same rules to choose the trial. Figure 2 compares the two.

![Reported S/N against drift rate with and without smearing correction](../figs/tn24_smearing_sensitivity.png)

*Figure 2. Top: S/N reported for tones injected with S/N 100, without a smearing correction (green), with the `boxcar` correction (orange), and with the `exact` correction (blue). Lines are the calculation without noise, and points are means over 40 injected tones. Green points are omitted where fewer than 97% of the tones were found, because the mean is then biased, and the green lines stop near the detection threshold of 8. Bottom: ratio of the `exact` to the `boxcar` S/N. (a) Search one channel wide. (b) Search with four boxcar widths.*

The correction matters most without boxcar trials. At 1 Hz/s, a tone of S/N 100 is reported at S/N 35 with either correction and at about 15 without one. With boxcars of up to 8 channels, the uncorrected search does almost as well at 1 Hz/s (34.6 against 35.9), because the boxcars take up the smearing. That stops working once the tone crosses more channels per integration than the widest boxcar covers, at about 1.2 Hz/s here. By 4 Hz/s the calculated S/N is 11 without the correction and 18 with it.

The two corrections differ far less from each other. Averaged over the 79 rates, `exact` gives an S/N 0.7% higher than `boxcar` in the one-channel search and 0.2% higher with four widths. Table 3 shows that the averages hide larger differences below about 1.4 Hz/s. Above that rate, they agree to within 2%.

| Search | Mean ratio | Lowest ratio | Highest ratio |
| :--- | ---: | ---: | ---: |
| One channel wide | 1.007 | 0.895 at 0.60 Hz/s | 1.159 at 0.25 Hz/s |
| Four boxcar widths | 1.002 | 0.939 at 0.30 Hz/s | 1.043 at 0.45 Hz/s |

*Table 3. Ratio of the S/N with `exact` smearing to that with `boxcar` smearing, over 79 drift rates in steps of 0.05 Hz/s.*

Both extremes have simple causes. The `boxcar` correction rounds the smearing down, so a tone that crosses 1.9 channels per integration is not corrected at all. `exact` gains most just below 2 channels per integration (0.31 Hz/s). At exactly 2 channels per integration, the position changes. A tone that starts at the centre of a channel then touches 3 channels in every integration, and the `exact` mask covers all 3. A tone that starts at the edge of a channel fills only 2, for which the mask is one channel too wide. The same happens at 4 channels per integration (0.61 Hz/s), where the `exact` mask covers 5. The loss is therefore a consequence of designing the masks for one starting position, and other masks could avoid it.

### 4.2 Injection and recovery

We also injected signals of three widths at four drift rates, 40 of each, into simulated noise and searched for them with a threshold of 10. All had a total S/N of 60 before they were spread over the channels. Table 4 gives the fraction recovered. The kernels were almost equal, and `jetsum` recovered at least as many signals as `ddsk` in each of the 12 combinations of width and drift rate, with either correction.

| Kernel and smearing | Recovered, one width | Recovered, 8 widths | Unmatched hits, 8 widths |
| :--- | ---: | ---: | ---: |
| `ddsk` | 0.746 | 0.906 | 41 |
| `jetsum`, `boxcar` | 0.746 | 0.908 | 35 |
| `jetsum`, `exact` | 0.750 | 0.912 | 52 |

*Table 4. Recovery of 480 injected signals, with widths of 0, 12 and 60 Hz and drift rates of 0.1, 0.8, 1.9 and 3.6 Hz/s. Unmatched hits are those that correspond to no injected signal.*

One signal is 0.2% of the sample, so these differences amount to three signals at most and do not show that one kernel is more sensitive. Boxcar trials make the real difference: they raise the recovery from about 75% to 91% for every kernel. The `exact` search also returned the most unmatched hits.

Comb blanking was off in all these tests. `injection_recovery()` places its signals at regular intervals, and comb blanking takes them for a comb of interference: in one run it reduced 300 injected tones to a single hit. Anyone who repeats the tests should set `hitsearch.comb_blanking.enabled: false`.

### 4.3 Voyager 1

Table 5 compares the three brightest signals in the Voyager 1 test file, searched with the `wideband` preset. All three searches return the same five signals. The carrier drifts at −0.367 Hz/s, and the sidebands should share its drift rate. `ddsk` puts them 0.08 Hz/s away, whereas `jetsum` puts them at most 0.04 Hz/s away, because it compares widths and drift rates by S/N rather than ranking each width by $\mathrm{S/N}/\sqrt{S}$.

| Signal | `ddsk` | `jetsum`, `boxcar` | `jetsum`, `exact` |
| :--- | ---: | ---: | ---: |
| Carrier | 1094.9 at −0.367 | 1094.9 at −0.367 | 1127.2 at −0.367 |
| Sideband at 8419.520 MHz | 215.8 at −0.286 | 216.7 at −0.388 | 216.8 at −0.408 |
| Sideband at 8419.565 MHz | 212.0 at −0.286 | 213.0 at −0.367 | 213.0 at −0.408 |

*Table 5. S/N and drift rate (Hz/s) of the carrier and the two bright sidebands of Voyager 1, with 10 boxcar widths. The sidebands were found with a boxcar of 128 channels.*

Without boxcar trials, `exact` lowers the carrier from S/N 1095 to 1077, a reminder that its small average gain does not apply to every signal.

## 5. Speed and memory

Figure 3 shows the time to search one gulp of the Voyager 1 file once, for 1 to 10 boxcar widths. It covers dedoppler, filtering, and peak finding, but not preprocessing or later blanking passes. The gulp has 2^20 channels and the search covers 193 drift trials up to ±10 Hz/s with a threshold of 20. Each value is the median of seven runs on an otherwise idle NVIDIA RTX A4500.

![Search time against the number of boxcar widths](../figs/tn24_search_time.png)

*Figure 3. Time to search one gulp of 2^20 channels with the `ddsk` kernel (orange) and the `jetsum` kernel with `exact` smearing (blue), against the number of boxcar widths. The times with `boxcar` smearing are within 3% of the blue line.*

With one width, the kernels take the same time (31 ms). With two, `jetsum` is slower (61 against 47 ms) because the second pass doubles its work. The two are level at three widths, and `jetsum` pulls ahead beyond that: it is 1.9 times faster with 6 widths and 6.3 times faster with 10. Its time rises by only 20% between 2 and 10 widths, as the doubling scheme predicts. For `ddsk`, the last two widths alone (256 and 512 channels) account for more than half of the 462 ms.

The GPU buffers take 224 MiB for one width and 440 MiB for several, against 1564 MiB for `ddsk`, which stores the dedoppler and spectral kurtosis planes. Comb blanking still needs those planes. When a group of hits looks like a comb, the pipeline computes them with the `ddsk` kernel, and the savings in time and memory are lost for that gulp.

## 6. Limitations

The main uncertainty is strong broadband interference. We searched one gulp of a GBT L-band scan with dense interference (`blc43`, gulp 21), up to ±4 Hz/s with a threshold of 20 and a single blanking pass. Table 6 gives the number of hits.

| Search | `ddsk` | `jetsum`, `boxcar` | `jetsum`, `exact` |
| :--- | ---: | ---: | ---: |
| One width | 295 | 295 | 299 |
| 10 widths | 731 | 564 | 696 |

*Table 6. Hits in one L-band gulp with dense interference, for a single blanking pass.*

Without boxcar trials, `jetsum` with `boxcar` smearing reproduces the 295 hits of `ddsk`. With 10 widths the two differ: 307 of the `ddsk` hits have no `jetsum` counterpart within 8 channels or one boxcar width, and 194 of the `jetsum` hits have none in `ddsk`. Some are bright, with S/N up to 205 and 404 respectively. We expect differences, because `ddsk` reports hits from each width and `jetsum` only from the best, but we have not inspected them to see which correspond to real signals. Hit counts from the two kernels should therefore not be compared directly. Further blanking passes add to the differences, even without boxcar trials, since each pass depends on what the last one removed.

Three other limits apply. The kernel accepts at most 11 widths (up to 1024 channels), and it needs at least two integrations. The results above are for 16 integrations; we have not timed longer observations in `hyperseti`.

## 7. Conclusions

The `jetsum` kernel searches drift rate, smearing and boxcar width together. It recovers at least as many injected signals as `ddsk`, and it makes wide searches cheap enough that the number of widths hardly affects the run time. We recommend the following settings:

- Use `kernel: jetsum` for searches with four or more boxcar widths.
- Keep `kernel: ddsk`, the default, for searches with one or two widths, where `jetsum` offers no gain in speed, and for surveys that must be compared with earlier hit counts.
- Set `dedoppler.jetsum.smearing: boxcar` to reproduce the S/N of the other kernels. The choice between the two corrections has little effect on sensitivity.

For example, this configuration searches widths of 1 to 32 channels:

```yaml
dedoppler:
  kernel: jetsum
hitsearch:
  boxcar_search:
    enabled: true
    n_trials: 6
```

Before `jetsum` could become the default for wideband searches, three pieces of work would be needed:

1. Inspect the hits that only one kernel finds in the L-band gulp, and repeat the comparison on a full scan.
2. Design the `exact` masks for the average starting position within a channel, which should remove the losses at 2 and 4 channels per integration.
3. Change `injection_recovery()` so that comb blanking can stay on, for example by placing signals at irregular intervals.

## Code and data availability

The kernel is in `hyperseti/kernels/jetsum_search.py`, with tests in `test/test_jetsum_kernel.py`. The [dedoppler page](../pipeline/dedoppler.md#jetsum-kernel) describes its options and installation. All results use `jetsum` 0.4.0 (commit 094f500). The Voyager 1 file is part of the public Breakthrough Listen test data, which `hyperseti` downloads for its own tests. The L-band scan is not distributed with `hyperseti`, and the scripts that made the measurements and figures are not in the repository.

## Disclosure

This technical note was prepared with AI assistance using Claude Opus 5.6 under human direction. The AI assistant also wrote the kernel and ran the measurements reported here.

## References

- Gupta, V., Bannister, K. W., Flynn, C., & James, C. (2024). 'Efficient Summation of Arbitrary Masks – ESAM.' arXiv:2412.10678. https://arxiv.org/abs/2412.10678
