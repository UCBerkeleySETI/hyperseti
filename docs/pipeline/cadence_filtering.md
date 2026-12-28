# Cadence filtering

A single radio observation cannot distinguish a distant narrowband technosignature from local or terrestrial
radio-frequency interference (RFI), because both can produce drifting narrowband hits. A 'cadence' breaks
this degeneracy by alternating between the target position (ON) and spatially separated reference fields (OFF),
for example in an `ABACAD` sequence. A genuine celestial signal localized to the target appears only in the ON
scans along a coherent frequency-drift trajectory, whereas RFI entering telescope sidelobes or local electronics
typically appears in the OFF scans as well, or shares RFI-like spectral and kinematic signatures across the band.

Hyperseti provides two cadence filtering algorithms, seticore-style trajectory matching and HDBSCAN midpoint
clustering with comb and property filtering. Both operate on the hit tables that `find_et` produces for all the
scans in a cadence. The [cadence (ON-OFF) search notebook](../usage/cadence.ipynb) shows how to use them and
gives full parameter tables.

## Spatial and kinematic assumptions

Before comparing hits across scans, `check_cadence` verifies that every scan shares the same channel width
(`foff`) and sampling time (`tsamp`). Two search choices strongly affect cadence filtering:

1. The drift-rate discretization matters because cadence filters extrapolate or compare hit trajectories across
   scans spanning several minutes. The [`optimal` dedoppler plan](dedoppler.md#drift-rate-plans) keeps drift-rate
   quantization at the fine resolution $\Delta\dot{f} = \Delta f / [(N_{\text{time}} - 1) t]$, whereas the
   coarser high-drift steps of the `hybrid` plan, and even more of the `stepped` plan, can shift extrapolated frequencies outside the matching tolerances.
2. Stationary (zero-drift) tones are signals with zero frequency drift relative to the observer. They are almost
   always terrestrial or instrumental RFI, such as local oscillator leakage or unshifted carriers, because
   Earth's rotation gives distant sky targets a nonzero Doppler acceleration, and therefore a nonzero drift rate.
   Both cadence methods drop zero-drift ON hits by default (`remove_zero_drift=True`).

## Seticore trajectory matching and interval veto

The `'seticore'` method (`SeticoreEventSearch`) implements the classical ON-OFF filter from `seticore` /
`seticore2` (`find_events.cpp`), extended to operate on a common frequency grid and isolate beams in
multi-beam data (`beam_idx`).

```mermaid
flowchart TD
    hits(["<b>ON & OFF scan hit tables</b><br/>check_cadence: matching foff & tsamp"])
    grid["<b>1. Project onto scan-0 channel grid</b><br/>map each hit to integer interval [i0, i1]"]
    extrap["<b>2. Forward ON-scan extrapolation</b><br/>project each scan-0 ON hit (f0, ḟ0) to every ON scan within w(t_s)"]
    on_chk{"Every ON scan has<br/>exactly 1 match?"}
    drop1["<b>Reject candidate</b><br/>missing or ambiguous ON match"]
    env["<b>3. Bound drift envelope</b><br/>[lo − wiggle_off, hi + wiggle_off] across matched ON hits"]
    off_chk{"Zero overlapping<br/>OFF-scan hits?"}
    drop2["<b>Reject candidate</b><br/>OFF-scan interval veto"]
    keep(["<b>Accept event</b><br/>write matched ON hits"])

    hits --> grid --> extrap --> on_chk
    on_chk -->|"No"| drop1
    on_chk -->|"Yes"| env --> off_chk
    off_chk -->|"No"| drop2
    off_chk -->|"Yes"| keep

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31
    classDef veto fill:#fdecea,stroke:#b84233,stroke-width:1.5px,color:#6e1f16
    classDef accept fill:#eaf5ee,stroke:#2e7d4f,stroke-width:1.5px,color:#1b4d31

    class hits io
    class grid,extrap,env stage
    class on_chk,off_chk decision
    class drop1,drop2 veto
    class keep accept
```

### 1. Grid projection

Each scan's hits are projected onto the first scan's channel grid so that scans need not start at the exact
same `fch1`:

$$i_0 = \text{round}\!\left(\frac{f_{\text{start}} - f_{\text{ch1},0}}{\Delta f}\right), \qquad i_1 = \text{round}\!\left(\frac{f_{\text{end}} - f_{\text{ch1},0}}{\Delta f}\right)$$

where $f_{\text{end}} = f_{\text{start}} + \dot{f} \cdot t_{\text{dur}}$ (with $\dot{f}$ converted to MHz/s) and
$\Delta f$ is the channel width (`foff`). Each hit therefore spans the integer channel interval
$[\min(i_0, i_1), \max(i_0, i_1)]$.

### 2. Forward ON-scan extrapolation

Starting from each candidate hit $(f_0, \dot{f}_0)$ in the first ON scan, the algorithm
extrapolates its linear trajectory to the start time $t_s$ of every ON scan:

$$f_{\text{exp}}(t_s) = f_0 + \dot{f}_0 (t_s - t_0)$$

It then converts $f_{\text{exp}}$ to an expected channel index $i_{\text{exp}}$. An ON scan matches if and only if
exactly one hit (with the same `beam_idx`, when present) starts within a channel half-width

$$w(t_s) = \text{wiggle\_on} + \left\lceil \frac{|t_s - t_0| \cdot \text{drift\_tol}}{|\Delta f_{\text{Hz}}|} \right\rceil$$

and, optionally, satisfies $|\dot{f} - \dot{f}_0| \le \text{max\_drift\_diff}$. With the default
`drift_tol = 0`, the tolerance stays fixed at `wiggle_on` channels (matching `seticore`); increasing `drift_tol`
widens the window linearly with elapsed time to accommodate drift-rate measurement error or slowly accelerating
signals.

### 3. Drift-interval bounding and OFF veto

From the matched ON hits, the algorithm takes the full channel envelope covered by their drift paths,

$$\text{lo} = \min_{\text{ON}} \min(i_0, i_1), \qquad \text{hi} = \max_{\text{ON}} \max(i_0, i_1)$$

and widens it by `wiggle_off` channels on either side to $[\text{lo} - \text{wiggle\_off}, \text{hi} + \text{wiggle\_off}]$.
Using a sorted interval index (`_ScanChannelIndex`), it counts how many hits in each scan have a drift interval
overlapping that widened band. The candidate is accepted as an event only if every ON scan has count 1 and every
OFF scan has count 0.

Comb blanking (`hitsearch.comb_blanking`, on in the `cadence` preset) keeps one hit per frequency comb. The other
teeth of an OFF-scan comb are therefore rebuilt from its `comb_f_min`, `comb_f_max`, and `comb_spacing_hz` columns, and
each one counts as an OFF hit. The widened band covers all the channels that a signal drifts through during the
cadence, so an OFF comb with a spacing narrower than this band vetoes every candidate within its span. Dense packs
without a regular spacing cannot be rebuilt.

### Limitations of box-overlap vetoing

The OFF veto tests only whether channel intervals overlap, regardless of drift rate or signal morphology. This
causes two problems:

* Crossing RFI causes false negatives. An OFF-scan interferer drifting across $[\text{lo} - \text{wiggle\_off}, \text{hi} + \text{wiggle\_off}]$ at a completely different drift rate vetoes a genuine ON track.
* Non-local RFI structures are missed. A drifting frequency comb, or an ensemble of RFI signals sharing a common drift rate and spectral kurtosis, can evade detection if one tooth or burst happens to fall below the OFF-scan threshold.

## HDBSCAN clustering and multi-stage RFI filtering

The `'hdbscan'` method (`HDBSCANEventSearch`) addresses these limitations with a four-stage pipeline: fast
kinematic pre-filtering, midpoint-frequency track clustering with HDBSCAN, frequency comb detection, and
non-local signal-property clustering.

```mermaid
flowchart TD
    in_hits(["<b>ON & OFF scan hit tables</b><br/>check_cadence: matching foff & tsamp"])

    subgraph s0_grp ["Stage 0 · O(N log N) pre-filtering"]
        direction TB
        s0["<b>prefilter_candidates</b><br/>project to cadence midpoint · prune zero_drift ·<br/>check ON support · sorted OFF pre-veto (off_match)"]
    end

    subgraph s1_grp ["Stage 1 · Midpoint track clustering"]
        direction TB
        s1["<b>cluster_tracks_hdbscan</b><br/>block-partitioned HDBSCAN on (Δf_mid, Δḟ, log1p(SK))<br/>+ connected-component split → summarize_tracks"]
    end

    subgraph s2_grp ["Stage 2 · Frequency comb veto"]
        direction TB
        s2["<b>find_frequency_combs</b><br/>OLS lattice fit f(k) = f0 + k·s across same-drift tracks"]
        s2_chk{"Comb contains<br/>OFF track?"}
        v_comb["<b>Veto comb teeth</b><br/>rfi_reason = comb_rfi"]
        s2 --> s2_chk
        s2_chk -->|"Yes"| v_comb
    end

    subgraph s3_grp ["Stage 3 · Non-local property clustering"]
        direction TB
        s3["<b>cluster_track_properties_hdbscan</b><br/>cluster in (drift_rate, log1p(SK), extra_features)"]
        s3_chk{"Cluster has ≥<br/>property_min_off_tracks?"}
        v_prop["<b>Veto ON tracks</b><br/>rfi_reason = property_rfi"]
        s3 --> s3_chk
        s3_chk -->|"Yes"| v_prop
    end

    out_ev(["<b>Label hits & extract events</b><br/>rfi_reason on all hits · clean ON tracks (≥ min_on_scans)<br/>best-S/N hit per (event_id, scan_idx)"])

    in_hits --> s0 --> s1 --> s2
    s2_chk -->|"No (ON-only preserved)"| s3
    s3_chk -->|"No (clean ON track)"| out_ev

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31
    classDef veto fill:#fdecea,stroke:#b84233,stroke-width:1.5px,color:#6e1f16
    classDef accept fill:#eaf5ee,stroke:#2e7d4f,stroke-width:1.5px,color:#1b4d31

    class in_hits io
    class s0,s1,s2,s3 stage
    class s2_chk,s3_chk decision
    class v_comb,v_prop veto
    class out_ev accept
```

### Stage 0: $O(N \log N)$ pre-filtering

Real surveys can produce tens or hundreds of thousands of hits per cadence, which makes dense all-pairs
clustering expensive. When `prefilter=True` (the default), `prefilter_candidates` projects every hit to the
cadence midpoint $t_{\text{cad,mid}} = \frac{1}{2}(t_{\min} + t_{\max})$,

$$f_{\text{cad,mid}} = f_{\text{mid}} + \dot{f}(t_{\text{cad,mid}} - t_{\text{mid}})$$

and uses sorted 1D frequency sweeps to eliminate obvious non-candidates before HDBSCAN runs. The pre-filter has
four steps:

1. Zero-drift pruning marks ON hits with $|\dot{f}| \le \text{zero\_drift\_tol}$ as `zero_drift`.
2. ON-scan support pruning splits active ON hits into frequency blocks separated by gaps wider than the
   maximum kinematic matching reach, and removes groups whose connected components under `max_distance` span
   fewer than `min_on_scans` distinct ON scans.
3. The direct OFF-match pre-veto sweeps sorted OFF hits near each surviving ON candidate. If any OFF hit lies
   within normalized track distance `pre_off_distance`, the ON hit is vetoed as `off_match`, the veto is
   propagated across tightly linked ON neighbours ($\le \text{pre\_off\_distance}$), and ON-scan support is
   re-checked.
4. Block window selection passes only surviving ON candidates and OFF hits within the HDBSCAN block window
   $w_{\text{block}}$ into Stage 1. If no ON track survives Stage 1, Stages 2 and 3 exit immediately; otherwise,
   remaining drift-relevant OFF hits outside the Stage 1 subset are grouped into tracks (`fast_group_off_tracks`)
   so Stages 2 and 3 still see them.

### Stage 1: Midpoint-frequency track clustering

Rather than extrapolating from scan 0 to every later scan, `HDBSCANEventSearch` represents each hit $i$ at its
own scan midpoint:

$$t_i = t_{\text{start}, i} + \frac{1}{2} t_{\text{dur}, i}, \qquad f_i = f_{\text{start}, i} + \frac{1}{2} \dot{f}_i t_{\text{dur}, i}$$

`midpoint_frequency_diff` compares two hits, 1 and 2, at their shared time midpoint $t_m = \frac{1}{2}(t_1 + t_2)$:

$$\Delta f_{\text{mid}} = (f_2 - f_1) - \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1)$$

Comparing trajectories at the pairwise midpoint has an important mathematical property for accelerating
signals ($f(t) = f_0 + \dot{f}_0 t + \frac{1}{2}\ddot{f} t^2$, such as an orbiting spacecraft). Because the
average drift rate over a scan equals the instantaneous drift at the scan midpoint, $\dot{f}_i = \dot{f}_0 + \ddot{f} t_i$,
the quadratic displacement satisfies

$$f(t_2) - f(t_1) = \dot{f}_0(t_2 - t_1) + \frac{1}{2}\ddot{f}(t_2^2 - t_1^2) = \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1)$$

Hence $\Delta f_{\text{mid}} = 0$ identically for both constant-drift and constant-acceleration signals, and
$|\Delta f_{\text{mid}}|$ is symmetric under exchanging hits 1 and 2.

#### Normalized pairwise track distance

For each pair $(i, j)$ separated by $\Delta t = t_j - t_i$, `pairwise_track_distance` combines midpoint
frequency discrepancy, drift-rate discrepancy, and optional signal-property differences in quadrature:

$$D_{ij}^2 = \left(\frac{\Delta f_{\text{mid}}}{\sigma_f}\right)^2 + \left(\frac{\dot{f}_j - \dot{f}_i}{\sigma_d}\right)^2 + \sum_k \left(\frac{p_{j,k} - p_{i,k}}{\sigma_{p,k}}\right)^2$$

with time-dependent scales

$$\sigma_f = \sqrt{\text{freq\_tol\_hz}^2 + (\text{drift\_tol} \cdot |\Delta t|)^2}, \qquad \sigma_d = \sqrt{\text{drift\_tol}^2 + (\text{accel\_tol} \cdot |\Delta t|)^2}$$

By default (`sk_col='auto'`), the property axis uses stabilized spectral kurtosis $\log(1 + \max(\text{SK}, 0))$
(from `ddsk` if present, otherwise `hit_sk`), normalized by `ddsk_tol`, plus any user-supplied `extra_features`.
Non-finite feature pairs contribute 0 on that axis.

#### Block-partitioned HDBSCAN

To avoid building an $N \times N$ matrix across the entire band, `cluster_tracks_hdbscan` sorts hits by
$f_{\text{cad,mid}}$ and splits them at gaps larger than $w_{\text{block}}$. Blocks of up to `max_dense_block`
(3000) hits are clustered with `HDBSCAN(metric='precomputed')` on $D$; larger blocks use Euclidean HDBSCAN in
projected $(f_{\text{cad,mid}} / \sigma_{f,\text{blk}}, \dot{f} / \sigma_{d,\text{blk}}, \dots)$ coordinates. Any
HDBSCAN cluster whose threshold graph $D_{ij} \le \text{max\_distance}$ disconnects into multiple components
is split so transitive chaining cannot merge unrelated signals.

Each cluster and each unclustered singleton is summarized into a 'track' (`summarize_tracks`) carrying its
median drift rate, median projected frequency, median transformed SK, and distinct ON/OFF scan counts. A
crossing OFF signal with a different drift rate or SK forms a separate track and does not false-veto a
genuine ON track.

### Stage 2: Frequency comb detection

Electronic interference from clocks, switching power supplies, and digital harmonics frequently appears as a
'frequency comb': a family of narrowband tracks sharing a common drift rate and lying on a linear lattice
$f(k) = f_0 + k \cdot s$ with fundamental spacing $s$. Even when an OFF scan misses individual teeth, other
teeth in the comb often appear in OFF scans.

`find_frequency_combs` detects combs among the track summaries in four steps:

1. It finds candidate edges: pairs of tracks with matching drift rates
   ($|\Delta \dot{f}| \le \text{comb\_drift\_tol} + \text{accel\_tol} \cdot |\Delta t|$), matching transformed SK
   (within `comb_ddsk_tol`), and a midpoint separation between `comb_min_spacing_hz - comb_tol_hz` and
   `comb_max_gap * comb_max_spacing_hz + comb_tol_hz`.
2. It discovers fundamental spacings by clustering pair separations in $[\text{comb\_min\_spacing\_hz}, \text{comb\_max\_spacing\_hz}]$,
   accepting spacings supported by $\ge 2$ pairs (or by a fundamental and harmonic pair when `comb_max_gap >= 2`),
   and adds any explicit `comb_spacings_hz`.
3. It refines the lattice for each candidate spacing $s$: it builds connected components of edges consistent
   with integer multiples $k \cdot s$ ($1 \le k \le \text{comb\_max\_gap}$), fits $(f_0, s)$ by ordinary least
   squares, rejects outlier tracks beyond the drift-adjusted frequency tolerance, and refits on the inliers. It
   then splits the result into sub-combs wherever consecutive occupied teeth are separated by more than
   `comb_max_gap`.
4. It ranks valid combs (those with at least `comb_min_size` distinct teeth) by member count, breaks ties toward
   smaller $s$, and assigns tracks to combs greedily.

In a crowded band, unrelated tracks often line up by accident. `find_frequency_combs` therefore estimates the
probability that a track lies on such a comb by chance, from the density of nearby tracks with a similar drift rate
and spectral kurtosis, and discards combs for which it exceeds `comb_max_chance` (default 0.01). Two tracks always
define a lattice, so only the teeth beyond the first two count as evidence. Three teeth are enough in a quiet band,
but a band crowded with tracks at the same drift rate needs four or more. If the spacing
is listed in `comb_spacings_hz`, one track defines the lattice, so every tooth but the first counts. Set `comb_max_chance=None` to accept every comb with `comb_min_size` teeth.

Any comb containing at least one OFF-contaminated track vetoes all its member tracks as `comb_rfi`, including
ON-only teeth. Purely ON-only multi-tone signals, such as a spacecraft carrier and its two modulation
sidebands, are preserved unless you explicitly configure `max_on_only_comb_size`.

### Stage 3: Non-local signal property clustering

An interference source may hop in frequency across scans or produce sporadic narrowband bursts across the band
while retaining a characteristic signature in drift rate, spectral kurtosis, or hit morphology. Stage 3
(`cluster_track_properties_hdbscan`) ignores frequency altogether and clusters active tracks in normalized
signal-property space. By default, that space is `(drift_rate / drift_tol, log1p(SK) / ddsk_tol)` plus any
`extra_features`; `property_features` sets it explicitly instead.

When pre-filtering is active, clustering is anchored to tracks within $\max(3 \cdot \text{property\_max\_distance}, 5.0)$
of at least one surviving ON track. Clusters are then refined into connected components of Euclidean radius
`property_max_distance`. Any property cluster containing at least `property_min_off_tracks` (default 2)
OFF-contaminated tracks vetoes all ON tracks in that cluster as `property_rfi`.

### Final labelling and event extraction

Every hit receives a diagnostic status (`rfi_reason`). The statuses, in order of precedence, are as follows:

1. `off_scan`: the hit belongs to an OFF scan.
2. `zero_drift`: the hit is an ON hit with $|\dot{f}| \le \text{zero\_drift\_tol}$.
3. `off_match`: the hit belongs to an OFF-contaminated track or matched an OFF hit in the pre-filter, or a tooth of a comb that
   comb blanking reduced to one OFF hit.
4. `comb_rfi`: the hit belongs to an OFF-contaminated frequency comb (or an oversized ON-only comb).
5. `property_rfi`: the hit belongs to an OFF-contaminated property cluster.
6. `too_many_on_hits`: the hit belongs to a track that exceeds `max_hits_per_on_scan`.

The clean ON tracks that remain are output as events if they span at least `min_on_scans` distinct ON scans
(and, when `min_on_scans >= 2`, belong to an HDBSCAN cluster). Each event keeps the highest-S/N hit per
`(event_id, scan_idx)`.

## Choosing between methods

The table below compares the two methods.

| Aspect | `seticore` | `hdbscan` |
|---|---|---|
| Trajectory comparison | Forward extrapolation from the first ON scan to scan start times | Symmetric pairwise comparison at time midpoints |
| Accelerating signals ($\ddot{f} \neq 0$) | Needs larger `drift_tol` / `wiggle_on` | Zero midpoint bias for constant $\ddot{f}$ |
| Crossing OFF hits (different drift / SK) | Vetoes ON track if drift paths overlap in channel window | Separated into distinct tracks; no false veto |
| Multi-beam isolation | Isolates ON matches and OFF vetoes per `beam_idx` | Labels each `beam_idx` separately |
| Spectral kurtosis & extra features | Not used | Used in track clustering, combs, and property clustering |
| Non-local RFI (combs, property clusters) | Not detected | Vetoed via Stage 2 combs and Stage 3 property HDBSCAN |
| Hit-level diagnostics | Returns surviving event rows only | `label_hits()` annotates every hit with cluster, comb, and `rfi_reason` |

Step-by-step usage examples and configuration tables are in the [cadence (ON-OFF) search](../usage/cadence.ipynb)
and [hit screening](../usage/screening.ipynb) notebooks.
