# Cadence filtering

A single radio observation cannot distinguish a distant narrowband technosignature from local or terrestrial
radio-frequency interference (RFI), because both can produce drifting narrowband hits. A 'cadence' breaks
this degeneracy by alternating between the target position (ON) and spatially separated reference fields (OFF),
for example in an `ABACAD` sequence. A genuine celestial signal localized to the target appears only in the ON
scans along a coherent frequency-drift trajectory, whereas RFI entering telescope sidelobes or local electronics
typically appears in the OFF scans as well, or shares RFI-like spectral and kinematic signatures across the band.

Hyperseti provides three cadence filtering algorithms: seticore-style trajectory matching, HDBSCAN midpoint
clustering with comb and property filtering, and direct track matching with a check against the OFF data. All
three operate on the hit tables that `find_et` produces for the scans of a cadence;
[Choosing between methods](#choosing-between-methods) compares them. The
[cadence (ON-OFF) search notebook](../usage/cadence.ipynb) shows how to use them and gives full parameter tables.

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
   All three methods drop zero-drift ON hits by default (`remove_zero_drift=True`).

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

## Track matching and the data check

The `'track'` method (`TrackEventSearch`) is a cadence filter for bands crowded with interference. Like the track
clustering of `'hdbscan'`, it compares hits by frequency along the track, drift rate, and spectral kurtosis (SK), so
a signal that shares a frequency with RFI survives if its drift rate or kurtosis differs. It compares hits directly
instead of clustering them, and a second step, the 'data check', then looks for each event in the data of the OFF
scans. In the crowded band [tested below](#performance-in-a-crowded-band), `'track'` finds 59% of added signals, and
the other two methods find 13% each.

The other methods lose signals there for different reasons. The OFF window of `'seticore'` covers every channel that
the signal drifts through during the cadence, and a crowded band nearly always has an unrelated OFF hit or comb tooth
in that window. `'hdbscan'` loses most of its signals in Stage 3, because in a large population of RFI some tracks
resemble any given signal in drift rate and kurtosis.

```mermaid
flowchart TD
    t_hits(["<b>ON & OFF scan hit tables</b><br/>check_cadence: matching foff & tsamp"])
    t_link["<b>1. Link ON hits</b><br/>closest match in frequency along the track, ḟ and log1p(SK)"]
    t_on{"Match in<br/>every ON scan?"}
    t_drop["<b>Drop track</b><br/>missing from an ON scan"]
    t_off{"<b>2. OFF hit or comb tooth</b><br/>that matches the track?"}
    t_veto["<b>Reject track</b><br/>OFF-hit veto"]
    t_data{"<b>3. Data check</b><br/>signal on the same path<br/>in any OFF scan's data?"}
    t_rej["<b>Reject event</b><br/>kept in rejected_events"]
    t_keep(["<b>Accept event</b><br/>one row per ON scan"])

    t_hits --> t_link --> t_on
    t_on -->|"No"| t_drop
    t_on -->|"Yes"| t_off
    t_off -->|"Yes"| t_veto
    t_off -->|"No"| t_data
    t_data -->|"Yes"| t_rej
    t_data -->|"No"| t_keep

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31
    classDef veto fill:#fdecea,stroke:#b84233,stroke-width:1.5px,color:#6e1f16
    classDef accept fill:#eaf5ee,stroke:#2e7d4f,stroke-width:1.5px,color:#1b4d31

    class t_hits io
    class t_link stage
    class t_on,t_off,t_data decision
    class t_drop,t_veto,t_rej veto
    class t_keep accept
```

### Distance between two hits

The method assumes that a signal is present in every ON scan, and that its drift rate changes no faster than the
Earth's rotation allows. Each hit is represented by its frequency $f$ at the middle of its scan, its drift rate
$\dot f$, and its kurtosis. For two hits $i$ and $j$ separated by a time $\Delta t$, the distance is

$$
d_{ij}^2 = \left(\frac{(f_j - f_i) - \tfrac{1}{2}(\dot f_i + \dot f_j)\,\Delta t}{\sigma_f}\right)^2
         + \left(\frac{\dot f_j - \dot f_i}{\sigma_{\dot f}}\right)^2
         + \left(\frac{\log(1 + \mathrm{SK}_j) - \log(1 + \mathrm{SK}_i)}{\sigma_{\mathrm{SK}}}\right)^2,
$$

where the scales are

$$
\sigma_f = \sqrt{\text{freq\_tol\_hz}^2 + (\tfrac{1}{4}\,\text{drift\_tol}\,\Delta t)^2}, \qquad
\sigma_{\dot f} = \sqrt{\text{drift\_tol}^2 + (\text{accel\_tol}\,\Delta t)^2},
$$

and $\sigma_{\mathrm{SK}}$ is `sk_link_tol` between two ON hits and `sk_tol` between an ON hit and an OFF hit. Two hits
match if $d_{ij} \le \text{max\_distance}$, which is 1.5 by default. The frequency term is zero for any constant
change of drift rate, as [shown above](#stage-1-midpoint-frequency-track-clustering).

The defaults follow from the resolution of the data: `freq_tol_hz` is five channels, and `drift_tol` is two drift
steps. `accel_tol` is the largest change of drift rate that the Earth's rotation causes at the observing frequency,
$\omega^3 R_\oplus f / c$, where $\omega$ is the Earth's angular speed and $R_\oplus$ its radius. A transmitter on a
spacecraft in orbit can change its drift rate faster, so increase `accel_tol` to search for one.

For example, a GBT L-band cadence with 2.79 Hz channels and 16 integrations of 18.25 s has a drift step of 0.010 Hz/s,
which gives `freq_tol_hz` = 14 Hz and `drift_tol` = 0.020 Hz/s. An OFF hit in the next scan, exactly on the path of an
ON track, then rejects it only if the two drift rates differ by less than about 0.03 Hz/s. With equal drift rates, an
OFF hit with an SK of 2 rejects a track with an SK of 1 ($d$ = 0.8), but one with an SK of 4 does not ($d$ = 1.8).

### Matching

`match_tracks` finds the events in four steps:

1. It starts a track at each hit of the first ON scan. In each later ON scan, the track takes the hit closest to its
   previous one, and a track without a match is dropped. The kurtosis tolerance is loose here (`sk_link_tol` = 3),
   because scintillation, for example, can change the kurtosis of a real signal from scan to scan.
2. It rejects a track if an OFF hit matches any of the track's ON hits. The kurtosis tolerance is tighter here
   (`sk_tol` = 0.5), so an OFF hit at the same frequency but with a different drift rate or kurtosis does not reject
   the track.
3. It rejects a track that lies on a tooth of an OFF comb that comb blanking reduced to one hit, if the drift rates
   also match. The kurtosis of the missing teeth is unknown and is not compared.
4. It keeps the strongest of any tracks that share a hit, because they are one signal.

Hits are sorted by frequency, and each is compared only with those near its predicted frequency. The time taken
therefore grows with the number of hits and not with its square: 290 000 hits take about 0.1 s.

### The data check

A hit table does not list all the interference in a scan. Some is below the search threshold, and some is hidden by
stronger signals nearby. In crowded bands most of the tracks that survive matching are interference of this kind:
without added signals, 58 survive in the cadence tested below. `check_events` therefore measures each event in the
data of every OFF scan, along the path through its ON hits. The path is a cubic between two ON scans, and a straight
line before the first and after the last.

The 'strength' of a path is the median over time of its S/N in each integration, multiplied by
$\sqrt{N_{\text{time}}}$, where $N_{\text{time}}$ is the number of integrations. For a steady signal it is close to the
S/N of a hit. Unlike a sum, the median hardly changes when bright interference crosses the path, because the crossing
affects only a few integrations. The check takes the highest strength within `search_channels` (3) of the path and one
drift step of its slope, and searches further from the path in scans that are further from an ON hit.

An event is rejected if its strength in any OFF scan is at least `min_strength` (5) and also at least `max_ratio` (0.5)
of its median strength in the ON scans. The second condition allows a very bright source to leak into the OFF
pointings. An event passes if its path lies outside the band of every OFF scan, because there is then nothing to
measure; its `ref_strength` is NaN.

The check reads the data files, whereas event search methods use only hit tables, so it is a separate step.
`find_et_cadence`, `run_cadence`, and `CadenceResult.find_events` run it by default for `'track'`, and with
`data_check=True` for the other methods; the plain `find_events` function never does. If the data files are missing,
the default check is skipped with a warning, and `data_check=True` raises an error.

### Performance in a crowded band

We tested the methods on one six-scan GBT L-band cadence with heavy interference, at a threshold of 10 and drift rates
up to 4 Hz/s. We added two sets of ON-only signals, with an S/N of 15 or 30, to six crowded coarse channels: 479 steady
tones spread over the band, and 459 signals that cross interference or run beside it. The table gives the percentage of
each set that every method reports as events; the 1σ counting uncertainty is at most 2.3 percentage points.

| Method | Steady tones | Signals on interference |
|---|---|---|
| Hit in all three ON scans | 64% | 23% |
| `seticore` | 13% | 0% |
| `hdbscan` | 13% | 4% |
| `hdbscan`, `enable_property_clustering=False` | 46% | 18% |
| `track`, `data_check=False` | 62% | 19% |
| `track` | 59% | 15% |

The first row is the most that any method could find, because all of them work from the hit tables. `'track'` comes
close to this limit, so most of the remaining losses are in the hit search and not in the cadence filter.

To estimate the rate of false events, we swapped the ON and OFF scans of the same cadence, without added tones, so that
every event is false. Matching alone gives 68 events, and the data check leaves 3. The 18 other ways of splitting the
six scans into two sets of three give a median of 5 false events and a maximum of 89. In the correct order, the
cadence has no events.

### Limitations

- All the results above come from one cadence, which we also used to choose the default options. Expect different
  numbers in other bands, and look at the events by eye.
- A signal must have a hit in every ON scan. One that switches off, or scintillates below the threshold in one scan, is
  lost; `'hdbscan'` can allow for this with `min_on_scans`.
- The data check rejects almost every signal that runs close beside steady interference at the same drift rate, even if
  its kurtosis is different. Of the signals added 10–30 Hz (4–11 channels) from interference, matching alone finds 7%, and
  1% remain after the check. Rejected events are kept in `CadenceResult.rejected_events`, or the `findET --rejected-out`
  file, for this reason.
- A signal whose frequency jumps between scans is not one track. The sidebands of Voyager 1, which jump by about 320 Hz
  during the test cadence, are missed, and only its carrier is an event.

### Other beams as references

`match_tracks` compares target `View`s, which must all see a signal, with reference `View`s, which must not. In a
cadence the targets are the ON scans and the references the OFF scans, but the same comparison applies to beams that
observe at the same time. If you set `beam_leakage`, `TrackEventSearch` also uses the other beams of each ON scan as
references, and the data check measures them too. A matching hit in another beam rejects an event only if its S/N is
above that fraction of the event's S/N, because a bright source leaks into neighbouring beams. No OFF scans are needed,
so `pattern='A'` searches a single observation. We have tested this with synthetic data only.

## Choosing between methods

`'seticore'` reproduces a published algorithm and is the default. Use `'track'` in bands with heavy interference, or when
a signal may cross interference. Use `'hdbscan'` to label every hit with the reason it was rejected, or to allow a signal
to be missing from an ON scan. The table below compares the three methods.

| Aspect | `seticore` | `hdbscan` | `track` |
|---|---|---|---|
| Trajectory comparison | Forward extrapolation from the first ON scan to scan start times | Symmetric pairwise comparison at time midpoints | From each ON scan to the next, at time midpoints |
| Accelerating signals ($\ddot{f} \neq 0$) | Needs larger `drift_tol` / `wiggle_on` | Zero midpoint bias for constant $\ddot{f}$ | As `hdbscan`, and allows for the Earth's rotation by default |
| Crossing OFF hits (different drift / SK) | Vetoes ON track if drift paths overlap in channel window | Separated into distinct tracks; no false veto | Kept |
| Multi-beam isolation | Isolates ON matches and OFF vetoes per `beam_idx` | Labels each `beam_idx` separately | Separate, or compared with other beams (`beam_leakage`) |
| Spectral kurtosis & extra features | Not used | Used in track clustering, combs, and property clustering | SK only, between ON hits and for the OFF veto |
| Non-local RFI (combs, property clusters) | Not detected | Vetoed via Stage 2 combs and Stage 3 property HDBSCAN | Not detected |
| Interference without an OFF hit | Not detected (available with `data_check=True`) | Not detected (available with `data_check=True`) | Rejected by the data check |
| Signals missing from an ON scan | Rejected | Allowed with `min_on_scans` | Rejected |
| Hit-level diagnostics | Returns surviving event rows only | `label_hits()` annotates every hit with cluster, comb, and `rfi_reason` | Event rows, and `rejected_events` from the data check |

Step-by-step usage examples and configuration tables are in the [cadence (ON-OFF) search](../usage/cadence.ipynb)
and [hit screening](../usage/screening.ipynb) notebooks.
