# Design notes

Deliberate architectural decisions in `hyperseti`, and why certain techniques used by other SETI search codes are intentionally avoided or implemented differently.

## No 2D connected-components hit grouping

Some pipelines (for example, `bliss`) group threshold crossings into 2D connected components in `(drift, frequency)` space and collapse each island to a single hit. `hyperseti` deliberately uses 1D peak finding with iterative hit blanking instead.

- **Signals hidden behind strong RFI:** 2D connected-component grouping merges any weaker technosignature whose footprint touches or overlaps a bright RFI island, silently discarding candidate SETI signals hiding behind or alongside strong RFI.
- **Edge merging at large drift rates:** At large drift rates, the footprints of neighbouring signals tilt and widen in `(drift, frequency)` space, causing distinct islands to merge at their edges.
- **Iterative blanking alternative:** By finding the brightest peak, blanking only its drift track (plus a small padding), and re-searching, `hyperseti` can recover weaker drifting signals that cross or sit next to strong RFI rather than absorbing them into one component.

## No pre-dedoppler SK pixel masking; use `ddsk` along the drift path

Some pipelines flag individual channels (or pixels) using spectral kurtosis (SK) computed along each channel's time series and mask them out before running the dedoppler search. `hyperseti` deliberately does **not** mask SK-flagged channels out of the dedoppler data (it uses channel SK flags only to exclude contaminated channels from normalization statistics, or to skip an entire gulp when the gulp-level flagged fraction exceeds `preprocess.flagging.max_flag_frac`).

- **Drifting signals trigger channel-wise SK:** A bona fide narrowband signal that drifts in and out of a fine channel produces a brief power excess in a small subset of time integrations while the remaining integrations contain noise. That channel's time series therefore has a large SK and is flagged by standard per-channel SK (for example, the Voyager 1 carrier has per-hit `flag_frac = 1.0` under default SK thresholds). Masking SK-flagged channels before dedoppler would excise genuine drifting technosignatures.
- **Dedoppler-path SK (`ddsk`):** Computing SK *along the dedoppler drift path* (`dedoppler.kernel: ddsk` and `hit_sk`) is fundamentally different from channel-wise time-series SK. Along the true drift path of a steady narrowband drifting signal, the signal is present in every integration, so the path SK remains low (near or below 1), whereas impulsive or intermittent RFI along a path produces high path SK. Screening should therefore use path-based SK (`ddsk` / `hit_sk`) rather than pre-dedoppler channel-wise SK masking.
