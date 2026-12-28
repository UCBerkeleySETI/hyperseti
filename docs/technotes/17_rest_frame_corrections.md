# Rest-frame frequency corrections

**barycentric, LSRK, and multiplicative Doppler factors**

*Note ID: TN-17 · Published: 21 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Raw narrowband hit tables report topocentric start frequencies (`f_start`) measured at the telescope, which shift continuously with Earth's rotation and orbital motion. Comparing detections across epochs, telescopes, or astrophysical line catalogues requires a consistent rest-frame frequency column (`f_corrected`) across `find_et`, `.dat` exports (`tsdat`, `hsconvert`), and Parquet hit databases. This note documents the rest-frame conventions implemented in `hyperseti/observation/barycentric.py` (commits `34f3cce`, `b5d832f`, and `7685705`) for `hyperseti` developers and survey analysts.

## 2. Supported frames and multiplicative Doppler composition

`output.rest_frame` (CLI flag `--rest-frame`) supports three values: `barycentric` (default, Solar System barycentre), `lsrk` (kinematic local standard of rest), and `topocentric` (no correction, `f_corrected = f_start`). All corrections are evaluated at the observation midpoint (`t_start + 0.5 × duration`) using the source sky coordinates and telescope location via `astropy`. When a dataset lacks sky coordinates (such as synthetic `setigen` frames), `f_corrected` falls back to `f_start` and the hit table records `rest_frame = 'topocentric'` and `v_corr = 0.0` in `attrs` and database metadata.

For `lsrk`, `hyperseti` follows `astropy`'s `LSRK` definition, in which the Solar System barycentre moves at $20\text{ km\,s}^{-1}$ towards RA $18^\text{h}$, Dec $+30^\circ$ (B1900). Let $v_{\text{bary}}$ denote the topocentric-to-barycentric radial velocity correction and $v_{\text{off}}$ denote the LSRK radial velocity offset of an object at rest at the barycentre ($|v_{\text{off}}| \le 20\text{ km\,s}^{-1}$). Rather than summing velocities linearly, `hyperseti` multiplies the two Doppler factors:

$$f_{\text{LSRK}} = \frac{f_{\text{topo}}}{\left(1 + v_{\text{bary}} / c\right)\left(1 + v_{\text{off}} / c\right)},$$

where $c$ is the speed of light. At high spectral resolution, this distinction is directly observable. On the GBT Voyager 1 observation ($8419.54\text{ MHz}$, $v_{\text{bary}} = -14.689\text{ km\,s}^{-1}$, $v_{\text{off}} = +18.644\text{ km\,s}^{-1}$), naive velocity addition shifts the corrected frequency by 25 Hz (about nine fine channels of 2.79 Hz width) relative to multiplicative composition.

## 3. Consistency across tools and excluded frames

Every hit table produced by `find_et` carries `f_corrected`, and `.dat` writers (`write_dat`, `tsdat`, `hsconvert`, and `HitBrowser.to_dat`) reuse that column directly for `Corrected_Frequency`. Verification tests on the Voyager 1 file confirm identical corrected frequencies across `find_et`, `tsdat`, and `hsconvert`.

A geocentric frame was deliberately excluded (`CHANGELOG.md`, commit `7685705`) because topocentric-to-barycentric already covers the diurnal Earth-rotation term (~0.46 km/s) while keeping the public option set minimal (`barycentric`, `lsrk`, `topocentric`).

## 4. Limitations

The correction applies a single midpoint velocity factor to `f_start` and does not adjust the reported linear drift rate `drift_rate` for the time derivative of Earth's barycentric acceleration during the scan; topocentric drift rates remain in the observer frame for direct comparison with the dynamic spectrum.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti/observation/barycentric.py`, `design/hyperseti_2.0.0_pr.md`, and commits `34f3cce`, `b5d832f`, and `7685705`.
