# Likelihood revision — a calibrated objective for the cruise fit of noise model v4

**Status:** in progress · 2026-12-02 – · branch `likelihood-revision` · results `results/likelihood_revision/` (R2 `artifacts/likelihood_revision/`)

## Motivation

The v4 flight fit minimises a cell-level Whittle contrast plus priors
(`docs/explainers/noise-model-v4.qmd` § Fitting). Three defects were raised on
2026-12-01:

1. **Dependence.** The cells are not independent. On the bench the likelihood
   overstates its information 33× on a planted twin and 755× on real data, by a
   different factor per parameter group (levels 6.5×/236×, shared laws
   56–146×/825–9,800×; `results/noise_v4/bench/eta/*.npz`).
2. **Priors.** 10⁵–10⁷ cells overpower every prior. Weak directions run away
   (α_m to −40.8/+17.5, widths to 9.4 kHz), and hard caps hold them.
3. **Amplitude against phase.** No periodogram separates the two modulations.
   The flight fit holds the amplitude part from a separate measurement.

The incumbent cruise fits of D3SET and November M100 did not converge
(20 restart passes; `results/freeflight_generator_comparison/d3set_25_oct/proposed/ours_matched/fit.json`,
`results/november_cruise_generator/FLY018/report.json`).

**Goal.** One objective that plain L-BFGS or Adam drives to sensible values,
consistently, by the same procedure on MD2, D3SET and November M100, cruise only.

## Current decision: physical fit with Adam (2026-12-03)

**What counts now.** Judge a fixed-budget Adam fit on separation of amplitude
and phase noise, plausibility, agreement between fits and held-out sound.
A small gradient, a particular minimum or the earlier last-10% stationarity
test is **not** required. The earlier A1–A4 results remain as recorded; no
stopped convergence or calibration job is part of this study.

**Verdict.** Fixed-budget Adam finds compatible answers from opposite
starts. It does not generally measure how much of the noise is amplitude
versus phase: on blind mixtures both component variances were within a
factor of two of truth in 23/64 measurable fits. On real recordings, none
of the five class estimates eligible for use repeated on independent
halves of the training windows. Keep the ordinary fit as reference;
do not use these splits as measured generator parameters.

The [subsequent recording-disjoint, 64 s/64 s test](drone-noise-generator-paper.md#matched-results)
used main's unified source model. One MD2 group improved its held-out
spectrum; the other two rigs retained the ordinary Adam fit. That is a
different protocol, not a revision of the blind recovery counts above.

### Joint AM/PM window likelihood — registered before this screen

- **Question.** Can we infer both log-amplitude variance `a` and angular
  variance `p` rather than holding AM fixed or giving the fit their sum?
  A line's expected spectrum depends only on `a+p` when the two OU rates
  coincide. A symmetric prior or reproducibility across starts cannot
  identify the split. Compare the new joint fit with the previous
  lag-one-power measurement (amendment 17) and a radial-only ablation
  of the new fit. The tested parameters are classwise values for orders
  1–3, 4–8 and 9–20. Rates, higher orders, levels, receiver, floor and
  shaft are conditional nuisance; they are not claimed as joint estimates.
- **Observations.** On disjoint 128 ms Hann frames, measure lag-one
  covariance of log cluster power and two circular dispersions of the
  carrier-demodulated unit phasor (lags one and four frames). The fourth
  observable is lag-one dispersion of `u_k conj(u_{k/2})²` for jointly
  visible harmonic pairs on the same rotor. It cancels common shaft phase
  on ideal envelopes; mixing and finite frame width need not cancel.
  Form phase increments separately per channel/rotor/order, then average.
  Freeze visibility using the **training** reference. No valid pairs means
  no measurement. Never take the phase of a channel-averaged waveform.
- **Measurement model.** Render the full mixture on the same trajectories,
  apply the same receiver correction and measurement, and interpolate the
  resulting summary response. Vary `(a,p)` independently on
  `{.002,.06,.30} × {.002,.06,.35,3}` for each class with the others at
  `(.06,.06)`. Use a bilinear response within class, add changes from
  the common reference across classes, and retain their effects on all
  observables. This is a conditional approximation, not an exact waveform
  likelihood. Use three paired calibration seeds (0–2); no proposal
  selection or calibration on evaluation draws or held-out audio.
- **Prior and likelihood.** Fit all six log variances together. The default
  prior sets equal log centres `log(.05)` and SDs `1.5` for the two variances.
  Their calibration supports differ, so even this prior need not give
  `Pr(a>p)=.5`. It is a modelling choice, not a flight measurement.
  Use the covariance of the **mean of whole-window residuals**, not a count
  of mics, bins or adjacent frames.
  Freeze it before fitting; shrink the window correlation halfway to the
  identity and floor each marginal variance by the reference-render
  variance including uncertainty in its three-replicate mean. Measurements
  missing across the included windows contribute no precision. This gives
  a generalized posterior for the summaries. Its local curvature is not
  evidence of frequentist coverage.
- **Adam and sensitivity.** 600 stock Adam updates (cosine learning rate
  .04 to .004); central start `(.05,.05)` and opposing starts
  `(.01,.18)` / `(.18,.01)`. Main estimate = central start, not the best
  looking run. Repeat with prior centres `(.025,.10)` and `(.10,.025)`
  at unchanged precision. Check disjoint alternating halves of the eight
  training windows. Compatible starts require range of `f=a/(a+p)` ≤.10
  and each variance within a factor of 1.5. Call a class data-informed
  only with both radial and angular evidence, ≥50% contraction of local
  variance of `log(a/p)` relative to its prior allowing the other
  coordinates to vary, ≤.20 shift in `f` across prior tilts, and neither
  variance in the outer 1% of its log range. Report disagreement between
  halves separately; do not count prior-only agreement as recovery.
  As a check beyond local curvature, integrate the same summary likelihood
  against the actual truncated prior using two scrambled Sobol sets of
  32,768 points. Report prior and posterior 5th/50th/95th percentiles and
  `Pr(a>p)`; withhold the posterior interval when either effective sample
  size is below 100 or the two median fractions differ by more than .05.
  This checks numerical integration, not empirical coverage.
  Also distinguish moving the prior centre from changing its strength.
  On the frozen summaries, refit from the same neutral start with
  `0.5 J_data + J_prior` and `2 J_data + J_prior`. Report the spread
  of `f`, `a` and `p` against the unchanged unit-weight fit. This is
  a sensitivity check only: neither test truth nor recording scores
  select a likelihood power.
- **Blind score on planted waveforms.** Use the original matched family
  and nuisance from amendment 17 on D3SET hover, MD2 and FLY018. The
  split and total are not optimizer inputs. On complementary `.2/.8`
  worlds and independent seeds 4–7, require median absolute fraction
  error ≤.20, correct side of .5 on ≥7/8 draws, and median absolute log
  total error ≤`log 2`. Also test one new draw (seed 8) with class totals
  `(.035,.10,.18)` and fractions `(.8,.2,.8)`, reported separately.
  Report all classes, including failures and abstentions.
- **Real recordings.** Use the same procedure on D3SET hover, MD2, FLY018
  and the independent FLY022 recording; condition on the training-only
  `O0p` plain Adam r0 nuisance fit (4,000 steps, no fitted L-BFGS pilot).
  Keep the base per-order rates and recompute phase widths consistently.
  Compare held-out third-octave and visible-order errors to that exact
  Adam fit (same orders, +.30 dB margin). Report the raw estimates even
  when unsupported. An update must be data-informed, restart-compatible
  and satisfy the existing bench AM-variance cap for every affected order,
  `p ≤ 3` and reconstructed phase width ≤24 Hz. A failure is not repaired
  by clipping. No changed classes is not a success. Report fit-half
  reproducibility separately: `|Δf| ≤ .20` and both component variances
  within a factor of two. November cross-flight agreement is a replication
  check, not a prior that forces the recordings together.
  On the two held-out windows also compare the observed polar statistics
  to predictions from full-mixture renders of the original and adopted
  payloads (paired fresh seeds 32–39). This tests something the mean
  spectrum cannot. It is not used to select a fit or calibrate the likelihood.

**Retrospective control: how much did window power alone tell us?**
Reuse amendment 17's archived calibration and test draws, here **giving**
the fit the true total `.06` and common rate `.18 Hz`. Interpolate the
recording-level lag covariance between the `.02` and `.98` AM-fraction
anchors. Use `1.25 × max(var_cal02, var_cal98)` for the variance of a new
whole-recording summary minus its calibrated mean (four calibration
draws per anchor). Do not divide by the number of microphones or frames.
Integrate the one-dimensional logit-fraction posterior with prior SD
`sqrt(2) × 1.5` and prior centres at fractions `.2`, `.5` or `.8`, on the
same `[.02,.98]` interval. This is a conditional scalar control, not the
six-parameter fit or an uncertainty-coverage result.

The neutral posterior median got the dominant component right on 59/64
measurable trials, but its 90% interval excluded an even split on the
correct side on only 22/64. D3SET orders 1–3 had no direct measurement.
On MD2 orders 1–3, all eight medians were correct under all
three priors and seven neutral intervals separated the components. On
D3SET orders 4–8 that was three and zero, with a median `.342` change of
AM fraction between the tilted priors. Thus a point estimate can look
reproducible without decisive evidence for the split even when the total
is supplied. Source: `joint-modulation/known-total-control/summary.json`
(source digests, all priors, per-draw intervals and direction checks).

**Ordinary Adam reference.** On the measured D3SET hover, MD2 and FLY018
recordings, all four `O0p` Adam starts give held-out spectra within
0.226, 0.145 and 0.233 dB RMS respectively (worst pair). Yet among
r0-visible orders 1–20, the worst per-order phase-variance ratio between
starts is 6.9×, 14.5× and 30.2×. The AM variance was held, not recovered.
Close spectra are therefore a necessary acoustic check, not a test of
AM/PM compatibility. Source: `joint-modulation/adam-reference-repeatability/`.

### Blind separation result: compatible estimates need not be identified

With neither the total nor the split supplied, the three Adam starts
were compatible on **64/64** measurable paired-draw class fits. Only
**23/64** met the independent data-information test. The full polar
fit chose the correct dominant component on 52/64 draws, against
50/64 using log-power covariance alone. Both methods passed the joint
fraction, direction and total-variance criteria in **3/9** recording/class
cells; D3SET orders 1–3 had no training-visible observations.
The same-data restart result does not carry over to new windows: only
24/64 met the separate even/odd-window compatibility check, and 11/64
were both data-informed and compatible across halves. The median
absolute half-split difference in AM fraction was .124 (maximum .578).
In physical units, AM variance fell within a factor of two of truth in
55/64 fits, PM variance in 30/64, and both in 23/64. For a true AM
fraction of .2 or .8, the median fitted fractions were .348 and .587:
the fit distinguishes the extremes less sharply than the point
classification count alone suggests.

| Recording | Full polar: classes passing | Radial only: classes passing | Data-informed / measurable full fits |
|---|---|---|---:|
| D3SET hover | 4–8 | 4–8 | 0/16 |
| MD2 | 1–3, 9–20 | 4–8, 9–20 | 15/24 |
| FLY018 | none | none | 8/24 |

The useful exception is MD2 orders 1–3: adding phase raises the
correct-direction count from 4/8 to 8/8, with 7/8 data-informed.
It is not a general resolution of the split. Of 61 numerically usable
90% posterior intervals, 60 included the planted fraction, but **only
one excluded an even split**. Their median width was .753 on the 0–1
fraction scale. The remaining three integrations were unresolved.
These draws share trajectories and nuisance; this is not an unconditional
coverage estimate. On the separate mixed-total seed, the full fit chose
the right side in 5 of 8 measurable classes.

Across the measured paired-draw fits, opposing prior centres moved the
estimated fraction by a median .221 (39/64 moved by more than .20).
At the original prior centre, changing the likelihood power from
one-half to two moved the fraction by a median .055, maximum .152.
Individual component variances differed by as much as 2.48× across
those powers. The default was not changed to favour any test result.
In an exploratory check on the paired AM-heavy/PM-heavy worlds, the
absolute change in mean log-power covariance was 0.63–1.71 reference
single-window SDs, across the eight measurable class/cases. None of
the 22 measurable angular-feature changes exceeded 0.23 SD. These
contrasts reverse several classes together; they measure sensitivity
of the observations, not isolated per-order effects.
The *total* variance was within a factor of two of truth in 55/64
(median multiplicative error 1.30); it agreed across halves within a
factor of two in 41/64. Recovering the total is easier than assigning it.

Evidence: `joint-modulation/matched/<case>/{summary.json,calibration.npz}`
(`lr-polar-matched-dd21cc`, fit code `a608b723`) and
`joint-modulation/balance/matched/<case>.json` (`scripts/lr_joint_balance.py`).

### Real recordings: same starts agree, different windows do not

Each row fits eight windows from one recording, keeping its ordinary
4,000-step Adam reference fixed except for the six modulation variances.
`f = a/(a+p)` below is the **raw** neutral-prior MAP fraction, not a
deployed value, an interval, or ground truth. “Eligible” requires support
from the data, compatible estimates from opposing starts and admissible
physical parameters; an ineligible class retains its reference value in
the held-out comparison. The half-window check is independent of eligibility.

| Recording | AM fractions: orders 1–3 / 4–8 / 9–20 | Eligible orders | Orders compatible on alternating halves |
|---|---|---|---|
| D3SET hover | .772 / .023 / .428 | 4–8, 9–20 | 1–3 |
| MD2 | .293 / .449 / .352 | 9–20 | 4–8 |
| November FLY018 | .336 / .897 / .100 | 4–8 | 1–3, 9–20 |
| November FLY022 | .757 / .179 / .049 | 4–8 | none |

All twelve class estimates agreed from three starts on the same windows.
Four agreed between alternating halves (AM fraction difference ≤.20
**and** each variance within 2×), but **none of the five eligible classes
did**. On the same November rig, orders 4–8 went from .897 AM to .179 AM;
the two fitted AM variances differed by 4.52× and the PM variances by
8.81×. This does not establish that the source changed. Sound, level,
speed and propagation can differ between recordings, and the fit is
conditional on one nuisance estimate per recording. The two numerical
posterior integrations did not resolve usable intervals on the real fits.

Is the discrepancy between training halves just the common prior?
Swapping the two halves' six fitted parameters and rescoring on both
original data terms raises their summed negative log likelihood by 19.94
(D3SET hover), 175.83 (MD2), 6.49 (FLY018) and 36.05 (FLY022). The two
prior terms cancel exactly in this exchange: the data summaries themselves
prefer different points. This post-fit contrast is descriptive, not a
likelihood-ratio test (`joint-modulation/balance/half-exchange.json`).

With the prior centre fixed, changing the likelihood power from .5 to 2
moved the real fitted AM fractions by a median .014 and a maximum .061.
This robustness to the weight on *one set of windows* did not translate
into robustness to using different windows.

**Held-out sound.** Two windows per recording, not used to fit or choose
the prior. Errors below are changes against that recording's ordinary
Adam reference after substituting only eligible classes; positive means
worse. All four comparisons stayed inside the pre-specified +.30 dB
margin on both spectral errors.

| Recording | Third-octave error ΔV3 (dB) | Visible-order error ΔV4 (dB) | Held-out angular mismatch, reference → updated |
|---|---:|---:|---:|
| D3SET hover | −.006 | +.052 | 1.42 → 2.06 |
| MD2 | +.003 | +.044 | .79 → 1.10 |
| November FLY018 | −.012 | +.002 | 11.52 → 11.14 |
| November FLY022 | +.011 | +.007 | 7.71 → 7.12 |

The last column is the median absolute discrepancy between observed and
predicted angular statistics across the updated classes on both windows,
in units of the **same reference-render SD** before and after substitution.
Each prediction uses eight fresh simulation seeds per window; these are
descriptive errors, not significance tests. The update worsens that error
on two recordings; both November flights remain far from their simulated
phase statistics despite the very small spectral changes.

Evidence: `joint-modulation/real/<case>/{summary.json,heldout.npz}` and
`joint-modulation/balance/real/<case>.json`. Original generation:
`lr-polar-real-82d5b4`, `a608b723`. D3SET and FLY022 held-out readout:
`lr-polar-real-readout-3d80b3`, `3d47bd3f`, reusing the original frozen
calibrations. One of fourteen log-spaced floor knots differed by a single
binary64 rounding step in the archived reference; only the axis replay
check changed, not the fit, its physical limits or any acoustic threshold.

**Next measurement, not another optimiser.** Test radial and tangential
fluctuations on individual high-SNR, resolved harmonic lines before pooling
orders. Estimate the shared shaft phase from *other* lines, so subtracting
it does not erase the very phase noise being tested. On independent
equal-spectrum draws, check that increasing `p` changes the residual phase
statistic while increasing `a` at fixed `p` does not, including at the
realistic noise floor. Then repeat the unknown-total Adam fit and the
opposing-prior and disjoint-window checks. Until those pass, retain the
reference split where a separation is needed by the renderer; label it
an assumption rather than a measurement.

## Setup (pre-registered 2026-12-02, before any run)

### Hypotheses

- **H1.** The dominant dependence is a *common level fluctuation* of all cells
  of one line cluster (one realisation of the amplitude process, heard by every
  microphone) and of one stretch of floor, plus taper and microphone
  redundancy. A likelihood that keeps independence only between
  band × time-block groups is calibrated.
- **H2.** Once evidence is counted per group, the priors regularise the weak
  directions. Caps and truncations are no longer needed and restarts agree.
- **H3.** Amplitude and phase modulation separate when the level and the phase
  of a line are kept as nuisances: (a) the frame-to-frame level series
  identifies the amplitude process; (b) around a demodulated line the
  quadrature part carries phase noise and the in-phase part amplitude noise;
  (c) across the orders of one rotor the phase has a common factor with
  loadings ∝ k (shaft and label error).

### Data, supports, model (as the incumbents; nothing here changes)

| Case | Dataset | Fit supports | Held-out | Mics | Labels |
|---|---|---|---|--:|---|
| `md2` | `michaels-frames` FLY125 | 8 × 8 s at 16, 32, 48, 64, 96, 112, 128, 144 s (`--sets michaels-cruise`) | FLY124 cruise windows of the existing scorer | 8 | `rps_refined` |
| `d3set` | `D3SET-frames` `Flights/Training/25 oct`, onboard mono, 8 kHz | 8 × 4 s at 26, 32, 38, 43, 58, 63, 83, 90 s | 2 × 8 s at 48, 72 s | 1 | actuator BPF / 2 |
| `nov18` | `new_motor_data-frames` FLY018 | 8 × 4 s at 80…780 s step 100 | 8 s at 319, 621 s | 2 | `rps` |
| `nov22` | same, FLY022 | same starts | 8 s at 310, 592 s | 2 | `rps` |

Front end, band, array response, geometry gains, wander-held amplitude
pedestal, pinned shaft rate and priors are those of each incumbent builder
(`flight_v4.prepare`, `scripts/november_cruise_fit.py`, the D3SET builder of
the generator-week flight stage). Model: `FlightV4Model(free_phase_pedestal=True, kappa=0)`.
`nov22` replicates `nov18` on a second flight of the same rig.

### Objectives

Cells `c = (m, q, f)`: microphone, frame, bin in band. `I_c` the periodogram
(after the array response), `Λ_c(Θ)` the forward, `a_q` the exposure weight.

- **O0, incumbent.** `Σ_c a_q [I_c/Λ_c + log Λ_c] − log p(Θ)`.
- **Structural weight.** `κ_c = a_q · ω_T · M_eff/M`, `ω_T = 18/35` (Hann:
  the variance of a band sum is 35/18 times that of independent bins),
  `M_eff = 1` (default: the microphones count as one look). Variant `m`:
  `M_eff(f)` measured from the spatial coherence of the data
  (`M² / Σ_{m,m'} |C_mm'(f)|²`).
- **O1, counted Whittle.** O0 with `a_q → κ_c`.
- **CW, compound Whittle.** Each group `g` has a random gain `u_g`, mean one,
  inverse-gamma with shape and scale `ν_g`. Given `u_g`, a cell is gamma with
  shape `κ_c` and mean `u_g Λ_c`. The gain integrates out in closed form:

  `J_CW = Σ_g [ Σ_{c∈g} κ_c log Λ_c + (ν_g + K_g) log(ν_g + S_g) − ν_g log ν_g − lgamma(ν_g + K_g) + lgamma(ν_g) ] − log p(Θ) − log p(ν)`,

  `S_g = Σ_{c∈g} κ_c I_c/Λ_c`, `K_g = Σ_{c∈g} κ_c`. `ν → ∞` gives O1. The
  score of a cell is the Whittle score with the residual divided by
  `û_g = (ν_g + S_g)/(ν_g + K_g)`: the level information of a group saturates
  at `ν_g`, the shape information inside a group keeps its cells.
- **Groups.** Frame `q` has rotor speeds `f_r(q)` (frame mean of the label),
  `f̄_q` their mean, `d_q = max_r |f_r(q) − f̄_q|`. For a bin at `f`:
  `k = round(f/f̄_q)`; the cell is a **line** cell of order `k ≥ 1` if
  `|f − k f̄_q| ≤ k d_q + g_0` (`g_0` = 2.5 bins), else a **gap** cell of index
  `floor(f/f̄_q)`. Time blocks are runs of 8 consecutive frames inside one
  support window (a remainder under 4 frames joins the previous block). A
  group is (kind, index, block), all microphones together.
- **Dispersions.** `ν` is shared per class: line groups by order group
  (1–3, 4–8, 9–20, 21–40, ≥ 41), gap groups by octave of the group's mean
  frequency. `log ν ~ N(log 10, 2²)`, box `[log 0.5, log 1e5]`. Fitted with Θ.
- **Uncapped variants** (`O0u`, `CWu`). `α_m` without the tanh truncation, the
  `σ²_φ` cap 3 → 30, the `W_φ` cap 24 Hz → none. Priors unchanged.
- **CW2, two levels** (added 2026-12-02, before any run). The lines of one
  time block can rise and fall together, and so can the floor. Each (block,
  kind) gets a common gain `c`, `log c ~ N(−σ_c²/2, σ_c²)`, on top of the group
  gains. `c` scales `Λ` of every cell of that kind in the block, so per node
  the group term is the CW term with `S_g → S_g/c` plus `K_g log c`; the
  integral over `log c` is a 16-node Gauss–Hermite sum. `σ_c` is free per
  kind, `log σ_c ~ N(log 0.2, 1²)`. `σ_c → 0` gives CW.

- **SL, shape–level** (added 2026-12-03, before any run). With frame-level
  groups (kind, index, frame) the gamma cell model splits exactly:
  `−log p(I_g | u_g) = [Σ_{c∈g} κ_c log Λ_c + K_g log S_g] − log p(log S_g | u_g)`.
  The first bracket, the **shape** part, does not change when `Λ` of the group
  is rescaled. The second is the density of the log group total given the
  gain. SL keeps the shape part as it is and models the **level** part:
  `y_g = log(S_g/K_g) − ψ(K_g) + log K_g = log u_g + ε_g`,
  `ε_g ~ N(0, φ ψ'(K_g))`. Along the frames of one support window the log gain
  of one (kind, index) is a stationary AR(1): variance `v`, lag-one
  correlation `ρ`, mean `−v/2`. `v`, `ρ`, `φ` are free per class (the classes
  of the dispersions above). The level part is the Gaussian likelihood of the
  chains by Kalman filter; a frame without cells is a missing observation.
  `log v ~ N(log 0.3, 1.5²)`, `logit ρ ~ N(0, 1.5²)`, `log φ ~ N(0, 1.5²)`.
  The fitted `v` and `ρ` of the line classes give the amplitude process:
  `σ²_A ≈ v / (4 Σ_r w_r²)` (`w_r` the rotors' shares of the cluster power)
  and `γ_A = −ln ρ / (2π · hop)`.
- **SL2.** SL plus one common AR(1) log gain per kind and window, added to
  every chain of that kind (`v_c`, `ρ_c` per kind;
  `log v_c ~ N(log 0.02, 2²)`, `logit ρ_c ~ N(1, 1.5²)`). `SL2u` is its
  uncapped variant.

A toy check motivated the last three arms (scratch script, 12 line clusters,
8 microphones, AR(1) log-normal gains, 40–60 replicates): estimator variance
over claimed variance for (levels, speed exponent) was (125, 105) under the
cell Whittle, (1.3, 1.7) under CW and (0.9, 0.6) under SL; with a common block
gain of 0.25 it was (1.4, 4.2–4.8) under CW, (1.3, 2.3) under CW2, (1.2, 3.7)
under SL and (1.05, 1.1) under SL2. SL recovered the planted gain variance
and correlation (0.58 and 0.60 against 0.60 and 0.60).

Arms: `O0`, `O0u`, `O1`, `CW`, `CWu`, `CW2`, `SL`, `SL2`, `SL2u`.

### Optimisers and restarts

Plain, full batch, float64. No stages, freezes, minibatches or restart passes.

- `adam`: lr 0.02, cosine to 0.001, 4000 steps.
- `lbfgs`: strong Wolfe, history 20, at most 2000 iterations; stops when the
  objective falls by less than 1e-10 (relative) over 20 iterations.

Deadline per fit on an A100-class GPU: `d3set` 20 min, `nov*` 40 min, `md2`
90 min. Four restarts per (case, arm, optimiser). Restart 0 is the incumbent
data-driven start. Restarts 1–3 add N(0, 6 dB) to every line level and N(0, 1)
to the floor coordinates, and draw exponents, shaft, pedestal from their priors
and `log ν ~ U(log 2, log 200)`. `nov22` runs `O0` and `CW` with `lbfgs` only.

### Readouts

- **Convergence.** A fit is converged when, over its last 10 % of iterations,
  no parameter group moves by more than `flight_v4.MOVE_TOL` and the objective
  changes by less than 1e-9 (relative). The record says what ended the run.
- **Restart consistency.** `D_fn`: rms over held-out frames and bins of
  `10 log10(Λ̄_r/Λ̄_best)` (mic-mean expected spectrum, restart `r` against the
  restart of lowest objective). Spread over restarts of `α_a`, `α_m`, `b_0`,
  `b_1`, `log σ_ν`, `a_σ`, floor control values, visible line levels (line over
  floor ≥ 3 dB at the best fit), `σ²_φ` and `W_φ` of visible orders.
- **Sense flags.** S1 no coordinate within 1 % of a cap or box bound. S2
  `α_a ∈ [2, 8]`, `|α_m| ≤ 4`, `b(f) ∈ [0, 8]` on the band. S3 the floor within
  ±6 dB of a robust gap-minimum estimate at every control frequency. S4 every
  visible order has `W_φ ≤ 0.5 min_r f_r` and `σ²_φ ≤ 3`. S5 `σ_ν(80 rev/s)`
  inside the central 99 % of its prior.
- **Held-out validity** (mic mean, held-out windows). V1 cell Whittle per
  cell. V2 CW per cell with the fitted `ν`. V3 third-octave absolute error
  between the mean observed and mean expected spectrum (dB). V4 rms error of
  the visible order-cluster levels (dB).
- **Calibration** (twins). Per parameter group, the median over its
  data-identified parameters (prior shrinkage under 0.5) of
  `var_seeds(θ̂) / mean_seeds(se²)`, `se² = diag(H⁻¹)`, `H` the Hessian of the
  objective at the optimum by central differences of the analytic gradient.
- **Cross-flight consistency.** `nov18` against `nov22`: differences of the
  shared laws and of the visible mean profile, with sandwich standard errors
  (time blocks as replicates).

### Twins

Truth: the incumbent payloads (`md2`:
`results/noise_v4/flight/restarts/md2_fly125_cruise_fpb__flight_v4__s0__r6c3.json`;
`d3set`: `results/freeflight_generator_comparison/d3set_25_oct/proposed/ours_matched/fit.json`;
`nov18`: `results/november_cruise_generator/FLY018/`). Audio:
`data_processing.noise_model.render.render_noise` along the label tracks of the
fit and held-out windows, the case's microphones and rate, seeds 0–7. Variants
of the pedestal for H3: **A** as fitted; **B** amplitude-dominant
(`σ²_A,k` at its cap `c_g`, `σ²_φ,k = 0.05`); **C** phase-only
(`σ²_A,k = 10⁻³`). Twin fits: `O0`, `CW` (and `CWm` on `md2`), `lbfgs`, started
at the truth for seeds 0–7 (calibration) and from restarts 1–3 on seed 0
(recovery).

### Structure measurements (fit windows of every case, and twins A/B/C)

- **M-a, microphones.** Per cell kind and octave: rank-one share (top
  eigenvalue over trace) and `M_eff` of the normalised spatial covariance.
- **M-b, dispersion.** At the incumbent payload: the variance of the group
  totals `S_g/K_g` against the Whittle prediction `1/K_g`, per class; the lag-1
  correlation of the frame-level log totals.
- **M-c, mirror cells.** Frames demodulated by the label phase of one isolated
  strong line (≥ 15 dB over the floor, nearest other line > 4 bins); reference
  phase from the centre cell; in-phase and quadrature excess at offsets 1–3
  bins, per order group.
- **M-d, order factor.** Unwrapped phase residuals of the low even orders of an
  isolated rotor; share of the increment variance carried by one factor with
  loadings ∝ k; spectrum of that factor.
- **Amplitude module.** Three estimators of `σ²_A` and `γ_A` per order group,
  with standard errors: **E1** an AR(1)-plus-white state-space likelihood on
  the frame-level log band power of each order cluster; **E2** the same on the
  log-amplitude of joint Vold–Kalman envelopes per line; **E3** the existing
  wander method of moments.

### Predictions

| | Prediction |
|---|---|
| P1a | Line cells: rank-one share ≥ 0.8 for k ≤ 20 on `md2` and `nov18`. Gap cells on `md2` above 1 kHz: `M_eff/M ≥ 0.3`. |
| P1b | At the incumbent, block-level group totals are over-dispersed against Whittle by ≥ 10× (line groups, k ≤ 20) and ≥ 3× (gap groups) on every case. |
| P1c | Twin variance ratio: `O0` ≥ 5 for line levels and shared laws; `CW` within [1/3, 3] for every group. |
| P2a | `O0u` breaks a sense flag or has `D_fn > 0.5 dB` on at least two cases. `CWu` passes every flag with `D_fn ≤ 0.5 dB` on all. |
| P2b | `CW` restarts agree better than `O0` restarts: smaller `D_fn` and smaller spread of the shared laws, on every case. |
| P1d | On real data the time-block sandwich ratio of the shared laws (`α_a`, `b_0`, `b_1`, `σ_ν`, `a_σ`) exceeds 3 under `CW` and `SL` and lies within [1/3, 3] under `SL2`. On twins the common gains vanish (`CW2` equals `CW`, `SL2` equals `SL`). |
| P1e | Twin variance ratio under `SL` within [1/3, 3] for every group. On twins A and B the line-class `v`, `ρ` give `σ²_A` within ×1.5 and `γ_A` within ×2 of the planted values. |
| P3a | On twins, E1 and E2 recover `σ²_A` within ×1.5 and `γ_A` within ×2 (A, B) and read `σ²_A ≤ 0.01` on C. |
| P3b | Mirror cells, k ≤ 12: in-phase excess above quadrature on twin B, below it on twin C. On real data the quadrature part dominates for k ≥ 8. |
| P3c | On real data one factor ∝ k carries ≥ 70 % of the low-order phase-increment variance of an isolated rotor. |

### Acceptance of an objective (all of `md2`, `d3set`, `nov18`)

- **A1.** For each optimiser, at least 3 of 4 restarts have `D_fn ≤ 0.5 dB`
  against the best and pass every sense flag; the two optimisers' best fits
  agree to `D_fn ≤ 0.5 dB`.
- **A2.** Held-out V3 and V4 are not worse than the best `O0` fit by more than
  0.3 dB.
- **A3.** Twin variance ratio within [1/3, 3] for every parameter group.
- **A4.** `nov18` against `nov22`: shared laws within 3 standard errors;
  visible mean profile within 2 dB rms.

The simplest arm that passes is recommended. A failed criterion is reported as
failed; a further design round states what it changes and why.

### Compute

Free backends only (`kaggle`, `colab`, `uni-gpushort`, `uni`, `uni-cpu`,
`isambard`). Jobs run from clean detached worktrees at pushed commits of
`likelihood-revision` and publish with `scripts/r2sync.py push`. One seed per
unit beyond the stated restarts and twin seeds.

### Amendments after the first results (2026-12-03)

Each is dated and states what it changes; nothing above was edited.

1. **Twin fits are polished.** Plain L-BFGS from the truth stopped at its
   2000-iteration limit on the `d3set` twin under `O0` and `CW`. For the
   calibration readouts only, each twin endpoint takes chord-Newton steps on
   the finite-difference Hessian of seed 0. Variance ratios use the polished
   estimates; the unpolished traces stay as the record of the plain optimiser.
2. **Recovery twin S.** The `d3set` incumbent used as twin truth is degenerate:
   floor exponent at the `b ≥ 0` edge, floor tens of dB under the gap minimum,
   pedestal variances at their cap. Variant **S** plants a sensible truth
   (`b_0 = 3`, `b_1 = 0.5`, floor at its measured centre, static share
   2.5·10⁻³, `σ²_φ ≤ 2`, `W_φ ≤ 12 Hz`, the rest as fitted) and is fitted as
   real data are: data-driven start and three perturbed restarts, `O0` and
   `SL2`, both optimisers, every case. It reads whether a plain optimiser
   reaches sensible values when the truth is sensible.
3. **Twin and full-grid arms.** Twins: `O0`, `SL`, `SL2` on every case (`CW`
   on `d3set` only; `CW2` dropped). Adam deadline on `d3set` 45 min: 4000
   steps do not fit 20 min at 0.3–0.5 s per evaluation.
4. **CW erratum.** An inverse-gamma gain with shape and scale `ν` has mean
   `ν/(ν−1)`, not one. CW as run therefore lowers levels by about
   `10 log10(ν/(ν−1))` dB (1 dB at `ν = 5`). Shape `ν+1` with scale `ν` has
   mean one. CW was not rerun: the real-data dispersion measurement shows
   correlation across frames and across line clusters that CW cannot model.
5. **Convergence is also read in function space.** The parameter-movement
   flag fails for fits whose spectrum no longer changes, because prior-only
   and tied directions keep drifting. Every fit also reports the spectrum
   change between its half-way iterate and its end.
6. **Twin truth and audio corrected (`twins2`).** The twins did not match the
   forward at their own truth. (a) The forward keeps only the floor's shape
   from a payload and measures the floor mean and scale again on the audio it
   is given; the renderer uses the payload's values. At the truth the
   forward's floor was 3.5 dB (`d3set`), 2.4 dB (`nov18`) and 2.3 dB (`md2`)
   above the rendered one on twin S. (b) The forward includes the roll-off of
   the work-rate decimator (−4.9 dB at 7.9 kHz); the renderer makes the floor
   and the in-band lines at the output rate without it (+0.5 to +0.6 dB in the
   4–8 kHz octave on `nov18`, `md2`). `twin.planted_payload` now writes the
   truth in the twin's measured floor coordinates and `twin.forward_transfer`
   filters twin audio by the forward's transfer. On `d3set` (8 seeds) the
   twin S line-cell mismatch went from −0.8…−3.15 dB to −0.16…+0.02 dB. Every
   twin stage was rerun under `results/likelihood_revision/twins2`; the first
   tree is not used. Point (b) is also a defect of the production renderer.
7. **Floor flag S3 is valid only where clean gaps exist.** Its reference is
   the bias-corrected minimum of each gap between lines. Between about 250 Hz
   and 2.2 kHz the four rotors' lines leave no clean gap and the reference is
   line skirt. `S3c` restricts the check to control frequencies below the
   lowest blade-pass line or above the top visible order.
8. **Round 2: pinned speed laws.** A direct regression of log cluster power
   on log rotor speed (even orders 2–20, fit windows) shows that the cruise
   supports cannot identify a speed law: on `nov18` and `nov22` the speed
   varies by 0.7–0.8 % inside a window and 0.2–0.4 % between windows, and on
   `d3set` the levels do not follow the PWM-derived speeds (slopes −5.5 to
   +0.6). Arms `O0p`, `SL2p`, `SL2up` hold `α_a = 5.5`, `α_m = 0`, `b_0 = 3`,
   `b_1 = 0.5`, `a_σ = 1` and the static share `2.5·10⁻³` (the prior centres)
   and fit the rest. With the free arms this is a two-by-two of likelihood
   and pinning. `A1c` replaces S3 by S3c and does not count pedestal
   variances at their cap, which is a flat direction of the model.
9. **Zero-centred gains (`SL2zp`).** `SL` and `SL2` centre each log gain at
   `−v/2` so that the gain has mean one. A poorly determined gain variance
   then trades against every level. Adam on `SL2` ends with held-out V3/V4 of
   5.3/5.9 dB (`nov18`) and 3.5/3.7 dB (`md2`) against 1.2/0.85 and about
   1.8/1.3 dB under L-BFGS. `SL2zp` is `SL2p` with log gains centred at zero
   (median-one gains); levels are then geometric means.
10. **Comparisons at the operating speed.** Levels and the shaft size are
   stored at 80 rev/s and moved by the speed exponents; the supports run at
   69.0 (`nov18`), 70.3 (`nov22`), 80.6 (`md2`) and 98.9 rev/s (`d3set`).
   Arms with different, unidentified exponents differ by several dB at 80
   rev/s and agree at the operating speed (`O0`, shaft size at 80 rev/s:
   4.6 against 14.6 rad/s on `nov18`/`nov22`; at the operating speed 5.5
   against 6.9). Restart, cross-arm and cross-flight comparisons use line
   levels (rotor sum per order, orders within 30 dB of the strongest), floor
   and shaft size at each case's mean fit-window speed `f_op`.
11. **D3SET labels and support (`d3hover`).** The `d3set` labels are the
   publisher's static map from commanded throttle to blade-pass frequency,
   not measured speeds. A model-free harmonic comb (mean over frames and
   blade-pass harmonics of log power at the labelled harmonic minus the local
   median, as a function of a scale on the label) shows: (a) six of the eight
   `d3set` fit windows are manoeuvres, the label varying by 6–28 % of its
   mean inside the window; only 80–88 s of that flight is steady (under 3 %);
   (b) in steady stretches of four other flights the comb peaks 1–3 % away
   from the label, differently per rotor and per flight, and is near zero at
   the label; on the incumbent flight's steady stretch the offset is 0.2–0.6
   %. One per cent is three bins at the tenth blade-pass harmonic. The fits
   answer with a shaft jitter of either 0.16 or 20 rad/s (2.7 % of the rotor
   speed) between restarts. `d3set` as built stays as a negative control. A
   new case `d3hover` uses steady windows of
   `Flights/Distance test flights/24 avril vol 2` (every rotor's command sd
   under 2 % of its mean: fit 4 s at 174, 200, 214, 273, 311, 331, 379, 435
   s; held out 8 s at 282, 402 s) with speeds refined from the audio, the
   `d3set` front end otherwise. The comb is run on every case; a rotor with
   visible lines passes if its comb peaks within 0.1 % of the label.
   (2026-12-03, after the run: the comb decides only where a rotor's lines
   are clear of its neighbours'. On `nov18` and `nov22`, whose labels are
   measured, each rotor's peak moves 0.8–1.8 % towards its nearest neighbour
   with a gain of about 0.2 nats, so the comb is not used as a gate there.)
12. **Which spectrum is scored.** `SL2zp` optimises a median group spectrum.
    Under its log-normal gain model the corresponding arithmetic mean is
    `Λ · exp((v_class + v_c,kind)/2)`. Compare this mean to observed power.
    For example, an analogous conversion using the `md2` `SL2` r0 variances
    would be +0.74 dB for orders 1–3, +1.38 dB for orders 4–8 and +2.84 dB
    for the 31–62 Hz gap. This is a readout change, not a change of fit. Keep
    the raw median readout; `†` marks a unit not yet converted.
13. **Fixed-dispersion estimating objective (`QSL`, `QSLp`).** The two
    ingredients to test separately are correlation-aware weighting and the
    latent gain model. Keep the counted Whittle shape term and multiply its
    *level* term `S_g − K_g log S_g` by a positive, fixed `η_class`. For one
    free group scale its stationary equation is still `S_g = K_g`. This is
    an estimating objective, not an exact joint probability density. Estimate
    `1/η_class` once from a training-only `O0p` pilot: the larger of one and
    the Pearson dispersions of eight-frame block totals and whole-window
    totals. Pool sparse classes by kind (<8 residual degrees of freedom).
    `QSL` fits the laws; `QSLp` pins them as in amendment 8. Test whether
    removing the fitted AR(1) gains preserves held-out mean-power accuracy
    and improves optimiser agreement; calibration still has to be measured.
14. **Pinned-model bootstrap (P).** Use the physical, mean-power payload of
    the natural-start `SL2p` L-BFGS fit as a common generating world per case.
    The truth unit and payload digest travel with each draw. Keep the
    generator-to-forward check separate from recovery and calibration. For
    P report regular, data-identified coordinates separately from coordinates
    at a boundary; the latter do not have ordinary two-sided Hessian errors.
    This extra diagnostic does not retroactively pass the original A3.
15. **Numerical control, same objective.** Continue the two stored FLY018
    `O0p` endpoints r0 and r1 for up to 600 L-BFGS iterations each. Compare
    identity scaling with a fixed positive-definite inverse metric obtained
    from the same pilot Hessian for both endpoints. Both continuations of a
    given restart start from the same reconstruction. Record its objective
    discrepancy, Hessian cost, gradient, movement in physical units and
    endpoint spectra. A lower objective alone does not certify convergence.
16. **Conditional phase-width test (`QSLpw`).** Bench measurements set the
    existing half-normal width scale `C_W = 6.94 Hz`; its median is 4.68 Hz.
    Can the cruise data improve on that independent width template? Compare
    `QSLp` with the same pilot, weights, starts and priors, holding *only*
    `W_φ` at the bench median in addition to the pinned speed laws. Still fit
    the phase variance of every order, shaft size, line levels and floor.
    Initial screen if free widths hit their cap or do not settle: L-BFGS
    r0/r1 on `md2`, `nov18`, `d3hover`. Do not promote if held-out V3 or V4
    degrades by more than 0.3 dB relative to the best incumbent on a case.
    Passing the screen requires the full four-start, two-optimiser check
    before recommending anything. A held width is an assumption, not a
    recovered phase-noise parameter; report its status even on a passing fit.
17. **Can a time-domain observable distinguish identical mean spectra?**
    For the paper's aerodynamic line the modulation autocorrelation factor
    is `exp[s_A (ρ_A−1) + s_φ (ρ_φ−1)]`. Equal OU rates make the expected
    periodogram depend on **only the sum** of the two variances. For an
    isolated complex line, by contrast, the covariance of its log intensity
    at lag τ is `4 s_A ρ_A(τ)`: the unit-modulus phase cancels. Test the
    latter idea on mixtures, without access to individual line envelopes.
    On the three P-truth cruise supports hold `s_A + s_φ = 0.06` and both
    rates at 0.18 Hz for orders 1–20. Fit a bounded AM fraction to lag-one
    covariance of cluster log power. Simulation anchors (AM fractions
    0.02 and 0.98) use paired seeds 0–3; test on independent seeds 4–7
    with alternating class fractions (0.2, 0.8, 0.2) and their complements.
    Visibility is fixed before seeing test draws. A class needs median
    absolute fraction error ≤0.2 **and** at least 7/8 classifications on
    the correct side of 0.5. Report nonpositive calibration contrast,
    missing gates and endpoint clipping explicitly. This is conditional on
    the assumed total modulation and rate; it cannot establish recovery
    of both unconstrained processes on real data.
18. **Same promoted target, standard bounded solver.** Test whether the
    remaining numerical failure on `QSLpw` can be removed without changing
    its data term or prior. For a family with free line levels `p_ik`, the
    hierarchical mean per order and the zero-sum offset per rotor enter
    *only* a quadratic prior. Solve that small conditional problem exactly
    at every evaluation. Optimise the remaining physical coordinates with
    L-BFGS-B, representing phase variance by `ln σ²_φ ≤ ln 3`, rather than
    approaching the same upper bound only at an infinite logit. This targets
    the original constrained MAP in its closure; it does not add a density
    Jacobian or a second width prior. A diagonal scaling derived from 12
    fixed finite-difference Hessian probes at the data-driven start is shared
    by the restarts. Count its 24 gradient evaluations separately. Start at
    r0 and r1 on each primary dataset, no endpoint initialisation, at most
    2,000 accepted iterations. Validate objective/gradient equivalence and
    report the projected gradient in physical coordinates alongside the
    unchanged 10%-window convergence test.
19. **Does a coupled numerical metric resolve a remaining bounded-solver
    failure?** A diagonal scale cannot rotate a line-power/floor trade. Use
    the same `QSLpw` target, profiled coordinates, starts and L-BFGS-B as
    amendment 18. At the common data-driven start only, set a separate
    metric calculation's power observation equal to its model expectation.
    For a perturbation `d_c = δ log Λ_c`, its exact data curvature there is
    `Σ_g [Σ κ_c d_c² − (1−η_g)(Σ κ_c d_c)²/K_g]`: weighted within-group
    shape information plus `η_g` times the level information. Add the
    profiled prior curvature. This positive data metric is **not** an
    uncertainty estimate or a different loss for the actual fit.
    Whiten the free levels and floor jointly; residualise them against the
    bounded shaft and phase coordinates and scale those separately, so their
    original boxes remain boxes. Charge the full one-off gradient count.
    Only launch on a primary case where the diagonal fit misses numerical
    stationarity; compare r0/r1 under the same evaluation criteria.
    A line-search failure, a physical-gradient residual without agreement,
    or worse held-out sound is not a success. Do not promote solely on the
    synthetic curvature or on a smaller gradient in transformed coordinates.
20. **Is a passing bounded fit a local minimum on its free coordinates?**
    At the first data-driven bounded endpoint that passes stationarity on
    each case (r0; no selection by held-out score), replay the actual
    training data, frozen class weights and physical phase variances.
    Compute the Hessian in reduced coordinates using the gradient of the
    observed objective, not the matched metric. Separate coordinates on
    their true bounds and report their KKT signs and multipliers. Report
    the free Hessian spectrum and the numerical resolution of small or
    negative eigenvalues. A positive free Hessian is not a global
    optimality certificate; a nearly zero multiplier also requires
    considering directions into the feasible region. Use the original
    time-block score covariance for sandwich standard errors on regular
    free coordinates. Do not assign two-sided errors to active bounds or
    held speed laws. Retain the digest of the exact endpoint for A4.
21. **Sensitivity to the unfinished dispersion pilot.** With no refitting,
    compute `φ` on each case's calibration frames at the data-driven `O0p`
    start and the four archived `O0p` L-BFGS endpoints. Compare each with
    the r0 weights used in `QSLpw`; report class degrees of freedom and
    distinguish pooled values from independent estimates. This checks
    sensitivity of the weights only. It does not show that the final
    optimizer is insensitive or that the pilot can be dropped.
22. **Does the successful numerical procedure need a fitted dispersion
    pilot at all?** Compare bounded `QSLpw` with `O1pw`: set every level
    weight `η_g` to one. The QSL term then reduces exactly to the counted
    Whittle term `Σ κ_c (log Λ_c + I_c/Λ_c)`. The taper/mic counts, original
    priors, held laws/widths, physical starts, hierarchy elimination,
    diagonal scaling rule and stock L-BFGS-B budget remain the same.
    `O1pw` needs the measured initialization but **no optimization of a
    separate O0p pilot**. Do not substitute the very different no-step
    weights for `η=1` or tune weights on held-out sound. First run r0 on
    D3SET hover, MD2, FLY018 and FLY022; add r1 on cases that pass strict
    stationarity, per-start physical checks and both original A2 margins.
    Compare held-out error and flags, not raw objective values across
    different losses. This is an ablation of empirical level weighting,
    not a claim that the observations have become independent.
23. **Does the bounded solver recover an interior generating state?** The
    same data-driven start now passes the numerical test on all three
    primary real supports. Before interpreting that as recovery, use the
    bounded `QSLpw` r0 physical payload on each of D3SET hover, MD2 and
    FLY018 as a separate source world. Keep its absolute floor, profiles,
    shaft, width and AM; replace only `σ²_φ,k` by `min(σ²_φ,k, 2)` and
    recompute `γ_φ,k = W_φ,k(1−exp(−σ²_φ,k))/σ²_φ,k`. Thus a fitted
    variance at 3 is a false cap hit on this challenge. Retain hashes of the
    original and transformed truth. Use the corrected render/transfer and
    original fit/held-out trajectories, with independent fit and held-out
    window seeds. Run seed 0, starts r0 and r1, on each case. Remeasure the
    auxiliaries from synthetic fit audio, run the **ordinary 2,000-step
    O0p pilot on that draw**, estimate its weights, then use the same
    profiled diagonal L-BFGS-B procedure as on real data. Neither the
    generator truth nor the real fit's weights initialize the fit.
    Report strict stationarity, restart agreement, visible per-rotor
    level errors, absolute floor controls, shaft scale, log phase variance,
    false cap hits and held-out spectrum against the known generator,
    distinguishing remeasured AM from generating AM. Width and speed laws
    are held, not recovered. This first paired-start challenge tests a
    failure mode; one draw per case is **not** an A3 calibration test.
24. **Do the disagreeing November profile coordinates drive the measured
    sound?** A4 calls order `k` visible from *all* predicted line power
    over the floor in its frequency mask. Neighbouring lines, motor tones
    and their skirts can meet that condition without the aerodynamic
    `k`th order itself being strong. On each bounded November r0 endpoint
    remove just that aerodynamic order across all rotors in the exact
    forward (zero power, no refit). Report the drop in summed expected
    power inside its original training mask. On the original 91-order
    intersection, show how many orders reduce power by at least 3 dB on
    **both** flights and their reference-speed profile discrepancy. Leave
    the registered 91-order A4 result unchanged.
    As a separate transfer check, translate the target's per-rotor dB
    levels by `pbar_donor,k − pbar_target,k` on the 91 common orders,
    holding within-order contrasts, other orders, motors, shaft, pedestal,
    floor, receiver and target speeds fixed. Evaluate both directions on
    held-out audio. Report native versus translated V3, V4 on the target
    O0 orders, and distance between predictions. This checks the acoustic
    consequence of exchanging those levels, not a jointly fitted rig model.
25. **One finite-difference refinement on numerically unresolved faces.**
    On D3SET and MD2 the observed-Hessian antisymmetric norm falls by a
    factor of four when the step is halved, but the original absolute
    resolution rule still cannot separate all free eigenvalues from that
    bound. For each r0 where the `10⁻³`/`5×10⁻⁴` stencil leaves a positive
    mode unresolved or an active multiplier weak, replay the identical
    endpoint once at relative steps `2.5×10⁻⁴` and `1.25×10⁻⁴`. Keep the
    same sign, resolution, score-covariance and certification tests, and
    report coarse and fine results separately. This changes a numerical
    derivative, not the optimizer or observation model; any remaining
    unresolved direction stays unresolved.
26. **Can level-invariant scatter estimates remove the optimization
    pilot? Forward-only screen.** In amendment 13, multiplying all
    `I/Λ` in one reference set by `a` multiplies its dispersion numerator
    by `a²`, even when its fractional temporal fluctuations are identical.
    On each calibration case compare the no-step `O0p` start with its
    fitted r0. For each original block or window reference set use
    `G = Σ_u K_u (T_u/T̄ − 1)²`, `T_u = S_u/K_u`,
    `T̄ = Σ S_u/Σ K_u`; multiply `G` by `(K_total+1)/K_total` before
    pooling by the original degrees of freedom. Under independent gamma
    totals of shapes `K_u` and a common unknown scale this gives expectation
    `n_units−1` exactly (the normalised shares are Dirichlet). That identity
    is not an assumption of independence on real data. Keep the same sparse
    class pooling and `φ = max(1, φ_block, φ_window)`. Report any zero-mean
    set, fallback, and both old and new weights; use no held-out data.
    Consider a single-solve arm with the new start-only weights **only if**
    every supported final class weight is within a factor of two of its
    counterpart under the same normalised estimator at fitted r0 on all
    four recordings. No heavy fit follows a failed screen; matching weights
    alone does not demonstrate convergence, recovery or fidelity.
27. **Does limited curvature memory, rather than the counted objective,
    prevent `O1pw` from settling?** Keep the original real FLY018 r0
    physical start, stored reference metric, optimizer, 2,000-iteration
    ceiling and all scoring rules. Change only the stock L-BFGS-B history
    from 20 to 128 curvature pairs. The method can then retain more of
    the geometry seen *along the optimization path*, unlike the expensive
    fixed metric at the initial point. This is not an iteration extension.
    One prespecified memory setting, no sweep. Only if stationarity, the
    amended physical flags and both A2 margins pass on FLY018, apply that
    same setting to r0 on the other three recordings. Do not promote a
    start from a different numerical target under the old label.
28. **Are the pilot-free endpoints constrained local minima? (Registered
    2026-12-03, before any outcome was inspected.)** Repeat the
    amendment-20 observed Hessian and KKT analysis with the amendment-25
    fine stencil: natural-coordinate relative steps `2.5×10⁻⁴` and half
    that. Do it at the actual `QSLrelpw` r0 endpoint of each of D3SET
    hover, MD2, FLY018 and FLY022. Use that fit's recorded normalized
    weights, its own time-block scores and its exact endpoint digest. Use
    no `O0p` pilot and substitute no `QSLpw` endpoint or result. Keep the
    same sign, resolution and certification tests. The result is
    conditional on the measured priors, weights and labels. Compare the
    November shaft scale against three combined sandwich SEs only if both
    endpoints pass the same certification. Held laws are not scored, and the
    registered A4 profile result is unchanged.
29. **Is the A4 mismatch inherited from each flight's measured profile
    centre? (Registered 2026-12-03, before any outcome was inspected.)**
    The prior centre `μ_k` of `pbar_a,k` comes from each flight's measured,
    floor-dependent line levels. Use no new forward, and start with the
    certified `QSLpw` r0 pair. Let `R` be the number of rotors, `a` the
    centre sd and `l` the line sd. Let `E` replicate an order vector over
    the rotors, with zeros on all other coordinates. Set `D = l² + R a²`,
    `L = (a²/D) Eᵀ` and `w = l²/D`. With the training nuisance, active face
    and weights fixed, `dpbar/dμ = w I + L_F H_FF⁻¹ E_F / D`. This is a
    local derivative, not a finite exchange. At the two flights' midpoint
    centre, the predicted discrepancy is `d − (S₁₈ + S₂₂)(μ₂₂ − μ₁₈)/2`,
    with every common order centre as an input. First verify the affine
    profile against the stored `pbar` and natural coordinates.
    Report:
    - the registered 91-order RMS before and after, also split into the
      amendment-24 groups (strong on both flights, one-sided, weak on both);
    - the direct centre difference;
    - conditional per-order sandwich SEs from `L_F V L_Fᵀ`, treating the
      flights as independent.

    The SEs are rank-limited, so there is no 91-degree-of-freedom test and
    no posterior or calibration claim. No pooling, no new A4, no tuning on
    held-out data. Exact common-centre refits are considered only if the
    local prediction removes at least half of the squared discrepancy.
    That threshold is a trigger for further work, not an acceptance
    criterion.
30. **Noiseless matched recovery control. (Registered 2026-12-03, before
    any outcome was inspected.)** Use the three seed-0 interior worlds of
    amendment 23, the same ones used for `QSLrelpw`. Build noiseless
    training observations `I_mqf = Λ_mqf(θ_true)` per mic, frame and bin
    under the *working* fixed nuisance. Hold fixed the measured centres,
    widths, shaft law, AM/receiver, the draw's normalized class weights and
    the saved numerical diagonal scale. At truth the data score must then
    vanish (scaled ∞-norm ≤ 10⁻⁶) and the data term is at its minimum; the
    prior term need not be. Two diagnostic starts: the ordinary measured
    r0, and the known truth. The truth start is a control only, not
    deployable. Run 2,000 unchanged stock L-BFGS-B iterations under the
    strict rule. Compare:
    - total, data and prior objective changes from the same truth;
    - the two starts' spectra;
    - held-out predicted spectra against the matched working truth;
    - floor and visible levels;
    - false phase-variance caps where the planted value is ≤ 2.

    This separates residual MAP/prior and geometry error, and finite
    optimization, from sampling and plug-in error. Because it removes
    sampling and nuisance error together, it cannot tell those two apart.
    It is neither A2 nor A3 and changes no real fit.
31. **Do spectral shape contrasts within a group fluctuate beyond the
    counted-gamma reference? (Registered 2026-12-03, before any
    measurement.)** This is a screen, not a fit. H1 attributes cell
    dependence to a shared gain, and QSL discounts only the group *level*.
    This tests whether the frequency *shape* inside a group also
    over-disperses once every frame-group level is normalised away.

    For a training group `(kind, index, frame)`, pool all mics and sort its
    distinct band bins. Two predefined subsets `A`:
    - the lower `⌊n/2⌋` ranks, if `n ≥ 2`;
    - the central ranks `[⌊n/4⌋, n − ⌊n/4⌋)`, if `n ≥ 4`.

    Each subset gives one contrast
    `z = (S_A/S − u) / √(u(1−u)/(K+1))`, with `u = K_A/K`, `S = Σ κ I/Λ`
    and `K = Σ κ`. Under an independent, common-scale `Gamma(κ, 1)`
    reference the share is beta-distributed, so `z` has mean 0 and
    variance 1. That is a reference, not a claim of independence. Within each
    `(kind, index, class)` chain, compute `Σ n_b (z̄_b − z̄_ref)²`:
    - **block scale:** over eight-frame blocks within each window, with the
      window mean as reference;
    - **window scale:** across windows, with the chain mean as reference.

    In both cases the degrees of freedom are the non-empty units minus one.
    Omit and count groups with zero `S` or an undefined split. For each
    class and scale, pool sums and degrees of freedom over both contrasts.
    Below 8 degrees of freedom, use the existing kind fallback. Also report
    each contrast separately, since the two are dependent. No p-values.
    `φ_shape = max(1, φ_block, φ_window)`. A kind that stays undefined keeps
    1, explicitly marked unmeasured.

    Measure it at the frozen start: the same unfitted `O0p` natural forward
    that `QSLrelpw` uses. Compare that with the same case's
    identity-certified `QSLrelpw` r0 forward on the same training frames, on
    all four recordings. Use no held-out data and no tuning. A shape-weighted
    fit follows only if both of these hold:
    - **(i)** at least one directly supported line class has
      `φ_shape ≥ 2` at both start and endpoint, on each of at least two
      primary recordings;
    - **(ii)** on all four recordings, every supported post-fallback shape
      weight agrees within a factor of two between start and endpoint.

    Count unavailable classes separately; empty coverage never passes. If
    promoted, the candidate weights only the scale-invariant shape by
    `1/φ_shape`. It keeps the `QSLrelpw` level weights, priors, starts and
    gates. A weight signal alone cannot certify a new solver or any of
    A1–A4.
32. **Four-start check of the pilot-free fit (registered 2026-12-03,
    before fitting).** With the shape change rejected, keep `QSLrelpw`
    unchanged and retain r0/r1. Add only the original r2/r3 on D3SET hover,
    MD2 and FLY018, where both screen starts passed strict stationarity,
    A1c and A2: exactly six stock L-BFGS-B solves, each with the same
    2,000-iteration budget. Reuse each case's actual normalized weights,
    archived diagonal metric and start receipt, source GPU and held-out
    data; keep the comparison to best `O0`. No fitted pilot or new
    hyperparameters. Do not promote FLY022 after its A2 miss. Do not pool
    mismatched receipts: report missing starts or separate cohorts. Report
    the four-start objective range, maximum held-out `D_fn` to the best
    start, and each stop under the unchanged rule. This does not establish
    original two-optimizer A1, A3 or A4.
33. **Does a separate non-blade phase width improve the pilot-free fit?
    (Registered 2026-12-03, before any refit.)** `QSLrelpw` holds every
    `W_φ` at 4.68 Hz, the A0 even half-normal median. The November
    discrepancy is concentrated in weak odd orders, for which we have no
    credible transferable absolute level. There is an independent width
    observation: in the committed 20-record DREGON A0 analysis
    (`results/noise_v4/phase_width/{summary.json,findings.md}`, summary blob
    `ab7531dab766f0c8a8e7ecd78486e860cbf269dc`), the clean even median is
    4.622 Hz (`n = 387`) and the odd median is 19.910885360030825 Hz
    (`n = 94`). With the floor shifted by ±1 dB, the odd medians are
    16.89/22.79 Hz; only 15 clean odd observations have `k ≥ 41`. These
    observations were selected for measurable pedestals on a different,
    near-field rig. The width template is a transfer test, not a universal
    law or a measurement from the flight audio. The hypothesis is that
    forcing non-blade harmonics to the even width induces compensating
    phase variance, line power and floor, worsening A2 and A4.

    Compare one candidate, `QSLrelpwParity`, against `QSLrelpw`. Change
    only the held width of orders not divisible by the supplied blade
    count to the fixed pooled non-blade median, 19.91 Hz. Blade-pass
    orders stay at 4.68 Hz. All rigs here have two blades. Import no level
    profile and make no data-dependent width choice or parity/width sweep.
    Reuse the incumbent's exact normalized-start measurement and frozen
    `φ`, with no fitted pilot. Keep the physical r0, priors, constraints,
    stock profiled L-BFGS-B and 2,000-iteration limit. Re-evaluate the
    same 12-probe diagonal scaling rule for the new target. Raw objectives
    across the two fixed templates are not comparable. Amendment 31's
    negative H1 screen still stands: apply no within-group shape weights.

    Screen one r0 each on D3SET hover, MD2, FLY018 and FLY022. Keep the
    original stationarity rule, per-start A1c, A2 against best `O0` and the
    A4 profile rule. Compare spectra against each paired `QSLrelpw` r0 and
    report changes in `pbar_a`, phase variances and cap hits separately
    for blade and non-blade orders. Report the November profile RMS on
    both the candidate's native visible intersection and the fixed common
    order IDs from the original `QSLrelpw` r0 pair. Promote only if all
    four cases pass strict stationarity, per-start A1c and both A2 margins,
    and the November profile RMS is ≤ 2 dB on **both** order sets. A pass
    permits the perturbed r1 and known-truth tests, not cutover, and does
    not establish original A1, A3 or law agreement.
34. **One iteration-budget doubling on FLY018 seed 0 (registered
    2026-12-03, before the replay).** Replay the sampled and noiseless
    matched `QSLrelpw` cases from their original measured r0, not by
    continuing or polishing the stalled fits. Verify the sampled training
    signature and reuse the exact frozen weights, cached diagonal metric,
    physical assumptions and stock L-BFGS-B settings (`maxcor = 20`,
    `ftol`, `gtol`, `maxfun` and wall deadline unchanged). Change only
    `maxiter` from 2,000 to 4,000: one doubling, no sweep or further
    automatic increase. Use separate UIDs and an isolated output root.
    At accepted step 2,000, if reached, compare the objective and projected
    gradient with the recorded trace; agreement is not proof of bitwise
    iterate identity. Report each final stop, last-10% objective change and
    parameter movement, floor drift, costs, held-out spectrum against the
    corresponding truth, discrepancy between the two endpoints, physical
    floor error and false caps. Apply the longer budget once to the original
    sampled perturbed r1 only if both r0 replays stop normally and pass
    the unchanged strict rule; otherwise stop. This neither reclassifies
    the original misses nor tests A1–A4. A longer solve can settle a biased
    MAP estimate; it cannot undo the observed penalized objective below
    that of the generating point.

**Source qualification (a note, not a prior proposal).** The external DREGON
static single-rotor recordings measure total low-order power on another,
near-field rig. The current `C4` centre `μ` is a prior that depends on the
training floor. It is not an independent per-order measurement of
aerodynamic level. High-order odd levels must not be imported from this
campaign's own flight outcomes.

The interior-draw screen (amendment 23) produced a numerical miss on
FLY018 despite a close held-out spectrum. Apply the matched numerical
metric of amendment 19 to **that same synthetic recording only**, at the
same two independent starts. Reuse the authenticated synthetic pilot and
its exact frozen `φ`, not the generating truth as a fit start or a source
of weights. Retain the original iteration limit, score and movement gate.
Charge curvature setup separately. This is a post-screen numerical
control; it does not retroactively convert the two misses into successes.
For the promoted single-solve `QSLrelpw`, use the same three frozen
interior draws, oracle and r0/r1 starts. Replace the synthetic O0p pilot
by one normalized-weight forward on each draw's own measured training
start. Compare actual recovery and the unchanged stationarity rule, not
training values across the two different objectives.

## Results

Interim results, 2026-12-03. The four-start L-BFGS comparison of likelihood
and law pinning is complete on all four cruise supports. Pinned-model
bootstrap, mean-power replays and the width/conditioning screens are separate
checks. Unit JSONs, spectra and numerical summaries are under
`results/likelihood_revision/` (R2 `artifacts/likelihood_revision/`).

### Cells are not independent (hypothesis 1)

Variance of the block totals of a line cluster over the value plain Whittle
implies, incumbent payload, real fit windows:

| case | k 1–3 | k 4–8 | k 9–20 | k 21–40 | frame lag-1 correlation |
|---|--:|--:|--:|--:|---|
| `d3set` | 109 | 171 | 116 | 52 | 0.50–0.60 |
| `md2` | 127 | 577 | 395 | 179 | 0.42–0.64 |
| `nov18` | 25 | 8.8 | 26 | 51 | 0.18–0.28 |

P1b (at least 10 for `k ≤ 20`) passes on `d3set` and `md2` and misses on
`nov18` in one class (8.8). The excess is already there frame by frame
(variance of the log cluster total over `ψ′(K)`: 8–38 on `md2` and `d3set`
lines). Line clusters of one frame move together (correlation 0.30–0.42 per
frame, 0.40–0.69 per block; first principal component 34–46 % and 50–67 %),
which is why `SL2` has a common gain. Microphones are close to one source but
not exactly: rank-one share of line cells 0.78 (`md2`) and 0.76 (`nov18`)
against the 0.8 of P1a.

**Within-group shape screen (amendment 31).** The input, start and frozen
weight hashes matched exactly on all four recordings; only training frames
were scored. Condition A passed on all three primary recordings: even
after normalising away each group's level, some line frequency-shape
contrasts varied across windows more than the counted-gamma reference.
Condition B failed: on MD2 the `k = 9–20` line class went from
`φ_shape = 6.398` at the start to `2.625` at the endpoint, a factor of
2.437 (> 2). The worst factors on D3SET hover, FLY018 and FLY022 were
1.357, 1.514 and 1.903 respectively. No shape-weighted fit was launched
or recommended. The `k ≥ 41` line class kept `φ_shape = 1` on both
November flights and on MD2: this screen does not support discounting
those high-order shapes, but a weight of one shows neither independence
nor calibration. This qualifies H1, not the solver or any A1–A4 gate.
Source: `shape-dispersion/summary.md`, job `lr-shape-disp-8419d5`, commit
`6a5fc34f4f0e`.

### Amplitude and phase noise (hypothesis 3)

- **Mirror cells do not work in cruise.** Amplitude modulation is slow
  (0.12–0.34 Hz against a 7.8 Hz bin), so its sidebands stay in the line's
  own cell; 88 of 775,656 (rotor, order, frame) triples on `md2` pass the
  isolation gates. P3b fails or has no data on every case.
- **Order dependence.** The share of line-cluster scatter that grows with
  order as phase noise does is 0.693 ± 0.026 on `md2` (P3c asks 0.70); no
  rotor on `d3set` or `nov18` has enough isolated low even orders.
- **Level variation detects some planted AM; it is not a general separator.**
  In a synthetic-series check, the level-series estimators
  recover a planted amplitude variance within 5–12 % and
  its rate within 3–21 % on synthetic series (the wander estimator: −35 % and
  −61 to −74 %); their floor is about 0.01. Inside the `SL` fit the same
  information is the AR(1) variance of the log totals: on the `d3set` twins A
  and B it returns 0.4–0.75 of the planted amplitude variance and the rate
  within a factor 2 below order 41 (`twins2`, after amendment 6).
  Repeating the independent extraction on the corrected audio (`structure2`,
  job `lr-structure2-8c40a3`) did not rescue P3a. On the amplitude-dominant
  control, E2 (envelope) passed both tested groups on MD2 and FLY018,
  neither on D3SET. On the near-phase-only control (planted `σ²_A = 0.001`)
  it passed none: 0/3 on MD2, 0/2 on D3SET, 0/2 on FLY018. Inferring AM
  from the envelope both detects strong AM and mistakes other variation for
  AM. The mirror-cell test on MD2 gave the *same sign* for B and C:
  I−Q = −0.036 ± 0.011 and −0.040 ± 0.003, respectively.

### Calibration on twins (hypotheses 1 and 2)

Variance ratio: spread of an estimate over eight twin seeds over the variance
the fit claims (inverse Hessian). One is calibrated; above one the fit is
overconfident. `d3set` twin (truth as fitted):

| group | `O0` | `SL` | `SL2` |
|---|--:|--:|--:|
| line levels | 2.3 | 0.57 | 0.58 |
| line exponent `α_a` | 20 | 2.4 | 5.0 |
| floor shape (common coordinate basis) | 1.41 | 0.90 | 0.82 |
| shaft size | 8.7 | 0.54 | 1.1 |
| shaft exponent | 37 | 2.0 | 2.4 |
| pedestal width | 0.12 | 0.42 | 0.43 |
| mean profile / rotor offset | 0.61 / 1.8 | 0.17 / 0.19 | 0.19 / 0.27 |
| pedestal variance (9, 6, 5 of 62 identified) | 817 | 5100 | 208 |

On the FLY018 twin, switching from `O0` to `SL2` takes the ratios for line
levels from 0.73 to 0.41, for `α_a` from 1.41 to 0.67, for `ln σ_ν` from
20.97 to 6.55, and for `a_σ` from 20.44 to 7.11. The two shaft ratios
improve but remain outside [1/3, 3]; this is not the D3SET result repeated.
Only 3/108 phase-variance coordinates qualified as identified for `SL2`.
On this twin the `SL2` floor-shape ratio is 0.22 once expressed in seed
0's basis. The old 0.42 mixed up movement of the estimator with the
per-draw remeasurement of the floor mean and scale. AM measurements are
also repeated on the synthetic flight supports that use measured wander.
These are full-procedure tests, not fits with every nuisance parameter
known.

The incumbent is overconfident in the laws (9–37 times) and in pedestal
variances, mildly or not in line levels (0.7–2.3). On D3SET, `SL` and `SL2` put
levels, floor and the shaft law inside [1/3, 3]; the line exponent is at 2.4
and 5.0 (90 % intervals 0.5–4.0 and 1.7–7.0 with eight seeds). Both are
conservative on the hierarchical means, and coordinates at a cap or edge
have no meaningful ratio. By the letter P1c (levels at least 5 under `O0`)
and A3/P1e (every group inside [1/3, 3]) fail. On the twin `SL2`'s common
gain does not vanish (variance 0.017), against P1d.

A fixed-truth estimator's sampling variance and posterior curvature are
different quantities when a prior acts. On the retained positive subspace,
the local independent-data reference for the former is
`diag(H⁺ H_data H⁺)`, not `diag(H⁺)`. Relative to that reference the D3SET
`SL` mean-profile ratio is 0.92 (vs 0.17 against claimed curvature) and the
line-level ratio is 1.02 (vs 0.57); `O0` line levels are at 3.66. This
explains much of the apparent conservatism of the hierarchical means. It
is diagnostic, not a new A3 gate; coordinates with nonpositive reference
are excluded and counted (`twins2/summary.md`).

Recovery of a planted sensible truth (twin S, four starts as real data are
fitted; ranges over starts):

| case · arm · optimiser | spectrum error dB | objective spread nats | floor median / max dB | visible lines dB |
|---|---|--:|---|---|
| `d3set` · `O0` · L-BFGS | 0.21–0.28 | 146 | 0.29–0.78 / 0.84–3.25 | 1.8–3.1 |
| `d3set` · `O0` · Adam | 0.27–0.35 | 163 | 1.3–2.3 / 2.1–3.1 | 7.6–8.8 |
| `d3set` · `SL2` · L-BFGS | 0.25–0.26 | 8 | 0.14–0.48 / 0.44–1.65 | 1.9–2.3 |
| `d3set` · `SL2` · Adam | 3.33–8.92 | 57 | 2.24–8.14 / 3.32–9.13 | 10.34–16.13 |
| `nov18` · `SL2` · L-BFGS | 0.37 | 1.3 | 0.27–0.38 / 0.46–0.75 | 0.27–0.35 |
| `nov18` · `SL2` · Adam | 2.06–2.69 | 117 | 1.39–2.51 / 2.09–2.83 | 1.79–3.31 |

With this truth `SL2` under L-BFGS recovers the spectrum and floor closely.
It does **not** recover every physical parameter: on D3SET, the median
absolute log width error of its visible phase pedestals is 4.2–4.5 despite
the quarter-dB spectral error. Stable predictions are not parameter recovery.

### Real data, round 1 (free laws)

L-BFGS, four restarts (`d3set` `SL2`: two). Spreads are max − min over
restarts; level spread is the median over strong orders at `f_op`; a value in
brackets is the spread of a law where it matters.

| case | arm | objective spread nats | level spread dB | spectrum spread dB | `α_a` | `α_m` | `b_0` | `a_σ` | `σ_ν(f_op)` rad/s | held-out V3 / V4 dB |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| `nov18` | `O0` | 398 | 0.03 | 0.19 | 7.45 | 3.99 (cap) | 0.002 | −1.11 | 5.44 | 0.97 / 0.65 |
| `nov18` | `O0u` | 637 | 0.02 | 0.21 | 7.27 | 5.3 [5.5] | 0.004 | −1.14 | 5.50 | 0.97 / 0.66 |
| `nov18` | `SL` | 20 | 0.04 | 0.08 | 1.98 | 3.9 [2.6] | 6.78 | 0.91 | 5.30 | 0.94 / 0.85 |
| `nov18` | `SL2` | 17 | 0.02 | 0.09 | −1.75 | −0.33 | 0.20 | 0.75 | 5.39 | 1.17 / 0.85 |
| `nov18` | `SL2u` | 15 | 0.04 | 0.09 | −1.74 | −0.43 | 0.20 | 0.77 | 5.36 | 1.16 / 0.85 |
| `nov22` | `O0` | 1104 | 0.07 | 0.30 | 9.89 | 4.0 (cap) | 0.003 | 5.83 | 6.94 | 1.91 / 1.75 |
| `nov22` | `SL2` | 12 | 0.06 | 0.09 | 5.56 | −3.3 [7.8] | 5.18 | 6.8 | 5.54 | 1.60 / 1.72 |
| `md2` | `O0` | 1437 | 0.18 | 0.11 | 14.1 | −4 (cap) | 2·10⁻⁵ | 2.02 | 5.56 | 1.75 / 1.36 |
| `md2` | `O0u` | 1535 | 0.32 | 0.12 | 14.9 | −92 | 2·10⁻⁵ | 1.35 | 6.23 | 1.76 / 1.33 |
| `md2` | `SL` | 65 | 0.53 | 0.19 | 7.41 | −1.0 [3.1] | 2.37 | 0.17 | 6.85 | 1.81 / 1.30 |
| `md2` | `SL2` | 73 | 0.21 | 0.14 | 8.95 | −1.6 [3.1] | 4.86 | −0.12 | 7.08 | 1.89 / 1.22 |
| `md2` | `SL2u` | 75 | 0.21 | 0.15 | 8.95 | −1.4 [0.6] | 4.90 | −0.11 | 7.13 | 1.90 / 1.26 |
| `d3set` | `O0` | 540 | 0.51 | 1.18 | 4.04 | 0 | 10⁻⁵ | −1.43 | 17.3 [5.8] | 3.17 / 8.12 |
| `d3set` | `SL` | 49 | 0.59 | 0.79 | 3.2 [1.7] | 0 | 8.7 [8.8] | −2.29 | 12.2 | 4.60 / 6.82 |
| `d3set` | `SL2` | 96 | 1.13 | 1.34 | 5.0 [2.7] | −2 [4] | 5.5 [8.5] | 3.0 [11] | 6.7 [11] | 4.11 / 5.37 |

- **The incumbent's spectrum is stable; its parameters are not sensible.**
  On `md2` and both November flights every L-BFGS restart gives the same
  spectrum (0.1–0.3 dB) and the same strong-line levels (0.03–0.18 dB). The
  motor exponent ends at or within 0.15 of its cap on all twelve restarts
  and runs to −92 on `md2` without the cap; the floor exponent sits at zero;
  19–29 pedestal coordinates are at a cap; restarts with the same spectrum
  differ by 400–1,500 nats.
- **Fixing a motor exponent is not fixing every runaway.** Under the relaxed
  bounds, `SL2u` puts the MD2 motor exponent at −1.78…−1.17, versus
  −92.3…−91.1 for `O0u`. Its maximum visible-order width is 19.1–21.6 Hz
  rather than 61.7–78.5 Hz. But every `SL2u` restart has 16–17 visible
  orders with phase variance above 3, and three of four reach the relaxed
  cap of 30. On FLY018 the excesses are smaller (1–2 orders, maximum
  3.07–4.01). H2 is supported for the motor law, not as a general claim
  that a dependence-aware objective makes physical constraints unnecessary.
  The cost is directly visible on MD2: at their best L-BFGS endpoints
  `O0u` gained 9,188 data nats against `O0` while paying 1,461 extra prior
  nats, 1,063 of them in the motor exponent. These are nested-objective
  endpoint differences, not gains attributable to the exponent alone.
  Held-out V3/V4 changed from 1.75/1.36 to 1.74/1.33 dB. For synthesis
  the consequence is less modest: at exponent −92, a 5% speed increase
  reduces that motor family's power by 19.5 dB.
- **Compound-Whittle check on matching starts.** On the original D3SET
  support, r0 vs r1 improved from 1.18 to 0.59 dB `D_fn` under L-BFGS
  (`O0` vs `CW`), but worsened from 0.31 to 1.24 dB under Adam. No `CWu`
  start passed the sense checks. This contradicts the across-optimiser
  prediction as run; the corrected mean-one inverse-gamma arm was not run.
  Objective ranges across *different* weightings are not convergence tests.
- **It does not make the speed laws sensible on steady flights.** `α_a` is
  −1.75 on `nov18` and 5.56 on `nov22`, `a_σ` 0.75 and 6.8. At operating
  speed the shaft sizes under `SL2` are 5.39 and 5.54 rad/s (under `O0`:
  5.44 and 6.94). The aero power of order k is proportional to
  `10^(p_ik/10) · (r_i/r_ref)^α`. With each rotor at a constant speed,
  increasing `α` by one and subtracting `10 log10(r_i/r_ref)` from that
  rotor's levels leaves every line power unchanged. It is **within-rotor**
  speed change, not the spread *between* rotors, that breaks this symmetry.
  After subtracting each rotor's mean log speed, a one-unit change of `α`
  produces just 0.074 dB RMS change of line power on FLY018, 0.107 on
  FLY022, 0.112 on MD2 and 0.105 on D3SET hover (128 ms speed summaries).
  The old D3SET support gives 0.668 dB, but those tracks are commands.
- **Floor against pedestal.** On held-out `md2` both objectives predict the
  order-cluster power within 1.3 dB above order 10, with different parts:
  `O0` gives 26–54 % of it to the floor at orders 22–40, `SL2` under 1 %. On
  `nov18` both give the floor nothing above order 1. The split is carried by
  spectral shape between lines only; twin S shows it is recovered when the
  truth has narrow pedestals.
- **Adam.** At 4,000 steps Adam leaves `O0` restarts 0.15 dB (`nov18`) and
  1.1 dB (`md2`) apart in levels and fails on `SL2` (levels 2.0–2.5 dB
  apart, held-out V3/V4 5.3/5.9 dB on `nov18`, 3.5/3.7 dB on `md2`).
- **`d3set`** is inconsistent under every arm; see amendment 11.
- Acceptance A1c under L-BFGS on `md2` and the November flights: `SL2` on
  `nov22` passes 3 of 4 restarts. Reasons are reported separately (a fitted
  bound, physical sense check, clean-gap discrepancy or excess restart
  distance); prior distance alone is not an A1c test.

### D3SET labels (`d3hover`)

The refiner (the project's `F_VK` trajectory optimiser, seeded by commands
low-passed at 2 Hz and scaled per rotor) ran on the ten windows; commit
`483f547b`, tables in `results/likelihood_revision/labels/d3hover.md`.

- The commands are off by a rotor-specific factor over the whole flight:
  0.987 (rotor 0), 0.978 (rotor 1), 0.957 (rotor 3). Rotor 2 shows no lines
  within ±5 %.
- Rotor 1, the loudest, passes in nine windows (comb at the label 1.0–2.2
  nats where it was −0.6 to 0.5 before) and misses the tenth by 0.05 nats.
- Rotor 0 passes in five windows and misses narrowly in three; in two more
  it has no lines separate from rotor 1's. Four windows are flagged as
  crossings (the two commands within 1.5 rev/s).
- Rotor 3 is refined in five windows (0.5–1.0 nats); elsewhere rotors 2 and
  3 carry the command scaled by the window's visible rotors.
- Cost: 14–34 s per 4 s window on two laptop threads.

These are consistency checks against the same audio used for tracking, not
tachometer validation. The common speed-scale seed used all ten windows;
held-out predictions here are conditional on speeds inferred from the
held-out sound. The `d3set`→`d3hover` comparison changes recording, support
and labels together and cannot isolate a causal label effect.

### Numerical convergence and the acceptance-count correction

The law-only count in early summaries was mislabeled A1c: it dropped the
phase-width cap, the clean-gap floor check and the visible-order check. Under
amendment 8 only the *variance* cap is exempt. Commit `75c94ee6` restores the
specified test. The pinned incumbent's reported passes on both November
flights, MD2 and D3SET hover were **not** A1c passes. At r0 respectively
12, 13, 37 and 14 fitted widths exceed 23.76 Hz (99% of the 24 Hz cap).
On MD2 this includes all odd shaft orders 3–19, not only remote high orders.
The acoustic weight of these orders differs. At the case's operating speed,
sum aerodynamic line powers over orders with centres in band. In the
numerator retain width-capped orders only and multiply each by
`1 − exp(−σ²_φ,k)`, its phase-modulated fraction. Across the four `O0p`
L-BFGS starts the result is **29.7–36.3%** of line power on D3SET hover,
**8.6–16.3%** on MD2 and **0.08–0.12%** on the November flights. This is
source power, excluding motor lines, floor and receiver weighting; it is
not an observed error or a new pass criterion. The independent bench
measurements are also asymmetric: median width 4.62 Hz on even orders
(387 estimates) and 19.91 Hz on odd orders (94). See
`results/noise_v4/phase_width/findings.md`.

Convergence is a separate question. From iteration 1800 to 2000 under
`O0p` r0, the floor controls still move 8.17 dB on FLY018, 20.34 dB on
FLY022, 1.42 dB on MD2 and 1.23 dB on D3SET hover. All four reports say
`max_iter`, not convergence. On MD2, `SL2` Adam r0 finishes 164.5 nats below
the best L-BFGS endpoint, yet its held-out V3 is 2.28 vs 1.88 dB. This
demonstrates a better training value, **not** two proven local minima:
neither endpoint meets the stationarity checks.

Operationally, `optim.converged` compares the final iterate with the last
saved parameter snapshot at or before 90% of the run. It requires
`|J_end−J_ref| / |J_end| < 10⁻⁹` **and** the registered movement checks.
Levels use the median absolute change (≤0.1 dB); floor controls use the
maximum (≤0.1 dB); exponents use the maximum (≤0.02). The shaft log scale
and the median per-order changes in log phase variance and log width have
tolerance 0.05. This is not a bound on every individual harmonic.
`log_s` is reported but has no separate tolerance; it is fixed in the
pinned arms. The relative loss test uses the recorded objective including
its constants, so it is not invariant to adding a constant to that loss.
Physical movement and the independently reported projected gradient matter.

How much of the Adam discrepancy is just overall level? On **32/32**
mean-centred `SL2` and `SL2p` endpoints, moving every source and floor
level by a common dB shift gives a quadratic in that shift on the actual
**training** objective. On FLY018 `SL2` the best Adam/L-BFGS disagreement
falls from 2.31 to 0.27 dB after each takes its own optimal shift (2.80
to 0.48 dB for the *within-Adam* spread on `SL2p`). On MD2 `SL2` the
between-optimizer distance falls from 0.84 to 0.36 dB, but within-Adam
spread is still 1.64 dB. Thus a common level accounts for much, not all,
of the apparent optimizer disagreement. These are diagnostic replays,
not new stationary fits. Source: `gain-profile-v2/summary.md`.

An extra 600 L-BFGS iterations on FLY018 `O0p` lowered the objective
without solving the problem (job `lr-condition-9f577a`). From the same r0
endpoint, identity scaling gained 125 nats and the fixed pilot-Hessian
metric gained 322. Final held-out V3 was 0.961 and 0.954 dB, respectively.
The metric reduced late floor movement from 1.34 to 0.044 dB but missed
the width and objective-change checks. From r1 the identity run also used
all 600 steps without converging. The metric run returned **no endpoint**:
a strong-Wolfe trial underflowed `exp(log_sigma_nu)` to zero, outside the
log-normal prior's support. This is a numerical failure, not a fit with a
physically zero shaft size. The metric cost 1,620 gradient evaluations to
construct; it did not supply a robust replacement for the original solver.

Time-block sandwich variances at the available `O0` endpoints tell a
different story from repeated parametric twins. On FLY018 the variance
ratios for `α_a`, `ln σ_ν`, `a_σ` are 872, 63 and 56; on MD2 they are 1,833,
395 and 316. These are sensitivity diagnostics, not coverage guarantees:
the selected endpoints failed convergence, the Hessians have negative
eigenvalues and only 32 and 64 blocks, respectively, underlie the scores.

### Two-by-two: does pinning or the likelihood fix cruise inference?

Same four L-BFGS starts per arm and case. Each cell is **largest distance
from the best restart's held-out spectrum (dB) / number passing amended
A1c out of four**. These are within-arm comparisons, not errors against
recorded sound. No fit in this grid passed the parameter convergence test.

| Case | Whittle, laws free (`O0`) | Whittle, laws held (`O0p`) | Shape–level, laws free (`SL2`) | Shape–level, laws held (`SL2p`) |
|---|---:|---:|---:|---:|
| D3SET hover | 0.32 / 0 | 0.32 / 0 | 0.06 / 4 | 0.20 / 0 |
| MD2 | 0.11 / 0 | 0.13 / 0 | 0.14 / 0 | 0.10 / 0 |
| November FLY018 | 0.19 / 0 | 0.21 / 0 | 0.09 / 0 | 0.15 / 1 |
| November FLY022 | 0.30 / 0 | 0.17 / 0 | 0.09 / 3 | 0.12 / 4 |

Pinning removes a set of ill-determined parameters; it does not select
among decompositions of the remaining power. The ordering even reverses
between the D3SET hover and FLY018 rows. A2 also matters: the best `SL2p`
on D3SET hover misses the third-octave margin (3.73 dB vs 3.14 for `O0`;
allowed difference 0.30 dB). The problem is not simply overall gain. For
the best L-BFGS `O0p` fit there, the median observed-minus-expected
third-octave error is −2.75 dB at 31–250 Hz and +3.00 dB above 2 kHz
(within the 3.6 kHz analysis band).

The seven strong orders on both November flights differ by 2.70 dB rms
under `O0`, 2.48 under `O0p`, 1.81 under `SL2` and 1.53 under `SL2p`
(order-summed power at each flight's operating speed). These seven orders
are the amendment-10 strong-order comparison, **not** the original A4
mean-profile test on all commonly visible orders.

The original A4 quantity is `pbar_aero_db` at the reference speed, on the
intersection of orders at least 3 dB above the model floor on both flights.
At the selected real endpoints it differs by **6.30 dB** (`O0`, 93 orders),
**3.98 dB** (`SL2`, 28), **4.90 dB** (`O0p`, 95) and **5.78 dB** (`SL2p`,
27). All four fail the 2 dB profile criterion. The free shared laws for
`O0` and `SL2` lie within three combined sandwich standard errors, but the
errors are wide. The criterion tests replication across two recordings;
failure is not proof that their true acoustic parameters were identical.
Decisions and endpoint IDs: `results/likelihood_revision/verdict/verdict.md`.
The observed held-out recordings themselves differ: across 24 common
third-octave bands FLY022 minus FLY018 is −2.44 dB on average, 3.56 dB
RMS, and 2.58 dB RMS after removing the overall offset. These are
channel-corrected total powers, not the isolated aerodynamic levels in A4.
They rule out treating the two observations as identical calibration tones.

This mismatch is not just the distinction between arithmetic and geometric
rotor means. On **the same 27 orders, at the same reference speed**, `SL2p`
differs by 5.78 dB RMS for `pbar_aero_db`, 5.94 dB for the arithmetic mean
of rotor levels in dB, and 5.74 dB when linear rotor powers are summed
before converting to dB. Including the coincident motor lines gives 5.77 dB.
Held-out *observed* total cluster power on those orders differs by 5.35 dB
RMS; e.g. FLY022 is 8.98 dB lower at order 17 and 5.56 dB lower at order
23. These are sums inside the local order masks, not identified powers of
individual rotors. They neither rescue A4 nor justify enforcing a common
source profile just to pass it.
Different numbers of cells per order are not the main explanation: counting
the actual masked held-out cells gives only 0.23 dB RMS exposure difference.
Normalising each observed order sum by its cell count changes the 5.35 dB
contrast to 5.37 dB, not to 2 dB. Mask indices were checked by replaying the
stored predicted order sums from their spectrum arrays (maximum relative
error 2.1×10⁻⁸).

### Real-data uncertainty and fixed dispersion

`SL2` does not calibrate the shared laws' curvature on real data (P1d).
The time-block sandwich to inverse-Hessian variance ratios below use the
same scoring rule within each column; all are evaluated at non-converged
endpoints. Very small ratios at a constraint are not evidence of accuracy.
For the same aerodynamic line-level coordinates, the leading principal
component of the **standardised block scores** accounts for 85% of their
variance on MD2 under `O0`, versus 19% under `SL2`; the corresponding
changes are 69% to 19% on FLY018 and 80% to 23% on FLY022. This supports
the common-fluctuation mechanism, but is not a coverage test. With B=32
or 64 blocks the centred score covariance has rank at most B−1, far less
than the 642–851 fit coordinates. Inverting the unregularised empirical
score covariance is not a viable joint calibration.

| Best real endpoint | `α_a` | `b_0` | `b_1` | `ln σ_ν` | `a_σ` |
|---|---:|---:|---:|---:|---:|
| MD2 `SL2` | 13.0 | 5.1 | 1.5 | 7.7 | 7.6 |
| FLY018 `SL2` | 257 | 305 | 303 | 424 | 304 |
| FLY022 `SL2` | 12.7 | 2.9 | 3.0 | 6.7 | 5.6 |

On D3SET hover, the pilot-weighted arm `QSLp` retained good held-out power
predictions (selected Adam r0, V3/V4 3.19/3.49 dB; `O0` 3.14/3.81 dB).
The two optimisers' best spectra differ by 0.24 dB, yet only 2/4 Adam and
0/4 L-BFGS starts pass A1c: the others hit phase-width caps. No start
converged. The independent-width template screen tests whether estimating
one width per order is responsible, without calling a preset width a
measurement.

### Holding phase width: screen, not a measured width

At `W_φ = 4.681 Hz`, both L-BFGS starts pass the per-restart part of
amended A1c and both A2 error margins on **each** primary dataset. Thus
the four-start, two-optimiser test is warranted (amendment 16). For the
lower-objective start in each pair:

| Case | Held-out ΔV3 / ΔV4 vs best O0 (dB) | D_fn between starts (dB) | Corrected A1c | Converged |
|---|---|---:|---:|---:|
| D3SET hover | +0.04 / −0.31 | 0.09 | 2/2 | 0/2 |
| MD2 | +0.27 / −0.09 | 0.03 | 2/2 | 0/2 |
| November FLY018 | +0.03 / +0.07 | 0.13 | 2/2 | 0/2 |

MD2 is close to the +0.30 dB V3 margin. All six hit 2,000 iterations.
Both D3SET starts pass the physical *movement* tolerances but still miss
the objective-change tolerance. Floor controls move 0.11–0.51 dB on MD2
and 0.20–0.54 dB on FLY018 over the final 200 iterations. Original A1 fails
all six: some **variances** touch their cap. These results support carrying
a prior width as an assumption; they do not validate inference of it.

### Mean-power, modulation and pinned-bootstrap evidence

At the 13:20 UTC snapshot none of 239 original-coordinate real fits passed
stationarity. All 28 available `SL2zp` fits had matched **mean**-power readouts, not
new fits. Against the best `O0`, their selected endpoints pass both held-out
error margins on MD2 (+0.28/+0.24 dB), FLY018 (−0.05/+0.15) and FLY022
(−0.25/−0.44), but not on D3SET hover (+0.85/−0.10). Pinning and reporting
the mean do not fix the cross-flight profile disagreement: 5.82 dB on the
32 orders visible on both flights, against the 2 dB limit. Pilot-weighted
`QSLp` also fails to transfer uniformly: FLY022 misses the V3 margin by
0.11 dB (+0.41 relative to `O0`).

The matched-spectrum modulation test (amendment 17) passed **6 of 9**
case/order-band pairs: all three on MD2, two on FLY018 and one on D3SET
hover. One D3SET band had **no visible order**, so could not pass. With
known total variance and equal known rates the mean kernels agreed to
1.11×10⁻¹⁶; lagged cluster-power fluctuations, not the mean spectrum,
distinguished the allocations in the six passing pairs. This does not
demonstrate recovery of unconstrained AM and PM on real recordings.
Source: `matched-modulation/summary.md`.

The first complete pinned-truth calibration cell is MD2 `QSLp` (widths
**free**, unlike `QSLpw`): eight independent renders, three additional
starts on seed 0, eleven polish records and both expected Hessians. All
records match `md2__SL2p__lbfgs__r0`, digest `b6685dc36ead…`. Across the
eight renders the empirical-to-curvature variance ratio is 0.46 for the
aerodynamic line levels and 2.00 for log shaft size, both within the A3
interval [1/3, 3]. It is **0.109** for the per-order mean line levels,
**0.052** for floor shape and **0.046** for phase-width coordinates: this
cell fails the all-groups rule. None of its eleven plain L-BFGS fits
passed stationarity; all eight truth-start polishes hit their step limit.
These ratios describe the computed endpoints, not proven optima.
Comparing repeat-fit spread to the *penalised-estimator* reference
`diag(H⁺ H_data H⁺)` rather than to posterior curvature changes the
aerodynamic results: empirical/reference is 0.91 for individual levels
(236 of 269 eligible coordinates retained) and 1.16 for the per-order
means (57/68). That does not cure floor shape (0.057, 3/3) or phase
width (0.0029, 32/36). Nineteen negative Hessian modes were discarded;
the shaft-size coordinate has no positive local sampling reference.
These are conditional diagnostics, **not** a replacement pass for A3.
Sources: `twinsP/{manifest,fit,hess,polish}`, MD2 `QSLp` slice only.
The separate four-render MD2 forward check at this truth has mean line
power within 0.17 dB of the forward in all eight measured octaves and
agrees on the floor control level (+0.00 dB). The 250–500 Hz gap band is
−0.65 ± 0.50 dB (seed standard error), not within the 0.5 dB screen.
Weighted `O0` excess was −0.0004 nats per mic-cell at the planted nuisance
values versus +0.0306 with nuisance values remeasured from each draw.
Source: `twinsP/check-md2/summary.md`.

The April D3SET P bootstrap is complete for all three **free-width**
objectives (33 fits, 33 polish records and six Hessians; single source
payload `70d3b508a6d1…`). None of the three passes A3. On the regular
coordinates the empirical-to-curvature ratios for `O0p` / `SL2p` / `QSLp`
are **1.94 / 1.01 / 0.95** for individual aerodynamic levels, but
**0.208 / 0.061 / 0.078** for floor shape. For phase variance they are
4.76 / 1.33 / 0.76, based on only 6 / 2 / 3 eligible coordinates after
removing cap hits. The apparent improvement for line levels is real on
these eight draws, not evidence of calibrated errors for the whole model.
All 33 plain fits missed stationarity. This is not a bootstrap of the
later **held-width, bounded** solver.

**Complete P panel:** the three independently pinned truth digests match
the original `SL2p` source payloads. All 99 fit units, 18 Hessian/array
pairs and 99 polish records are present and matched; none of the 99
unpolished full-batch fits passed strict stationarity. A3 fails in **all
nine case–arm cells**, including after the boundary exclusions. On MD2,
the empirical/claimed variance ratio for individual aerodynamic levels
falls from 17.05 (`O0p`) to 0.88 (`SL2p`) or 0.46 (`QSLp`). The same
shift on FLY018 is 1.12 to 0.66 or 0.41; `QSLp` still gives 6.75 for
shaft scale and 0.0038 for phase width there, on opposite sides of the
accepted interval. Line-level weighting is not a joint uncertainty
calibration. Sources: `twinsP/coverage.json` and `twinsP/summary.md`.

### External baselines under the same numerical question

The Yang pulse adapter solves the equalizer by linear least squares for
each of 48 modulation/noise settings and selects minimum calibration
Welch log-spectral distance. That exhausts the declared grid, so no
last-iteration movement is defined. It does not establish that the winning
setting is uniquely supported by the audio: the next grid point cost only
0.0064 dB more on FLY022 (integer-period variant).

The adapted Lee coefficient GP used 200 Adam steps, not a stationarity
stop. Relative change of the summed negative marginal log likelihood from
recorded evaluations 180 to 200 was 1.93×10⁻³ on the October D3SET fit,
2.76×10⁻⁴ on MD2 FLY125 cruise, 4.92×10⁻⁴ on FLY018 and 5.07×10⁻⁴ on
FLY022. All exceed 10⁻⁹. The losses are pre-update; only final kernel
parameters were archived, so we cannot score their movement. White and
coloured residuals share the fit. This is a result about our benchmark
adapter and its iteration budget, not Lee et al.'s original waveform GP.
Reproduction: sum `gp.loss_traces` over task chunks; compute
`abs(J[199] - J[179]) / abs(J[199])`. The three free-flight traces are in
`results/freeflight_generator_comparison/<case>/lee/lee2026_gp/fit.json`
under `native_report`. The MD2 cruise trace is the `lee2026_gp__cruise.json`
fit receipt of `genpaper-r7-regimes-cpu-170b8a` (SHA-256 `4bbbc33bb786…`).

In the original publications, [Yang et al., §II](https://doi.org/10.23919/EUSIPCO63237.2025.11226465)
describe a synthesis recipe; their localisation networks are trained, not
a 48-point target-calibration search. That search belongs to our adapter.
[Lee et al., §III.C, Eq. 17](https://doi.org/10.1121/10.0043469) train a
sparse variational waveform GP by maximising predictive log likelihood.
The approximately 1% diminishing improvement in §IV.A concerns **adding
microphone locations** (12 selected), not stopping hyperparameter updates.
The paper does not supply the late loss and parameter histories needed
here. Its original GP is **unscored**, not a failed fit.

### First strict convergence: bounded `QSLpw` on D3SET hover

On the April hover, both independent starts of the amendment-18 procedure
meet the original stationarity rule. The generator, training contrast,
priors, O0p pilot and fixed widths are unchanged. The differences are
analytical elimination of the quadratic hierarchy, finite bounds on the
natural phase variances, and diagonal scaling for stock L-BFGS-B. This
test does **not** distinguish the contribution of each change.

| Start | Accepted iterations | Objective evaluations | Last-window relative objective change | Largest floor change (dB) | Natural projected-gradient ∞-norm |
|---|---:|---:|---:|---:|---:|
| Data-driven r0 | 615 | 641 | 5.02×10⁻¹² | 0.00011 | 0.00079 |
| Perturbed r1 | 632 | 669 | 9.35×10⁻¹² | 0.00098 | 0.00048 |

Both stopped at SciPy's function tolerance, **not** its gradient tolerance.
The objectives differ by 9.13×10⁻⁸ nats, the held-out spectra by
0.0000182 dB RMS, and no visible line level differs by more than 0.00046 dB.
The selected endpoint's held-out V3/V4 change against `O0` is
+0.041/−0.313 dB. Both pass the per-start amended sense/agreement checks.
Seven variances reach the allowed upper bound, so the original no-bound
check still fails. Neither the fixed speed laws nor the held 4.681 Hz
widths have been recovered from the recording.

Both original QSLpw starts and the bounded fits name the same pilot payload
(`bc6472eec3fd…`). Recomputing the pilot weights on this accelerator
changed `φ` by at most 8.8×10⁻¹³ relative; the largest start-objective
discrepancy was 2.3×10⁻¹⁴ relative. The diagonal metric took 24 gradient
evaluations (6.1 s, shared). The solves took 155 and 169 s on an A100-80.
Sources: `profiled/raw/` and `profiled/spectra/`, job `lr-prof-d3hover-5c91f8`.
Complete r2/r3 for a case after both screen starts meet stationarity,
per-start A1c, and the A2 margins. A two-start success is not the full
two-optimizer test or evidence of cross-dataset success.
All four D3SET hover bounded starts subsequently passed stationarity and
the amended per-start checks with the **same** metric fingerprint and
bitwise-identical dispersion weights. They did not all reach the same
parameters: r2 finished 0.164 nats below r0/r1/r3. The largest held-out
spectral distance is 0.0687 dB; the maximum difference at a visible line
is 0.215 dB. The largest overall per-rotor level difference is 22.28 dB
at rotor index 2, order 47: the centre is above the 3.594 kHz band for
about 60% of the fit time, and this order is not on the visible list.
Thus four-start functional agreement is strong, but tighter than
0.00002 dB was a result for the **first pair only**.

The first MD2 bounded start also passes stationarity: 1,112 accepted
iterations, relative change 3.46×10⁻¹², maximum late floor movement
0.00134 dB, natural projected gradient 0.00330. Against the best `O0`,
V3/V4 change by +0.270/−0.086 dB. The amended physical flags pass, while
ten phase variances reach their cap and the original floor flag fails.
This single start is not a restart-consistency result. `profiled-verdict/`
holds the reduction against the original O0 order sets and reference fits.

**MD2 four-start cohort (GH200).** All four bounded starts of a separate,
complete MD2 cohort meet strict stationarity, in 1,155, 1,080, 1,047 and
1,028 accepted iterations, and all four pass the amended per-start checks.
The largest held-out distance to the best start is 0.0594 dB and the
objectives span 2.0 nats. The selected fit is r0, at +0.26983/−0.08616 dB
(V3/V4) against the best `O0`, inside both A2 margins. Ten phase variances
still reach their cap on every start, so original A1 is 0/4. The four starts
share one metric fingerprint and the same physical pilot payload as the
A100 run (`54c13887…`), but the earlier A100 r0 had a different raw-start
hash. The two runs are therefore not pooled into one cohort. Source:
`profiled-cohort-md2-verdict/summary.md`.

At the exact MD2 r0 endpoint, all ten active variances have the correct
upper-bound gradient sign. One (order 25) has a weak multiplier. The
observed free-coordinate Hessian has no negative eigenvalues, but the
predeclared finite-difference test leaves 16 of its 446 modes unresolved;
its sandwich is **not numerically certified**. As a sensitivity check,
including the weak bound's inward direction still gives positive
symmetrised Hessians at both step sizes. Their generalised eigenvalues
range from 0.99998 to 1.00352, close relative to each other despite the
wide range of physical coordinate scales. Agreement between two step
sizes is supporting evidence, not proof of a local or global minimum.
Source: `profiled-curvature/{raw,arrays}/md2__QSLpw__lbfgsb__r0.*`.
At the one permitted finer stencil the original resolution test **does**
resolve all free modes as positive on D3SET (338), MD2 (446), FLY018
(571) and FLY022 (569); every active variance has the correct, strong
KKT sign. The MD2 weak-bound classification above was a result of the
coarse derivative resolution. This supports constrained local solutions
at the four measured r0 endpoints, not a proof of global uniqueness or
a calibration of uncertainty on new recordings. Source:
`profiled-curvature-fine/`, exact raw and natural-coordinate digests.

The same r0 procedure then passed on FLY018 in 1,567 iterations.
Relative objective change was 1.00×10⁻¹¹ and the largest late floor
change was 0.00713 dB. Held-out V3/V4 moved +0.0361/+0.0853 dB relative
to `O0`. Thus **all three primary data-driven starts** meet the numerical,
amended per-start physical and held-out checks. They still hit the original
variance cap (7, 10 and 4 orders on D3SET, MD2 and FLY018). Those orders
carry 1.01%, 10.16% and 0.055% of the fitted aerodynamic source power
among orders with in-band centres at operating speed, respectively. These
are source powers, not measured errors. Repeated-start and FLY022 checks
remain separate.

**FLY018 four-start cohort.** r2 and r3, run with the identical metric
(`47ed54d7726c`), also meet strict stationarity, in 1,832 and 1,746 accepted
iterations. Over r0–r3 all four are strict, the largest held-out distance to
the best start (r0) is 0.0000311 dB, and the objectives span 2.71×10⁻⁶
nats. A2 is unchanged. Source: `profiled-verdict/summary.json`, job
`lr-prof-nov18-r23-b11621`.

In the forward-only pilot audit, all 16 archived `O0p` pilots hit 2,000
iterations. Nevertheless, switching among their starts changed the final
line-class dispersion `φ` by at most 3.5% relative to r0 on any case.
The possible gap changes are larger, notably 0.65–1.12 times r0 on MD2.
At the **unfitted** data-driven start, line `φ` is only 0.25–0.44 of r0
on D3SET hover, 0.048–0.45 on MD2, 0.051–0.26 on FLY018 and 0.026–0.17
on FLY022. Thus the pilot's converged parameters are not needed to get
similar **line weights across the tested endpoints**; dropping its fit is
not the same procedure. Source: `pilot-sensitivity/summary.md`.
The level-invariant estimator (amendment 26) **passed the training-only
screen on every recording**. The largest start/r0 factor across line
classes and gap classes respectively was 1.58/1.06 (D3SET), 1.09/1.60
(MD2), 1.46/1.55 (FLY018) and 1.37/1.30 (FLY022), all below 2. At the
same inputs the legacy estimator failed on every recording. This promotes
`QSLrelpw`: compute the normalised class weights once at the measured
start, then perform one bounded solve with no pilot optimization. Screen
r0 on each case, then r1 only if stationarity, amended per-start checks
and both A2 margins pass. Weight stability is not evidence that the new
fits pass. Source: `pilot-relative/summary.json`.

**Single-solve result.** All seven `QSLrelpw` fits that actually ran
passed strict stationarity and the amended per-start physical checks.
There were **zero pilot optimizer evaluations**. The training forward
which fixed the weights took 0.33–0.58 s per case; the standard 24
diagonal-metric gradient evaluations still count. The two starts differ
by 0.000010, 0.0584 and 0.101 dB RMS on D3SET, MD2 and FLY018. They
need not agree in training objective: the latter two ranges are 1.95
and 3.17 nats. All three primary cases pass the held-out margins.
FLY022 r0 converges but fails V3 (+0.3819 dB, allowed +0.30); V4 passes
(+0.2829 dB), so its conditional r1 was not run. The two November mean
profiles differ by 6.66 dB across 91 orders. Removing the unfinished
optimizer pilot solves a practical problem, not physical identifiability.
Source: `profiled-relative-verdict/summary.md`.

**Fine curvature at the pilot-free endpoints (amendment 28).** At the
actual `QSLrelpw` r0 on all four recordings, the exact training data,
endpoint and recorded normalized weights were replayed without any pilot
optimizer evaluations. At relative steps `2.5×10⁻⁴` and half that, the
free curvature was positive and numerically resolved, with no negative
modes; every active variance cap had the correct KKT sign and a strong
multiplier. Free/active coordinate counts were 339/6 (D3SET hover), 446/10
(MD2), 571/4 (FLY018) and 568/7 (FLY022). This supports constrained local
minima conditional on the measured priors, weights and labels, not global
optimality or uncertainty coverage.
In the observed free-face inverse Hessian's 14×14 marginal floor GP
coefficient block, 6/8/8/7 eigenvalues are ≥ 0.5 on D3SET hover, MD2,
FLY018 and FLY022, respectively, against unit prior variance
(`z ~ N(0,I)`): these are local curvature ratios in standardised floor
modes, not coverage or independent dB control measurements.

The pilot-free November log shaft scales are 1.7328860 and 1.8325112,
with conditional block-sandwich SEs of 0.0333276 and 0.0502406. Their
difference is 1.65244 combined SEs, below the three-SE threshold. This
law pass uses the pilot-free endpoints' own scores and curvature, not the
`QSLpw` result (1.764 combined SEs). Held laws are not scored. The profile
still fails at 6.6631 dB on 91 orders, so overall A4 fails. Sources:
`profiled-relative-curvature-fine/` and
`profiled-relative-curvature-verdict/summary.md`, job `lr-rel-curv4-8c43e4`
at `26b34b91`.

Setting every class weight to one (`O1pw`) removes the fitting pilot
entirely but does **not** by itself solve numerical convergence. All four
data-driven starts stop at 2,000 iterations. D3SET and MD2 satisfy the
movement thresholds but miss objective change; on FLY018 and FLY022
movement also fails. All four pass both held-out margins, including
FLY022 (+0.0805/+0.0878 dB), and their per-start amended physical flags.
This trades a good acoustic endpoint for no numerical certificate; it
does not earn the conditional r1 promotion. The visible November profiles
still differ by 7.37 dB on 96 orders. Source: `profiled-o1pw-verdict/`.

**Limited curvature memory is not the obstacle (amendment 27).** One
registered FLY018 control repeats `O1pw` r0 with 128 instead of 20 L-BFGS-B
correction pairs. It uses the same start and the byte-identical metric. It
also stops at 2,000 iterations: the last-window relative objective change is
3.51×10⁻⁸ and the late floor movement 0.474 dB, against 1.25×10⁻⁷ and
0.470 dB at memory 20. Held-out V3/V4 change by −0.01374/−0.01119 dB against
`O0`, so A2 passes, but nothing is promoted. Source:
`profiled-o1pw-h128-verdict/summary.md`.

The complete **original-coordinate** `QSLpw` grid has four Adam and four
L-BFGS starts on every recording. All four recordings pass overall A1c;
none of the 32 fits passes stationarity or original A1. The two
optimizers' best spectra differ by 0.084, 0.121, 0.077 and 0.190 dB
on D3SET hover, MD2, FLY018 and FLY022. D3SET and FLY018 pass A2; MD2
passes narrowly (+0.2977/−0.0313 dB); FLY022 fails on V3
(+0.3678/+0.2791 dB). These finite-budget November endpoints differ by
5.57 dB on 30 commonly visible orders. Source: `verdict/verdict.json`.
Over the whole ordinary-coordinate grid, all 164 intended units and their
spectra are present, and **0 of 286 fit units** meet strict stationarity
(`verdict/verdict.md`).

**Independent November replication, 14:57 UTC.** FLY022 r0 and r1 both
passed stationarity in 1,326 and 1,670 accepted L-BFGS-B iterations. Their
held-out spectra differ by 0.000033 dB RMS and their objectives by
1.64×10⁻⁷ nats. Both pass the amended per-start checks. Six phase variances
reach their cap (0.027% of in-band aerodynamic source power); neither passes
original A1. Against FLY022's best `O0`, the selected fit changes V3/V4 by
**+0.31199/+0.25509 dB**: V3 misses the +0.30 dB margin by 0.01199 dB.
Across the two 8 s held-out spans separately, the V3 increase is +0.236 dB
at 310 s and +0.427 dB at 592 s (V4: +0.100/+0.464 dB). The gate scores
the pooled recordings, not a vote by span. A 0.012 dB miss is not a
statistically resolved population effect on the basis of two windows.

The two bounded November r0 profiles differ by **6.69 dB RMS on 91
commonly visible orders**, against A4's 2 dB. The visibility set changed
as the fits settled: the ordinary r0 pair had 25 common orders. Even on
those same 25, the bounded difference is 5.75 dB. This is not just an
order-selection effect. The two fitted shaft scales are 5.65 and 6.26 rad/s
at reference speed. Using the finer time-block sandwich, the log
difference is 0.1023; its individual standard errors are 0.03294 and
0.04778. The resulting 1.764 combined standard errors **pass** the
three-SE shaft gate. The remaining laws were pinned, not measured, and
the failed profile criterion still makes overall A4 fail.
Source: `profiled-verdict/summary.json`, `lr-prof-nov22-r01-7d9264`.

### Which November profile differences affect sound?

At the two converged r0 fits, removing an order's own aerodynamic line
reduces power in its order mask by at least 3 dB on **both** flights for
only 9 of the 91 orders in A4. On those nine the fitted profiles differ
by 2.54 dB RMS. Another 11 orders pass the removal test on one flight
only (2.84 dB RMS difference). The remaining 71 pass on neither flight
(7.43 dB RMS), accounting for **96.4% of the original squared discrepancy**.
Calling a cluster visible above the broadband floor does not establish
that its own aerodynamic line produced that power. At orders 17 and 23,
for example, large differences in fitted level coexist with less than a
0.06 dB removal effect on either flight.

Yet the profiles are not interchangeable. Translating the 91 aerodynamic
levels by the other flight's fitted order-mean offsets, with its motors,
floor, phase, within-order rotor contrasts and receiver all left at the
target's values, worsens held-out V3/V4 on FLY018 from 1.02/0.73 to
2.16/2.13 dB and on FLY022 from 2.20/2.00 to 2.91/3.27 dB. Weak
individual contributions are compatible with a measurable spectral
effect when **all** order levels are exchanged. This forward-only
diagnostic neither reconciles the profiles nor replaces A4. Source:
`profile-transport/summary.json`, `lr-prof-transport-095651`.
The weak set matters collectively. Swapping **only** the 71 double-weak
orders increases V3/V4 by +0.249/+0.655 dB on FLY018 and +0.283/+0.761
on FLY022. Swapping only the other 20 gives +0.819/+0.877 and
+0.452/+0.643 dB, respectively. The two perturbations add pointwise in
linear expected power to relative error <1.2×10⁻¹⁰; their errors in dB
need not add. Thus it would also be wrong to discard all weak orders as
acoustically irrelevant. Source: `profile-transport-partition/summary.md`.

**The measured profile centres do not explain the mismatch (amendment 29).**
At the certified fine-stencil `QSLpw` r0 pair, the two flights' prior
centres differ by only 1.346 dB RMS on the 91 A4 orders, against a native
profile difference of 6.6864 dB. The local midpoint-centre prediction moves
the profiles by 0.357 dB RMS and leaves a 6.621 dB discrepancy. That is 98.1%
of the original squared discrepancy, and neither flight's face predicts a box
or multiplier crossing. The predeclared exact common-centre refit was
therefore not run. Within the amendment-24 groups, the 9 orders strong on
both flights go from 2.543 to 2.469 dB and the 71 weak on both from 7.432
to 7.362 dB. 25 of the 91 orders exceed three combined conditional sandwich
SEs, and they carry 83.0% of the squared mismatch. Their combined covariance
has rank 62 from only 32 blocks per flight, and the SEs condition on fixed nuisance, `φ` and
empirical centres. The count is not a joint p-value and claims no
unconditional accuracy. Source: `profile-prior-response/summary.{json,md}`.
In the same reducer's projected rows, the 15 of 91 orders with
`|Δpbar| ≥ 10 dB` carry 86.7% of the squared discrepancy. Ranking the
flights by fitted level separately at each of those orders, the louder
and quieter fits have median `pbar − μ_own` of +15.57 and +0.29 dB,
respectively, and median own-centre derivatives `S_kk` of 0.071 and
1.062 dB/dB. The large differences typically pair a fit pulled away
from its centre with one near and sensitive to its own centre, rather
than two widely separated prior centres; this exploratory local
estimator pattern does not show that the physical source switched off.

An exploratory external coverage check, not preregistered, uses
`results/static_rig/single_rotor/amplitude_jitter.json` (git blob
`cd2745ab3885a7c235c4bb0583c00fdd8d54e780`). 35 of the 91 A4 orders are odd,
have `k > 20`, and are weak
in their own order on both flights. Together they carry 81.5% of the squared
mismatch. DREGON has 20 independent motor/throttle records; take each
record's median `snr_db` over its good mics. Only 2 of the 35 orders reach
6 dB in at least half the records. 19 never reach 6 dB in any record, and
those alone carry 41.7% of the total squared mismatch. These are presence
screens for total line power on another rig, not measurements of
aerodynamic level. No bench profile is imposed at high orders.

### Recovery when every planted phase variance is interior

One new synthetic draw per primary case with `σ²_φ ≤ 2` throughout.
Fit the complete pipeline, including the draw's own 2,000-step `O0p`
pilot, from both starts. Errors below refer to the known source and
held-out oracle, **not agreement between restarts**. For the r0 parameter
errors, “visible” uses the original line-over-floor definition at truth.

| Case | Converged r0/r1 | Spectrum versus held-out truth, r0/r1 (dB RMS) | Visible per-rotor level error, r0 (median / max dB) | In-band floor error, r0 (median / max dB) | False phase caps at either start |
|---|---|---|---|---|---|
| D3SET hover | 2/2 | 0.605 / 0.605 | 1.29 / 4.61 | 0.13 / 0.49 | 1 (order 5) |
| MD2 | 2/2 | 0.359 / 0.359 | 1.33 / 13.22 | 0.85 / 3.45 | 1 (order 22) |
| FLY018 | 0/2 | 0.201 / 0.202 | 0.71 / 12.36 | 2.18 / 6.12 | 0 |

All six pass the amended *per-start* sense/agreement checks. That neither
guarantees stationarity nor eliminates false cap hits. On the FLY018 draw
the two predicted spectra agree within 0.0092 dB RMS, yet late floor
movement is 0.328 and 3.40 dB. The measured block and window dispersions
of every class on this draw were below one, so the rule legitimately set
all 13 weights to one; the real FLY018 weights do not describe this draw.
The results do not establish coverage from a single draw. Source:
`bounded-recovery/{d3hover,md2,nov18}/s0/{summary,receipt}.json`.
On the same synthetic FLY018 draw, the coupled matched metric
(amendment 19) also failed: both starts stopped at 2,000 iterations
(0/2 strict). Source: `bounded-recovery-matched/nov18/s0/summary.json`.

**The pilot-free procedure on the same draws (`QSLrelpw`).** Using the same
seed-0 truth files (identical SHA per case) and no pilot, r0/r1 are strict on
D3SET hover (2/2) and MD2 (2/2) but not on FLY018 (0/2, both 2,000
iterations). Held-out distances to truth are 0.6095/0.6095, 0.3584/0.3584
and 0.2024/0.2031 dB, close to the pilot-QSLpw values. The same false caps
reappear: order 5 on D3SET and order 22 on MD2, where the true variance is 2.
FLY018 has no false cap, but its late floor still moves 0.314 and 2.574 dB
although its two spectra agree within 0.0093 dB. The largest visible per-rotor
level error at r0 is 4.59, 13.05 and 12.92 dB. Without the pilot, the
convergence pattern and the false caps are unchanged and the errors similar.
One draw per case does not establish A3. Source:
`bounded-recovery-relative/{d3hover,md2,nov18}/s0/summary.json`.

**Noiseless matched control (amendment 30).** On GH200, replaying the same
three authenticated working draws, weights and diagonal scales with exact
expected training power gave a scaled data-gradient infinity norm at truth
of at most `7.74×10⁻¹⁴`. All six endpoints increased the data term relative
to truth. None hit a false variance cap, unlike the sampled fits on D3SET
hover and MD2.

| Case | Strict (r0 and truth start) | Held-out `D_fn` to working truth, r0 / truth start (dB) | Held-out `D_fn` between starts (dB) |
|---|---:|---:|---:|
| D3SET hover | 2/2 | 0.121 / 0.137 | 0.0345 |
| MD2 | 2/2 | 0.0849 / 0.0849 | 0.0000263 |
| FLY018 | 0/2; both at 2,000 iterations | 0.0577 / 0.0578 | 0.00249 |

Relative to truth, r0 raised the data term and lowered the prior term by
`+9.23/−27.29` nats on D3SET hover and `+28.25/−88.37` nats on MD2. Even
with exact training power, MD2 r0's largest visible per-rotor level error
was 10.69 dB. On FLY018 the floor still moved 0.297/0.273 dB in the late
window, with worst in-band floor errors of 9.74/9.22 dB from r0 and the
truth start, respectively. The FLY018 truth-start endpoint changed the
data/prior/total terms by `+10.136/−33.507/−23.371` nats; both FLY018
endpoints have a lower penalised objective than truth. Neither sampling
noise nor a mismatch in fixed nuisance is necessary for the floor
displacement or the numerical miss. The absent false caps do not separate
the effects of sampling and nuisance mismatch, which were removed together.
This is not A3, does not rule out caps elsewhere, and does not establish
that either unsettled endpoint is the exact MAP. Source:
`bounded-recovery-expected/{d3hover,md2,nov18}/s0/{summary,receipt}.json`
(job revision `5a8881f5`).

For FLY018 matched r0, the conditional prior change of −33.2854 nats
relative to truth comes mostly from the aerodynamic hierarchy (−16.96)
and phase variance (−13.53), not the floor's own `z` penalty (−2.02;
motor −0.76 and shaft −0.023 nats); that accounting does not identify
what caused the floor shift. The largest in-band floor shift is +9.736 dB
at the 607 Hz control, where the generating oracle's broadband floor is
just 0.0169% of summed expected power on the fit frames (bins assigned
to the nearest control in log frequency), not a 9.7 dB error in total sound.

## Conclusion

For the current physical-fit decision see [the joint AM/PM study](#current-decision-physical-fit-with-adam-2026-12-03).
The conclusions below describe the preceding convergence campaign and
retain its original criteria; they are not requirements for the Adam fit.

**Interim decision: numerical success on the measured recordings, no
production cutover.** Strict stationarity is reached only by the bounded,
profiled solves with dispersion-based level weights (`QSLpw`, `QSLrelpw`).
The original-coordinate optimizers do not reach it. Nor does the same
bounded solve with unit weights (`O1pw`).

- **Pilot-free single solve (`QSLrelpw`, strongest so far).** The class
  weights come once from normalised dispersions at the unfitted `O0p` start:
  one training forward and no pilot optimization. Both starts are strict and
  pass the amended per-start checks and both A2 margins on D3SET hover, MD2
  and FLY018. On FLY022, r0 is strict but fails V3 (+0.3819 dB against
  +0.30; V4 +0.2829 dB), so its r1 was not run. All four r0 endpoints
  have resolved positive free curvature and strong, correct active KKT
  signs. The November shaft-scale law passes at these exact pilot-free
  endpoints (1.652 combined sandwich SEs), but the visible profile differs
  by 6.6631 dB on 91 orders, so A4 fails. These are conditional local
  results, not global optimality, coverage or recovery.
- **Fitted pilot (`QSLpw`, bounded).** Four starts are strict on each
  primary recording: D3SET hover, MD2 (GH200 cohort) and FLY018. FLY022 has
  two strict starts. Across four starts the held-out spectra agree within
  0.0687, 0.0594 and 0.0000311 dB respectively. The 0.00002 dB agreement on
  D3SET held for its first pair only. FLY022 misses V3 by 0.012 dB. At the
  exactly matched November r0 curvature pair, the shaft-scale law passes
  (1.764 combined sandwich SEs), but the visible profile fails (6.69 dB),
  so A4 fails. That law comparison uses the fitted-pilot endpoints, not
  the independently matched pilot-free pair. The local midpoint
  prediction leaves 98.1% of the squared mismatch; no common-centre refit was
  warranted. Most of the mismatch sits on high odd orders that a bench check
  on another rig rarely detects.
- **What does not converge.** 0 of 286 ordinary-coordinate fit units are
  strict. `O1pw` stops at 2,000 iterations on all four recordings, and still
  does with 128 correction pairs on FLY018. The coupled matched metric failed
  on the synthetic FLY018 draw (0/2).
- **Real convergence is not recovery.** On one interior synthetic draw per
  case, both weightings converge on D3SET and MD2 but not on FLY018. Both
  falsely cap one phase variance on D3SET and on MD2. Both miss visible
  per-rotor levels by up to 4.6 dB on D3SET and 12.4–13.2 dB on MD2 and
  FLY018. Strict convergence on real recordings does not imply convergence on
  every synthetic draw, parameter recovery or cross-flight agreement.

Per-start A1c passes are not original A1: variances still sit at the
original cap. They are not A3 either: the twins are not finished. None of
this shows that cruise audio identified the held speed laws, the bench phase
widths or the November profile.

For the hypothesis audit, distinguish three tests: held-out sound against
real recordings, numerical stationarity at the same objective, and parameter
recovery or uncertainty against a known synthetic truth. A success on one
cannot substitute for either of the others. In particular, when the AM and
PM rates are equal, their variance exchange leaves the data term of any
mean-spectrum-only contrast unchanged **for every observed periodogram**.
Only an additional observable or external assumption can distinguish them.

The [idea tree](../../writing/reports/2026-12-03_generator-idea-tree/index.html)
is a dated walkthrough of the path from the original generator. The later
numbers here and the isolated `verdict/`, `conditioning/`, `profiled/` and
`twinsP/` result directories distinguish follow-on tests from that snapshot.
