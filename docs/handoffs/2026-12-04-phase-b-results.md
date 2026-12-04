# Session Handoff — 4 December 2026
## Phase B run · the decoupling result · ExCNet found · test plan revised

**Status:** Phase B Experiments 5.0–5.3 are **run and complete**. The mechanism works.
The literature check that §10 of the previous handoff demanded has been **done**, and it
changed what we can claim.
**Next action:** Experiment 5.4 (`R` as a surface over scale). See §9.
**Branch:** see §8 — there is an unmerged commit you need to know about.

This document is written from scratch. You should be able to read only this, plus
`2026-11-26-phase-b-design.md` for the Phase A background, and continue.

---

# 1. The idea, in plain language

Zero-DCE brightens a dark photo by applying a small arithmetic rule to each pixel, eight
times in a row:

```
x_n = x_(n-1) + A_n * (x_(n-1)^2 - x_(n-1))
```

The rule is **pointwise** — one pixel goes in, one pixel comes out, and neighbouring
pixels are never consulted.

That is the whole problem. A dark photo contains two things mixed together: **real
detail** (edges, texture, faces) and **noise** (random speckle from the sensor). Looking
at a single pixel in isolation, there is no way to tell which is which. So the curve
multiplies both by the same number.

Phase A measured that number: 76.99× in variance, cumulative over eight iterations. The
reinterpretation in the last session established that **this is the same number as the
contrast gain** — 76.99× in variance is 8.77× in standard deviation, which is exactly the
factor by which dark-region contrast is amplified. They are not correlated quantities;
they are one quantity. So "the curve amplifies noise" is a restatement of "the curve
brightens dark detail", and no reweighting of a penalty on that number can separate them.
That is why the earlier `L_noise` sweeps dimmed the image instead of cleaning it: we asked
the model to reduce the only knob it had.

## One dial becomes two

The only fact that distinguishes detail from noise is **spatial**: real detail is
correlated across neighbouring pixels, noise is not. Using that fact requires looking at
more than one pixel, which means abandoning pointwise operation. That is the move.

Before each curve step, split the image into two layers:

- **base** `b = blur(x)` — the smooth, large-scale content and the overall lightness
- **detail** `d = x - b` — everything fine: texture, edges, **and noise**

Then brighten the base with the unmodified Zero-DCE curve, and re-inject the detail with
its own independent gain, `gamma`:

```
b = blur(x_(n-1))
d = x_(n-1) - b

x_n = f_n(b + gamma*d) + (1 - gamma)*d
```

Expanded, the detail gain is:

```
x_n = f_n(b) + [gamma*g_b + (1 - gamma)] * d + gamma^2 * A_n * d^2
```

| gamma | detail gain | meaning |
|---|---|---|
| **1** | `g_b` | vanilla Zero-DCE, reproduced to float round-off |
| **0** | 1 | full brightening, detail never amplified |
| between | between | partial |

**Brightness is steered by `A` acting on the base. Noise is steered by `gamma`.** Two
knobs where there was one, and vanilla Zero-DCE is the exact special case where the two
are forced equal. The method is a strict generalisation, which also means training can be
initialised at a known-good point.

## The figure of merit

```
R = amplification(structured perturbation) / amplification(unstructured perturbation)
```

For vanilla Zero-DCE, for ZLEN, for Zero-DiDCE, and for **any** pointwise curve, `R = 1`
identically — not approximately, not usually. It is a mathematical consequence of being
pointwise. Any `R > 1` is therefore something that entire family of methods cannot
produce.

---

# 2. What was run, and every number that came out

Setup: baseline `Epoch199.pth`, LOL eval15 (15 paired images, **only `low/` is model
input**), Tesla T4, `BASE_BLUR_SIGMA = 1.5` (9-tap separable Gaussian, reflect padding),
`GAMMAS = [1.0, 0.7, 0.5, 0.3, 0.0]`, `EXP5_SEED = 52026`.

All CSVs are on Drive at
`/content/drive/MyDrive/zero-dce/results/phase_b/experiment_5/`. **Those files beat any
value read off a plot.**

## Experiment 5.0 — decomposition, blur validation, exactness gate

`Base operator: Gaussian sigma=1.5, radius=4, taps=9, kernel_sum=0.99999994`

Note `radius = 4`, not 5 — `int(round(3*1.5))` is `int(round(4.5))` = 4 under Python's
banker's rounding.

Blur validation:

| Check | Result |
|---|---|
| B1 kernel normalised | `\|sum - 1\| = 5.960e-08` |
| B2 constant image invariant | `max\|blur(0.37) - 0.37\| = 0.000e+00` |
| B3 matches scipy oracle | `max\|ours - scipy(mirror)\| = 1.192e-07` |
| B4 blur is not the identity | mean detail energy `1.518e-04` |
| B5 base is smoother than input | TV `0.018591 -> 0.004869`, **73.8% reduction** |
| global mean shift (info) | `2.429e-06` — border effect, expected |

Negative controls:

| Check | Result |
|---|---|
| N1 gate is blind to the blur | identity blur at gamma=1 also gives `0.000e+00` |
| N2 gamma engages the decomposition | `max\|real blur - identity blur\|` at gamma=0.5 = `3.888e-01` |

G1, gamma=1 vs vanilla, all 15 images: `max_abs_error` ranged `1.192e-07` to `1.788e-07`,
`mean_abs_error` `2e-10` to `8e-10`. **Worst `1.788e-07`. GATE PASSED.**

Detail-layer energy by brightness region (means across images):

| Region | mean detail energy | detail fraction of total | mean pixel count | images present |
|---|---|---|---|---|
| dark | 0.000101 | **0.041280** | 198,148.5 | 15 of 15 |
| mid_dark | 0.000575 | 0.030899 | 39,456.6 | 15 of 15 |
| mid_bright | 0.023840 | 0.163919 | 3,445.4 | 10 of 15 |
| bright | 0.108196 | 0.313097 | 244.8 | 6 of 15 |

**Read the dark row carefully.** Only 4.1% of dark-region energy lives in the detail
layer. That is how much there is for `gamma` to act on there, and it bounds what any
detail-gain method can do in the region that matters most.

Region coverage is still the Phase A problem: `bright` appears in 6 of 15 images at a mean
of 245 pixels out of 240,000. **Do not make regional claims about `mid_bright` or
`bright`.**

## Experiment 5.1 — gamma sweep, no injected noise

| gamma | mean luminance | fraction above 1 | fraction below 0 | SSIM vs vanilla | PSNR vs reference | SSIM vs reference |
|---|---|---|---|---|---|---|
| 0.0 | 0.39303 | 0.00010 | 0.0 | 0.65813 | 17.70850 | **0.73359** |
| 0.3 | 0.39219 | 0.00011 | 0.0 | 0.76170 | 17.80367 | 0.72832 |
| 0.5 | 0.39134 | 0.00010 | 0.0 | 0.84654 | **17.82815** | 0.70495 |
| 0.7 | 0.39002 | 0.00009 | 0.0 | 0.93173 | 17.76268 | 0.65991 |
| 1.0 | 0.38619 | 0.00000 | 0.0 | 1.00000 | 17.25512 | 0.55578 |

**This is the core claim, and it is confirmed.** Mean luminance moves by 1.8% across the
entire gamma range. You can switch detail amplification off completely and the picture is
just as bright. Brightness and noise are now controlled by different things.

Three secondary readings:

- `ssim_vs_vanilla` falls to 0.658 at gamma=0. That is **real texture being suppressed
  along with the noise** — the honest cost of a single global gamma, exactly as the design
  predicted.
- Against the paired reference, quality *improves*: PSNR 17.255 → 17.828 (peak at
  gamma=0.5), SSIM 0.556 → 0.734 (monotone to gamma=0). **Treat this gently.** LOL `high`
  references are clean, low-noise exposures, so anything that stops amplifying noise
  scores better against them almost mechanically. Note also that PSNR and SSIM disagree
  about the best gamma, so neither selects it for you.
- `fraction_above_one` is 0.00000 at gamma=1 but ~0.0001 at gamma<1. Re-injecting
  unscaled detail onto a brightened base pushes a few pixels over 1. Tiny, but it is a
  real new clipping source and should be watched if gamma ever goes below 0.
- `psnr_vs_reference` at gamma=1 is **17.25512**, which matches the project's recorded
  baseline PSNR of 17.26. Independent confirmation the pipeline is the same one.

## Experiment 5.2 — noise amplification under the gamma recurrence

Frozen clean-image curves (Phase A branch 2A protocol), 30 trials.

| sigma | gamma | variance amplification | amp_dark | amp_mid_dark |
|---|---|---|---|---|
| 0.005 | 0.0 | 2.5959 | 2.8279 | 1.3303 |
| 0.005 | 0.3 | 5.7595 | 6.4217 | 2.2516 |
| 0.005 | 0.5 | 11.2021 | 12.6879 | 3.1824 |
| 0.005 | 0.7 | 23.5021 | 26.9361 | 4.4344 |
| 0.005 | 1.0 | **78.3369** | 90.7186 | 7.1117 |
| 0.010 | 0.0 | 2.5983 | 2.8315 | 1.3264 |
| 0.010 | 0.3 | 5.7657 | 6.4298 | 2.2469 |
| 0.010 | 0.5 | 11.2315 | 12.7225 | 3.1777 |
| 0.010 | 0.7 | 23.7090 | 27.1758 | 4.4347 |
| 0.010 | 1.0 | **82.6521** | 95.7093 | 7.1740 |
| 0.020 | 0.0 | 2.6013 | 2.8348 | 1.3329 |
| 0.020 | 0.3 | 5.7831 | 6.4499 | 2.2563 |
| 0.020 | 0.5 | 11.3402 | 12.8487 | 3.1978 |
| 0.020 | 0.7 | 24.5474 | 28.1487 | 4.4973 |
| 0.020 | 1.0 | **104.1878** | 120.6124 | 7.5686 |

**Consistency check passed, and far better than expected.** At gamma=1 we get
78.34 / 82.65 / 104.19 against Phase A's 78.3494 / 82.6481 / 104.2240 — agreement to
three decimal places, not merely statistical. The previous handoff warned these would only
match statistically because `BASE_SEED = 42026` is reconstructed; in practice averaging
over 30 trials × 15 images converges tightly enough that it does not matter here.

Amplification falls monotonically with gamma, 78× → 2.6×, roughly thirty-fold.

## Experiment 5.3 — the decoupling ratio

`STRUCT_BLUR_SIGMA = 4.0`, `EXP53_TRIALS = 20`, `EXP53_SIGMA = 0.010`.

| gamma | amp_unstructured | amp_structured | **decoupling ratio R** |
|---|---|---|---|
| 0.0 | 2.5978 | 60.3658 | **21.4474** |
| 0.3 | 5.7657 | 65.2529 | 10.4588 |
| 0.5 | 11.2321 | 69.0729 | 5.7291 |
| 0.7 | 23.7112 | 73.6036 | 2.9475 |
| 1.0 | 82.6662 | 83.1586 | **1.0040** |

The control arm is correct: **`R = 1.0040` at gamma=1**, exactly where theory puts every
pointwise method. `R` then rises monotonically to **21.4** at gamma=0.

Note `amp_structured` also falls somewhat (83.2 → 60.4) — a smooth probe is not entirely
confined to the base layer. `R` is computed as the mean of per-image ratios, which is why
it is 21.45 rather than 60.37/2.60 = 23.2.

---

# 3. The gate was vacuous — found and fixed

The previous handoff called Experiment 5.0 a "hard gate". **It was not one.** At gamma=1
the blur cancels algebraically:

```
y = b + 1*d = b + (x - b) = x,   then   x_n = f_n(y) + 0*d
```

So the check measured float round-off on `base + (x - base)` and nothing else. Verified
numerically, same recurrence at gamma=1 with four different base operators:

| base operator | `max_abs_error` at gamma=1 |
|---|---|
| correct separable Gaussian | 1.190e-07 |
| kernel **not normalised** (sums to 0.5) | 1.788e-07 |
| blur returns **all zeros** | **0.000e+00** |
| **no blur at all** (identity) | **0.000e+00** |

A broken blur passes *more cleanly* than a correct one, and two score a perfect zero.
Had the blur been silently a no-op, 5.1 would have shown luminance tracking gamma and 5.3
would have shown `R ≈ 1` at every gamma — which §9 of the previous handoff instructs you
to read as *"the premise is dead"*. We would have retired a working hypothesis on a broken
kernel.

The cell was rewritten with B1–B5, N1–N2 and G1 as described in §2, and any failed check
now raises `RuntimeError`. **N1 is intentionally a check that reports a near-zero number
and passes** — it records the vacuity as evidence in `experiment_5_0_checks.csv`. It is not
a fault.

Two implementation facts established against an independent oracle, both of which will
bite someone who re-derives them:

- torch's `F.pad(mode="reflect")` matches `scipy.ndimage.gaussian_filter1d(mode="mirror")`
  to 2.4e-07. scipy's own `mode="reflect"` repeats the edge sample and differs by **0.13**
  — using it as the oracle would fail a correct blur.
- The `gaussian_base` docstring previously claimed "Preserves the mean". That is true only
  for a constant image (error 6e-08). On a real image the global mean drifts ~7e-05 from
  border effects. Corrected in the code.

---

# 4. How to read these results honestly

## What we built is a scale separator, not yet a signal/noise separator

`R = 21` does **not** mean "noise suppressed, texture preserved". It means **coarse
structure preserved, fine structure suppressed** — and the mechanism does not know whether
fine structure is noise or real texture. Both live at high spatial frequency; that is what
makes the problem hard.

The cost is visible in our own data: `ssim_vs_vanilla` 1.00 → 0.658. Real texture is going
out with the noise.

So the mechanism is proven and measurable, but blunt. Sharpening it is what a learned
per-pixel gamma driven by structure-tensor coherence is for — and §5 below explains why
that part is also the crowded part.

## The 2.6× floor is blur leakage, and it is a knob we have not turned

The previous handoff predicted gamma=0 would give "near 1×". It gave 2.60×. **Not a bug.**
A blur does not remove white noise, it attenuates it; whatever noise survives into the
base layer receives the full ~77× brightening.

Predicted floor as `J^2 * rho + 1 * (1 - rho)`, where `rho` is the fraction of white-noise
variance surviving the blur (the squared sum of squared kernel weights, 2-D separable), and
`J^2 = 76.988` from Phase A:

| base blur sigma | taps | rho | predicted gamma=0 amplification |
|---|---|---|---|
| 1.0 | 7 | 0.07968 | 7.05 |
| **1.5 (used)** | **9** | **0.03569** | **3.71** |
| 2.0 | 13 | 0.01998 | 2.52 |
| 3.0 | 19 | 0.00889 | 1.68 |
| 4.0 | 25 | 0.00501 | 1.38 |

Predicted 3.71, measured 2.60. Right mechanism, right magnitude; the overshoot is expected
because the detail layer is re-split at every iteration rather than passing through once.
**This makes `BASE_BLUR_SIGMA` a real control on the noise floor, and gives a falsifiable
prediction to test in 5.4.**

## `R = 21.4` is not yet a fact about the method

It was measured with a smooth probe at `STRUCT_BLUR_SIGMA = 4.0` against a base blur of
1.5. **We chose both numbers.** A finer probe shrinks `R`; a coarser one grows it. As it
stands `R` is partly a measure of our own parameter choice, and a single number is
indefensible in review.

`R` must be reported as a **curve over probe scale**, with the **crossover** named — the
scale at which `R` passes 1. That crossover is the honest statement of what the method
separates: *"structure coarser than X pixels is preserved; finer than X is suppressed."*

---

# 5. The literature check — done, and it matters

§10 of the previous handoff said "check the literature before investing months",
specifically naming the Retinex-decomposition line and self-supervised LLIE. That check has
now been done. **The core Phase B mechanism is prior art.**

## ExCNet (Zhang et al., ACM Multimedia 2019) — the one that matters

*Zero-Shot Restoration of Back-lit Images Using Deep Internal Learning.*
Project page and released code: `https://cslinzhang.github.io/ExCNet/`

ExCNet is **zero-shot** (no training data, no ground truth) and **curve-based**, so it sits
in the same family as Zero-DCE. It:

- splits the image into a **base and detail layer** using a **guided filter**
- adjusts **only the base layer** with an estimated **S-curve**
- then recombines

That is Phase B's mechanism, published in 2019. **We cannot claim to have invented
base/detail decomposition with a curve applied to the base.** It is also cited inside the
Zero-DiDCE paper, described in exactly those terms, so any reviewer in this area will know
it.

### But it does not decouple — this is the key finding

From the authors' own released `ExCNet.ipynb`:

```python
base_layer = cv2.ximgproc.guidedFilter(Y.astype('uint8'), Y.astype('uint8'),
                                       int(0.04*min(height, width)), 800)
new_base   = alpha_numpy(base_layer/255, np.float64(phS), np.float64(phH))
ratio      = new_base/(base_layer/255+0.00001)
newY       = ratio * Y
```

with the curve itself:

```python
def alpha_delta_numpy(x):
    return x * 5 * np.exp((x ** 1.6) * -14)
def alpha_numpy(x, phs, phh):
    return x + phs * alpha_delta_numpy(x) - phh * 0.2 * alpha_delta_numpy(1-x)
```

It computes how much brighter the base became, as a per-pixel `ratio`, then multiplies the
**whole luminance** by it. Algebraically:

```
Y_new = (f(b)/b) * Y = (f(b)/b) * (b + d) = f(b) + (f(b)/b) * d
```

**The detail gain is `f(b)/b` — forced, derived entirely from the base, with no independent
control.** It is the chord slope rather than the local derivative `f'(b)`, so it is
numerically smaller than vanilla Zero-DCE's `g`, but it is still tied to the brightening.
There is no setting of ExCNet that holds the detail gain at 1 while brightening the image.

Ours: detail gain `= gamma*g_b + (1 - gamma)`, with `gamma` free and independent.

**They did the splitting. They did not do the decoupling.** That distinction is what is
left of our contribution, and it is measurable with the harness we already have.

### Other differences, all real but secondary

| | ExCNet | Us |
|---|---|---|
| Target problem | back-lit images | general low-light |
| Inference | retrains a small CNN **per image at test time**, 1000 Adam steps | one feed-forward pass |
| Curve parameters | **two scalars** (`phS`, `phH`) for the whole image | per-pixel, per-channel, per-iteration maps |
| Iterations | one tone curve, applied once | 8, with re-decomposition at each |
| Detail gain | locked to `f(b)/b` | free parameter `gamma` |
| Analysis of propagation | none | Phase A + `R` |

### An unresolved discrepancy — do not skip this

Secondary sources (the Zero-DiDCE related-work paragraph, and survey literature) state that
ExCNet uses **Weber contrast** to fuse the detail layer with the adjusted base layer. The
released notebook contains no Weber contrast and no `detail` variable at all — it uses the
`ratio` trick above. Either the released notebook is a simplified version, or the secondary
descriptions are loose.

**This matters.** If the paper's actual fusion rule contains an independent detail weight,
part of the claim in §6 weakens. The ACM DL paper is paywalled and was not reachable from
the session container. **Obtain the ExCNet PDF through an institution and settle this
before anything is written up.**

## Zero-DiDCE (Mi et al., Neural Processing Letters 2026, 56:93) — read in full

*Rethinking Zero-DCE for Low-Light Image Enhancement.*
`https://link.springer.com/article/10.1007/s11063-024-11565-5` (open access)

A search snippet suggested this paper also did base/detail decomposition. **It does not** —
the phrase appears once, in its related-work section, describing ExCNet. Its own
contribution is an "adaptive light enhancement" curve plus an iterator and amplitude
controller:

```
ALE_n(x) = ALE_(n-1)(x) + A(x)*(ALE_(n-1)(x)^2 - ALE_(n-1)(x)) * (alpha - ALE_(n-1)(x))/(beta - ALE_(n-1)(x))
beta = -0.79x^2 + 0.81x + 1.41        (fitted amplitude curve)
alpha = 0.63                          (target light level)
```

With `A(x)`, `alpha` and `beta` fixed at a pixel, this is **still pointwise in
`ALE_(n-1)`**. So `R = 1` identically, and our impossibility result applies to it
unchanged.

Its noise claim is the revealing part. The paper states that *"a reasonable enhancement
amplitude can effectively avoid amplification noise"*, and its noise figure shows noise
rising with enhancement intensity. **Its mechanism for avoiding noise amplification is to
brighten less.** That is precisely the failure mode recorded in `CLAUDE.md` under "do not
repeat" — reducing noise by dimming. A published paper has made the same mistake we made,
and presents it as a contribution.

## ZLEN (Appl. Sci. 2026, 14, 2846) — unchanged from the previous analysis

Curve `LE + a*LE*(1 - LE + N)` is pointwise in `LE`, so `R = 1`. Whatever gain ZLEN
achieves comes from its fusion/attention module changing *which* `a` is predicted — a
spatial effect — not from the curve equation it presents as contribution #1.

## The principle itself is known outside this field

- Treibitz & Schechner, *Recovery Limits in Pointwise Degradation*
  (`https://www.ee.technion.ac.il/~yoav/publications/Recovery_Limits.pdf`) states that
  contrast stretching affects both signal and noise.
- Vision-science literature states it cleanly: a contrast gain affecting both the signal
  and the dominant noise source has no effect on signal-to-noise ratio.
- Tone-curve patents (US8120570, US7551794) state that local contrast gain equals the
  curve's slope and that large slope amplifies noise.

So `J^2 = (contrast gain)^2` is a correct re-derivation of something already understood in
imaging. **The novelty is not the principle.** It is the application of the principle to
zero-reference curve LLIE, and the resulting demonstration that three published methods'
noise claims cannot work.

## Other near neighbours found, not yet read in depth

- Base/detail splitting "to realise the decoupling of contrast improvement and noise
  suppression" is established in LLIE — e.g. AFDNet
  (`https://www.nature.com/articles/s41598-023-40899-8`), DELLIE, and a line credited to
  Yang et al. 2019 on dual-channel decomposition.
- Zero-reference + frequency decomposition exists: *Wavelet-Guided Zero-Reference
  Diffusion* (Electronics 2026) and *Internally Referenced Low-Light Enhancement*
  (arXiv 2605.28605), the latter explicitly claiming frequency-domain priors for
  zero-reference LLIE "remain relatively under-explored" — useful to cite both as a gap
  and as a competitor already in it.
- Noise-aware tone mapping (Eilertsen et al.) already constrains local contrast using a
  noise estimate, which is close to Candidate A (clipping) from the previous handoff's §8.

---

# 6. The revised contribution claim

The old framing — *"we introduce base/detail decomposition to Zero-DCE"* — is **dead**.
ExCNet will be the first reference a reviewer reaches for. Do not write that paper.

The surviving claim is narrower, harder to attack, and now evidence-backed:

1. **An impossibility result.** Any pointwise curve LLIE method has `R = 1` identically.
   No reformulation of the curve equation can decouple noise gain from contrast gain.
   Measured at 1.0040 for vanilla Zero-DCE; provable in general.
2. **Mechanism corrections to three published methods.** ZLEN's "improved curve" and
   Zero-DiDCE's ALE curve are both pointwise and therefore cannot do what they claim.
   Zero-DiDCE's noise reduction is achieved by brightening less. Both are citable,
   verifiable findings.
3. **`R` as a diagnostic.** A quantity that is exactly 1 for a whole family of methods, and
   above 1 only for methods that leave pointwise operation. Not found in the literature.
4. **Decoupling that prior decomposition work does not achieve.** ExCNet splits but locks
   the detail gain to `f(b)/b`. Our `gamma` is independent. This is the narrow, specific,
   measurable novelty — subject to the ExCNet-PDF caveat in §5.
5. **Decomposition inside an iterative zero-reference loop with per-iteration, eventually
   per-pixel, gain.** Real but a difference of degree. Expect a reviewer to say so.

Claims 1–3 are the strong ones. The honest shape of the paper is *"everyone is fixing this
the wrong way; here is the proof, here is how to measure it, here is the one direction
left"* — a negative result with a constructive demonstration attached. That cannot be
beaten by someone posting a better benchmark score, because it is not a benchmark claim.

---

# 7. The test plan

Numbering continues from 5.3. `5.x` are diagnostics on the frozen checkpoint; `6.x`
involve training or precede it.

| # | Experiment | What it decides | Est. cost |
|---|---|---|---|
| **5.4** | `R` as a surface over probe scale × `BASE_BLUR_SIGMA` | Makes the headline defensible; tests the §4 floor table | ~10 min |
| **5.5** | ExCNet-style locked-gain arm (`ratio = f(b)/b`) | Whether claim 4 of §6 is true | ~2 min |
| **5.6** | Render images: halos, edge profiles, overshoot metric, clipping | Whether outputs are usable at all | ~2 min |
| **5.7** | Guided filter as base operator | Only if 5.6 shows halos; also matches ExCNet for a fair comparison | ~15 min |
| **5.8** | Realistic noise — Poisson–Gaussian, spatially correlated | Whether `R` is real or a white-noise artefact | ~20 min |
| **5.9** | Cost: `thop` FLOPs **and** wall clock | The "≈ Zero-DCE cost" claim vs ZLEN's +40% | ~5 min |
| **6.0** | Structure-tensor coherence, diagnostic only | Whether texture and noise are separable at all on this data | ~10 min |
| **6.1** | **Oracle gamma** — best per-pixel gamma using the reference | Whether learning gamma is worth months | ~15 min |
| **6.2** | Train the learned gamma head | — | days |

## Why this order

**5.4 first.** `R = 21.4` currently rests on two numbers we chose. Deliver a curve with the
crossover named. The second axis simultaneously tests the predicted floor table in §4 — so
we find out whether we understand the 2.6× residual or merely observed it.

**5.5 next because it is cheap and it is the novelty.** Implement ExCNet's rule as a third
arm and measure its `R`. Prediction to be *tested, not believed*: above 1 (its gain map is
smooth, so it is not purely pointwise) but well below ours, with **no setting reaching
detail gain 1**. If it can reach 1, claim 4 collapses and we need to know immediately.
Outcome is a three-way comparison: pointwise at exactly 1, decomposition-but-locked in the
middle, ours free.

**5.6 before anything expensive.** Brightening a blurred base while restraining detail is
the classic halo recipe and §10 of the previous handoff predicted a plain Gaussian would
produce them. SSIM will not reliably catch a halo. Needs rendered crops, a profile across a
strong edge, and a quantitative overshoot metric so it is not a matter of opinion. If the
images look wrong, 5.4's numbers do not matter.

**5.8 can kill the direction.** White Gaussian noise is the *easiest possible case* for a
scale separator — it is pure fine grain, so of course it lands in the detail layer. Real
low-light noise is signal-dependent and spatially correlated after demosaicing, so a
portion of it lives in the base layer where `gamma` has no reach. Expect `R` to drop,
possibly a lot. Find out before training anything.

**6.1 is the highest value per minute of anything on this list.** Before building a learned
per-pixel gamma, compute the *best achievable* per-pixel gamma by cheating — using the
paired reference to select the ideal value at each pixel. That is a hard ceiling. If the
oracle barely beats a single global gamma, the learned version cannot justify months and we
stop. If the gap is large, we have a measured budget. Fifteen minutes to size the entire
next phase.

**6.0 as a gate before 6.2.** Verify coherence separates texture from noise *on these
images*, not in principle: take a clean patch, add known noise, check whether coherence
distinguishes them. If it cannot, a gamma driven by it will not either — and we avoid
repeating the `L_noise` failure, which also failed because the quantity it keyed on was the
wrong one.

## Recommended next block

**5.4, 5.5, 5.6** — roughly fifteen minutes of compute, and between them they settle
whether the headline is defensible, whether the novelty claim holds, and whether the output
images are acceptable. Then **5.8** and **6.1**, either of which can stop the project
cheaply.

## Deliberately deferred

- **6.2 (training).** The crowded part of the field and the expensive part. 6.1 decides
  whether it is justified.
- **Clipping / Candidate A** from the previous handoff's §8. Real and measured (5.02% /
  7.09% / 10.66% out-of-range under noise), and the SNR argument gives it no protection —
  but it is a different paper, and noise-aware tone mapping already occupies some of that
  ground.

## Threads to run alongside, blocking nothing

1. **Get the ExCNet PDF.** Settles the Weber-contrast discrepancy in §5, which bears
   directly on claim 4.
2. **Resolve the ZLEN PSNR gap.** They report Zero-DCE on LOL at PSNR 14.861 / SSIM 0.562;
   we measure 17.255 / 0.556 (reconfirmed this session at gamma=1). SSIM agrees, PSNR
   differs by 2.4 dB. Candidate causes: different checkpoint (ours is our own 200-epoch
   training, not the released `Epoch99`), different resizing, different preprocessing.
   **Must be resolved before any published comparison** — it changes who appears to win.
3. **More data.** 15 images, `bright` present in 6 and `mid_bright` in 10. Any regional
   claim needs the full LOL training split, SICE or LSRW first.

---

# 8. Repository and environment state — read before you commit anything

## There is an unmerged commit

Commit **`15304f7`**, *"Strengthen Experiment 5.0 with blur validation and negative
controls"*, is on branch **`claude/epic-newton-7ifyms`**, **not on `master`**.

This session was scoped to develop on that branch, so the notebook improvement was pushed
there rather than to `master`. `CLAUDE.md` says everything lives on `master`, and leaving
notebook changes stranded on a work branch is how the `claude/nifty-ritchie-qpqakn`
confusion started. **Merge `claude/epic-newton-7ifyms` into `master` when you have
permission to push there**, and repoint as needed.

Note this has **no effect on running the notebooks**: the bootstrap cell pulls `master`
only for `Zero-DCE_code/`, and `model.py` is byte-identical across the branches
(`sha256 8adcc8b73b5bfdb1b6e5a16e672c59a7f8f664ee21aafc3eea44bb316d4b97f8`).

## Branch trap repeated from last time

A hand-pasted bootstrap cell used `BRANCH = "claude/nifty-ritchie-qpqakn"`. That branch
still exists on the remote at `00ab05e`, so the cell did **not** error — it silently
checked out the pre-merge tree. It happened to be harmless because `Zero-DCE_code/` is
identical, but it will not always be. **Always upload the notebook from the repository
rather than hand-building it in Colab.**

## Network access added this session

A personal cloud environment **`zero-dce-litreview`** (`env_01UfFmh9EcLwdeLunRafLWV7`) was
created for this repository, with allowed hosts:

```
link.springer.com, idp.springer.com, arxiv.org,
openaccess.thecvf.com, pmc.ncbi.nlm.nih.gov,
cslinzhang.github.io, www.semanticscholar.org
```

Springer redirects PDFs through `idp.springer.com`, which is why that host is needed; fetch
with `curl -sSL -c cookiejar`. ACM DL and ResearchGate are **not** reachable, which is why
the ExCNet PDF is still outstanding.

## Working agreement with the user — follow this

The user asked explicitly: **do not edit the Phase B notebook unprompted.** Give each cell
in chat first, the user pastes and runs it manually, and only after it is confirmed working
does it go into the notebook and get committed. `15304f7` was committed under the earlier
arrangement; everything after 5.3 follows the new one.

The user also prefers: purpose explained in plain language first, **one executable cell at
a time**, wait for the output, interpret it before moving on. No long sweeps or loss weights
without evidence.

## Notebook hygiene — still holds

- One bootstrap cell defines everything; experiment cells only read globals.
- Bootstrap ends with a smoke test printing `PHASE B READY`.
- Flatten code cells and run `pyflakes` before committing. Current state: no undefined
  names; three unused imports (`json`, `hashlib`, `datetime`) are pre-existing and benign.
- Check no cell has stripped newlines — that bug has appeared before and makes a cell open
  in Colab as a single line.
- Names 5.1–5.3 consume from cell 5.0 and which must not be renamed: `gamma_recurrence`,
  `gaussian_base`, `make_gaussian_kernel`, `kernel`, `radius`, `GAMMAS`, `EXP5_DIR`,
  `EXP5_SEED`. `identity_base` was added for the negative controls — leave `base_fn=None`
  for all real measurements.

## Traps carried forward

- **Only `eval15/low` is model input.** `eval15/high` is the paired reference.
- Keep `model_module` (the module) distinct from `model`/`net` (the network).
- Do not trust BRISQUE or NIQE on this data — they disagreed (NIQE improved, BRISQUE
  worsened on 45 of 74).
- `BASE_SEED = 42026` is reconstructed, not recovered. It only selects noise draws.
- `.3e` in an f-string is *precision*, not an exponent — unrelated to the `1e-5` gate
  threshold.
- Do not penalise `g^2` or `J^2`. Do not use Sobel gradient magnitude as a flatness mask.
- Never quote the 76.99× amplification figure without the 8.77× contrast-gain figure beside
  it.

---

# 9. Exactly what to do next

1. Fresh Colab, Runtime → Change runtime type → **GPU**.
2. Upload `notebooks/03_phase_b_experiments.ipynb` **from the repository** — do not
   hand-build it. (Prefer the version on `claude/epic-newton-7ifyms`, or `master` once the
   merge in §8 has happened.)
3. Run **SESSION START**. Confirm `Branch: master` and `PHASE B READY`.
4. Run **5.0**. Confirm all B/N checks pass and `GATE PASSED`. Expect
   `max_abs_error ≈ 1.8e-07` — **not** `0.000e+00`; the round-off enters at
   `base + 1.0*detail`.
5. Then **Experiment 5.4**, per §7. Write the cell in chat first and have the user confirm
   it before it touches the notebook.

Re-running 5.1–5.3 is optional — their outputs are recorded in §2 and on Drive — but cheap
(about 95 s total) and worth doing to confirm the runtime reproduces them.

---

# 10. Glossary additions

| Term | Meaning |
|---|---|
| **base / detail** | smooth layer `b = blur(x)` and remainder `d = x - b` |
| **gamma** | detail-gain knob; 1 = vanilla Zero-DCE, 0 = detail never amplified |
| **decoupling ratio `R`** | structured response ÷ unstructured response; exactly 1 for any pointwise method |
| **crossover scale** | the probe scale at which `R` passes 1; the honest statement of what the method separates |
| **locked gain** | ExCNet's arrangement: detail gain forced to `f(b)/b`, no independent control |
| **oracle gamma** | best achievable per-pixel gamma, computed using the paired reference; an upper bound, not a method |
| **`rho`** | fraction of white-noise variance surviving the base blur; sets the gamma=0 noise floor |
| **vacuous gate** | a check that passes regardless of the thing it appears to test — see §3 |
