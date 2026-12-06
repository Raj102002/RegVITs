# RegViT

Can a **frozen** Vision Transformer be made cheaper by giving each image only the compute it
needs — its own input resolution, its own number of register tokens, its own numerical
precision?

No. Not with anything in this repository, and I tried for a while. Everything here is the
record of that attempt: the code that ran it, the numbers it produced, and the measurements
that explain why the idea does not work in this setting. The negative result is the point,
and the three side findings underneath it are, I think, worth more than the thing I set out
to build.

Everything lives in one file, `regvit_pipeline.py`. That is deliberate — it runs on a Slurm
cluster where a package tree is a liability.

---

## The headline

Three adaptive mechanisms, all measured against a single **fixed** configuration at **matched
wall-clock time** on a test split used exactly once:

| Mechanism | DINOv2-S | DeiT-S |
|---|---|---|
| Router over a cheap preview | **−1.24 pp** | **−6.00 pp** |
| Registers added step by step | **−9.5 pp** | **−17.6 pp** |
| Resource choice from a completed first pass | fails its pre-set bar (13.9% of ceiling vs. 25%) | — |

All three lose. The oracle sits **7–8 pp above fixed**, so the headroom is real; nothing I
built reaches any of it.

What *did* meet my pre-registered efficiency target was embarrassingly boring: a **smaller
input plus a 73,728-parameter LoRA adapter — 72.96% at 0.572× the cost of a full-size pass**.
I invented none of that, and it beat everything I did invent.

### The three findings I did not expect

1. **Resources do not damage the same images.** After removing shared difficulty, per-image
   sensitivities correlate between **0.00 and 0.27**. Resolution vs. registers is **0.13**;
   registers vs. 8-bit is **exactly 0.00**. Two factors survive a permutation null. There is
   no single difficulty dial to threshold — which is *why* one-scalar routing cannot work.
2. **Register tokens on a frozen backbone buy nothing that an equal-parameter adapter
   doesn't buy more cheaply.** Same trained parameter count, no extra tokens, and the
   adapter wins by **0.70 pp (DINOv2-S)** and **2.26 pp (DeiT-S)**.
3. **A compression method's accuracy cost is not a property of that method alone.** 4-bit
   coding costs **1.56 pp** on its own and **3.11 pp** once tokens have been merged, on
   DINOv2-S. On DeiT-S the two are additive. Compression methods are benchmarked
   independently almost everywhere; at least sometimes that is wrong.

---

## Setup

**Backbones** (frozen, weights never updated, neither pre-trained with registers):

| | timm name | blocks | width | heads | params |
|---|---|---|---|---|---|
| DINOv2-S/14 | `vit_small_patch14_dinov2.lvd142m` | 12 | 384 | 6 | ~22M |
| DeiT-S/16 | `deit_small_patch16_224.fb_in1k` | 12 | 384 | 6 | ~22M |

One is self-supervised with no classifier, the other supervised. Anything that holds on both
is not an artefact of pre-training.

**What gets trained:** a bank of up to 8 register vectors plus a linear head. Using `k`
registers means using the **first `k` vectors of the one bank** — nested, so `k` is a dial at
inference time and not a separate model.

**Data** — ImageNet-1k (`ILSVRC/imagenet-1k`), disjoint and class-balanced, fixed seed,
cached as uint8 `(N, 3, 224, 224)`:

| split | n | what for |
|---|---|---|
| `reg_train` | 100,000 | bank + head |
| `monitor` | 5,000 | training curves |
| `calib` | 5,000 | temperature / thresholds |
| `rtrain` | 20,000 | router training |
| `rval` | 5,000 | router development |
| `test` | 20,000 | **used once, ever** |
| | **155,000** | |

**Cost is wall-clock, not FLOPs.** This matters more than it sounds. Measured on an A100 at
batch 64, as a fraction of a full 224 px pass:

| input | measured | what a quadratic model predicts |
|---|---|---|
| 224 px | 1.000 | 1.000 |
| 168 px | 0.572 | 0.563 |
| 140 px | 0.399 | 0.391 |
| **112 px** | **0.355** | **0.250** |

At 112 px a token-count model is wrong by 42%. Every "speedup" in this repository is a
stopwatch number.

---

## What I measured

**Do different resources hurt the same images?** Rank-transform each per-image sensitivity,
residualise on confidence, entropy, margin and their squares so that "both got harder
because the image is hard" is removed, then correlate. What survives is **0.00 – 0.27**.

**Is the need a property of the image, or of the run?** Split each image's augmentation
views into even and odd halves and correlate, Spearman–Brown corrected: **0.77 – 0.85**. So
register need is a real, stable property of the image. That is the encouraging half.

**What is the most any predictor could reach?** The square root of that reliability:
**0.88**. Measured against it:

| predictor | ρ |
|---|---|
| preview confidence alone | **−0.011** (i.e. nothing) |
| best fit over ~800 preview features | **0.112** |
| a **completed, adapted** forward pass (free in a cascade) | **0.123** |
| ceiling | **0.88** |

0.123 is **13.9%** of the ceiling, against a bar of 25% fixed before the run. That is the
pre-registered failure of the whole idea. I report the correlation and the ceiling separately
rather than as a ratio, because the gap bounds *what my predictors managed*, not what the
representation contains.

**4-bit coding** gives **3.96× memory** (measured; 3.959× predicted) and **+0.08 pp**
accuracy, which is free. It saves no time.

All of the arithmetic is written out below.

### Every formula used

**Preview scores** (what a router is allowed to read after the cheap pass). For logits
`z` and `p = softmax(z)`:

```
confidence   c = max_j p_j
entropy      H = -Σ_j p_j · log p_j
margin       m = z_(1) - z_(2)            (top-two LOGIT gap, not a probability gap)
```

**True-class margin**, the per-image quality used everywhere a "need" is measured:

```
M(x) = z_y - max_{j≠y} z_j
```

A resource's per-image sensitivity is the drop in `M` when that resource is taken away.

**Rank transform**, applied before every correlation, so nothing depends on the scale or
the tails:

```
rank01(v)_i = rank(v_i) / n
```

**Residualisation.** With `X = [1, c, H, m, c², H², m²]` as columns:

```
s_resid = s - X·(XᵀX)⁻¹·Xᵀ·s          (least squares, via lstsq)
```

**Partial Spearman** between two resources = Pearson correlation of their residualised
rank-transformed sensitivities. This is the **0.00 – 0.27** above.

**Split-half reliability, Spearman–Brown corrected.** Correlate even and odd augmentation
views, then undo the penalty for having used half the data:

```
ρ = 2·ρ½ / (1 + ρ½)                    → 0.77 – 0.85
```

**Attenuation ceiling.** No predictor of a noisy target can beat:

```
ceiling = √ρ_residual                   → 0.88
```

**The pre-registered observability test** (`obsgap`), fixed before the run:

```
PASS  ⟺  ρ_stage1 / ceiling ≥ 0.25
observed: 0.123 / 0.88 = 0.139        → FAIL
```

**Parallel analysis.** Eigenvalues of the residual sensitivity correlation matrix against a
permutation null built by shuffling each column independently:

```
observed [1.58, 1.03, 0.88, 0.82, 0.69]
null 95% [1.02, 1.01, 1.00, 1.00, 0.99]   → 2 factors survive
```

**Standardisation and ridge.** Features are z-scored, `(v − mean)/std`; the ridge penalty α
is chosen on a 20% held-out slice of the training rows, never on the evaluation rows.

**Bootstrap interval**, 2,000 resamples over images, percentile method:

```
CI = [ P_2.5(means), P_97.5(means) ],  means from v[resample] over B = 2000
```

**Paired bootstrap** resamples the per-image *differences* between two policies, so the
comparison keeps the pairing on the same images.

**McNemar**, on the discordant pairs `b` and `c` (one model right, the other wrong):

```
χ² = (|b - c| - 1)² / (b + c)         final comparison: p = 0.0003
```

**TurboQuant codec.** Per vector `v` of dimension `D`, keep the norm, rotate with a fixed
seeded orthogonal `Q`, quantise with the Lloyd–Max codebook for `N(0,1)` (coordinates scaled
by `√D` so they are approximately standard normal), rotate back:

```
v̂ = ‖v‖ · Qᵀ · LloydMax_b( √D · Q·v / ‖v‖ ) / √D
```

Optional residual stage (the 'prod' variant, unbiased for inner products):

```
r̂ = (√(π/2) / D) · ‖r‖ · Sᵀ · sign(S·r),   S a fixed Gaussian D×D
```

**Real 4-bit packing.** Two codes per byte, plus the fp16 norm:

```
bytes = D/2 + 2   against  2D  for fp16
ratio = 2D / (D/2 + 2) = 3.959×  at D = 384     → measured 3.96×
```

**LoRA fold**, applied before inference so the adapter costs nothing at test time:

```
W ← W + (α/r)·B·A ,   α = 1 held fixed
```

α = 1 fixed matters. The common `α = r` default makes the step size grow with the rank, so a
"rank effect" is really a learning-rate effect; that is exactly the error the earlier version
of this study made. With α pinned, the rank curve is flat: r=1, r=4 and r=8 differ by at most
0.03 pp, all pairwise McNemar p > 0.3.

**Nested register bank.** One bank `R ∈ ℝ^(8×384)`; using `k` registers means

```
R_k = R[:k]          so k is an inference-time dial, not a separate model
```

**Adapter parameter counts** (DINOv2-S, 12 blocks × 384 wide):

```
bias          3,072        scale-shift   9,216
bias (all)    4,608        LoRA          73,728 × r
```

**Cost and speedup**, always from a stopwatch:

```
fraction(side) = t(side) / t(224)        speedup = 1 / fraction
```

**Inside-the-model statistics** (`attnfig`), per image, over patch tokens with norms `n_i`
and class-token attention `a_i` across `P` patches:

```
outlier share    = |{ i : n_i > 3 · median(n) }| / P
norm ratio       = max(n) / median(n)                      (the `nratio` column)
concentration    = Σ of the largest 1% of a_i  /  Σ a_i
normalised entr. = -Σ â_i log â_i / log P,  â = a / Σa     (1.00 = uniform)
```

---

## Results in detail

### Registers help, then stop helping

At 112 px, a learned bank at `k=4` against the same model with the bank switched off:

| | DINOv2-S | DeiT-S |
|---|---|---|
| bank on − bank off | **+2.38 pp** [+2.06, +2.68] | **+10.03 pp** [+9.55, +10.49] |
| vs. norm-matched **random** registers | +14.89 pp | +8.00 pp |
| **at 224 px** | **+0.04 pp** | — |

The gain vanishing at full resolution was the first hint that registers here are compensating
for lost resolution rather than providing extra room to think.

Then the control that killed it:

| | DINOv2-S | DeiT-S |
|---|---|---|
| registers on a size-specific head | +1.41 [+1.10, +1.72] | +8.01 [+7.56, +8.45] |
| **equal-parameter adapter, no tokens** | **+2.40** [+2.00, +2.78] | — |
| **tokens − that adapter** | **−0.70** [−1.04, −0.34] | **−2.26** |

Same parameter budget, no extra tokens, better accuracy. The tokens are not doing anything
special.

### A placebo that beat the real thing

Select the register count per image on half the augmentation views and score on the other
half, and a **placebo bank of norm-matched random vectors beats the learned bank at every
input size** (+0.37, +2.35, +3.20 pp). The placebo is not better. Selecting on the same data
you score on rewards the noisier option, and the placebo is noisier. Any paper reporting
oracle-selected per-image gains without this control should be read carefully.

### Token merging bought no time at all

| | DINOv2-S, r=16, batch 64 |
|---|---|
| token-count proxy predicts | 0.66× |
| **measured, eager** | **2.50×** |
| measured, CUDA-graph replay | 1.04× |

The cause is specific and worth knowing: merging's proportional-attention mask disables the
fused SDPA kernel, so the "cheaper" model takes a slower code path.

### What finally worked

| input | adapter | params | top-1 | vs. same-size head | time |
|---|---|---|---|---|---|
| 168 | head only | 0 | 71.74 | — | 0.572 |
| 168 | bias | 3,072 | 71.80 | +0.06 | 0.572 |
| **168** | **LoRA r=1** | **73,728** | **72.96** | **+1.22** | **0.572** |
| 140 | LoRA r=1 | 73,728 | 71.38 | +2.30 | 0.399 |
| 112 | head only | 0 | 64.44 | — | 0.355 |
| 112 | LoRA r=1 | 73,728 | 68.23 | +3.79 | 0.355 |

**1.75× faster for +1.03 pp.** Note the row above it: a head-only model at 168 px reaches
71.98%, which is 0.01 pp short of the target with *zero* adapter parameters. And my cascade's
lead over that head is +0.39 pp [−0.02, +0.83] — not significant. The honest summary is that
a smaller input did the work and the adapter added a little.

---

## Running it

```bash
python regvit_pipeline.py selftest      # 2 min, tiny random model, no downloads. Run this first.
python regvit_pipeline.py prep --hf     # build all partitions (gated dataset: accept terms, set HF_TOKEN)
python regvit_pipeline.py slurm         # emit the job scripts
```

Then, roughly in order:

| command | GPU | what it does |
|---|---|---|
| `train` | yes | bank + head, `--mode main \| c1 \| c2 \| c3` |
| `eval` | yes | per-image results for every (size, k, precision) + preview features |
| `bench` | yes | measured ms/image, eager and CUDA-graph, batch 1 and 64, real int8 backend |
| `regmeasure` | yes | true-class margin under several augmented views, learned bank and placebo |
| `regneed` | no | reliability, ceiling, predictability, the split-repeat gate |
| `corr` | no | do size, registers and precision hurt the same images? |
| `route` | yes | train the router, compare policies at matched measured time |
| `gate` | no | the register gate and paired accuracy tables |
| `controls` | no | are registers more than resolution adaptation? (needs C4 / C4R / C5) |
| `tome` / `tomebench` / `tomereport` | yes | token merging as a fourth resource, and its timing |
| `t4cache` | yes | 4-bit packing of cached tokens, measured memory |
| `stage1feat` | yes | one completed pass of the cascade's first stage, keeping everything it saw |
| `obsgap` | no | the observability gap, PASS/FAIL against the pre-set bar |
| `attnfig` | small | attention and token-norm maps inside the frozen backbone, ± registers |
| `qualfig` | no | the qualitative figure: real evaluated images beside each claim |
| `plots` | no | every figure and table |
| `legacy` | — | the earlier study, embedded in full |

**Requirements:** Python 3.10+, PyTorch 2.1+ with CUDA, `timm`, numpy, scipy, matplotlib.
`torchao` only for the real int8 backend.

---

## Rules I held myself to

These are the reason I believe the negative result rather than suspecting I just implemented
it badly.

- **The test split was used exactly once per backbone.** `route --final` is not to be re-run.
  Every development decision was made on `rval`.
- **Every gate was written down before the run that decided it.** The 25%-of-ceiling bar, the
  register gate, the efficiency target. `obsgap` prints PASS/FAIL against the rule as fixed,
  not as reinterpreted afterwards.
- **Placebo and equal-parameter controls everywhere**, because both of them changed a
  conclusion here.
- **Time on a clock**, never a token-count proxy. See the 112 px row above.
- **Paired tests on the same images**: 2,000-resample paired bootstrap, and McNemar where
  two models are scored on the same images (the final comparison is p = 0.0003) rather than
  eyeballing two overlapping intervals.
- **Figures are rules, not selections.** Every panel `qualfig` draws is a deterministic rule
  over the whole partition, printed above the panel, so nothing in them was picked by eye.

## Status

Current version is **v14**. The GPU paths — CUDA-graph timing, large-batch benchmarks, the
control trainings — have all been run on A100s; earlier versions of this README said they
had not, which was true at the time and is no longer.

Not yet run: the final batch (`slurm --v13_only`) covering extra seeds for the 168 px LoRA
and the C4 head at 168 px. Two known rough edges: the selftest's cascade check is brittle
when toy timings come out non-monotone, and `obsgap`'s criterion (iii) is stricter in the
code than in its docstring.

## Paper

Write-up in `paper/` (TMLR format): *Different Images Need Different Resources, and We Could
Not Predict Which.*
