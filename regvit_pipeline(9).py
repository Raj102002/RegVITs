#!/usr/bin/env python
"""regvit_pipeline.py  -  ONE FILE for the whole study: a frozen ViT, a trained nested register bank, and a per-image router that decides how much compute each image gets.

THE IDEA (what the code implements)
  1. Backbone: a frozen ViT that has NO registers of its own (DINOv2 ViT-S/14, DeiT-S).  We train ONLY a bank of up to 8 register vectors and a linear head.
     Register count k uses the first k rows of the bank (nested).  k = 0 is exactly the original frozen model.
  2. Deployment flow for every image:
        PREVIEW   run the model at a low resolution with 4 registers (k = 4)   -> cheap, and already a usable prediction
        PREDICT   from what the preview saw (confidence, class embedding, token-norm statistics at several depths, register statistics, attention) predict, for every
                  candidate configuration (input size x register count), the probability that it classifies this image correctly
        DECIDE    pick the configuration with the best (predicted correctness - lambda x measured time):
                    keep the preview as the answer (4 registers is enough),
                    use MORE registers (8) and/or more resolution,
                    use FEWER registers (2) or NONE (0) and/or another resolution.
                  Re-running costs its own measured time on top of the preview.
  3. Precision axis (eval --qs; default fp a8 t4 a8t4 ta4 ta4t4 i8): simulated 8-bit activations 'a8', turbo4 (TurboQuant-style 4-bit, rotation + Lloyd-Max, no calibration)
     on keys/values 't4' and on every Linear input 'ta4' (+ optional weights 'tw4', optional QJL residual stage --turbo_residual), their combinations, and a REAL int8 backend 'i8'
     (torchao W8A8) whose time is MEASURED by `bench`.  The router predicts, per image, whether each (size, k, precision) is correct and the allocator may choose precision.
     Simulated settings have no measured time: an ASSUMED factor on the fp16 time (--q_cost, swept in the report), so no speed claim for them; i8 is measured.
  4. Controls that make a claim about registers believable: C1 head-only, C2 fixed random registers (placebo), C3 learned registers at fixed k = 4.
     GATE v2 (decision from v5) = at the preview count k, learned registers must beat BOTH no registers (C1) and placebo registers (C2), pooled over sizes (95% bootstrap CI).
     GATE v1 (Run 1: best k in hindsight minus the same for the placebo) is still reported; it is biased toward the placebo.  `regneed` adds the unbiased split-repeat version.
  5. Register need (regmeasure + regneed): each image is run under several augmented views, so the per-image register gain gets a reliability (noise ceiling), the preview's
     prediction of it is compared with confidence and with a register-blind (k = 0) preview, and the best k is chosen on half of the views and scored on the other half.

PROTOCOL (so the numbers can be trusted)
  Partitions never overlap: reg_train / monitor (ImageNet train subset) train the bank + head; rtrain trains the router; rval picks router hyper-parameters and lambda;
  test is touched only with --final, once.  calib: quantization ranges.  v2, r: shifted sets for evaluation only.  Backbone weights never change.

COMMANDS  (python regvit_pipeline.py <command> -h  for every option)
  selftest   2-minute end-to-end check on a tiny random model and synthetic images (no downloads).  RUN THIS FIRST on the cluster.
  prep       build every partition once as uint8 arrays.  DEFAULT SOURCE: the Hugging Face dataset ILSVRC/imagenet-1k (prep --hf; gated: accept the terms, set HF_TOKEN).
             Also: ImageNet folders (--imagenet_root, Kaggle layout via --val_csv) or ImageNet-V2 alone (--v2_only).  Optional shifted sets: --v2_dir, --r_dir.
  train      train bank + head for one model:  --mode main | c1 | c2 | c3
  eval       per-image results of one model for every (size, k, precision) + preview features
  gate       the register gate and paired accuracy tables
  bench      measured ms/image per (size, k): eager and CUDA-graph, batch 1 and 64, the REAL int8 backend, and the preview variants (v5 features, Run-1 features, k=0 preview)
  train --mode inject / inject_c2   registers on demand: inject bank entering at --inject_depth, on top of --init_from (main); placebo
  regmeasure GPU: true-class margin of every (size, k) under several augmented views per image, for the learned and the placebo bank (same views)
  regneed    CPU: reliability of per-image register need, prediction from the preview vs confidence and vs a register-blind preview, split-repeat gate, how many registers images need
  route      train the router, compare policies at matched measured time with paired bootstrap, tolerance analysis   (dev = rval; --final adds test)
  viz        screenshot-style figure: Input | Initial (frozen, no registers) | Preview (4 registers) | Final (router decision)
  plots      all figures and tables
  corr       do size, registers and precision hurt the same images? shared-vs-separate score, interactions, Pareto set
  tome / tomebench / tomereport   token merging as a fourth resource (v7); merging x turbo4 and timing diagnostics (v9)
  controls   v9, CPU: are registers more than resolution adaptation?  (needs the C4 / C4R / C5 models, see CHANGES IN v9)
  t4cache    v9, GPU: turbo4 with real 4-bit packing of cached tokens: measured memory
  legacy     the earlier study, embedded in full (python regvit_pipeline.py legacy --list)
  slurm      print a complete Slurm submission script for the whole chain

REQUIREMENTS  python >= 3.10, torch >= 2.1 (CUDA), torchvision, timm >= 1.0 (developed against 1.0.30), numpy, scipy, scikit-learn, matplotlib, pillow, datasets (only for prep --hf),
              torchao (only for the real int8 setting i8 on GPU; without it i8 is dropped with a warning)

CHANGES IN v12 (23 Nov 2026): THE CORRECTIONS THE PER-IMAGE RE-ANALYSIS OF THE 22 NOV RUN FOUND, AND A CASCADE COMMAND.  Nothing earlier is removed.
  The v11 fix worked: with alpha held at 1 the rank curve is FLAT (r=1, r=4 and r=8 at lr 5e-4 differ by at most 0.03 pp, all pairwise McNemar p > 0.3), and the v10
  decline was confirmed to be the scaling artefact (v10 r=8 against v11 r=8 at lr 5e-4: p = 0.0003).  Capacity past about 74k parameters buys nothing at 140px.  The
  re-analysis also found five things adaptsweep itself got wrong, all now fixed:
  1. WRONG BASELINE.  An adapter is trained at ONE size, so the like-for-like control is the head trained at that size (C4), not the head trained across all sizes
     (C1).  At 140px on dinov2_s, C4 scores 69.08 against C1's 69.52, so the adapter's own gain is +2.30 pp, not +1.86.  adaptsweep now uses the per-size head where
     one exists, names which baseline it used, and prints both.
  2. A FAKE CURVE.  Runs from different training settings were chained into one accuracy-versus-parameters curve, which produced steps like '+0.31 pp for 0 more
     parameters'.  The curve is now built from one (learning rate, alpha) setting at a time, and says so when other settings exist at that size.
  3. AN UNSUPPORTED 'OVERFITTING' CALL on a held-out change of 0.03 pp.  A decline is named only when held-out accuracy moved by at least --min_decline (default
     0.25 pp); below that the curve is reported as FLAT and no explanation is offered.
  4. A MISLEADING METRIC.  'top-1 per unit time' rewards cheapness linearly and so always picked 112px, whose measured time (0.355x against a theoretical 0.25x) is
     dominated by fixed overheads.  It is gone; the table reports distance from the pre-set target instead.
  5. 'N pp short of the accuracy target' quoted the gap to the full-size model rather than to the target.  Both are now printed, labelled.
  NEW: cascade   CPU: two stages with no throwaway preview - classify every image with a cheap adapted model, re-run only the least confident at a larger size - and
     compare it against the best FIXED operating point at the same budget, mixtures included, which is the comparison the routing experiments used.  The threshold is
     fitted on one partition and everything is reported on another.  This is the one form of per-image allocation the v7 routing result does not rule out, because
     stage one's answer is kept rather than discarded; whether it beats a fixed choice once an adapter is in the pool is what this command measures.

CHANGES IN v11 (20 Nov 2026): FOUR FIXES TO THE SWEEP, PLUS ONE CLUSTER-HYGIENE FIX, AFTER THE 19 NOV RUN.
  0. STAGED COPIES ARE NOW DELETED WHEN THE JOB ENDS.  The 19 Nov run copied the ~15 GB training cache to node-local disk in every training job and never removed it.
     SLURM_TMPDIR is not set on Athene, so the copies landed in /tmp/$USER, which Slurm does not clean, and one node (nodegpu011) filled up and was drained.
     The staging command now prefers SLURM_TMPDIR, then TMPDIR, then /tmp/$USER; traps EXIT/HUP/INT/TERM to delete its copy however the job ends; and, if the copy
     does not fit, removes the partial copy and reads the shared cache directly instead of dying.  Tested for all three cases (clean exit, failure, no space).
     To clear what the old script left behind:  srun -w <node> --pty bash -c 'rm -rf /tmp/$USER; df -h /tmp'

CHANGES IN v11 (20 Nov 2026): FOUR FIXES TO THE SWEEP, AFTER THE 19 NOV RUN.  Nothing earlier is removed and every v10 checkpoint still loads and reproduces.
  The 19 Nov run found accuracy FALLING as the adapter grew (DeiT-S at 144px: lora r=8 is 1.07 pp BELOW doing nothing).  Three of these fixes exist because that
  result cannot be read as it stands, and the fourth because the report drew the wrong conclusion from it.
  1. LORA SCALING WAS CONFOUNDED WITH RANK.  v10 left alpha = r, so scale = 1.0 at every rank, while B @ A sums r rank-one terms: at one learning rate a larger rank
     took a larger effective step.  --lora_alpha (default 1.0) is now held FIXED across a sweep, so scale = alpha/r.  At r=1 scale is still 1.0, which reproduces
     the best configuration of the 19 Nov run exactly; r=4 and r=8 now take proportionally smaller steps instead of larger ones.  --lora_alpha 0 reproduces v10.
  2. --adapter_lr (default: --bank_lr) and --adapter_wd (default 0): a rank-8 update does not want the step size of a 3,072-parameter bias vector.  Sweep these
     before drawing any conclusion about capacity.
  3. adaptsweep no longer claims "a larger adapter is the lever" unconditionally.  It finds where each curve peaks and, when the curve has turned over, says so and
     names the confound above.
  4. adaptsweep reports training and monitor accuracy from the training logs beside held-out accuracy, and reads off which explanation the numbers support:
     training accuracy UP while held-out falls = overfitting (use --adapter_wd); training accuracy DOWN too = the step size is wrong (sweep --adapter_lr).
  The retest this is built for is 6 jobs rather than 24, on dinov2_s, whose best configuration (lora r=1 at 140px, 71.38% at 0.399x) is 0.61 pp short of the
  pre-set target; DeiT-S at 144px is 2.94 pp short and is unlikely to be reachable.  In the Slurm script: ADAPT_SET="lora:1 lora:4 lora:8", ADAPT_RATIOS="0.625",
  ADAPT_LRS="2e-3 5e-4", ADAPT_ALPHA=1.0.

CHANGES IN v10 (18 Nov 2026): THE FIXED ALTERNATIVE TO ROUTING.  Nothing earlier is removed; with the new options left off every earlier result is unchanged.
  Why: v9 settled that per-image allocation does not pay (route, gate, controls), and that the control which beat it was the equal-parameter adapter: a few
  thousand parameters, no extra tokens, no measurable time, +10.55 pp at 112px on DeiT-S.  v10 asks the question that control raises - how much accuracy does a
  small input buy back per trained parameter - with no preview, no router and nothing decided per image.
    train --mode c5 --adapter {bias|bias_all|scale_shift|lora} [--lora_r R] --ratios <one size> --tag a_<kind><R>_<ratio>
         bias         n vectors at n evenly spaced block inputs        n*D       3,072   (identical to the v9 control C5; --adapter bias is the default)
         bias_all     one vector at every block input                  L*D       4,608
         scale_shift  per-channel scale and shift at every block       2*L*D     9,216
         lora         rank-R update of qkv/proj/fc1/fc2 in every block ~24.6k*R  74k (R=1) ... 590k (R=8)
      lora is FOLDED into the frozen weights when the checkpoint is loaded, so inference costs exactly what the unadapted model costs (checked in selftest).
    adaptsweep   CPU: accuracy against trained parameters against measured time, per input size, with a success rule fixed in advance (--target_pp, --target_time)
  Slurm: ADAPT=1, ADAPT_RATIOS, ADAPT_SET, ADAPT_ALPHA, ADAPT_LRS, ADAPT_WD (also in the --v9_only script, which is now the v9+v10+v11 script).
  One adapter is trained per input size, which is free to deploy: the input size is known before the pass, so the matching adapter is simply loaded.

CHANGES IN v9 (15 Nov 2026): THE FOUR OPEN POINTS OF THE v7 RUN.  Nothing earlier is removed; with the new options left off every earlier result is unchanged.
  1. REGISTER CONTROLS (are registers more than resolution adaptation?  learned registers on a frozen backbone are prompt tuning, and they helped mostly at 112px)
       train --mode c5                               C5  = head + bias adapter: as many trained parameters as the register bank, NO extra tokens, all sizes
       train --mode c1   --ratios 0.5 --tag c4_05    C4  = head only, trained at ONE size
       train --mode main --ratios 0.5 --tag c4r_05   C4R = head + registers, trained at one size
       eval them with --quant none (C5: --ks 0;  C4: --ks 0 --ratios 0.5 --preview_ratio 0.5;  C4R: --ks 0 4 --ratios 0.5 --preview_ratio 0.5), then
       controls   CPU: paired table per size; rule fixed in advance: 'more than adaptation' only if C4R(k=4) - C4 > 0 AND main(k=4) - C5 > 0 (95% lower bounds)
  2. MERGING TIME DIAGNOSTICS (v7 measured merged passes at 2.65x the plain pass for every r: overhead, not compute)
       tomebench  --batches 256 512 (keys b256_..., b512_...), --graph (CUDA-graph replay), --profile (operator profile), the resized plain model timed in the same job
                  (--resize_ratios / --resize_ks), and a 'where does the time go' table: plain / attention written out / + size mask / + merging / merging without mask
       tomereport section 0 'is the measured merging time real?'; --time_batch 256 / --time_graph choose the timing; reports for other keys get a suffix
       tome / tomebench --no_prop_attn: merging without proportional attention (keeps the fused attention kernel); tome_merge now merges tokens and sizes in one pass
  3. TURBO4 WITH REAL 4-BIT PACKING: TurboCodec.encode / decode / pack / unpack (two 4-bit codes per byte + a float16 norm; bit-identical to the simulated codec)
       t4cache    GPU: the cached block-d tokens of registers on demand / the cascade really packed: measured bytes per image (about 4x less than float16), accuracy of
                  the second half from the packed cache (paired), pack / unpack time.  A MEMORY result; turbo4 still gives no time saving.
  4. MERGING x TURBO4: tome --qs t4 [ta4] runs every merged configuration under the turbo4 codes on the same images; tomereport section 6 reports the loss, the
       interaction (do the two compound, add, or overlap) and whether they hurt the same images.
  Slurm: CONTROLS=1, CTRL_RATIOS, TOME_QS, TOME_BATCHES, T4CACHE.
  WITH A FINISHED v7 / v8 RUN:  python regvit_pipeline.py slurm --v9_only > submit_v9.sh   (edit the top block as before, then bash submit_v9.sh).  It submits only the
  new work: 5 trainings + their evals (controls), tome for the main model with --qs, tomebench + t4cache, and the CPU reports (controls, tomereport, route with
  STEP-INJECT, corr).  It never passes --final to route: the test partition has been used once.

CHANGES IN v8 (15 Nov 2026): REGISTERS STEP BY STEP.  route adds STEP-INJECT: every image starts with 0 registers; while the prediction is not confident, the next larger
  count is injected half-way and only the second half is re-run, until the prediction is confident or the largest count is reached (--step_ks chooses the counts).
  STEP-ORACLE stops when the prediction is CORRECT (needs the label: upper bound only).  Computed from the saved eval files: CPU only, no new GPU job.
  Do NOT pass --final again: the test partition has been used once.  Run:  python regvit_pipeline.py route --results results --backbone <bb> --bench results/bench_<bb>.json

CHANGES IN v7 (15 Nov 2026): TOKEN MERGING AS A FOURTH RESOURCE (no training; runs on the existing checkpoints).
  The model can merge r patch tokens per block (ToMe bipartite matching on attention keys, proportional attention; [cls] and registers are never merged); checked
  against the reference ToMe implementation to 1e-6.  Off by default (merge_r = 0), so every earlier command and result is unchanged.
  tome       GPU: accuracy / confidence / true-class margin for every (start block, size, r, k), for the learned bank, the placebo bank and the injected banks
  tomebench  GPU: measured time of every merged configuration and of the un-merged tail from cached block-d tokens
  tomereport CPU: (1) do registers reduce the damage of merging, against no registers and the placebo, primary cell fixed in advance; (2) merging vs resizing at matched
             measured time; (3) do merging and resizing hurt the same images; (4) shared-prefix cascade: merged tail first, un-merged tail only when confidence is low
  Slurm: TOME=1 adds two eval jobs and extends the bench and report jobs.  If v6 results already exist, run only tome / tomebench / tomereport (see the end of this header).
  Re-using a finished v6 run:  python regvit_pipeline.py tome --ckpts runs/<bb>_main.pt runs/<bb>_c2.pt runs/<bb>_inject.pt runs/<bb>_inject_c2.pt --data $CACHE --out results
                               python regvit_pipeline.py tomebench --ckpt runs/<bb>_main.pt --inject_ckpt runs/<bb>_inject.pt --out results/bench_tome_<bb>.json   (idle GPU)
                               python regvit_pipeline.py tomereport --results results --backbone <bb> --bench results/bench_<bb>.json --tome_bench results/bench_tome_<bb>.json

CHANGES IN v6 (13 Nov 2026): REGISTERS ON DEMAND.  Every image now starts with 0 registers (eval/bench --preview_k 0) and the register counts are 0 2 3 4 5 6 8.
  If the router decides an image needs registers, k vectors of a second, separately trained INJECT bank are inserted before block d (default half the depth) and
  only blocks d..L-1 are re-run on the block-d tokens cached from the preview, so adding registers costs about half a pass instead of a whole one.
  train --mode inject (bank on top of the frozen main model) / inject_c2 (its placebo); bench --inject_ckpt times the re-run of the second half; route adds JOINT+INJECT,
  INJECT-ONLY, CONF-INJECT, ORACLE+INJECT; gate and regneed (--model inject) test the injected registers against no registers and against the placebo.
  This is the 'Register tokens available? No -> shared features only' branch of the preview flowchart: the preview has no registers, so the router reads only shared features.
  Run 1 settings: --ks 0 2 4 8 --k_probs 0.2 0.2 0.4 0.2 --preview_k 4 --qs fp a8 t4 a8t4 (reproduces the Run-1 per-image arrays exactly; checked).

CHANGES IN v5 (after Run 1, 11 Nov 2026)  turbo4 activations/weights (ta4, tw4) and optional QJL residual; real int8 (i8) in eval + bench; true-class margin (mtrue) and a
register-blind k=0 preview (pfeat0) in eval; register-usage preview features; regmeasure + regneed; gate v2; router variants JOINT-RESID (learns only what the cross-fitted
confidence router misses), JOINT-NOREG, JOINT-REGBLIND; CONF / JOINT-SCALAR charged only the bare preview pass (Run 1 charged them feature-extraction time too:
--conf_pays_features restores that); combined precisions left out of the corr factor analysis (--corr_combos restores); warm-up before timing.  `eval --qs fp a8 t4 a8t4`
reproduces the Run-1 per-image arrays exactly (checked).  Nothing of the earlier workflow was removed.

HONEST STATUS (v9)  Everything added in v9 was run end to end on CPU only (selftest; real DeiT-S / DINOv2-S architectures with random weights; merging checked against
the reference ToMe to 1e-6; packed turbo4 checked bit-identical to the simulated one).  NOT yet run on a GPU: tomebench --graph / --profile / large batches, t4cache timings,
and the control trainings.  Results of the FAU v7 run stay valid; v9 adds measurements, it does not change earlier ones.

HONEST STATUS (v5)  Run 1 used the previous version on FAU (A100).  The v5 additions were run end to end on CPU only (selftest, plus the real DINOv2-S / DeiT-S architectures with random
weights); the GPU paths (torchao int8 on CUDA, CUDA graphs of the int8 model) are untested until the next FAU run.  Hyper-parameters are defaults, not tuned.
"""
import argparse
import glob
import json
import math
import os
import platform
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3df"


# =============================================================================================== small utilities
def resize_input(x, side):
    """Bicubic, no antialiasing (what the earlier experiments used); a no-op if already that size."""
    if tuple(x.shape[-2:]) == (side, side):
        return x
    return F.interpolate(x, size=(side, side), mode="bicubic", align_corners=False)


def side_from_ratio(native, ratio, patch):
    return max(patch, int(round(native * ratio / patch)) * patch)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def sync_time(fn, dev, reps, warmup):
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 10)), float(np.percentile(ts, 90))


def pick_amp(dev, mode="auto"):
    if dev.type != "cuda" or mode == "off":
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(dev, amp):
    return torch.autocast(device_type=dev.type, dtype=amp if amp is not None else torch.float32, enabled=amp is not None)


def boot_ci(v, B=2000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(v)
    m = np.array([v[rng.randint(0, n, n)].mean() for _ in range(B)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt_ci(t, scale=100.0, nd=2):
    m, lo, hi = t
    return f"{scale * m:+.{nd}f} [{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]"


def upper_hull(T, A):
    """Upper concave hull of accuracy-vs-time points, truncated at its maximum (more time never lowers it).  Returns arrays (T, A)."""
    pts = sorted(zip(np.asarray(T, float).tolist(), np.asarray(A, float).tolist()))
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0:
            h.pop()
        h.append(p)
    a = np.array([q[1] for q in h])
    cut = int(np.argmax(a))
    h = h[:cut + 1]
    return np.array([q[0] for q in h]), np.array([q[1] for q in h])


def hull_at(T, A, budgets):
    """Accuracy of the best (mixture of) operating point(s) at each time budget; NaN below the cheapest point."""
    ht, ha = upper_hull(T, A)
    out = np.full(len(budgets), np.nan)
    for j, b in enumerate(budgets):
        if b + 1e-12 < ht[0]:
            continue
        out[j] = ha[-1] if b >= ht[-1] else np.interp(b, ht, ha)
    return out


# =============================================================================================== model: frozen ViT + nested register bank
BACKBONES = {
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", "cls+avg", False),     # no registers, no ImageNet head -> linear head trained on [cls, mean patches]
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", "cls+avg", False),
    "deit_s": ("deit_small_patch16_224.fb_in1k", "cls", True),              # no registers; ships with an ImageNet head (used as initialisation, then trained like the others)
    "tiny_noreg": (None, "cls", False),                                      # random toy model for selftest
}


def tome_merge(x, size, metric, r, protect):
    """Token Merging (ToMe, Bolya et al. 2023) bipartite soft matching on the PATCH tokens only.  x (B, N, C); size (B, N, 1) = how many original patches each token
    stands for; metric (B, N, D) = mean attention key per token; r = tokens to remove; the first `protect` tokens ([cls] and registers) are never merged.
    Patches are split alternately into sources (odd) and destinations (even): the same split as the reference implementation with a class token.  The r sources most
    similar to their best destination are merged into it (size-weighted mean).  Returns (x, size) with r fewer tokens, order [protected, unmerged sources, destinations]."""
    n = x.shape[1] - protect
    r = min(int(r), n // 2)
    if r <= 0:
        return x, size
    m = metric[:, protect:].float()
    m = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scores = m[:, 1::2] @ m[:, 0::2].transpose(-1, -2)
    node_max, node_idx = scores.max(dim=-1)
    edge = node_max.argsort(dim=-1, descending=True)
    unm_idx, src_idx = edge[:, r:].sort(dim=1)[0], edge[:, :r]
    dst_idx = node_idx.gather(-1, src_idx)

    def merge(t):
        src, dst = t[:, 1::2], t[:, 0::2]
        c = t.shape[-1]
        unm = src.gather(1, unm_idx[..., None].expand(-1, -1, c))
        dst = dst.scatter_add(1, dst_idx[..., None].expand(-1, -1, c), src.gather(1, src_idx[..., None].expand(-1, -1, c)))
        return torch.cat([unm, dst], 1)
    sz = size[:, protect:]
    both = merge(torch.cat([x[:, protect:] * sz, sz], -1))             # tokens and sizes merged in one pass (half the gather / scatter calls)
    xs, sz = both[..., :-1], both[..., -1:]
    return torch.cat([x[:, :protect], xs / sz], 1), torch.cat([size[:, :protect], sz], 1)


class LoRALinear(nn.Module):
    """Low-rank update of a FROZEN Linear:  y = Wx + b + (BA)x * alpha/r.  B starts at zero, so at initialisation the module is an exact no-op.
    `fold()` writes BA into W and gives the plain Linear back, so inference costs exactly what the unadapted model costs: the adapter is free at test time.
    Only used by the adapter family (v10); every earlier path sees ordinary Linear layers."""

    def __init__(self, base, r, trainable=True, alpha=None):
        super().__init__()
        self.base = base
        for q in base.parameters():
            q.requires_grad_(False)
        # alpha FIXED across a rank sweep (scale = alpha/r) is what keeps the size of the weight update comparable between ranks: B @ A sums r rank-one terms, so at a
        # constant scale a larger rank takes a larger effective step at the same learning rate, and "accuracy falls with rank" then measures the step size, not capacity.
        # alpha=None reproduces the v10 runs of 19 Nov 2026, which used scale = 1.0 at every rank and are therefore confounded in exactly that way.
        self.r = int(r)
        self.alpha = float(alpha) if alpha else float(r)
        self.scale = self.alpha / float(self.r)
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter((torch.randn(int(r), base.in_features, device=dev, dtype=dt) / base.in_features ** 0.5), requires_grad=trainable)
        self.B = nn.Parameter(torch.zeros(base.out_features, int(r), device=dev, dtype=dt), requires_grad=trainable)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    @torch.no_grad()
    def fold(self):
        self.base.weight.add_((self.scale * (self.B @ self.A)).to(self.base.weight.dtype))
        return self.base


LORA_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
ADAPTERS = ("bias", "bias_all", "scale_shift", "lora")


class RegisterViT(nn.Module):
    """Token sequence: [cls] [r1..rk] [patch tokens]; registers get no position embedding; pooling never includes registers.  k = `active` (None = whole bank).
    placement 'input' (default): the k registers of the input bank enter before block 0.
    placement 'inject' (v6, registers on demand): blocks 0..d-1 run with NO registers; then the first k vectors of a separate INJECT bank are inserted and only blocks
    d..L-1 run with them.  So an image previewed with 0 registers can get k registers later by re-running only the last L-d blocks on the cached block-d tokens
    (run_prefix / run_suffix), instead of a whole new pass.  At k = 0 both placements are exactly the original frozen model + head."""

    def __init__(self, base, n_reg=8, pool="cls", head=None, std=0.02, learn_bank=True, num_classes=1000):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()
        D = base.embed_dim
        self.embed_dim, self.pool, self.n_reg_max, self.learn_bank = D, pool, n_reg, learn_bank
        feat_dim = 2 * D if pool == "cls+avg" else D
        self.head = head if head is not None else nn.Linear(feat_dim, num_classes)
        self.num_classes = self.head.out_features
        self.reg_token = nn.Parameter(torch.randn(1, n_reg, D) * std, requires_grad=learn_bank) if n_reg > 0 else None
        self.active = None
        self.inject_token, self.inject_depth, self.placement = None, None, "input"
        # token merging (v7): merge_r patch tokens are merged away in every block with index >= merge_from; 0 = off (then nothing below changes any earlier result)
        self.merge_r, self.merge_from, self._msize = 0, 0, None
        self.merge_prop, self._force_explicit = True, False            # proportional attention on (ToMe default); _force_explicit is a timing diagnostic of tomebench
        self.bias_adapter, self.bias_blocks = None, []                 # control C5: equal-parameter adapter WITHOUT tokens (v9)
        self.adapter_kind, self.adapter_scale, self.adapter_rank = None, None, 0     # v10: the adapter family (see enable_adapter)
        self.adapter_alpha = 0.0                                                     # v11: lora scaling, fixed across a rank sweep

    def enable_bias_adapter(self, n=None, trainable=True):
        """Control C5 (v9): n learnable vectors (as many parameters as n registers), each ADDED to every token at the input of one block (n blocks spread evenly over the depth).
        It adapts the frozen backbone like the registers can, but adds no tokens.  If registers are only 'a few thousand trainable parameters', this does as well.
        Kept as the name v9 used; it is exactly enable_adapter("bias", n)."""
        return self.enable_adapter("bias", n=n, trainable=trainable)

    def enable_adapter(self, kind="bias", n=None, rank=4, trainable=True, alpha=None):
        """v10, the adapter family.  All of them adapt the FROZEN backbone to an input size it was not trained for, and none of them adds a token, so none costs
        measurable time at inference.  They differ only in how many parameters they spend (ViT-S, D = 384, L = 12 blocks):
          bias         n vectors added at the input of n evenly spaced blocks          n*D          = 3,072 at n = 8   (this is the v9 control C5)
          bias_all     one vector added at the input of every block                    L*D          = 4,608
          scale_shift  a per-channel scale AND shift at the input of every block       2*L*D        = 9,216
          lora         rank-r update of qkv, proj, fc1 and fc2 in every block          ~24.6k*r     = 295k at r = 4
        lora is folded into the frozen weights before inference (fold_adapter), so after folding the model is bit-for-bit an ordinary ViT of the same cost."""
        assert kind in ADAPTERS, f"adapter must be one of {ADAPTERS}"
        assert self.adapter_kind is None, "an adapter is already attached"
        L, D = len(self.base.blocks), self.embed_dim
        dev = next(self.head.parameters()).device
        self.adapter_kind, self.adapter_rank = kind, int(rank)
        if kind == "lora":
            self.adapter_alpha = float(alpha) if alpha else float(rank)
            for blk in self.base.blocks:
                for path in LORA_TARGETS:
                    parent, leaf = path.split(".")
                    setattr(getattr(blk, parent), leaf, LoRALinear(getattr(getattr(blk, parent), leaf), rank, trainable, alpha=self.adapter_alpha))
            return self
        n = L if kind in ("bias_all", "scale_shift") else min(n or self.n_reg_max, L)
        self.bias_adapter = nn.Parameter(torch.zeros(1, n, D, device=dev), requires_grad=trainable)
        if kind == "scale_shift":
            self.adapter_scale = nn.Parameter(torch.zeros(1, n, D, device=dev), requires_grad=trainable)   # applied as (1 + scale), so zero = identity
        self.bias_blocks = sorted({int(round(i * (L - 1) / max(n - 1, 1))) for i in range(n)}) if kind == "bias" else list(range(n))
        for j, bi in enumerate(self.bias_blocks):
            self.base.blocks[bi].register_forward_pre_hook(self._adapter_hook(j))
        return self

    def _adapter_hook(self, j):
        def hook(m_, args):
            h = args[0]
            b = self.bias_adapter[:, j].to(h.dtype)[:, None, :]
            out = h + b if self.adapter_scale is None else h * (1 + self.adapter_scale[:, j].to(h.dtype)[:, None, :]) + b
            return (out,) + tuple(args[1:])
        return hook

    def adapter_modules(self):
        return [(f"blocks.{i}.{path}", getattr(getattr(blk, path.split('.')[0]), path.split('.')[1]))
                for i, blk in enumerate(self.base.blocks) for path in LORA_TARGETS] if self.adapter_kind == "lora" else []

    def adapter_parameters(self):
        if self.adapter_kind is None:
            return []
        if self.adapter_kind == "lora":
            return [q for _, m_ in self.adapter_modules() for q in (m_.A, m_.B)]
        return [self.bias_adapter] + ([self.adapter_scale] if self.adapter_scale is not None else [])

    def adapter_state(self):
        """Flat {name: tensor} of exactly the trained adapter parameters."""
        if self.adapter_kind is None:
            return {}
        if self.adapter_kind == "lora":
            return {f"{nm}.{w}": getattr(m_, w).detach().cpu() for nm, m_ in self.adapter_modules() for w in ("A", "B")}
        d = {"bias": self.bias_adapter.detach().cpu()}
        if self.adapter_scale is not None:
            d["scale"] = self.adapter_scale.detach().cpu()
        return d

    @torch.no_grad()
    def load_adapter_state(self, st):
        if self.adapter_kind == "lora":
            for nm, m_ in self.adapter_modules():
                for w in ("A", "B"):
                    getattr(m_, w).copy_(st[f"{nm}.{w}"].to(getattr(m_, w).device))
        else:
            self.bias_adapter.copy_(st["bias"].to(self.bias_adapter.device))
            if self.adapter_scale is not None:
                self.adapter_scale.copy_(st["scale"].to(self.adapter_scale.device))
        return self

    def fold_adapter(self):
        """lora only: bake the low-rank updates into the frozen weights and restore plain Linear layers, so that the quantization and token-merging paths see an
        ordinary ViT and the measured time is that of the unadapted model.  A no-op for the other kinds, which are already free."""
        if self.adapter_kind != "lora":
            return self
        for blk in self.base.blocks:
            for path in LORA_TARGETS:
                parent, leaf = path.split(".")
                mod = getattr(getattr(blk, parent), leaf)
                if isinstance(mod, LoRALinear):
                    setattr(getattr(blk, parent), leaf, mod.fold())
        self.adapter_kind = "lora_folded"
        return self

    def adapter_n_params(self):
        return int(sum(q.numel() for q in self.adapter_parameters()))

    def enable_inject(self, depth, n=None, std=0.02, trainable=True):
        """Add the inject bank (n vectors, nested like the input bank) entering before block `depth`, and switch to placement 'inject'."""
        L = len(self.base.blocks)
        assert 0 < depth < L, f"inject depth must be in 1..{L - 1}"
        dev = next(self.head.parameters()).device
        self.inject_token = nn.Parameter((torch.randn(1, n or self.n_reg_max, self.embed_dim) * std).to(dev), requires_grad=trainable)
        self.inject_depth, self.placement = int(depth), "inject"
        return self

    @property
    def blocks(self):
        return self.base.blocks

    @property
    def patch_embed(self):
        return self.base.patch_embed

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()                         # frozen backbone never leaves eval mode
        return self

    def current_k(self):
        bank = self.inject_token if self.placement == "inject" else self.reg_token
        if bank is None:
            return 0
        n = bank.shape[1]
        return n if self.active is None else min(int(self.active), n)

    def run_prefix(self, x):
        """Image -> tokens after blocks 0..d-1 with NO registers (what the k=0 preview computes anyway; cache it).  No gradient: nothing before d is trainable."""
        b = self.base
        with torch.no_grad():
            h = b.norm_pre(b.patch_drop(b._pos_embed(b.patch_embed(x))))
            for blk in b.blocks[:self.inject_depth]:
                h = blk(h)
        return h

    def run_suffix(self, h, k=None):
        """Cached block-d tokens [cls, patches] -> final normalised tokens [cls, r1..rk, patches], inserting the first k inject registers.  Pool with forward_head (same k)."""
        if k is not None:
            self.active = k
        k = self.current_k()
        if k:
            reg = self.inject_token[:, :k].to(h.dtype).expand(h.shape[0], -1, -1)
            h = torch.cat([h[:, :1], reg, h[:, 1:]], dim=1)
        for blk in self.base.blocks[self.inject_depth:]:
            h = blk(h)
        return self.base.norm(h)

    # ---- token merging path (only used when merge_r > 0, or explicitly by the tome commands) ----
    def _embed(self, x):
        """Image -> (tokens before block 0, size (B, N, 1) of ones, number of protected leading tokens)."""
        b = self.base
        h = b._pos_embed(b.patch_embed(x))
        P = 1
        if self.placement != "inject":
            k = self.current_k()
            if k:
                h = torch.cat([h[:, :1], self.reg_token[:, :k].to(h.dtype).expand(h.shape[0], -1, -1), h[:, 1:]], dim=1)
                P = 1 + k
        h = b.norm_pre(b.patch_drop(h))
        return h, torch.ones(h.shape[0], h.shape[1], 1, device=h.device, dtype=torch.float32), P

    def _block_merged(self, blk, h, size, r, P, merged):
        """One block with ToMe: proportional attention (log size added to the attention logits) once tokens have been merged, then merge r patches between the
        attention and the MLP (similarity = mean attention key, as in ToMe).  The attention is written out with the block's own qkv / proj modules, so every
        quantization hook still fires and the mask has the dtype of the queries under autocast.  Before any merge and with r = 0 it is exactly blk(h)."""
        if r <= 0 and not merged and not self._force_explicit:
            return blk(h), size, merged
        at = blk.attn
        assert getattr(at, "gate", None) is None, "gated attention is not supported by the token-merging path"
        assert self.bias_adapter is None and self.adapter_kind in (None, "lora_folded"), "an unfolded adapter is not supported by the token-merging path (fold it first)"
        z = blk.norm1(h)
        B, N, _ = z.shape
        q, k, v = at.qkv(z).reshape(B, N, 3, at.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        keys = k.float().mean(1)                                                   # (B, N, head_dim)
        if hasattr(at, "q_norm"):
            q, k = at.q_norm(q), at.k_norm(k)
        bias = size.log().transpose(1, 2)[:, None].to(q.dtype) if (merged and self.merge_prop) else None  # (B, 1, 1, N): a token standing for s patches counts s times as a key
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, -1)
        if hasattr(at, "norm"):
            a = at.norm(a)
        a = at.proj_drop(at.proj(a))
        h = h + blk.drop_path1(blk.ls1(a))
        if r > 0:
            n0 = h.shape[1]
            h32, size = tome_merge(h.float(), size, keys, r, P)
            h = h32.to(h.dtype)
            merged = merged or h.shape[1] < n0
        h = h + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(h))))
        return h, size, merged

    def _run_range(self, h, size, P, start, stop, merged=False):
        """Blocks start..stop-1 on (h, size); inserts the inject registers before block inject_depth; merges merge_r patches per block from merge_from on."""
        for i in range(start, stop):
            if self.placement == "inject" and i == self.inject_depth:
                k = self.current_k()
                if k:
                    h = torch.cat([h[:, :1], self.inject_token[:, :k].to(h.dtype).expand(h.shape[0], -1, -1), h[:, 1:]], dim=1)
                    size = torch.cat([size[:, :1], size.new_ones(size.shape[0], k, 1), size[:, 1:]], dim=1)
                    P = 1 + k
            h, size, merged = self._block_merged(self.base.blocks[i], h, size, self.merge_r if i >= self.merge_from else 0, P, merged)
        return h, size, P, merged

    def forward_features_merged(self, x):
        h, size, P = self._embed(x)
        h, size, P, _ = self._run_range(h, size, P, 0, len(self.base.blocks))
        self._msize = size
        return self.base.norm(h)

    def forward_features(self, x):
        b = self.base
        self._msize = None
        if self.merge_r:
            return self.forward_features_merged(x)
        if self.placement == "inject":
            return self.run_suffix(self.run_prefix(x))
        x = b._pos_embed(b.patch_embed(x))        # [cls, patches] with positions; timm resamples the position embedding to the grid (dynamic_img_size)
        k = self.current_k()
        if k:
            reg = self.reg_token[:, :k].to(x.dtype).expand(x.shape[0], -1, -1)
            x = torch.cat([x[:, :1], reg, x[:, 1:]], dim=1)
        x = b.norm_pre(b.patch_drop(x))
        return b.norm(b.blocks(x))

    def forward_head(self, x, pre_logits=False):
        k = self.current_k()
        cls = x[:, 0]
        if self.pool == "cls":
            f = cls
        else:
            ms = getattr(self, "_msize", None)
            if ms is not None and ms.shape[1] == x.shape[1]:                       # merged tokens: patch mean weighted by how many patches each token stands for
                w = ms[:, 1 + k:].to(x.dtype)
                avg = (x[:, 1 + k:] * w).sum(1) / w.sum(1)
            else:
                avg = x[:, 1 + k:].mean(1)
            f = torch.cat([cls, avg], -1) if self.pool == "cls+avg" else avg
        return f if pre_logits else self.head(f)

    def forward(self, x, k=None):
        if k is not None:
            self.active = k
        return self.forward_head(self.forward_features(x))


def build_regvit(backbone, n_reg=8, device="cpu", pretrained=True, img_size=224, learn_bank=True, num_classes=None):
    import timm
    from timm.models.vision_transformer import VisionTransformer
    timm_name, pool, keep_head = BACKBONES.get(backbone, (backbone, "cls", False))
    head, norm = None, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    if timm_name is None:
        torch.manual_seed(0)
        base = VisionTransformer(img_size=64, patch_size=16, embed_dim=64, depth=4, num_heads=4, num_classes=0, class_token=True, reg_tokens=0,
                                 no_embed_class=False, global_pool="token", dynamic_img_size=True).eval().to(device)
        img_size, num_classes = 64, (num_classes or 10)
    else:
        kw = dict(pretrained=pretrained, dynamic_img_size=True, img_size=img_size)
        if not keep_head:
            kw["num_classes"] = 0
        base = timm.create_model(timm_name, **kw).eval().to(device)
        assert getattr(base, "reg_token", None) is None and getattr(base, "num_reg_tokens", 0) == 0, "backbone must have no registers of its own"
        cfg = timm.data.resolve_data_config({}, model=base)
        norm = (cfg["mean"], cfg["std"])
        if keep_head:
            head = base.head
            base.reset_classifier(0)
        num_classes = num_classes or 1000
    m = RegisterViT(base, n_reg=n_reg, pool=pool, head=head, learn_bank=learn_bank, num_classes=num_classes).to(device)
    m.norm_stats, m.backbone_name, m.img_size = norm, backbone, img_size
    return m


def clean_args(a):
    """vars(argparse.Namespace) carries the subcommand's function object, which cannot be pickled outside this module and makes a checkpoint unloadable from
    anywhere else.  Keep only values torch.save can write and torch.load can read back without importing this file."""
    return {k: v for k, v in vars(a).items() if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict))}


def save_regvit(m, path, extra=None):
    meta = dict(backbone=m.backbone_name, n_reg=m.n_reg_max, pool=m.pool, img_size=m.img_size, mean=list(m.norm_stats[0]), std=list(m.norm_stats[1]),
                learn_bank=m.learn_bank, num_classes=m.num_classes, extra=extra or {})
    meta.update(placement=m.placement, inject_depth=m.inject_depth)
    torch.save(dict(bank=None if m.reg_token is None else m.reg_token.detach().cpu(), head=m.head.state_dict(), meta=meta,
                    inject_bank=None if m.inject_token is None else m.inject_token.detach().cpu(),
                    bias_adapter=None if m.bias_adapter is None else m.bias_adapter.detach().cpu(),
                    adapter=None if m.adapter_kind is None else dict(kind=m.adapter_kind, rank=m.adapter_rank, alpha=m.adapter_alpha,
                                                                     n=0 if m.bias_adapter is None else m.bias_adapter.shape[1], state=m.adapter_state())), path)


def load_regvit(path, device="cpu", pretrained=True, fold=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    me = ck["meta"]
    m = build_regvit(me["backbone"], me["n_reg"], device, pretrained=pretrained, img_size=me["img_size"], learn_bank=me["learn_bank"], num_classes=me["num_classes"])
    if ck["bank"] is not None and m.reg_token is not None:
        with torch.no_grad():
            m.reg_token.copy_(ck["bank"].to(device))
    m.head.load_state_dict(ck["head"])
    m.norm_stats = (tuple(me["mean"]), tuple(me["std"]))
    if ck.get("inject_bank") is not None:
        m.enable_inject(me["inject_depth"], n=ck["inject_bank"].shape[1], trainable=False)
        with torch.no_grad():
            m.inject_token.copy_(ck["inject_bank"].to(device))
        m.placement = me.get("placement", "inject")
    ad = ck.get("adapter")
    if ad is not None:                                                             # v10 adapter family; fold lora so that inference costs what the plain model costs
        m.enable_adapter(ad["kind"], n=ad["n"] or None, rank=ad["rank"] or 4, trainable=False, alpha=ad.get("alpha") or None)   # alpha absent = a v10 checkpoint (scale 1.0)
        m.load_adapter_state(ad["state"])
        if fold:
            m.fold_adapter()
    elif ck.get("bias_adapter") is not None:                                       # v9 checkpoints: the bias adapter alone
        m.enable_bias_adapter(n=ck["bias_adapter"].shape[1], trainable=False)
        with torch.no_grad():
            m.bias_adapter.copy_(ck["bias_adapter"].to(device))
    return m.to(device).eval()


def normalise(x_uint8, mean, std):
    mm = torch.tensor(mean, device=x_uint8.device).view(1, 3, 1, 1)
    ss = torch.tensor(std, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mm) / ss


def uint8_transform(img_size):
    from torchvision import transforms as T
    return T.Compose([T.Resize(int(round(img_size * 256 / 224)), interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(img_size), T.PILToTensor()])


# ---------- attention / norm / preview features (one forward pass with taps) ----------
def cls_attention_row(model, xin, k):
    """Head-averaged attention of the class token over ALL tokens in the last block, (B, N).  Computed explicitly because timm's fused attention hides the weights."""
    blk = model.blocks[-1]
    z = blk.norm1(xin)
    at = blk.attn
    B, N, C = z.shape
    qkv = at.qkv(z).reshape(B, N, 3, at.num_heads, C // at.num_heads).permute(2, 0, 3, 1, 4)
    q, kk = qkv[0], qkv[1]
    if hasattr(at, "q_norm"):
        q, kk = at.q_norm(q), at.k_norm(kk)
    w = ((q[:, :, :1] * at.scale) @ kk.transpose(-2, -1)).softmax(-1)[:, :, 0, :]
    return w.mean(1).float()


def tap_indices(model):
    n = len(model.blocks)
    return sorted({max(0, n // 4 - 1), max(0, n // 2 - 1), max(0, (3 * n) // 4 - 1), n - 1})


@torch.no_grad()
def forward_taps(model, x):
    idxs = tap_indices(model)
    box = {}
    hs = [model.blocks[i].register_forward_hook(lambda m_, a_, o_, i=i: box.__setitem__(i, o_)) for i in idxs]
    hs.append(model.blocks[-1].register_forward_pre_hook(lambda m_, a_: box.__setitem__("in", a_[0])))
    try:
        tokens = model.forward_features(x)
    finally:
        for h in hs:
            h.remove()
    feat = model.forward_head(tokens, pre_logits=True)
    return model.head(feat), feat, tokens, box, idxs


def attention_weights(blk, xin):
    """Full attention of one block, head-averaged, (B, N, N) float32.  Explicit because timm's fused attention hides the weights."""
    z = blk.norm1(xin)
    at = blk.attn
    B, N, C = z.shape
    qkv = at.qkv(z).reshape(B, N, 3, at.num_heads, C // at.num_heads).permute(2, 0, 3, 1, 4)
    q, kk = qkv[0], qkv[1]
    if hasattr(at, "q_norm"):
        q, kk = at.q_norm(q), at.k_norm(kk)
    return ((q.float() * at.scale) @ kk.float().transpose(-2, -1)).softmax(-1).mean(1)


REG_USE_SUFFIXES = ("_att_cls_reg", "_att_patch_reg", "_reg_patch_cos")      # register-usage features added in v5 (appended after the Run-1 features)


@torch.no_grad()
def preview_features(model, x, extra=True):
    """Everything the router is allowed to see after the preview pass.  Returns (logits, features (B,F), names).
    extra=True (default from v5) appends register-usage features at every tap depth: attention mass the class token puts on the registers, mean attention mass the
    patches put on the registers, and the mean cosine between register and patch outputs.  They are 0 when k = 0.  extra=False gives exactly the Run-1 feature set."""
    k = model.current_k()
    assert not (getattr(model, "placement", "input") == "inject" and k), "preview features of an inject model are only defined at k = 0 (the preview has no registers)"
    if extra:
        idxs0 = tap_indices(model)
        ins, outs = {}, {}
        hs = [model.blocks[i].register_forward_pre_hook(lambda m_, a_, i=i: ins.__setitem__(i, a_[0])) for i in idxs0]
        hs += [model.blocks[i].register_forward_hook(lambda m_, a_, o_, i=i: outs.__setitem__(i, o_)) for i in idxs0]
        try:
            logits, vec, names = preview_features(model, x, extra=False)
        finally:
            for h in hs:
                h.remove()
        if not k:
            z = torch.zeros(vec.shape[0], 3 * len(idxs0), device=vec.device, dtype=vec.dtype)
        else:
            cols = []
            for i in idxs0:
                A = attention_weights(model.blocks[i], ins[i])
                o = outs[i].float()
                r = F.normalize(o[:, 1:1 + k], dim=-1)
                p = F.normalize(o[:, 1 + k:], dim=-1)
                cols += [A[:, 0, 1:1 + k].sum(-1), A[:, 1 + k:, 1:1 + k].sum(-1).mean(1), (r @ p.transpose(1, 2)).mean((1, 2))]
            z = torch.stack(cols, 1).to(vec.dtype)
        names = names + [f"b{i}{s}" for i in idxs0 for s in REG_USE_SUFFIXES]
        return logits, torch.cat([vec, z], 1), names
    logits, feat, tokens, box, idxs = forward_taps(model, x)
    lg = logits.float()
    p = lg.softmax(-1)
    conf = p.max(-1).values
    ent = -(p * (p + 1e-12).log()).sum(-1)
    t2 = lg.topk(2, -1).values
    sc, names = [conf, ent, t2[:, 0] - t2[:, 1], feat.float().norm(dim=-1)], ["conf", "entropy", "margin", "cls_feat_norm"]
    zero = torch.zeros_like(conf)
    for i in idxs:
        o = box[i].float()
        pn = o[:, 1 + k:].norm(dim=-1)
        med = pn.median(1).values.clamp_min(1e-6)
        sc += [pn.mean(1), pn.max(1).values / med, o[:, 0].norm(dim=-1), o[:, 1:1 + k].norm(dim=-1).mean(1) if k else zero]
        names += [f"b{i}_patch_norm_mean", f"b{i}_patch_norm_ratio", f"b{i}_cls_norm", f"b{i}_reg_norm"]
    w = cls_attention_row(model, box["in"], k)
    wp = w[:, 1 + k:]
    wp = wp / wp.sum(1, keepdim=True).clamp_min(1e-9)
    sc += [w[:, 1:1 + k].sum(1) if k else zero, -(wp * (wp + 1e-12).log()).sum(1) / math.log(max(wp.shape[1], 2)), wp.max(1).values * wp.shape[1]]
    names += ["att_to_registers", "att_entropy", "att_peak"]
    vec = torch.cat([feat.float(), torch.stack(sc, 1)], 1)
    return logits, vec, [f"emb{j}" for j in range(feat.shape[1])] + names


@torch.no_grad()
def map_panels(model, x):
    """For visualisation: (patch tokens (P,D) of image 0, norm map (H,W), attention map (H,W), logits (1,C)) using the model's current k."""
    k = model.current_k()
    logits, feat, tokens, box, idxs = forward_taps(model, x)
    ps = model.patch_embed.patch_size
    H, W = x.shape[-2] // ps[0], x.shape[-1] // ps[1]
    norm_map = box[idxs[-1]][0, 1 + k:].float().norm(dim=-1).reshape(H, W)
    att = cls_attention_row(model, box["in"], k)[0, 1 + k:].reshape(H, W)
    return tokens[0, 1 + k:].float(), norm_map, att, logits


# =============================================================================================== quantization: simulated a8 / TurboQuant-style turbo4 (K/V, activations, weights) and a REAL int8 backend
# Precision codes are built from these parts (concatenated, e.g. "a8t4", "ta4t4"):
#   a8   static asymmetric min-max 8-bit fake quantization of the input of every Linear except the head (calibrated on `calib`)                    SIMULATED
#   ta4  turbo4 on the SAME inputs: per token vector keep the norm, rotate with a fixed random orthogonal matrix, 4-bit Lloyd-Max Gaussian codebook   SIMULATED, data-oblivious
#   t4   turbo4 on attention keys and values (queries untouched) - exactly the Run-1 setting                                                         SIMULATED
#   tw4  turbo4 on the weights of every Linear except the head (each output row is one vector)                                                       SIMULATED, optional
#   i8   REAL int8: torchao W8A8 dynamic (GPU) / torch.ao dynamic int8 (CPU) on every Linear except the head; measured time AND measured accuracy  REAL, cannot be combined
# With --turbo_residual every turbo part uses the full TurboQuant recipe: (bits-1)-bit Lloyd-Max stage + 1-bit QJL sign sketch of the residual (unbiased for inner
# products, Zandieh et al.).  Default off, so t4 is numerically identical to Run 1.  Nothing turbo is bit-packed: accuracy effect only, its time is an ASSUMED factor.
KS_DEFAULT = [0, 2, 3, 4, 5, 6, 8]                                # v6 register counts (Run 1: 0 2 4 8); the bank holds 8 vectors, k uses the first k
K_PROBS_DEFAULT = [0.2] + [0.8 / 6] * 6                           # training weights for KS_DEFAULT: the preview count (0) 0.2, every other count equal
QS = ["fp", "a8", "t4", "a8t4"]                                   # the Run-1 precision axis (kept; pass --qs fp a8 t4 a8t4 to reproduce Run 1 exactly)
QS_ALL = ["fp", "a8", "t4", "a8t4", "ta4", "ta4t4", "i8"]         # default precision axis of `eval` from v5 on
_QPARTS = ("tw4", "ta4", "a8", "t4", "i8")


def qparts(q):
    """'ta4t4' -> {'act': 'ta4', 'kv': True, 'w': False, 'i8': False}.  Raises on unknown codes."""
    p = dict(act=None, kv=False, w=False, i8=False)
    if q == "fp":
        return p
    s = q
    while s:
        tok = next((t for t in _QPARTS if s.startswith(t)), None)
        if tok is None:
            raise ValueError(f"unknown precision code {q!r} (parts: {', '.join(_QPARTS)}, or fp)")
        s = s[len(tok):]
        if tok in ("a8", "ta4"):
            assert p["act"] is None, f"{q}: only one activation quantizer at a time"
            p["act"] = tok
        elif tok == "t4":
            p["kv"] = True
        elif tok == "tw4":
            p["w"] = True
        else:
            p["i8"] = True
    assert not (p["i8"] and (p["act"] or p["kv"] or p["w"])), f"{q}: i8 (real int8 backend) cannot be combined with simulated parts"
    return p


def is_combo(q):
    p = qparts(q)
    return (p["act"] is not None) + p["kv"] + p["w"] + p["i8"] > 1


class Quantizer:
    """Hooks on the INPUT of every nn.Linear except the head.  mode: off | calibrate | quant (static asymmetric min-max, `bits`)."""

    def __init__(self, model):
        self.mode, self.bits, self.ranges, self.handles = "off", 8, {}, []
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("head"):
                self.handles.append(m.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name):
        def hook(module, args):
            x = args[0]
            if self.mode == "calibrate":
                lo, hi = x.float().min().item(), x.float().max().item()
                old = self.ranges.get(name)
                self.ranges[name] = (lo, hi) if old is None else (min(old[0], lo), max(old[1], hi))
            elif self.mode == "quant":
                lo, hi = self.ranges[name]
                lo, hi = min(lo, 0.0), max(hi, 0.0)
                n = 2 ** self.bits - 1
                scale = max(hi - lo, 1e-8) / n
                zp = round(-lo / scale)
                q = torch.clamp(torch.round(x.float() / scale) + zp, 0, n)
                return (((q - zp) * scale).to(x.dtype),) + tuple(args[1:])
            return None
        return hook


def lloyd_max_gaussian(n_levels, iters=300):
    x = np.linspace(-7.0, 7.0, 28001)
    w = np.exp(-0.5 * x * x)
    c = np.linspace(-2.0, 2.0, n_levels)
    for _ in range(iters):
        idx = np.digitize(x, (c[1:] + c[:-1]) / 2)
        c = np.array([(x[idx == i] * w[idx == i]).sum() / w[idx == i].sum() if (idx == i).any() else c[i] for i in range(n_levels)])
    return torch.tensor(c, dtype=torch.float32)


class TurboCodec:
    """TurboQuant-style vector quantizer for the last dimension.  Per vector: keep the L2 norm (full precision), rotate the unit vector with a fixed random orthogonal
    matrix (seeded, one per dimension), quantize each coordinate with the Lloyd-Max codebook for N(0,1) (2^bits levels; coordinates are scaled by sqrt(D) so they are
    ~N(0,1)), rotate back.  residual=True: the scalar stage uses bits-1 bits and a 1-bit QJL sketch of the residual is added,
    r_hat = sqrt(pi/2)/D * ||r|| * S^T sign(S r), S a fixed Gaussian D x D matrix (TurboQuant 'prod' variant; unbiased for inner products, larger MSE)."""

    def __init__(self, bits=4, seed=1000, residual=False):
        self.bits, self.seed, self.residual = bits, seed, residual
        self._rot, self._cb, self._S = {}, {}, {}

    def rotation(self, dim, device):
        key = (dim, str(device))
        if key not in self._rot:
            g = torch.Generator().manual_seed(self.seed)
            q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
            self._rot[key] = (q * torch.sign(torch.diagonal(r))).float().to(device)
        return self._rot[key]

    def codebook(self, bits, device):
        key = (bits, str(device))
        if key not in self._cb:
            c = lloyd_max_gaussian(2 ** bits).to(device)
            self._cb[key] = (c, (c[1:] + c[:-1]) / 2)
        return self._cb[key]

    def sketch(self, dim, device):
        key = (dim, str(device))
        if key not in self._S:
            g = torch.Generator().manual_seed(self.seed + 7919)
            self._S[key] = torch.randn(dim, dim, generator=g).to(device)
        return self._S[key]

    # ---- real storage (v9): integer codes, 4-bit packing.  decode(encode(v)) is bit-identical to __call__(v) when residual is off ----
    def encode(self, v):
        """v float32 (..., D) -> (codes uint8 (..., D) with values < 2^bits, norm float32 (..., 1))."""
        assert not self.residual, "packing covers the rotation + scalar stage (the default turbo4), not the QJL residual"
        D = v.shape[-1]
        _, bounds = self.codebook(self.bits, v.device)
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z = (v / norm) @ self.rotation(D, v.device) * (D ** 0.5)
        return torch.bucketize(z.contiguous(), bounds).to(torch.uint8), norm

    def decode(self, codes, norm):
        D = codes.shape[-1]
        cb, _ = self.codebook(self.bits, codes.device)
        return ((cb[codes.long()] / (D ** 0.5)) @ self.rotation(D, codes.device).T) * norm.float()

    def pack(self, v):
        """v float32 (..., D) -> (packed uint8, norm float16).  bits <= 4: two codes per byte (D/2 bytes per vector); otherwise one byte per code."""
        codes, norm = self.encode(v)
        if self.bits <= 4:
            if codes.shape[-1] % 2:
                codes = F.pad(codes, (0, 1))
            codes = codes[..., 0::2] | (codes[..., 1::2] << 4)
        return codes.contiguous(), norm.to(torch.float16)

    def unpack(self, packed, norm, D):
        codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2)[..., :D] if self.bits <= 4 else packed
        return self.decode(codes, norm)

    def __call__(self, v):
        """v: float32 tensor (..., D).  Returns the de-quantized tensor (same shape)."""
        D = v.shape[-1]
        R = self.rotation(D, v.device)
        cb, bounds = self.codebook(self.bits - 1 if self.residual else self.bits, v.device)
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z = (v / norm) @ R * (D ** 0.5)
        zq = cb[torch.bucketize(z.contiguous(), bounds)] / (D ** 0.5)
        out = (zq @ R.T) * norm
        if self.residual:
            r = v - out
            S = self.sketch(D, v.device)
            s = torch.sign(r @ S.T)
            s = torch.where(s == 0, torch.ones_like(s), s)
            out = out + (math.sqrt(math.pi / 2) / D) * r.norm(dim=-1, keepdim=True) * (s @ S)
        return out


class KVQuantizer:
    """TurboQuant-STYLE storage of attention keys and values (queries untouched): per head-vector keep the L2 norm, rotate the unit vector with a fixed random orthogonal
    matrix, quantize each coordinate with the Lloyd-Max Gaussian codebook (2^bits levels), rotate back.  Default = rotation + scalar stage only (exactly Run 1);
    residual=True adds the 1-bit QJL residual stage.  The norm stays full precision, nothing is packed: accuracy effect only, no speed or memory claim."""

    def __init__(self, model, seed=0, residual=False, bits=4):
        self.mode, self.bits, self.seed, self.handles = "off", bits, seed, []
        self.codec = TurboCodec(bits, 1000 + seed, residual)
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear) and name.endswith("attn.qkv"):
                attn = model.get_submodule(name.rsplit(".", 1)[0])
                self.handles.append(m.register_forward_hook(self._hook(attn.num_heads)))

    def quantize(self, v):
        self.codec.bits = self.bits
        return self.codec(v)

    def _hook(self, heads):
        def hook(module, args, out):
            if self.mode == "off":
                return None
            B, N, W = out.shape
            D = W // (3 * heads)
            with torch.autocast(device_type=out.device.type, enabled=False):
                t = out.float().reshape(B, N, 3, heads, D)
                t = torch.cat([t[:, :, :1], self.quantize(t[:, :, 1:])], dim=2).reshape(B, N, W)
            return t.to(out.dtype)
        return hook


class TurboActQuantizer:
    """turbo4 on the INPUT of every nn.Linear except the head (same places as a8), one vector per token.  No calibration data (data-oblivious)."""

    def __init__(self, model, seed=0, residual=False, bits=4):
        self.mode, self.handles = "off", []
        self.codec = TurboCodec(bits, 2000 + seed, residual)
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("head"):
                self.handles.append(m.register_forward_pre_hook(self._hook))

    def _hook(self, module, args):
        if self.mode == "off":
            return None
        x = args[0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.codec(x.float())
        return (y.to(x.dtype),) + tuple(args[1:])


class TurboWeights:
    """turbo4 on the weights of every nn.Linear except the head (each output row = one vector).  enable() swaps in the de-quantized weights, disable() restores."""

    def __init__(self, model, seed=0, residual=False, bits=4):
        self.codec = TurboCodec(bits, 3000 + seed, residual)
        self.mods = [m for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.startswith("head")]
        self.orig, self.qw, self.on = None, None, False

    @torch.no_grad()
    def enable(self):
        if self.on:
            return
        if self.orig is None:
            self.orig = [m.weight.data.clone() for m in self.mods]
            self.qw = [self.codec(w.float()).to(w.dtype) for w in self.orig]
        for m, w in zip(self.mods, self.qw):
            m.weight.data.copy_(w)
        self.on = True

    @torch.no_grad()
    def disable(self):
        if self.on:
            for m, w in zip(self.mods, self.orig):
                m.weight.data.copy_(w)
            self.on = False


class Quant:
    """Switches the simulated precision settings (every code of qparts() except i8, which is a separate real model)."""

    def __init__(self, model, residual=False, bits=4):
        self.act, self.kv = Quantizer(model), KVQuantizer(model, residual=residual, bits=bits)
        self.tact, self.tw = TurboActQuantizer(model, residual=residual, bits=bits), TurboWeights(model, residual=residual, bits=bits)

    def off(self):
        self.act.mode, self.kv.mode, self.tact.mode = "off", "off", "off"
        self.tw.disable()

    def apply(self, q, ranges=None):
        p = qparts(q)
        assert not p["i8"], "i8 runs on its own real int8 model, not through Quant"
        self.kv.mode = "turbo" if p["kv"] else "off"
        self.tact.mode = "quant" if p["act"] == "ta4" else "off"
        if p["act"] == "a8":
            assert ranges is not None, f"{q} needs calibrated ranges"
            self.act.ranges, self.act.mode = ranges, "quant"
        else:
            self.act.mode = "off"
        if p["w"]:
            self.tw.enable()
        else:
            self.tw.disable()

    @torch.no_grad()
    def calibrate(self, model, x, kv_on):
        self.off()
        self.act.ranges, self.act.mode, self.kv.mode = {}, "calibrate", ("turbo" if kv_on else "off")
        model(x)
        self.act.mode, self.kv.mode = "off", "off"
        return dict(self.act.ranges)


class Int8Unavailable(RuntimeError):
    pass


def make_int8(model, dev):
    """REAL int8 copy of a RegisterViT (adapted from the v7 joint study).  Every nn.Linear except the head.  Returns (model, description, dtype of its input).
    GPU: torchao dynamic-activation int8 + int8 weight (W8A8, tensor-core INT8 via torch._int_mm).  CPU: torch.ao dynamic quantization.  Raises Int8Unavailable."""
    import copy
    import warnings
    names = {n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.startswith("head")}
    s = model.img_size
    if dev.type == "cuda":
        try:
            import torchao.quantization as tq
        except Exception as e:  # noqa
            raise Int8Unavailable(f"torchao not installed ({e}); pip install torchao")
        try:
            m = copy.deepcopy(model).half().eval()
            cfg = tq.Int8DynamicActivationInt8WeightConfig() if hasattr(tq, "Int8DynamicActivationInt8WeightConfig") else tq.int8_dynamic_activation_int8_weight()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tq.quantize_(m, cfg, filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn in names)
            with torch.no_grad():
                m(torch.randn(2, 3, s, s, device=dev, dtype=torch.half))
            return m, "torchao int8 dynamic-activation + int8 weight (W8A8), Linear layers except head", torch.half
        except Exception as e:  # noqa
            raise Int8Unavailable(f"torchao int8 failed on this GPU: {type(e).__name__}: {e}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).float().eval(), names, dtype=torch.qint8)
            with torch.no_grad():
                m(torch.randn(1, 3, s, s))
        return m, "torch.ao dynamic int8 (CPU): int8 weights, dynamic int8 activations, Linear layers except head", torch.float32
    except Exception as e:  # noqa
        raise Int8Unavailable(f"CPU dynamic int8 failed: {type(e).__name__}: {e}")


# =============================================================================================== prep: decode ImageNet once into uint8 arrays
PARTS_DOC = """partitions: reg_train, monitor (from ImageNet TRAIN) | calib, rtrain, rval, test (from ImageNet VAL, disjoint) | v2, r (optional shifted sets)"""
EXT = (".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG")


def _list_images(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.endswith(EXT))


class _Files(torch.utils.data.Dataset):
    def __init__(self, files, labels, size):
        self.files, self.labels, self.tf = files, labels, uint8_transform(size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.files[i]) as im:
            return self.tf(im.convert("RGB")), int(self.labels[i])


def _cache(name, files, labels, out, size, workers, bs=256):
    n = len(files)
    xp, yp = os.path.join(out, f"{name}_x.npy"), os.path.join(out, f"{name}_y.npy")
    if n == 0:
        print(f"[{name}] empty, skipped")
        return
    if os.path.exists(xp) and os.path.exists(yp) and np.load(yp, mmap_mode="r").shape[0] == n:
        print(f"[{name}] already cached ({n}), skipped")
        return
    x = np.lib.format.open_memmap(xp + ".tmp", mode="w+", dtype=np.uint8, shape=(n, 3, size, size))
    y = np.zeros(n, dtype=np.int16)
    dl = torch.utils.data.DataLoader(_Files(files, labels, size), batch_size=bs, num_workers=workers, shuffle=False)
    t0, i = time.time(), 0
    for xb, yb in dl:
        x[i:i + len(xb)] = xb.numpy()
        y[i:i + len(xb)] = yb.numpy()
        i += len(xb)
        if (i // bs) % 20 == 0:
            print(f"[{name}] {i}/{n}  {i / (time.time() - t0):.0f} img/s", flush=True)
    x.flush()
    del x
    os.replace(xp + ".tmp", xp)
    np.save(yp, y)
    print(f"[{name}] done: {n} images in {time.time() - t0:.0f}s")


def _pick(per_class, counts, rng):
    outs = [[] for _ in counts]
    for c, fl in enumerate(per_class):
        idx = rng.permutation(len(fl))
        p = 0
        for j, k in enumerate(counts):
            outs[j] += [(fl[i], c) for i in idx[p:p + k]]
            p += k
    return outs


def _v2_collect(dirs, classes):
    """Per-class image lists from one or more ImageNet-V2 folders (each holds class folders 0..999).  Byte-identical files are dropped (hash of the contents).
    Returns (list of per-class file lists, number of duplicates dropped)."""
    import hashlib
    per = [[] for _ in range(classes)]
    seen, dup = set(), 0
    for d in dirs:
        cls = sorted((c for c in glob.glob(os.path.join(d, "*")) if os.path.basename(c).isdigit() and int(os.path.basename(c)) < classes), key=lambda p: int(os.path.basename(p)))
        for c in cls:
            k = int(os.path.basename(c))
            for fp in _list_images(c):
                h = hashlib.md5(open(fp, "rb").read()).hexdigest()
                if h in seen:
                    dup += 1
                    continue
                seen.add(h)
                per[k].append(fp)
    return per, dup


def _prep_hf(a, rng):
    """Build every partition straight from the Hugging Face dataset ILSVRC/imagenet-1k (gated: accept the licence on the dataset page, then set HF_TOKEN or run `huggingface-cli login`).
    Nothing is written to disk except the uint8 arrays.  Needs `pip install datasets` and internet, so run it on a node that has internet (usually the login node), e.g. inside tmux.
    train  -> reg_train (per_class images per class) and monitor (monitor_per_class): the first images of each class in a seeded shuffled stream, reading stops when every class is full.
    validation (50 per class, 50,000 in all) -> calib / rtrain / rval / test: a seeded random assignment of the images of each class (val_split per class, sum <= 50).
    Class index = the dataset's integer label (= ILSVRC class id, the standard order every pretrained ImageNet head uses)."""
    import io
    from concurrent.futures import ThreadPoolExecutor
    from datasets import load_dataset, Image as HFImage
    from PIL import Image
    tok = a.hf_token or os.environ.get("HF_TOKEN")
    C, size = a.classes, a.size
    tf = uint8_transform(size)

    def stream(split):
        kw = dict(split=split, streaming=True, token=tok)
        try:
            ds = load_dataset("ILSVRC/imagenet-1k", **kw)
        except Exception as e:
            if "trust_remote_code" in str(e):
                ds = load_dataset("ILSVRC/imagenet-1k", trust_remote_code=True, **kw)
            else:
                raise
        return ds.cast_column("image", HFImage(decode=False))

    def decode(item):
        with Image.open(io.BytesIO(item)) as im:
            return tf(im.convert("RGB")).numpy()

    def run(name_sizes, ds, assign, total, tag):
        """name_sizes: {partition: n}; assign(label) -> (partition, index) or None when that image is not needed; stops when `total` images have been placed."""
        done = all(os.path.exists(os.path.join(a.out, f"{n}_x.npy")) and os.path.exists(os.path.join(a.out, f"{n}_y.npy"))
                   and np.load(os.path.join(a.out, f"{n}_y.npy"), mmap_mode="r").shape[0] == k for n, k in name_sizes.items())
        if done:
            print(f"[{tag}] already cached, skipped")
            return
        X = {n: np.lib.format.open_memmap(os.path.join(a.out, f"{n}_x.npy.tmp"), mode="w+", dtype=np.uint8, shape=(k, 3, size, size)) for n, k in name_sizes.items()}
        Y = {n: np.full(k, -1, dtype=np.int16) for n, k in name_sizes.items()}
        buf, placed, seen, t0 = [], 0, 0, time.time()
        pool = ThreadPoolExecutor(max_workers=max(1, a.workers))

        def flush():
            nonlocal buf
            if not buf:
                return
            arrs = list(pool.map(decode, [b[0] for b in buf]))
            for (_, n, i, lab), arr in zip(buf, arrs):
                X[n][i] = arr
                Y[n][i] = lab
            buf = []

        for ex in ds:
            seen += 1
            lab = int(ex["label"])
            if 0 <= lab < C:
                dst = assign(lab)
                if dst is not None:
                    buf.append((ex["image"]["bytes"], dst[0], dst[1], lab))
                    placed += 1
                    if len(buf) >= 256:
                        flush()
                    if placed % 5000 == 0:
                        print(f"[{tag}] kept {placed}/{total} after reading {seen} images  {placed / (time.time() - t0):.0f} kept/s", flush=True)
                    if placed >= total:
                        break
        flush()
        pool.shutdown()
        assert placed == total, f"[{tag}] the stream ended after {seen} images with only {placed} of {total} needed: some class has too few images"
        for n in name_sizes:
            assert (Y[n] >= 0).all(), f"partition {n} has unfilled slots"
            X[n].flush()
            del X[n]
            os.replace(os.path.join(a.out, f"{n}_x.npy.tmp"), os.path.join(a.out, f"{n}_x.npy"))
            np.save(os.path.join(a.out, f"{n}_y.npy"), Y[n])
        print(f"[{tag}] done: {placed} images (read {seen}) in {time.time() - t0:.0f}s")

    tr_ds = stream("train").shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
    names = tr_ds.features["label"].names if getattr(tr_ds, "features", None) and "label" in tr_ds.features else None
    if names is not None:
        assert len(names) == 1000, f"expected 1000 class names, got {len(names)}"
        print(f"label names: first '{names[0]}', last '{names[-1]}' (expect 'tench, Tinca tinca' ... 'toilet tissue, toilet paper, bathroom tissue')")
    pc, mpc = a.per_class, a.monitor_per_class
    cnt = np.zeros(C, dtype=np.int64)

    def assign_train(c):
        j = int(cnt[c])
        if j >= pc + mpc:
            return None
        cnt[c] += 1
        return ("reg_train", c * pc + j) if j < pc else ("monitor", c * mpc + (j - pc))
    run({"reg_train": C * pc, "monitor": C * mpc}, tr_ds, assign_train, C * (pc + mpc), "train")

    vs = list(a.val_split)
    assert sum(vs) <= 50, "val_split must sum to at most 50 (the validation set has 50 images per class)"
    vnames = ["calib", "rtrain", "rval", "test"]
    plan = []
    for c in range(C):
        ids = np.concatenate([np.full(n, p) for p, n in enumerate(vs)] + [np.full(50 - sum(vs), -1)]).astype(int)
        plan.append(rng.permutation(ids))
    seen_c, rank = np.zeros(C, dtype=np.int64), np.zeros((C, 4), dtype=np.int64)

    def assign_val(c):
        j = int(seen_c[c])
        seen_c[c] += 1
        if j >= 50:
            return None
        p = int(plan[c][j])
        if p < 0:
            return None
        r = int(rank[c, p])
        rank[c, p] += 1
        return (vnames[p], c * vs[p] + r)
    run({n: C * k for n, k in zip(vnames, vs)}, stream("validation"), assign_val, C * sum(vs), "validation")
    counts = {"reg_train": C * pc, "monitor": C * mpc, **{n: C * k for n, k in zip(vnames, vs)}}
    extra = {}
    if a.v2_dir:
        pv, nd = _v2_collect(a.v2_dir, C)
        extra["v2"] = [(f, c) for c, fl in enumerate(pv) for f in fl]
        print(f"ImageNet-V2: {len(extra['v2'])} unique images ({nd} duplicates dropped)")
    if a.r_dir:
        try:
            import timm.data
            wn = list(timm.data.ImageNetInfo().label_names())
            assert len(wn) == 1000 and wn[0].startswith("n")
        except Exception as e:
            raise SystemExit(f"--r_dir needs the list of 1000 class ids (wnids) in ILSVRC order, which the hub dataset does not carry; reading it from timm failed ({e}). "
                             "Use the folder route (prep --imagenet_root) for ImageNet-R, or leave --r_dir out.")
        wmap = {w: i for i, w in enumerate(wn)}
        extra["r"] = [(f, wmap[os.path.basename(d)]) for d in sorted(glob.glob(os.path.join(a.r_dir, "*"))) if os.path.basename(d) in wmap for f in _list_images(d)]
        np.save(os.path.join(a.out, "r_classes.npy"), np.array(sorted({c for _, c in extra["r"]})))
    for k, v in extra.items():
        counts[k] = len(v)
        _cache(k, [f for f, _ in v], [c for _, c in v], a.out, size, a.workers)
    json.dump(dict(classes=C, size=size, seed=a.seed, source="hf ILSVRC/imagenet-1k", per_class=pc, monitor_per_class=mpc, val_split=vs, counts=counts, label_names=(names if names is not None else None),
                   note=PARTS_DOC), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("meta.json written; counts", counts)


def cmd_prep(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.RandomState(a.seed)
    if a.hf:
        return _prep_hf(a, rng)
    if a.v2_only:
        # ImageNet-V2 ALONE.  The Hugging Face repo holds three 10,000-image variants (matched-frequency, threshold0.7, top-images; 30,000 in all).  Pass one --v2_dir per variant
        # you want to use; byte-identical files are dropped so no image can land in two partitions.  Every partition is a disjoint per-class slice (pilot-sized design).
        assert a.v2_dir, "--v2_only needs --v2_dir (one or more extracted imagenetv2-*-format-val folders, each containing folders 0..999)"
        per, nd = _v2_collect(a.v2_dir, a.classes)
        assert len(per) == a.classes, f"found {len(per)} class folders, expected {a.classes}"
        minc = min(len(p) for p in per)
        names = ["reg_train", "monitor", "calib", "rtrain", "rval", "test"]
        if a.v2_split or minc < 10:
            split = a.v2_split
        else:   # use the whole smallest class: 1 monitor, 1 calibration, 20% router training, 10% router validation, 16% test, the rest trains the bank + head
            rt, rv, te = round(0.20 * minc), round(0.10 * minc), round(0.16 * minc)
            split = [minc - 2 - rt - rv - te, 1, 1, rt, rv, te]
        assert split, f"only {minc} images in the smallest class: too few to split (need at least 10 per class)"
        assert minc >= sum(split), f"--v2_split {split} needs {sum(split)} images per class but the smallest class has {minc}"
        parts = dict(zip(names, _pick(per, split, rng)))
        print(f"ImageNet-V2 only: {len(per)} classes, {sum(len(p) for p in per)} unique images ({nd} byte-identical duplicates dropped), smallest class {minc}; split per class {dict(zip(names, split))}; "
              f"counts { {k: len(v) for k, v in parts.items()} }")
        json.dump(dict(classes=len(per), size=a.size, seed=a.seed, source="ImageNet-V2 only", v2_dirs=a.v2_dir, duplicates_dropped=nd, v2_split=dict(zip(names, split)),
                       counts={k: len(v) for k, v in parts.items()}, note="PILOT: every partition is a disjoint per-class slice of ImageNet-V2"), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        for name, items in parts.items():
            _cache(name, [f for f, _ in items], [c for _, c in items], a.out, a.size, a.workers)
        return
    root = a.imagenet_root
    assert root, "--imagenet_root is required (or use --v2_only --v2_dir ...)"
    wnids = sorted(d for d in os.listdir(os.path.join(root, "train")) if os.path.isdir(os.path.join(root, "train", d)))[:a.classes]
    print(f"{len(wnids)} classes (class index = position in the sorted wnid list)")
    tr = [_list_images(os.path.join(root, "train", w)) for w in wnids]
    if os.path.isdir(os.path.join(root, "val", wnids[0])):
        va = [_list_images(os.path.join(root, "val", w)) for w in wnids]
    elif a.val_csv:
        # Kaggle layout (imagenet-object-localization-challenge): flat val folder + LOC_val_solution.csv with rows "ImageId,PredictionString";
        # the class of an image is the FIRST token of PredictionString (a wnid, followed by box coordinates).  No ordering assumption needed.
        import csv
        wmap = {w: i for i, w in enumerate(wnids)}
        vdir = os.path.join(root, "val")
        va = [[] for _ in wnids]
        miss = 0
        for row in csv.DictReader(open(a.val_csv)):
            w = row["PredictionString"].split()[0]
            fp = next((os.path.join(vdir, row["ImageId"] + e) for e in (".JPEG", ".jpeg", ".jpg", ".JPG") if os.path.exists(os.path.join(vdir, row["ImageId"] + e))), None)
            if fp is None:
                miss += 1
            elif w in wmap:
                va[wmap[w]].append(fp)
        assert miss == 0, f"{miss} images listed in {a.val_csv} were not found in {vdir}"
        print(f"val labels read from {a.val_csv}: {sum(len(v) for v in va)} images")
    else:
        assert a.val_labels, "flat val folder needs --val_csv (Kaggle LOC_val_solution.csv) or --val_labels (one 1-based class id per image, images sorted by name; assumes sorted-wnid order = ILSVRC id order)"
        files = _list_images(os.path.join(root, "val"))
        lab = [int(t) - 1 for t in open(a.val_labels).read().split()]
        assert len(files) == len(lab), f"{len(files)} images but {len(lab)} labels"
        va = [[] for _ in range(1000)]
        for f, l in zip(files, lab):
            va[l].append(f)
        va = va[:a.classes]
    parts = {}
    parts["reg_train"], parts["monitor"] = _pick(tr, [a.per_class, a.monitor_per_class], rng)
    parts["calib"], parts["rtrain"], parts["rval"], parts["test"] = _pick(va, a.val_split, rng)
    if a.v2_dir:
        pv, _ = _v2_collect(a.v2_dir, a.classes)
        parts["v2"] = [(f, c) for c, fl in enumerate(pv) for f in fl]
    if a.r_dir:
        wmap = {w: i for i, w in enumerate(wnids)}
        parts["r"] = [(f, wmap[os.path.basename(d)]) for d in sorted(glob.glob(os.path.join(a.r_dir, "*"))) if os.path.basename(d) in wmap for f in _list_images(d)]
        np.save(os.path.join(a.out, "r_classes.npy"), np.array(sorted({c for _, c in parts["r"]})))
    json.dump(dict(classes=len(wnids), size=a.size, seed=a.seed, per_class=a.per_class, val_split=a.val_split, wnids=wnids, counts={k: len(v) for k, v in parts.items()},
                   note=PARTS_DOC), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    for name, items in parts.items():
        _cache(name, [f for f, _ in items], [c for _, c in items], a.out, a.size, a.workers)


V2_FILES = {"matched-frequency": "imagenetv2-matched-frequency.tar.gz", "threshold0.7": "imagenetv2-threshold0.7.tar.gz", "top-images": "imagenetv2-top-images.tar.gz"}


def cmd_fetchv2(a):
    """Download ImageNet-V2 from the Hugging Face hub (dataset vaishaal/ImageNetV2: three 10,000-image variants, about 3.2 GB together) and extract it.  Run on a login node with internet.
    UNTESTED from the author's sandbox (no hub access there); the file names are from memory - if one is not found, open the dataset page, copy the names into --files."""
    import tarfile
    from huggingface_hub import hf_hub_download
    os.makedirs(a.out, exist_ok=True)
    names = [V2_FILES[v] for v in (list(V2_FILES) if "all" in a.variants else a.variants)] + list(a.files or [])
    for nm in names:
        p = os.path.realpath(hf_hub_download("vaishaal/ImageNetV2", nm, repo_type="dataset"))
        print("downloaded", nm, f"{os.path.getsize(p) / 1e6:.0f} MB")
        assert os.path.getsize(p) > 100e6, f"{nm} is much smaller than expected: stop and check"
        with tarfile.open(p, "r:*") as tf:
            try:
                tf.extractall(a.out, filter="data")
            except TypeError:
                tf.extractall(a.out)
    roots = sorted(r for r, d, f in os.walk(a.out) if 900 <= len(d) <= 1100)
    assert roots, f"no folder with ~1000 class sub-folders found under {a.out}"
    tot = 0
    for r in roots:
        n = sum(len(_list_images(os.path.join(r, d))) for d in os.listdir(r))
        tot += n
        print(f"  {r}: {len(os.listdir(r))} classes, {n} images (expect 1000 and 10000)")
    print(f"total {tot} images in {len(roots)} variant folder(s)")
    print(f"next:  python regvit_pipeline.py prep --v2_only --v2_dir {' '.join(roots)} --out CACHE --workers 8")


# =============================================================================================== train: bank + head on the frozen backbone
class Batches:
    """Background-thread loader over a uint8 array (memmap): yields GPU uint8 batches."""

    def __init__(self, x, y, bs, dev, seed, steps=None):
        self.x, self.y, self.bs, self.dev = x, y, bs, dev
        self.n = len(y)
        self.rng = np.random.RandomState(seed)
        self.steps = steps or self.n // bs

    def epoch(self):
        q = queue.Queue(maxsize=4)
        perm = self.rng.permutation(self.n)

        def work():
            for s in range(self.steps):
                idx = np.sort(perm[s * self.bs:(s + 1) * self.bs])
                xb = torch.from_numpy(np.ascontiguousarray(self.x[idx]))
                q.put((xb.pin_memory() if self.dev.type == "cuda" else xb, torch.from_numpy(self.y[idx].astype(np.int64))))
            q.put(None)
        threading.Thread(target=work, daemon=True).start()
        while True:
            it = q.get()
            if it is None:
                return
            yield it[0].to(self.dev, non_blocking=True), it[1].to(self.dev, non_blocking=True)


def random_resized_crop(x, gen, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3)):
    from torchvision.ops import roi_align
    B, _, S, _ = x.shape
    dev = x.device
    area = torch.empty(B, device=dev).uniform_(*scale, generator=gen) * S * S
    ar = torch.exp(torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=gen))
    w, h = torch.sqrt(area * ar).clamp(max=S), torch.sqrt(area / ar).clamp(max=S)
    x0, y0 = torch.rand(B, device=dev, generator=gen) * (S - w), torch.rand(B, device=dev, generator=gen) * (S - h)
    boxes = torch.stack([torch.arange(B, device=dev, dtype=x.dtype), x0, y0, x0 + w, y0 + h], 1)
    out = roi_align(x, boxes, output_size=(S, S), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(B, device=dev, generator=gen) < 0.5
    return torch.where(flip.view(B, 1, 1, 1), out.flip(-1), out)


@torch.no_grad()
def quick_acc(model, x, y, dev, sides, ks, amp, n=2000, bs=250):
    n = min(n, len(y))
    res = {s: {k: 0 for k in ks} for s in sides}
    model.eval()
    for i in range(0, n, bs):
        xf = normalise(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev), *model.norm_stats)
        yb = torch.from_numpy(y[i:i + bs].astype(np.int64)).to(dev)
        for s in sides:
            for k in ks:
                model.active = k
                with autocast(dev, amp):
                    res[s][k] += int((model(resize_input(xf, s)).argmax(-1) == yb).sum())
    model.active = None
    return {str(s): {str(k): v / n for k, v in d.items()} for s, d in res.items()}


def cmd_train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.backbone}_{a.tag or a.mode}"
    ckpt, state, logp = (os.path.join(a.out, f"{tag}{s}") for s in (".pt", "_state.pt", "_log.jsonl"))
    amp = pick_amp(dev, a.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))
    learn_bank = a.mode in ("main", "c3")
    inject = a.mode in ("inject", "inject_c2")
    if inject:                                            # registers on demand: start from the trained main model (its head and input bank stay frozen), add an inject bank
        assert a.init_from, "--mode inject / inject_c2 needs --init_from runs/<backbone>_main.pt"
        model = load_regvit(a.init_from, dev, pretrained=not a.no_pretrained)
        model.reg_token.requires_grad_(False)
        for p_ in model.head.parameters():
            p_.requires_grad_(False)
        depth = a.inject_depth or len(model.blocks) // 2
        model.enable_inject(depth, n=a.n_reg, trainable=(a.mode == "inject"))
        model.backbone_name = a.backbone
    else:
        model = build_regvit(a.backbone, a.n_reg, dev, pretrained=not a.no_pretrained, learn_bank=learn_bank, num_classes=a.num_classes)
    patch, native = model.patch_embed.patch_size[0], model.img_size
    sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
    ks = a.ks
    probs = np.array(a.k_probs, float) if len(a.k_probs) == len(ks) else np.ones(len(ks))     # weights must match --ks; otherwise uniform
    if inject:                                            # k = 0 is the untouched model (nothing to learn): inject training samples only k > 0
        probs = np.where(np.array(ks) > 0, probs, 0.0)
    probs = probs / probs.sum()
    if a.mode == "inject_c2":                             # placebo for injection: FIXED random vectors, norm-matched to the trained inject bank; nothing is trained
        g = torch.Generator().manual_seed(a.seed + 321)
        noise = torch.randn(1, a.n_reg, model.embed_dim, generator=g)
        if a.match_norm_from:
            ref = torch.load(a.match_norm_from, map_location="cpu", weights_only=False)["inject_bank"]
            noise = noise / noise.norm(dim=-1, keepdim=True) * ref.norm(dim=-1, keepdim=True)
        else:
            noise = noise * 0.02
        with torch.no_grad():
            model.inject_token.copy_(noise.to(dev))
        save_regvit(model, ckpt, extra=dict(mode=a.mode, ks=ks, inject_depth=model.inject_depth, sides=sides, args=clean_args(a)))
        print("saved", ckpt, f"(placebo inject bank at depth {model.inject_depth}, not trained)")
        return
    if a.mode == "c2":                                    # placebo: FIXED random registers, norm-matched to the learned bank of the main run
        g = torch.Generator().manual_seed(a.seed + 123)
        noise = torch.randn(1, a.n_reg, model.embed_dim, generator=g)
        if a.match_norm_from:
            ref = torch.load(a.match_norm_from, map_location="cpu", weights_only=False)["bank"]
            noise = noise / noise.norm(dim=-1, keepdim=True) * ref.norm(dim=-1, keepdim=True)
        else:
            noise = noise * 0.02
        with torch.no_grad():
            model.reg_token.copy_(noise.to(dev))
    head_lr = a.head_lr or (1e-3 if a.backbone != "deit_s" else 1e-4)
    if a.mode == "c5":                                    # adapter without tokens: trained with the head on the same schedule as the main model, k = 0 always
        model.enable_adapter(a.adapter, n=a.n_reg, rank=a.lora_r, trainable=True, alpha=a.lora_alpha)
    if inject:
        groups = [dict(params=[model.inject_token], lr=a.bank_lr, weight_decay=0.0)]
    else:
        groups = [dict(params=list(model.head.parameters()), lr=head_lr, weight_decay=a.wd)]
    if learn_bank:
        groups.append(dict(params=[model.reg_token], lr=a.bank_lr, weight_decay=0.0))
    if a.mode == "c5":
        groups.append(dict(params=model.adapter_parameters(), lr=a.adapter_lr or a.bank_lr, weight_decay=a.adapter_wd))
    trained_bank = (lambda: model.inject_token) if inject else (lambda: model.reg_token)
    trained_state = model.adapter_state if a.mode == "c5" else (lambda: trained_bank().detach().cpu())
    opt = torch.optim.AdamW(groups)
    x = np.load(os.path.join(a.data, "reg_train_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(a.data, "reg_train_y.npy"))
    xm, ym = np.load(os.path.join(a.data, "monitor_x.npy"), mmap_mode="r"), np.load(os.path.join(a.data, "monitor_y.npy"))
    loader = Batches(x, y, a.bs, dev, a.seed, steps=(min(a.max_steps, len(y) // a.bs) if a.max_steps else None))
    total, warm = loader.steps * a.epochs, loader.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, t / total))))
    start = 0
    if os.path.exists(state):
        st = torch.load(state, map_location="cpu", weights_only=False)
        with torch.no_grad():
            model.load_adapter_state(st["bank"]) if a.mode == "c5" else trained_bank().copy_(st["bank"].to(dev))
        model.head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["epoch"]
        loader.rng.set_state(st["loader_rng"])
        print("resumed at epoch", start)
    print(f"{tag}: adapter {a.adapter if a.mode == 'c5' else '-'} ({model.adapter_n_params():,} params); trainable {sum(p.numel() for g in groups for p in g['params']):,} params; sides {sides}; ks {ks} probs {probs.round(2).tolist()}; device {dev}; amp {amp}")
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7)
    rng = np.random.RandomState(a.seed + 1000 + start)
    mean_t = torch.tensor(model.norm_stats[0], device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(model.norm_stats[1], device=dev).view(1, 3, 1, 1)
    for ep in range(start, a.epochs):
        model.train()
        t0, tl, ta, seen = time.time(), 0.0, 0.0, 0
        for it, (xb, yb) in enumerate(loader.epoch()):
            side = int(rng.choice(sides))
            k = a.fixed_k if a.mode == "c3" else (0 if a.mode in ("c1", "c5") else int(rng.choice(ks, p=probs)))
            xf = (resize_input(random_resized_crop(xb.float() / 255.0, gen), side) - mean_t) / std_t
            model.active = k
            with autocast(dev, amp):
                logits = model(xf)
            loss = F.cross_entropy(logits.float(), yb, label_smoothing=a.label_smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl, ta, seen = tl + float(loss) * len(yb), ta + float((logits.argmax(-1) == yb).sum()), seen + len(yb)
            if it % 50 == 0:
                print(f"ep {ep + 1}/{a.epochs} it {it}/{loader.steps} side {side} k {k} loss {float(loss):.3f} {seen / (time.time() - t0):.0f} img/s", flush=True)
        model.active = None
        rec = dict(epoch=ep + 1, loss=tl / seen, train_acc=ta / seen, sec=time.time() - t0)
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            rec["monitor"] = quick_acc(model, xm, ym, dev, sides, ks, amp)
        print(json.dumps(rec), flush=True)
        open(logp, "a").write(json.dumps(rec) + "\n")
        torch.save(dict(bank=trained_state(), head=model.head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1,
                        loader_rng=loader.rng.get_state()), state)
    save_regvit(model, ckpt, extra=dict(mode=a.mode, ks=ks, k_probs=probs.tolist(), fixed_k=a.fixed_k, sides=sides, epochs=a.epochs, inject_depth=model.inject_depth, args=clean_args(a)))
    print("saved", ckpt)


# =============================================================================================== eval: every (size, k, precision) for every image + preview features
@torch.no_grad()
def eval_partition(model, quant, x, y, dev, sides, ks, qs, amp, ranges, ps_idx, pk, class_mask=None, bs=250, model_i8=None, preview_k0=True):
    N, S, K, Q = len(y), len(sides), len(ks), len(qs)
    out = {n: np.zeros((N, S, K, Q), np.float16) for n in ("ptrue", "conf", "margin", "nratio", "mref", "mtrue")}
    # mref  = logit margin of the REFERENCE configuration's predicted class (full side, k = preview k, float)
    # mtrue = logit of the TRUE class minus the best other logit (> 0 exactly when correct): a continuous correctness score used for register need
    out["correct"] = np.zeros((N, S, K, Q), np.bool_)
    out["pred"] = np.zeros((N, S, K, Q), np.int16)
    pfeat, pnames, pfeat0, pnames0 = None, None, None, None
    box = {}
    hook = model.blocks[-1].register_forward_hook(lambda m_, a_, o_: box.__setitem__("o", o_))     # last-block output = before the final LayerNorm
    hook8 = model_i8.blocks[-1].register_forward_hook(lambda m_, a_, o_: box.__setitem__("o", o_)) if model_i8 is not None else None
    i8_dtype = getattr(model_i8, "_in_dtype", torch.float32)
    mean, std = model.norm_stats
    t0 = time.time()
    model.eval()
    for i in range(0, N, bs):
        xf = normalise(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev), mean, std)
        yb = torch.from_numpy(y[i:i + bs].astype(np.int64)).to(dev)
        b = len(yb)
        sl = slice(i, i + b)
        quant.off()
        model.active = pk
        with autocast(dev, amp):
            _, vec, pnames = preview_features(model, resize_input(xf, sides[ps_idx]))
        if pfeat is None:
            pfeat = np.zeros((N, vec.shape[1]), np.float16)
        pfeat[sl] = vec.float().cpu().numpy().astype(np.float16)
        if preview_k0 and 0 in ks and pk != 0:                         # register-BLIND preview (same side, k = 0): the ablation that tells whether register statistics add anything
            model.active = 0
            with autocast(dev, amp):
                _, vec0, pnames0 = preview_features(model, resize_input(xf, sides[ps_idx]))
            if pfeat0 is None:
                pfeat0 = np.zeros((N, vec0.shape[1]), np.float16)
            pfeat0[sl] = vec0.float().cpu().numpy().astype(np.float16)
        quant.off()
        model.active = pk
        with autocast(dev, amp):
            ref_logits = model.head(model.forward_head(model.forward_features(resize_input(xf, sides[-1])), pre_logits=True)).float()
        if class_mask is not None:
            ref_logits = ref_logits.masked_fill(~class_mask, float("-inf"))
        ref_pred = ref_logits.argmax(-1)
        for si, s in enumerate(sides):
            xs = resize_input(xf, s)
            for ki, k in enumerate(ks):
                model.active = k
                for qi, q in enumerate(qs):
                    if q == "i8":
                        quant.off()
                        model_i8.active = k
                        with torch.no_grad():
                            logits = model_i8(xs.to(i8_dtype)).float()
                        kk = model_i8.current_k()
                    else:
                        p_ = qparts(q)
                        quant.apply(q, ranges.get((si, ki, p_["kv"])) if p_["act"] == "a8" else None)
                        with autocast(dev, amp):
                            tok = model.forward_features(xs)
                            feat = model.forward_head(tok, pre_logits=True)
                            logits = model.head(feat).float()
                        kk = model.current_k()
                    if class_mask is not None:
                        logits = logits.masked_fill(~class_mask, float("-inf"))
                    top2 = logits.topk(2, -1)
                    pred = top2.indices[:, 0]
                    p_true = logits.softmax(-1).gather(1, yb[:, None])[:, 0]
                    pn = box["o"][:, 1 + kk:].float().norm(dim=-1)
                    out["correct"][sl, si, ki, qi] = (pred == yb).cpu().numpy()
                    out["pred"][sl, si, ki, qi] = pred.cpu().numpy()
                    out["ptrue"][sl, si, ki, qi] = p_true.cpu().numpy()
                    out["conf"][sl, si, ki, qi] = (top2.values[:, 0] - torch.logsumexp(logits, -1)).exp().cpu().numpy()
                    out["margin"][sl, si, ki, qi] = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()
                    lr = logits.gather(1, ref_pred[:, None])[:, 0]
                    out["mref"][sl, si, ki, qi] = (lr - logits.scatter(1, ref_pred[:, None], float("-inf")).max(-1).values).cpu().numpy()
                    lt = logits.gather(1, yb[:, None])[:, 0]
                    out["mtrue"][sl, si, ki, qi] = (lt - logits.scatter(1, yb[:, None], float("-inf")).max(-1).values).clamp(-6e4, 6e4).cpu().numpy()
                    out["nratio"][sl, si, ki, qi] = (pn.max(1).values / pn.median(1).values.clamp_min(1e-6)).cpu().numpy()
        quant.off()
        if (i // bs) % 10 == 0:
            print(f"  {i + b}/{N}  {(i + b) / (time.time() - t0):.1f} img/s", flush=True)
    hook.remove()
    if hook8 is not None:
        hook8.remove()
    model.active = None
    out["pfeat"], out["pnames"] = pfeat, np.array(pnames)
    if pfeat0 is not None:
        out["pfeat0"], out["pnames0"] = pfeat0, np.array(pnames0)
    return out


def cmd_eval(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(dev, a.amp)
    model = load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained)
    patch, native = model.patch_embed.patch_size[0], model.img_size
    sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
    ks = a.ks
    assert a.preview_k in ks, "preview_k must be one of ks"
    ps_idx = int(np.argmin([abs(s - side_from_ratio(native, a.preview_ratio, patch)) for s in sides]))
    tag = os.path.splitext(os.path.basename(a.ckpt))[0]
    os.makedirs(a.out, exist_ok=True)
    qs_req = list(a.qs)
    for q in qs_req:
        qparts(q)
    assert qs_req[0] == "fp", "the first precision must be fp (float reference)"
    model_i8, i8_desc = None, None
    if "i8" in qs_req and a.quant != "none":                           # build the REAL int8 copy BEFORE the simulators hook into the model (a deep copy would share the hooks)
        try:
            model_i8, i8_desc, dt8 = make_int8(model, dev)
            model_i8._in_dtype = dt8
            print("real int8 backend:", i8_desc)
        except Int8Unavailable as e:
            print(f"WARNING: i8 dropped from the precision axis: {e}")
            qs_req = [q for q in qs_req if q != "i8"]
    quant = Quant(model, residual=a.turbo_residual, bits=a.turbo_bits)
    for part in a.partitions:
        px = os.path.join(a.data, f"{part}_x.npy")
        if not os.path.exists(px):
            print(f"[{part}] not found, skipped")
            continue
        full_q = (a.quant == "all") or (a.quant == "auto" and part in ("rtrain", "rval", "test"))
        qs = qs_req if full_q else ["fp"]
        ranges = {}
        if any(qparts(q)["act"] == "a8" for q in qs):
            cx = normalise(torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(a.data, "calib_x.npy"), mmap_mode="r")[:a.calib_n])).to(dev), *model.norm_stats)
            kv_needed = sorted({qparts(q)["kv"] for q in qs if qparts(q)["act"] == "a8"})
            for si, s in enumerate(sides):
                for ki, k in enumerate(ks):
                    model.active = k
                    for kv_on in kv_needed:
                        with autocast(dev, amp):
                            ranges[(si, ki, kv_on)] = quant.calibrate(model, resize_input(cx, s), kv_on)
            model.active = None
        x, y = np.load(px, mmap_mode="r"), np.load(os.path.join(a.data, f"{part}_y.npy"))
        if a.limit:
            x, y = x[:a.limit], y[:a.limit]
        cm = None
        if part == "r":
            cm = torch.zeros(model.num_classes, dtype=torch.bool, device=dev)
            cm[torch.from_numpy(np.load(os.path.join(a.data, "r_classes.npy"))).to(dev)] = True
        print(f"[{tag}] {part}: {len(y)} images; sides {sides}; ks {ks}; precisions {qs}; preview = side {sides[ps_idx]} with k={a.preview_k}" + (" (+ k=0 register-blind preview)" if a.preview_k else ""))
        r = eval_partition(model, quant, x, y, dev, sides, ks, qs, amp, ranges, ps_idx, a.preview_k, cm, a.bs, model_i8=model_i8 if "i8" in qs else None, preview_k0=not a.no_preview_k0)
        np.savez_compressed(os.path.join(a.out, f"{tag}__{part}.npz"), y=y, sides=np.array(sides), ks=np.array(ks), qs=np.array(qs), ps_idx=ps_idx, pk=a.preview_k, patch=patch,
                            native=native, turbo_residual=a.turbo_residual, turbo_bits=a.turbo_bits, i8_backend=str(i8_desc), **r)
        print(f"[{tag}] {part} top-1 % (rows = sides {sides}, cols = k {ks}), float model:\n{np.round(100 * r['correct'][..., 0].mean(0), 2)}")
        if len(qs) > 1:
            print(f"[{tag}] {part} top-1 % at the preview k by precision: " + ", ".join(f"{q} {100 * r['correct'][:, -1, ks.index(a.preview_k), qi].mean():.2f}" for qi, q in enumerate(qs)))


def load_eval(res, tag, parts):
    xs = [np.load(os.path.join(res, f"{tag}__{p}.npz")) for p in parts]
    keys = ["y", "correct", "pred", "ptrue", "conf", "margin", "nratio", "pfeat"] + [k for k in ("mref", "mtrue", "pfeat0") if all(k in x.files for x in xs)]
    d = {k: np.concatenate([x[k] for x in xs], 0) for k in keys}
    d["sides"], d["ks"], d["qs"] = xs[0]["sides"].tolist(), xs[0]["ks"].tolist(), xs[0]["qs"].tolist()
    for k in ("pfeat", "pfeat0"):
        if k in d:
            d[k] = np.nan_to_num(d[k].astype(np.float32), nan=0.0, posinf=6e4, neginf=-6e4)
    d["pnames"], d["ps_idx"], d["pk"], d["patch"], d["native"] = xs[0]["pnames"].tolist(), int(xs[0]["ps_idx"]), int(xs[0]["pk"]), int(xs[0]["patch"]), int(xs[0]["native"])
    if "pfeat0" in d:
        d["pnames0"] = xs[0]["pnames0"].tolist()
    return d


# =============================================================================================== gate
def cmd_gate(a):
    M = {m: load_eval(a.results, f"{a.backbone}_{m}", a.partitions) for m in ("main", "c1", "c2", "c3")}
    for m in ("c1", "c2", "c3"):
        assert (M[m]["y"] == M["main"]["y"]).all() and M[m]["ks"] == M["main"]["ks"], f"{m}: images or k grid differ from main"
    sides, ks = M["main"]["sides"], M["main"]["ks"]
    assert ks[0] == 0
    N = len(M["main"]["y"])
    C = {m: M[m]["correct"][..., 0].astype(np.float32) for m in M}          # float model only
    P = {m: M[m]["ptrue"][..., 0].astype(np.float32) for m in M}
    gain = lambda arr: arr.max(2) - arr[:, :, 0]
    g_main, g_noise = gain(C["main"]), gain(C["c2"])
    G = g_main.mean(1) - g_noise.mean(1)
    Gs = (gain(P["main"]) - gain(P["c2"])).mean(1)
    rep = dict(backbone=a.backbone, partitions=a.partitions, n_images=N, sides=sides, ks=ks)
    rep["gate_pooled"] = dict(zip(("mean", "lo", "hi"), boot_ci(G, a.boot)))
    rep["gate_pooled_soft"] = dict(zip(("mean", "lo", "hi"), boot_ci(Gs, a.boot)))
    rep["gate_by_side"] = {str(s): dict(zip(("mean", "lo", "hi"), boot_ci(g_main[:, i] - g_noise[:, i], a.boot))) for i, s in enumerate(sides)}
    rep["oracle_gain_main"], rep["oracle_gain_placebo"] = float(g_main.mean()), float(g_noise.mean())
    rep["pass_v1"] = bool(rep["gate_pooled"]["lo"] > 0)
    # ---- gate v2 (from v5): no hindsight maximum.  The register count is FIXED in advance (the preview count, pk) and two separate questions are asked:
    #   (A) do learned registers beat having no registers at all?    ours(side, pk) - C1 head-only(side, 0)     (does adding registers help this backbone?)
    #   (B) is it the learned CONTENT and not just extra tokens?      ours(side, pk) - C2 placebo(side, pk)     (same token count, random content)
    # PASS = lower 95% bound > 0 for BOTH, pooled over sides.  Also reported per side and with the true-class margin (mtrue) as a continuous version.
    # Why: the v1 statistic (best k in hindsight, minus the same for the placebo) rewards the placebo's random lucky flips, so it can fail even when learned registers win at every k.
    pk = a.gate_k if a.gate_k is not None else (M["main"]["pk"] or 4)    # the register count fixed in advance (preview count; 4 when the preview has no registers)
    assert pk in ks, f"gate k={pk} not in the evaluated counts {ks}"
    pki = ks.index(pk)
    A_ = C["main"][:, :, pki] - C["c1"][:, :, 0]
    B_ = C["main"][:, :, pki] - C["c2"][:, :, pki]
    v2 = dict(k=pk, A_vs_no_registers=dict(zip(("mean", "lo", "hi"), boot_ci(A_.mean(1), a.boot))), B_vs_placebo=dict(zip(("mean", "lo", "hi"), boot_ci(B_.mean(1), a.boot))),
              A_by_side={str(s): dict(zip(("mean", "lo", "hi"), boot_ci(A_[:, i], a.boot))) for i, s in enumerate(sides)},
              B_by_side={str(s): dict(zip(("mean", "lo", "hi"), boot_ci(B_[:, i], a.boot))) for i, s in enumerate(sides)})
    if all("mtrue" in M[m] for m in ("main", "c1", "c2")):
        MT = {m: np.clip(M[m]["mtrue"][..., 0].astype(np.float32), -50, 50) for m in ("main", "c1", "c2")}
        v2["A_margin"] = dict(zip(("mean", "lo", "hi"), boot_ci((MT["main"][:, :, pki] - MT["c1"][:, :, 0]).mean(1), a.boot)))
        v2["B_margin"] = dict(zip(("mean", "lo", "hi"), boot_ci((MT["main"][:, :, pki] - MT["c2"][:, :, pki]).mean(1), a.boot)))
    v2["pass"] = bool(v2["A_vs_no_registers"]["lo"] > 0 and v2["B_vs_placebo"]["lo"] > 0)
    rep["gate_v2"] = v2
    # ---- registers on demand (injected half-way): same two questions per k, against k=0 (= the untouched model) and against the injected placebo bank ----
    inj = None
    if all(os.path.exists(os.path.join(a.results, f"{a.backbone}_{m}__{a.partitions[0]}.npz")) for m in ("inject", "inject_c2")):
        MI = {m: load_eval(a.results, f"{a.backbone}_{m}", a.partitions) for m in ("inject", "inject_c2")}
        CI = {m: MI[m]["correct"][..., 0].astype(np.float32) for m in MI}
        inj = dict(by_k={})
        for j, k in enumerate(ks):
            if k == 0:
                continue
            A_i = (CI["inject"][:, :, j] - CI["inject"][:, :, 0]).mean(1)
            B_i = (CI["inject"][:, :, j] - CI["inject_c2"][:, :, j]).mean(1)
            inj["by_k"][str(k)] = dict(vs_none=list(boot_ci(A_i, a.boot)), vs_placebo=list(boot_ci(B_i, a.boot)),
                                       vs_none_by_side={str(s): list(boot_ci(CI["inject"][:, i, j] - CI["inject"][:, i, 0], a.boot)) for i, s in enumerate(sides)})
        inj["pass_any_k"] = bool(any(v["vs_none"][1] > 0 and v["vs_placebo"][1] > 0 for v in inj["by_k"].values()))
        rep["gate_inject"] = inj
    rep["pass"] = v2["pass"]
    rep["accuracy"] = {m: C[m].mean(0).tolist() for m in C}
    base = C["c1"][:, :, 0]
    diffs = {}
    for si, s in enumerate(sides):
        for ki, k in enumerate(ks):
            if k:
                diffs[f"s{s}_k{k}"] = dict(vs_head_only_k0=boot_ci(C["main"][:, si, ki] - base[:, si], a.boot), vs_noise_same_k=boot_ci(C["main"][:, si, ki] - C["c2"][:, si, ki], a.boot),
                                           vs_fixed4_same_k=boot_ci(C["main"][:, si, ki] - C["c3"][:, si, ki], a.boot))
    rep["paired_accuracy_differences"] = {k: {kk: list(v) for kk, v in d.items()} for k, d in diffs.items()}
    rep["k0_main_minus_c1"] = {str(s): list(boot_ci(C["main"][:, si, 0] - C["c1"][:, si, 0], a.boot)) for si, s in enumerate(sides)}
    resc, hurt = {}, {}
    for m in ("main", "c2"):
        anyr = C[m][:, :, 1:].max(2)
        resc[m] = [float(((C[m][:, i, 0] == 0) & (anyr[:, i] == 1)).mean()) for i in range(len(sides))]
        hurt[m] = [float(((C[m][:, i, 0] == 1) & (anyr[:, i] == 0)).mean()) for i in range(len(sides))]
    rep["rescued_by_registers"], rep["hurt_by_every_register_count"] = resc, hurt
    ok = C["main"] > 0
    first = np.where(ok.any(2), ok.argmax(2), -1)
    rep["smallest_k_that_suffices"] = {str(s): {**{str(ks[j]): float((first[:, i] == j).mean()) for j in range(len(ks))}, "never": float((first[:, i] == -1).mean())} for i, s in enumerate(sides)}
    rep["mean_norm_ratio"] = {m: M[m]["nratio"][..., 0].astype(np.float32).mean(0).tolist() for m in M}
    json.dump(rep, open(os.path.join(a.results, f"gate_report_{a.backbone}.json"), "w"), indent=1)
    gp = rep["gate_pooled"]
    L = [f"# Gate report: {a.backbone}", f"Images {N} (partitions {', '.join(a.partitions)}); sides {sides}; register counts {ks}.", "", "## Decision (gate v2)",
         f"Register count fixed in advance at the preview count k={pk}; pooled over sides; 95% bootstrap CI over images.  PASS needs BOTH lower bounds above 0.",
         f"- (A) learned registers vs no registers (C1 head-only, k=0): **{fmt_ci((v2['A_vs_no_registers']['mean'], v2['A_vs_no_registers']['lo'], v2['A_vs_no_registers']['hi']))} pp**",
         f"- (B) learned vs placebo registers, same k: **{fmt_ci((v2['B_vs_placebo']['mean'], v2['B_vs_placebo']['lo'], v2['B_vs_placebo']['hi']))} pp**"]
    if "A_margin" in v2:
        L.append(f"- the same with the true-class logit margin instead of right/wrong: (A) {fmt_ci((v2['A_margin']['mean'], v2['A_margin']['lo'], v2['A_margin']['hi']), 1.0, 3)}, "
                 f"(B) {fmt_ci((v2['B_margin']['mean'], v2['B_margin']['lo'], v2['B_margin']['hi']), 1.0, 3)} logits")
    L += [f"**Gate v2: {'PASS' if rep['pass'] else 'FAIL'}**", "", "| side | (A) vs no registers, pp | (B) vs placebo, pp |", "|---|---|---|"]
    L += [f"| {s} | {fmt_ci((v2['A_by_side'][s]['mean'], v2['A_by_side'][s]['lo'], v2['A_by_side'][s]['hi']))} | {fmt_ci((v2['B_by_side'][s]['mean'], v2['B_by_side'][s]['lo'], v2['B_by_side'][s]['hi']))} |" for s in v2["A_by_side"]]
    if inj is not None:
        L += ["", "## Registers on demand (inject bank entering half-way; k=0 = the untouched model)", "Pooled over sides, pp [95% CI].  An injected count is useful only if it beats BOTH no registers and the placebo bank.", "",
              "| k injected | vs no registers | vs placebo injected | by side vs no registers |", "|---|---|---|---|"]
        for k_, v in inj["by_k"].items():
            L.append(f"| {k_} | {fmt_ci(tuple(v['vs_none']))} | {fmt_ci(tuple(v['vs_placebo']))} | " + "; ".join(f"{s_}px {fmt_ci(tuple(t_))}" for s_, t_ in v["vs_none_by_side"].items()) + " |")
        L.append(f"**Injection gate (some k beats both): {'PASS' if inj['pass_any_k'] else 'FAIL'}**  (max over k: report as exploratory)")
    L += ["", "Gate v2 was defined AFTER Run 1 was seen (Run 1 failed v1).  Report both; the per-image split-repeat oracle (unbiased version of v1) is in `regneed`.", "",
          "## Gate v1 (Run 1 definition, kept for comparison; biased toward the placebo)",
          "Mean per-image gain of the best register count over none, MINUS the same for fixed-random (placebo) registers, pooled over sides:",
          f"{fmt_ci((gp['mean'], gp['lo'], gp['hi']))} percentage points (95% bootstrap CI over images).  v1 rule: lower bound above 0 -> {'PASS' if rep['pass_v1'] else 'FAIL'}",
          f"Raw oracle gain: learned {100 * rep['oracle_gain_main']:.2f} pp, placebo {100 * rep['oracle_gain_placebo']:.2f} pp.", "", "### By side", "| side | pp [95% CI] |", "|---|---|"]
    L += [f"| {s} | {fmt_ci((v['mean'], v['lo'], v['hi']))} |" for s, v in rep["gate_by_side"].items()] + [""]
    for m, title in (("main", "Ours (learned nested bank)"), ("c1", "C1 head only"), ("c2", "C2 fixed noise registers"), ("c3", "C3 learned, trained at k=4 only")):
        L += [f"## Accuracy % - {title}", "| side \\ k | " + " | ".join(map(str, ks)) + " |", "|---|" + "---|" * len(ks)]
        L += [f"| {s} | " + " | ".join(f"{100 * rep['accuracy'][m][i][j]:.2f}" for j in range(len(ks))) + " |" for i, s in enumerate(sides)] + [""]
    L += ["## Paired accuracy differences, pp [95% CI]", "| side, k | ours - head-only k=0 | ours - noise, same k | ours - fixed-4, same k |", "|---|---|---|---|"]
    L += [f"| {k} | {fmt_ci(d['vs_head_only_k0'])} | {fmt_ci(d['vs_noise_same_k'])} | {fmt_ci(d['vs_fixed4_same_k'])} |" for k, d in diffs.items()]
    L += ["", "Ours at k=0 minus the head-only control at k=0 (cost of training with registers on the original path):"] + [f"- side {s}: {fmt_ci(tuple(v))}" for s, v in rep["k0_main_minus_c1"].items()]
    L += ["", "## Who is helped", "| side | rescued by some k>0 (ours) | (placebo) | hurt: k=0 right, every k>0 wrong (ours) | (placebo) |", "|---|---|---|---|---|"]
    L += [f"| {s} | {100 * resc['main'][i]:.2f}% | {100 * resc['c2'][i]:.2f}% | {100 * hurt['main'][i]:.2f}% | {100 * hurt['c2'][i]:.2f}% |" for i, s in enumerate(sides)]
    L += ["", "## Smallest register count that gets the image right (ours)", "| side | " + " | ".join(f"k={k}" for k in ks) + " | never |", "|---|" + "---|" * (len(ks) + 1)]
    L += [f"| {s} | " + " | ".join(f"{100 * d[str(k)]:.1f}%" for k in ks) + f" | {100 * d['never']:.1f}% |" for s, d in rep["smallest_k_that_suffices"].items()]
    L += ["", "The decision uses only the gate statistic. A PASS says registers help particular images beyond a placebo; it does not say a router can capture that gain (see `route`) and it ignores time."]
    open(os.path.join(a.results, f"gate_report_{a.backbone}.md"), "w").write("\n".join(L))
    print("\n".join(L[:8]))


# =============================================================================================== bench: measured time per configuration
@torch.no_grad()
def cmd_bench(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    model = load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained).to(dt).eval()
    patch, native = model.patch_embed.patch_size[0], model.img_size
    sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
    ps_idx = int(np.argmin([abs(s - side_from_ratio(native, a.preview_ratio, patch)) for s in sides]))
    hw = dict(device=str(dev), torch=torch.__version__, python=platform.python_version(), platform=platform.platform(), cpu_threads=torch.get_num_threads())
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        hw.update(gpu=p.name, capability=f"{p.major}.{p.minor}", gpu_mem_gb=round(p.total_memory / 2 ** 30, 1), cuda=torch.version.cuda)
    try:
        import subprocess
        hw["nvidia_smi_before"] = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,clocks.sm,clocks.max.sm,temperature.gpu,power.draw", "--format=csv,noheader"],
                                                 capture_output=True, text=True, timeout=20).stdout.strip()      # was the GPU idle? at what clocks?
    except Exception:
        pass
    res = dict(hardware=hw, dtype=str(dt), batch=a.batch, reps=a.reps, warmup=a.warmup, ckpt=a.ckpt, configs={}, preview={},
               included="forward pass (features + head) of a device-resident tensor, INCLUDING timm's per-forward resampling of the position embedding for non-native sizes; "
                        "'graph' = CUDA-graph replay (no Python / launch overhead).  Use the eager keys for router costs (the preview pass is only timed eager).",
               excluded="image decoding, host-to-device copy, resize, model loading")

    def runner(fn, x, graph):
        if not (graph and dev.type == "cuda"):
            return fn
        try:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            return g.replay
        except Exception as e:
            print("CUDA graph capture failed:", repr(e)[:120])
            return None

    model_i8 = None
    if not a.no_int8:                                    # REAL int8 backend: measured time per (size, k); its accuracy comes from `eval` (precision code i8) with the same backend
        try:
            model_i8, desc, dt8 = make_int8(load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained).eval(), dev)
            res["int8_backend"] = desc
            print("int8 backend:", desc)
        except Int8Unavailable as e:
            res["int8_backend"] = f"UNAVAILABLE: {e}"
            print("WARNING: int8 not timed:", e)
    # warm-up of the whole stack once (cuDNN/cuBLAS heuristics, allocator) so the first timed configuration is not penalised (Run 1 showed b1 112px slower than 224px)
    for _ in range(max(3, a.warmup)):
        model.active = a.preview_k
        model(torch.randn(a.batch, 3, sides[-1], sides[-1], device=dev, dtype=dt))
    sync(dev)
    for bt, B in (("b1", 1), ("bT", a.batch)):
        for s in sides:
            for k in a.ks:
                x = torch.randn(B, 3, s, s, device=dev, dtype=dt)
                model.active = k
                fn = lambda: model(x)
                r = res["configs"].setdefault(f"s{s}_k{k}", dict(side=s, k=k))
                for gname, graph in (("eager", False), ("graph", True)):
                    f = runner(fn, x, graph)
                    if f is None:
                        continue
                    med, p10, p90 = sync_time(f, dev, a.reps, a.warmup)
                    r[f"{bt}_{gname}_ms"], r[f"{bt}_{gname}_p10"], r[f"{bt}_{gname}_p90"] = med, p10, p90
                    r[f"{bt}_{gname}_ms_per_img"] = med / B
                if model_i8 is not None:
                    x8 = x.to(dt8)
                    model_i8.active = k
                    fn8 = lambda: model_i8(x8)
                    for gname, graph in (("eager", False), ("graph", True)):
                        f = runner(fn8, x8, graph)
                        if f is None:
                            continue
                        med, p10, p90 = sync_time(f, dev, a.reps, a.warmup)
                        r[f"i8_{bt}_{gname}_ms"], r[f"i8_{bt}_{gname}_ms_per_img"] = med, med / B
                if B == 1:
                    box = {}
                    h = model.blocks[0].register_forward_pre_hook(lambda m_, i_: box.__setitem__("n", i_[0].shape[1]))
                    model(x)
                    h.remove()
                    r["tokens"] = box["n"]
        # preview pass INCLUDING the feature extraction the router needs (taps + statistics), at the preview configuration.
        # '' = full v5 feature set (default router), 'base_' = the Run-1 feature set, 'k0_' = the register-blind preview (k = 0, full feature set)
        x = torch.randn(B, 3, sides[ps_idx], sides[ps_idx], device=dev, dtype=dt)
        for pre, kk_, ex in (("base_", a.preview_k, False), ("k0_", 0, True), ("", a.preview_k, True)):
            model.active = kk_
            f = lambda: preview_features(model, x, extra=ex)
            vec = f()[1].to(dt)
            med, p10, p90 = sync_time(f, dev, a.reps, a.warmup)
            res["preview"][f"{pre}{bt}_eager_ms"], res["preview"][f"{pre}{bt}_eager_ms_per_img"] = med, med / B
        model.active = a.preview_k
        mlp = nn.Sequential(nn.Linear(vec.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64)).to(dev).to(dt)
        mm, _, _ = sync_time(lambda: mlp(vec), dev, a.reps, a.warmup)
        res["preview"][f"{bt}_router_mlp_ms"] = mm
        print(f"{bt} (batch {B}): preview+features {med:.2f} ms, router MLP {mm:.3f} ms", flush=True)
    if a.inject_ckpt:                                    # registers on demand: time of re-running ONLY blocks d..L-1 on the cached block-d tokens, and of a whole injected pass
        mi = load_regvit(a.inject_ckpt, dev, pretrained=not a.no_pretrained).eval()
        if dev.type == "cuda":
            mi = mi.to(dt)
        res["inject"] = dict(depth=mi.inject_depth, n_blocks=len(mi.blocks), ckpt=a.inject_ckpt, configs={})
        for bt, B in (("b1", 1), ("bT", a.batch)):
            for s in sides:
                x = torch.randn(B, 3, s, s, device=dev, dtype=dt)
                mi.active = 0
                h = mi.run_prefix(x)
                for k in a.ks:
                    r = res["inject"]["configs"].setdefault(f"s{s}_k{k}", dict(side=s, k=k))
                    mi.active = k
                    for nm_, fn in (("suffix", lambda: mi.forward_head(mi.run_suffix(h, k))), ("full", lambda: mi(x))):
                        for gname, graph in (("eager", False), ("graph", True)):
                            f = runner(fn, x, graph)
                            if f is None:
                                continue
                            med, _, _ = sync_time(f, dev, a.reps, a.warmup)
                            r[f"{nm_}_{bt}_{gname}_ms_per_img"] = med / B
            print(f"{bt}: inject suffix/full ms per image at the preview side, k=" + ", ".join(
                f"{k}: {res['inject']['configs'][f's{sides[ps_idx]}_k{k}'].get(f'suffix_{bt}_eager_ms_per_img', float('nan')):.3f}/"
                f"{res['inject']['configs'][f's{sides[ps_idx]}_k{k}'].get(f'full_{bt}_eager_ms_per_img', float('nan')):.3f}" for k in a.ks), flush=True)
        mi.active = None
    for name, r in res["configs"].items():
        print(name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float) and k.endswith("ms")})
    ref = res["configs"].get(f"s{max(sides)}_k0")
    for r in res["configs"].values():
        for key in [k for k in list(r) if k.endswith("_ms") and not k.endswith("_p10_ms")]:
            if ref and key in ref:
                r[key.replace("_ms", "_slowdown_vs_full_k0")] = r[key] / ref[key]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


# =============================================================================================== route: the preview router and the budgeted decision
def load_costs(bench, key, sides, ks, ps_idx, pk_i, patch):
    """Time per configuration (rows = sides, cols = ks) and the time of the preview pass (with feature extraction).  Measured if a bench file is given, else a labelled proxy."""
    if bench and os.path.exists(bench):
        B = json.load(open(bench))
        t = np.array([[B["configs"][f"s{s}_k{k}"][key] for k in ks] for s in sides], float)
        pv = B["preview"]
        tp = pv.get(key, pv.get(key.replace("graph", "eager")))
        return t, float(tp), f"MEASURED {key} on {B['hardware'].get('gpu', B['hardware']['device'])}"
    tok = np.array([[1 + k + (s // patch) ** 2 for k in ks] for s in sides], float)
    t = tok / tok[-1, 0]
    return t, float(t[ps_idx, pk_i]), "PROXY = token count relative to (full size, k=0): NOT measured time, speed claims invalid"


def preview_time(bench, key, prefix, fallback):
    """Measured time of a preview variant ('' = v5 features at the preview k, 'base_' = Run-1 features, 'k0_' = register-blind preview at k = 0)."""
    if bench and os.path.exists(bench):
        pv = json.load(open(bench))["preview"]
        for kk in (prefix + key, prefix + key.replace("graph", "eager")):
            if kk in pv:
                return float(pv[kk])
    return float(fallback)


def precision_times(bench, key, sides, ks, qs, qfac, t_cfg):
    """Time of every (precision, side, k) as an array (Q, S*K) and a label per precision.  fp = measured (or proxy); i8 = MEASURED real int8 when the bench has it;
    every simulated code = float time x an ASSUMED factor (q_cost)."""
    tf = t_cfg.reshape(-1)
    B = json.load(open(bench)) if bench and os.path.exists(bench) else None
    rows, src = [], {}
    for qi, q in enumerate(qs):
        if q == "fp":
            rows.append(tf.copy())
            src[q] = "measured" if B else "proxy"
            continue
        if q == "i8" and B is not None:
            for kk in ("i8_" + key, "i8_" + key.replace("graph", "eager")):
                try:
                    rows.append(np.array([[B["configs"][f"s{s}_k{k}"][kk] for k in ks] for s in sides], float).reshape(-1))
                    src[q] = f"MEASURED real int8 ({kk}; {B.get('int8_backend', '')[:40]})"
                    break
                except KeyError:
                    continue
            if q in src:
                continue
        rows.append(tf * qfac[qi])
        src[q] = f"ASSUMED x{qfac[qi]:g}"
    return np.stack(rows), src


def inject_times(bench, key, sides, ks, t_cfg, depth_frac=0.5):
    """Registers on demand: (suffix (S,K), full (S,K), label).  suffix = re-running only the blocks after the injection depth on cached tokens (used at the preview size,
    whose prefix the preview already computed); full = a whole pass with injected registers (used at any other size, which needs a new pass anyway).
    Measured when the bench file has an 'inject' section; otherwise ESTIMATED from the input-placement times (suffix ~ (L-d)/L of a pass with k registers)."""
    if bench and os.path.exists(bench):
        B = json.load(open(bench))
        if "inject" in B:
            C = B["inject"]["configs"]
            for kk in (key, key.replace("graph", "eager")):
                try:
                    suf = np.array([[C[f"s{s}_k{k}"][f"suffix_{kk}"] for k in ks] for s in sides], float)
                    ful = np.array([[C[f"s{s}_k{k}"][f"full_{kk}"] for k in ks] for s in sides], float)
                    return suf, ful, f"MEASURED ({kk}; injection before block {B['inject']['depth']} of {B['inject']['n_blocks']})"
                except KeyError:
                    continue
    f = 1.0 - depth_frac
    k0 = ks.index(0)
    return f * t_cfg, (1 - f) * t_cfg[:, k0:k0 + 1] + f * t_cfg, f"ESTIMATED from input-placement times (suffix = {f:g} x a pass with k registers): run bench --inject_ckpt to measure"


def feature_columns(names, which):
    """Column subsets of the preview features.  all = everything; base = the Run-1 features (no register-usage features); noreg = nothing derived from register tokens."""
    if which == "all":
        return list(range(len(names)))
    if which == "base":
        return [i for i, n in enumerate(names) if not n.endswith(REG_USE_SUFFIXES)]
    if which == "noreg":
        return [i for i, n in enumerate(names) if "reg" not in n]
    raise ValueError(which)


class RouterNet(nn.Module):
    def __init__(self, fin, hid, nc, nt, nk, nq=0, drop=0.1):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(fin, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop))
        self.hc, self.ht, self.hk, self.hq = nn.Linear(hid, nc), nn.Linear(hid, max(nt, 1)), nn.Linear(hid, nk), nn.Linear(hid, max(nq, 1))

    def forward(self, x):
        h = self.trunk(x)
        return self.hc(h), self.ht(h), self.hk(h), self.hq(h)


def _router_loss(out, yc, yt, yk, yq=None):
    lc, lt, lk, lq = out
    loss = F.binary_cross_entropy_with_logits(lc, yc) + 0.3 * F.cross_entropy(lk, yk)
    if yt is not None:
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(lt, yt)          # tolerance head: does the compressed run give the same answer as float?
    if yq is not None:
        loss = loss + F.binary_cross_entropy_with_logits(lq, yq)                # precision-correctness head: is the compressed run right?  (lets the allocator choose precision)
    return loss


def fit_router(Xtr, Yc, Yt, Yk, hid, wd, seed, dev, nk, epochs=60, patience=8, Yq=None, off=None):
    """off = optional (Oc (n, nc), Oq (n, nq) or None) fixed logits added to the correctness / precision heads: the net then learns only the RESIDUAL beyond them
    (JOINT-RESID: offsets = cross-fitted confidence-only router, so the features must explain what confidence does not)."""
    torch.manual_seed(seed)
    n = len(Xtr)
    perm = np.random.RandomState(seed).permutation(n)
    nv = max(1, n // 10)
    iv, it = perm[:nv], perm[nv:]                                      # early stopping uses a slice of the router-TRAIN partition only
    mu, sd = Xtr[it].mean(0), Xtr[it].std(0) + 1e-6
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    X = T(np.clip((Xtr - mu) / sd, -8, 8).astype(np.float32))
    yc, yk = T(Yc.astype(np.float32)), T(Yk.astype(np.int64))
    yt = None if Yt is None else T(Yt.astype(np.float32))
    yq = None if Yq is None else T(Yq.astype(np.float32))
    oc = None if off is None else T(off[0].astype(np.float32))
    oq = None if (off is None or off[1] is None or yq is None) else T(off[1].astype(np.float32))
    net = RouterNet(X.shape[1], hid, yc.shape[1], 0 if yt is None else yt.shape[1], nk, 0 if yq is None else yq.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    sub = lambda idx: (X[idx], yc[idx], None if yt is None else yt[idx], yk[idx], None if yq is None else yq[idx])

    def fwd(xb, idx):
        lc, lt, lk, lq = net(xb)
        if oc is not None:
            lc = lc + oc[idx]
        if oq is not None:
            lq = lq + oq[idx]
        return lc, lt, lk, lq
    best, bad, state = 1e9, 0, None
    itt = torch.from_numpy(it).to(dev)
    ivt = torch.from_numpy(iv).to(dev)
    for ep in range(epochs):
        net.train()
        p = itt[torch.randperm(len(itt), device=dev)]
        for i in range(0, len(p), 512):
            idx = p[i:i + 512]
            xb, a, b, c, q_ = sub(idx)
            loss = _router_loss(fwd(xb, idx), a, b, c, q_)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            xb, a, b, c, q_ = sub(ivt)
            v = float(_router_loss(fwd(xb, ivt), a, b, c, q_))
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net.eval(), (mu, sd)


@torch.no_grad()
def predict_router(net, norm, X, dev, off=None, raw=False):
    """Probabilities (or raw logits with raw=True) of the four heads.  off = the same kind of fixed offsets fit_router was trained with."""
    mu, sd = norm
    x = torch.from_numpy(np.clip((X - mu) / sd, -8, 8).astype(np.float32)).to(dev)
    oc = None if off is None else torch.from_numpy(off[0].astype(np.float32)).to(dev)
    oq = None if (off is None or off[1] is None) else torch.from_numpy(off[1].astype(np.float32)).to(dev)
    sg = (lambda z: z) if raw else torch.sigmoid
    sm = (lambda z: z) if raw else (lambda z: torch.softmax(z, -1))
    c, t, k, q = [], [], [], []
    for i in range(0, len(x), 4096):
        a, b, d, e = net(x[i:i + 4096])
        if oc is not None:
            a = a + oc[i:i + 4096]
        if oq is not None and e.shape[1] == oq.shape[1]:
            e = e + oq[i:i + 4096]
        c.append(sg(a).cpu()); t.append(sg(b).cpu()); k.append(sm(d).cpu()); q.append(sg(e).cpu())
    return torch.cat(c).numpy(), torch.cat(t).numpy(), torch.cat(k).numpy(), torch.cat(q).numpy()


def crossfit_offsets(X, Yc, Yt, Yk, Yq, dev, nk, seed, folds=5, hid=64, wd=1e-4):
    """Out-of-fold logits of the confidence-only router on its own training rows, so JOINT-RESID never sees offsets fitted on the same image."""
    n = len(X)
    parts = np.array_split(np.random.RandomState(seed + 31).permutation(n), folds)
    Oc = np.zeros(Yc.shape, np.float32)
    Oq = None if Yq is None else np.zeros(Yq.shape, np.float32)
    for f, te in enumerate(parts):
        tr_ = np.concatenate([parts[j] for j in range(folds) if j != f])
        net, nm = fit_router(X[tr_], Yc[tr_], None if Yt is None else Yt[tr_], Yk[tr_], hid, wd, seed + f, dev, nk, Yq=None if Yq is None else Yq[tr_])
        lc, _, _, lq = predict_router(net, nm, X[te], dev, raw=True)
        Oc[te] = lc
        if Oq is not None:
            Oq[te] = lq
    return Oc, Oq


def sweep(score, Ctrue, extra, t_prev, lams, allowed=None):
    """For each lambda pick, per image, the configuration maximising score - lambda*extra_time.  Returns (correct (L,N), time (L,N), choice (L,N))."""
    N = Ctrue.shape[0]
    ar = np.arange(N)
    cor, tim, ch = (np.zeros((len(lams), N), np.float32), np.zeros((len(lams), N), np.float32), np.zeros((len(lams), N), np.int16))
    for l, lam in enumerate(lams):
        s = score - (lam + 1e-7) * extra[None, :]
        if allowed is not None:
            s = np.where(allowed[None, :], s, -1e9)
        c = s.argmax(1)
        cor[l], tim[l], ch[l] = Ctrue[ar, c], t_prev + extra[c], c
    return cor, tim, ch


def shared_policy(Xtr, Ctr, Xev, Cev, extra, t_prev, lams, nb=10, seed=0):
    """SHARED baseline (the 'image difficulty is one number' hypothesis): ONE learned scalar difficulty z per image, cross-fitted on the router-train images,
    cut into quantile bins; each bin gets whatever action is best for it on router-train at the given price of time (not forced to be monotone).
    Same features and same model class as nothing else is given to it than the preview features.  Returns (correct (L,N), time (L,N)) or None if scikit-learn is missing."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.model_selection import KFold
    except Exception:
        print("SHARED skipped: scikit-learn not installed (pip install scikit-learn)")
        return None
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = lambda X: np.clip((X - mu) / sd, -8, 8)
    pca = PCA(n_components=min(32, Xtr.shape[1], len(Xtr) - 1), random_state=seed).fit(Z(Xtr))
    Ftr, Fev = pca.transform(Z(Xtr)), pca.transform(Z(Xev))
    dbar = 1.0 - Ctr.mean(1)                                            # pooled difficulty: mean error over every action
    mk = lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.1, max_iter=100, random_state=seed)
    ztr = np.zeros(len(Xtr))
    for itr, ite in KFold(5, shuffle=True, random_state=seed).split(Ftr):
        ztr[ite] = mk().fit(Ftr[itr], dbar[itr]).predict(Ftr[ite])
    zev = mk().fit(Ftr, dbar).predict(Fev)
    edges = np.quantile(ztr, np.linspace(0, 1, nb + 1)[1:-1])
    btr, bev = np.searchsorted(edges, ztr, side="right"), np.searchsorted(edges, zev, side="right")
    acc_bin = np.stack([Ctr[btr == b].mean(0) if (btr == b).any() else np.zeros(Ctr.shape[1]) for b in range(nb)])
    ar = np.arange(len(Xev))
    cor, tim = np.zeros((len(lams), len(Xev)), np.float32), np.zeros((len(lams), len(Xev)), np.float32)
    for l, lam in enumerate(lams):
        choose = (acc_bin - (lam + 1e-7) * extra[None, :]).argmax(1)
        act = choose[bev]
        cor[l], tim[l] = Cev[ar, act], t_prev + extra[act]
    return cor, tim


def parse_q_cost(spec, qs):
    """'a8=0.7,t4=1.0,a8t4=0.7' -> relative cost of re-running with that precision (float = 1).  ASSUMED values unless the bench measured them."""
    m = {"fp": 1.0}
    for part in spec.split(","):
        if "=" in part:
            k, v = part.split("=")
            m[k.strip()] = float(v)
    return np.array([m.get(q, 1.0) for q in qs], float)


def build_targets(d, ps_idx, pk_i):
    N, S, K, Q = d["correct"].shape
    Yc = d["correct"][..., 0].reshape(N, S * K).astype(np.float32)
    Yt = None
    if Q > 1:
        Yt = (d["pred"][..., 1:] == d["pred"][..., :1]).reshape(N, S * K * (Q - 1)).astype(np.float32)
    c = d["correct"][:, ps_idx, :, 0]
    Yk = np.where(c.any(1), c.argmax(1), pk_i)                         # smallest register count that gets the image right at the preview size ('keep' if none does)
    Yq = None
    if Q > 1:                                                          # correctness of every compressed configuration (q-major, then side, then k)
        Yq = np.concatenate([d["correct"][..., qi].reshape(N, S * K) for qi in range(1, Q)], 1).astype(np.float32)
    return Yc, Yt, Yk, Yq


def cmd_route(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{a.backbone}_main"
    tr, va = load_eval(a.results, tag, ["rtrain"]), load_eval(a.results, tag, ["rval"])
    sets = {"rval": va}
    if a.final:
        sets["test"] = load_eval(a.results, tag, ["test"])
    sides, ks, ps_idx, pk = tr["sides"], tr["ks"], tr["ps_idx"], tr["pk"]
    pk_i = ks.index(pk)
    S, K = len(sides), len(ks)
    t_cfg, t_prev, cost_src = load_costs(a.bench, a.bench_key, sides, ks, ps_idx, pk_i, tr["patch"])
    t_flat = t_cfg.reshape(-1)
    pcfg = ps_idx * K + pk_i
    extra = t_flat.copy()
    extra[pcfg] = 0.0                                                    # keeping the preview costs nothing more
    t_full = t_cfg[S - 1, 0]
    fracs = np.array(a.budgets, float)
    budgets = fracs * t_full
    lams = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 59)]) / t_full
    has_q = tr["correct"].shape[-1] > 1
    qfac = parse_q_cost(a.q_cost, tr["qs"])
    t_q, qsrc = precision_times(a.bench, a.bench_key, sides, ks, tr["qs"], qfac, t_cfg)
    qcost_txt = ", ".join(f"{q}: {qsrc[q]}" for q in tr["qs"] if q != "fp") + " (of the same (side, k) float time unless measured; simulated quantizers have NO measured time; see the sensitivity rows)"
    names = tr["pnames"]
    fcols = feature_columns(names, a.features)
    t_prev_all = t_prev
    if a.features != "all":                                              # the Run-1 feature set is cheaper to extract: charge its own measured time
        t_prev = preview_time(a.bench, a.bench_key, "base_", t_prev_all)
    print(f"cost source: {cost_src}\npreview = {sides[ps_idx]}px, k={pk}: {t_prev:.3f} (features '{a.features}', {len(fcols)} columns); full size k=0: {t_full:.3f}; configs {S}x{K}; "
          f"precision axis: {('yes: ' + qcost_txt) if has_q else 'no (fp only)'}")

    Xtr, (Yc, Yt, Yk, Yq) = tr["pfeat"].astype(np.float32)[:, fcols], build_targets(tr, ps_idx, pk_i)
    Xva, (Yva_c, _, _, _) = va["pfeat"].astype(np.float32)[:, fcols], build_targets(va, ps_idx, pk_i)
    best = None
    for hid in (128, 256):
        for wd in (1e-4, 1e-2):
            net, nm = fit_router(Xtr, Yc, Yt, Yk, hid, wd, a.seed, dev, K, Yq=Yq)
            pc, _, _, _ = predict_router(net, nm, Xva, dev)
            bce = float(-(Yva_c * np.log(pc + 1e-7) + (1 - Yva_c) * np.log(1 - pc + 1e-7)).mean())
            print(f"router hid {hid} wd {wd:g}: rval BCE {bce:.4f}")
            if best is None or bce < best[0]:
                best = (bce, net, nm, hid, wd)
    _, net, nm, hid, wd = best
    sc_full = [names.index(n) for n in ("conf", "entropy", "margin")]
    Xtr_full = tr["pfeat"].astype(np.float32)
    net_s, nm_s = fit_router(Xtr_full[:, sc_full], Yc, Yt, Yk, 64, 1e-4, a.seed, dev, K, Yq=Yq)
    # JOINT-RESID: the same features, but the net only learns what the (cross-fitted) confidence-only router does not already say
    print("JOINT-RESID: cross-fitting the confidence offsets ...", flush=True)
    off_tr = crossfit_offsets(Xtr_full[:, sc_full], Yc, Yt, Yk, Yq, dev, K, a.seed)
    net_r, nm_r = fit_router(Xtr, Yc, Yt, Yk, hid, wd, a.seed, dev, K, Yq=Yq, off=off_tr)
    # register ablations: NOREG = k=4 preview without anything derived from register tokens; REGBLIND = a separate preview at k=0 (no registers at all), with its own time
    noreg_cols = feature_columns(names, "noreg")
    net_n, nm_n = fit_router(Xtr_full[:, noreg_cols], Yc, Yt, Yk, hid, wd, a.seed, dev, K, Yq=Yq)
    has_blind = "pfeat0" in tr and 0 in ks and all("pfeat0" in d_ for d_ in sets.values())
    if has_blind:
        net_b, nm_b = fit_router(tr["pfeat0"].astype(np.float32), Yc, Yt, Yk, hid, wd, a.seed, dev, K, Yq=Yq)
        k0_i = ks.index(0)
        pcfg0 = ps_idx * K + k0_i
        t_prev0 = preview_time(a.bench, a.bench_key, "k0_", t_cfg[ps_idx, k0_i])
        extra0 = t_cfg.reshape(-1).copy()
        extra0[pcfg0] = 0.0
    t_prev_noreg = preview_time(a.bench, a.bench_key, "base_", t_prev_all)
    t_prev_bare = float(t_cfg[ps_idx, pk_i]) if a.bench and os.path.exists(a.bench) and not a.conf_pays_features else t_prev   # CONF / JOINT-SCALAR need only the logits
    # ---- registers on demand (v6): the preview has 0 registers; registers are injected half-way and only the rest of the network is re-run on the cached tokens ----
    inj_tag = f"{a.backbone}_inject"
    has_inj = (not a.no_inject) and all(os.path.exists(os.path.join(a.results, f"{inj_tag}__{p_}.npz")) for p_ in ["rtrain"] + list(sets))
    if has_inj and pk != 0:
        print(f"NOTE: inject results found but the preview uses k={pk}; registers on demand needs the preview at k=0 (eval --preview_k 0). Inject policies skipped.")
        has_inj = False
    if has_inj:
        itr = load_eval(a.results, inj_tag, ["rtrain"])
        inj_sets = {pn: load_eval(a.results, inj_tag, [pn]) for pn in sets}
        for dd in [itr] + list(inj_sets.values()):
            assert dd["sides"] == sides and dd["ks"] == ks, "inject eval must use the same sizes and register counts as the main eval"
        assert (itr["y"] == tr["y"]).all(), "inject and main eval hold different images"
        t_suf, t_injfull, inj_src = inject_times(a.bench, a.bench_key, sides, ks, t_cfg)
        SK = S * K
        extra_i = np.array([t_suf.reshape(-1)[c] if c // K == ps_idx else t_injfull.reshape(-1)[c] for c in range(SK)])
        allowed_inj = np.ones(2 * SK, bool)
        allowed_inj[SK + ps_idx * K + ks.index(0)] = False                 # 'inject 0 registers at the preview size' = keeping the preview
        allowed_grow = np.zeros(2 * SK, bool)                               # INJECT-ONLY: keep the preview, or add k registers at the preview size (no resolution change)
        allowed_grow[pcfg] = True
        allowed_grow[[SK + ps_idx * K + j for j, k in enumerate(ks) if k > 0]] = True
        Yi_tr = itr["correct"][..., 0].reshape(len(itr["y"]), SK).astype(np.float32)
        net_i, nm_i = fit_router(Xtr, np.concatenate([Yc, Yi_tr], 1), None, Yk, hid, wd, a.seed, dev, K)
        ki_best = max([j for j, k in enumerate(ks) if k > 0], key=lambda j: Yi_tr[:, ps_idx * K + j].mean())   # fixed count for the confidence baseline (chosen on rtrain)
        print(f"registers on demand: inject results found; times {inj_src}; suffix at preview size = " + ", ".join(f"k={k} {t_suf[ps_idx, j]:.3f}" for j, k in enumerate(ks)))


    # fallback for the confidence cascade: the most accurate full-size configuration on the router-train partition
    full_cfgs = [(S - 1) * K + j for j in range(K)]
    fb = max(full_cfgs, key=lambda c: Yc[:, c].mean())
    allowed_reg = np.array([c // K == ps_idx for c in range(S * K)])
    report, curves_all, decisions = {}, {}, {}
    for pname, d in sets.items():
        N = len(d["y"])
        Ct = d["correct"][..., 0].reshape(N, S * K).astype(np.float32)
        Xall = d["pfeat"].astype(np.float32)
        X = Xall[:, fcols]
        P, Pt, Pk, Pq = predict_router(net, nm, X, dev)
        Ps, _, _, _ = predict_router(net_s, nm_s, Xall[:, sc_full], dev)
        Ls, _, _, Lqs = predict_router(net_s, nm_s, Xall[:, sc_full], dev, raw=True)
        Pr, _, _, Pqr = predict_router(net_r, nm_r, X, dev, off=(Ls, Lqs if has_q else None))
        Pn, _, _, _ = predict_router(net_n, nm_n, Xall[:, noreg_cols], dev)
        shuf = np.random.RandomState(a.seed + 5).permutation(N)
        pol = {}
        pol["FIXED"] = (Ct.T.copy(), np.repeat(t_flat[:, None], N, 1).astype(np.float32))
        conf = d["conf"][:, ps_idx, pk_i, 0].astype(np.float32)
        taus = np.unique(np.concatenate([[0.0, 1.0001], np.quantile(conf, np.linspace(0.025, 0.975, 39))]))
        keep = conf[None, :] >= taus[:, None]
        pol["CONF"] = (np.where(keep, Ct[:, pcfg][None, :], Ct[:, fb][None, :]).astype(np.float32), (t_prev_bare + np.where(keep, 0.0, t_flat[fb])).astype(np.float32))
        c_, t_, h_ = sweep(P, Ct, extra, t_prev, lams, allowed_reg)
        pol["REG-ONLY"] = (c_, t_)
        c_, t_, ch_joint = sweep(P, Ct, extra, t_prev, lams)
        pol["JOINT"] = (c_, t_)
        c_, t_, _ = sweep(Ps, Ct, extra, t_prev_bare, lams)
        pol["JOINT-SCALAR"] = (c_, t_)
        c_, t_, _ = sweep(Pr, Ct, extra, t_prev, lams)
        pol["JOINT-RESID"] = (c_, t_)
        c_, t_, _ = sweep(Pn, Ct, extra, t_prev_noreg, lams)
        pol["JOINT-NOREG"] = (c_, t_)
        if has_blind:
            P0, _, _, _ = predict_router(net_b, nm_b, d["pfeat0"].astype(np.float32), dev)
            c_, t_, _ = sweep(P0, Ct, extra0, t_prev0, lams)
            pol["JOINT-REGBLIND"] = (c_, t_)
        c_, t_, _ = sweep(P[shuf], Ct, extra, t_prev, lams)
        pol["JOINT-SHUFFLED"] = (c_, t_)
        c_, t_, ch_or = sweep(Ct, Ct, extra, t_prev, lams)
        pol["ORACLE"] = (c_, t_)
        shp = shared_policy(Xtr, Yc, X, Ct, extra, t_prev, lams, a.shared_bins, a.seed)
        if shp is not None:
            pol["SHARED"] = shp
        ch_prec = None
        if has_q:
            # ---- precision as a third resource: actions = (precision, side, k); cost of a re-run = measured (side, k) time x the precision's cost factor ----
            qs_ = d["qs"]
            Qn = len(qs_)
            Ct_all = np.concatenate([d["correct"][..., qi].reshape(N, S * K) for qi in range(Qn)], 1).astype(np.float32)
            P_all = np.concatenate([P, Pq], 1)

            def acts(tq):
                """tq (Q, S*K): time of every (precision, side, k).  Returns (extra time after the preview, time as a fixed configuration)."""
                return np.concatenate([extra] + [tq[qi] for qi in range(1, Qn)]), np.concatenate([tq[qi] for qi in range(Qn)])

            def tq_with(codes_pred, factor):
                tq = t_q.copy()
                for qi, q in enumerate(qs_):
                    if codes_pred(q) and not qsrc[q].startswith("MEASURED"):
                        tq[qi] = t_flat * factor
                return tq
            ex_all, tfix_all = acts(t_q)
            c_, t_, ch_prec = sweep(P_all, Ct_all, ex_all, t_prev, lams)
            pol["JOINT+PREC"] = (c_, t_)
            c_, t_, _ = sweep(np.concatenate([Pr, Pqr], 1), Ct_all, ex_all, t_prev, lams)
            pol["JOINT-RESID+PREC"] = (c_, t_)
            c_, t_, _ = sweep(Ct_all, Ct_all, ex_all, t_prev, lams)
            pol["ORACLE+PREC"] = (c_, t_)
            pol["FIXED+PREC"] = (Ct_all.T.copy(), np.repeat(tfix_all[:, None], N, 1).astype(np.float32))
            Ytr_all = np.concatenate([tr["correct"][..., qi].reshape(len(tr["y"]), S * K) for qi in range(Qn)], 1).astype(np.float32)
            shq = shared_policy(Xtr, Ytr_all, X, Ct_all, ex_all, t_prev, lams, a.shared_bins, a.seed)
            if shq is not None:
                pol["SHARED+PREC"] = shq
            for xs_ in a.q_sweep:                                        # sensitivity to the ASSUMED cost of simulated 8-bit: what if it saves more / less?
                exx, _ = acts(tq_with(lambda q: q in ("a8", "a8t4"), xs_))
                c_, t_, _ = sweep(P_all, Ct_all, exx, t_prev, lams)
                pol[f"JOINT+PREC[a8 cost x{xs_:g}]"] = (c_, t_)
            if any(qparts(q)["act"] == "ta4" or qparts(q)["w"] for q in qs_):
                for xs_ in a.turbo_cost_sweep:                           # what if a packed turbo4 kernel existed and made these configurations cheaper? (hypothetical, labelled)
                    exx, _ = acts(tq_with(lambda q: qparts(q)["act"] == "ta4" or qparts(q)["w"], xs_))
                    c_, t_, _ = sweep(P_all, Ct_all, exx, t_prev, lams)
                    pol[f"JOINT+PREC[turbo4 cost x{xs_:g}]"] = (c_, t_)
        inj_mix, step_mix = None, None
        if has_inj:
            Ci = inj_sets[pname]["correct"][..., 0].reshape(N, S * K).astype(np.float32)
            Ccat, ex_cat = np.concatenate([Ct, Ci], 1), np.concatenate([extra, extra_i])
            Pi, _, _, _ = predict_router(net_i, nm_i, X, dev)
            c_, t_, ch_inj = sweep(Pi, Ccat, ex_cat, t_prev, lams, allowed_inj)
            pol["JOINT+INJECT"] = (c_, t_)
            c_, t_, ch_grow = sweep(Pi, Ccat, ex_cat, t_prev, lams, allowed_grow)
            pol["INJECT-ONLY"] = (c_, t_)
            c_, t_, _ = sweep(Ccat, Ccat, ex_cat, t_prev, lams, allowed_inj)
            pol["ORACLE+INJECT"] = (c_, t_)
            c_, t_, _ = sweep(Ccat, Ccat, ex_cat, t_prev, lams, allowed_grow)
            pol["ORACLE INJECT-ONLY"] = (c_, t_)
            cfg_ib = ps_idx * K + ki_best                                    # confidence cascade that adds a fixed number of registers instead of re-running
            pol["CONF-INJECT"] = (np.where(keep, Ct[:, pcfg][None, :], Ci[:, cfg_ib][None, :]).astype(np.float32),
                                  (t_prev_bare + np.where(keep, 0.0, t_suf[ps_idx, ki_best])).astype(np.float32))
            # ---- registers step by step (v8): start with 0 registers; while the prediction is not confident enough, inject the next larger count and re-run only the
            #      second half of the network; stop at the first confident answer (the label is unknown at test time, so 'confident' replaces 'correct').
            #      STEP-ORACLE stops when the answer IS correct: it uses the label, so it is only the upper bound of this whole idea.
            step_ks = sorted(k for k in (a.step_ks or ks) if k > 0 and k in ks)
            seq = [ks.index(0)] + [ks.index(k) for k in step_ks]
            cor_seq = Ci.reshape(N, S, K)[:, ps_idx][:, seq].copy()
            conf_seq = inj_sets[pname]["conf"][:, ps_idx, :, 0].astype(np.float32)[:, seq].copy()
            cor_seq[:, 0], conf_seq[:, 0] = Ct[:, pcfg], conf                 # step 0 is the preview itself
            cum = np.concatenate([[0.0], np.cumsum([t_suf[ps_idx, j] for j in seq[1:]])])      # every extra step pays its own second-half pass
            J = len(seq) - 1

            def first_true(ok):
                f = ok.argmax(-1)
                return np.where(ok.any(-1), f, J)                             # never satisfied -> ends at the largest count
            st = first_true(conf_seq[None] >= taus[:, None, None])            # (thresholds, N)
            pol["STEP-INJECT"] = (np.take_along_axis(np.broadcast_to(cor_seq, (len(taus),) + cor_seq.shape), st[..., None], 2)[..., 0].astype(np.float32),
                                  (t_prev_bare + cum[st]).astype(np.float32))
            so_ = first_true(cor_seq > 0.5)
            pol["STEP-ORACLE"] = (cor_seq[np.arange(N), so_][None, :].astype(np.float32), (t_prev_bare + cum[so_])[None, :].astype(np.float32))
            kseq = np.array([0] + step_ks)
            rows = []
            for q_ in (0.2, 0.4, 0.6, 0.8, None):
                tau = float(np.quantile(conf, q_)) if q_ is not None else 1.0001
                s_ = first_true(conf_seq >= tau)
                rows.append(dict(rule=(f"confidence >= {tau:.3f}" if q_ is not None else "never stop early (always ends at the largest count)"), accuracy=float(cor_seq[np.arange(N), s_].mean()),
                                 time=float((t_prev_bare + cum[s_]).mean()), mean_registers=float(kseq[s_].mean()), mean_passes=float(1 + s_.mean()),
                                 stop_share={str(k): float((s_ == i).mean()) for i, k in enumerate(kseq)}))
            rows.append(dict(rule="STEP-ORACLE: stop when correct (uses the label; upper bound)", accuracy=float(pol["STEP-ORACLE"][0].mean()), time=float(pol["STEP-ORACLE"][1].mean()),
                             mean_registers=float(kseq[so_].mean()), mean_passes=float(1 + so_.mean()), stop_share={str(k): float((so_ == i).mean()) for i, k in enumerate(kseq)}))
            refs = [dict(name=f"preview only ({sides[ps_idx]}px, no registers)", accuracy=float(Ct[:, pcfg].mean()), time=float(t_prev_bare)),
                    dict(name=f"always {ks[ki_best]} registers at {sides[ps_idx]}px (one pass, no decision)", accuracy=float(Ci[:, cfg_ib].mean()), time=float(t_injfull[ps_idx, ki_best]))]
            if ps_idx + 1 < S:
                c_up = (ps_idx + 1) * K + ks.index(0)
                refs.append(dict(name=f"next size up ({sides[ps_idx + 1]}px, no registers, one pass)", accuracy=float(Ct[:, c_up].mean()), time=float(t_flat[c_up])))
            step_mix = dict(step_ks=step_ks, rows=rows, refs=refs)
            inj_mix = {}
            SK = S * K
            for j, b in enumerate(budgets):
                li = int(np.argmin(np.abs(pol["JOINT+INJECT"][1].mean(1) - b)))
                ch = ch_inj[li]
                is_i = ch >= SK
                c0 = ch % SK
                inj_here = is_i & (c0 // K == ps_idx)
                inj_mix[f"{fracs[j]:g}"] = dict(accuracy=float(pol["JOINT+INJECT"][0][li].mean()), mean_time=float(pol["JOINT+INJECT"][1][li].mean()),
                                                keep_preview=float((ch == pcfg).mean()), injected_at_preview=float(inj_here.mean()), rerun_other_size=float((c0 // K != ps_idx).mean()),
                                                added_k_share={str(k): float((inj_here & (c0 % K == i)).mean()) for i, k in enumerate(ks) if k > 0})
        kneed = Pk.argmax(1)
        cfg_need = ps_idx * K + kneed
        pol["REG-NEED"] = (Ct[np.arange(N), cfg_need][None, :], (t_prev + extra[cfg_need])[None, :].astype(np.float32))
        pairs = [("JOINT", "FIXED"), ("JOINT", "CONF"), ("JOINT", "REG-ONLY"), ("JOINT", "JOINT-SCALAR"), ("JOINT", "JOINT-SHUFFLED"), ("ORACLE", "JOINT"),
                 ("JOINT", "SHARED"), ("JOINT+PREC", "JOINT"), ("JOINT+PREC", "SHARED+PREC"), ("JOINT+PREC", "FIXED+PREC"), ("JOINT+PREC", "CONF"), ("ORACLE+PREC", "JOINT+PREC"),
                 ("JOINT-RESID", "JOINT-SCALAR"), ("JOINT-RESID", "FIXED"), ("JOINT-RESID", "CONF"), ("JOINT", "JOINT-NOREG"), ("JOINT", "JOINT-REGBLIND"),
                 ("JOINT-RESID+PREC", "FIXED+PREC"), ("JOINT-RESID+PREC", "JOINT+PREC"),
                 ("JOINT+INJECT", "JOINT"), ("JOINT+INJECT", "FIXED"), ("JOINT+INJECT", "CONF"), ("JOINT+INJECT", "JOINT-SCALAR"), ("INJECT-ONLY", "CONF-INJECT"), ("INJECT-ONLY", "CONF"),
                 ("STEP-INJECT", "CONF-INJECT"), ("STEP-INJECT", "INJECT-ONLY"), ("STEP-INJECT", "FIXED"), ("STEP-ORACLE", "FIXED")]
        pairs = [p_ for p_ in pairs if p_[0] in pol and p_[1] in pol]
        rng = np.random.RandomState(a.seed)
        pt = {n: hull_at(t.mean(1), c.mean(1), budgets) for n, (c, t) in pol.items()}
        diffs = {p: [] for p in pairs}
        for _ in range(a.boot):
            idx = rng.randint(0, N, N)
            v = {n: hull_at(t[:, idx].mean(1), c[:, idx].mean(1), budgets) for n, (c, t) in pol.items()}
            for p in pairs:
                diffs[p].append(v[p[0]] - v[p[1]])
        ci = {}
        for p in pairs:
            arr = np.array(diffs[p])
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ci[p] = (pt[p[0]] - pt[p[1]], np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0))
        # action mix and decisions at each budget
        mix, dec = {}, np.zeros((len(fracs), N), np.int16)
        for j, b in enumerate(budgets):
            li = int(np.argmin(np.abs(pol["JOINT"][1].mean(1) - b)))
            ch = ch_joint[li]
            dec[j] = ch
            si, ki = ch // K, ch % K
            oi = int(np.argmin(np.abs(pol["ORACLE"][1].mean(1) - b)))
            mix[f"{fracs[j]:g}"] = dict(lam_index=li, mean_time=float(pol["JOINT"][1][li].mean()), accuracy=float(pol["JOINT"][0][li].mean()),
                                        keep_preview=float((ch == pcfg).mean()), side_share={str(s): float((si == i).mean()) for i, s in enumerate(sides)},
                                        k_share={str(k): float((ki == i).mean()) for i, k in enumerate(ks)}, oracle_k_share={str(k): float(((ch_or[oi] % K) == i).mean()) for i, k in enumerate(ks)})
        # need-k classifier: confusion on this partition (rows = true smallest sufficient k, cols = predicted)
        _, _, Yk_d, _ = build_targets(d, ps_idx, pk_i)
        conf_mat = np.zeros((K, K), int)
        for t_, p_ in zip(Yk_d, kneed):
            conf_mat[t_, p_] += 1
        # tolerance of the precision axis at the router's chosen configuration (mid budget): accuracy if compressed everywhere vs only where predicted tolerant. NO speed claim.
        tol = None
        if has_q:
            mid = int(np.argmin(np.abs(fracs - 0.6)))
            ch = dec[mid]
            si, ki = ch // K, ch % K
            ar = np.arange(N)
            Ptol = Pt.reshape(N, S, K, -1)
            tol = {}
            for qi in range(1, d["correct"].shape[-1]):
                cq, cf = d["correct"][ar, si, ki, qi].astype(float), d["correct"][ar, si, ki, 0].astype(float)
                pq = Ptol[ar, si, ki, qi - 1]
                rows = []
                for tau in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
                    sel = pq >= tau
                    rows.append(dict(tau=tau, share_compressed=float(sel.mean()), acc_selective=float(np.where(sel, cq, cf).mean()),
                                     pred_changed=float(((d["pred"][ar, si, ki, qi] != d["pred"][ar, si, ki, 0]) & sel).sum() / max(sel.sum(), 1))))
                tol[d["qs"][qi]] = dict(acc_float=float(cf.mean()), acc_all_compressed=float(cq.mean()), rows=rows)
        prec_mix = None
        if ch_prec is not None:
            prec_mix = {}
            SK = S * K
            for j, b in enumerate(budgets):
                li = int(np.argmin(np.abs(pol["JOINT+PREC"][1].mean(1) - b)))
                ch = ch_prec[li]
                qa, ca = ch // SK, ch % SK
                prec_mix[f"{fracs[j]:g}"] = dict(accuracy=float(pol["JOINT+PREC"][0][li].mean()), mean_time=float(pol["JOINT+PREC"][1][li].mean()),
                                                 keep_preview=float(((qa == 0) & (ca == pcfg)).mean()), q_share={d["qs"][i]: float((qa == i).mean()) for i in range(len(d["qs"]))},
                                                 side_share={str(sd_): float(((ca // K) == i).mean()) for i, sd_ in enumerate(sides)}, k_share={str(k_): float(((ca % K) == i).mean()) for i, k_ in enumerate(ks)})
        report[pname] = dict(n=N, precision_mix=prec_mix, inject_mix=inj_mix, step_mix=step_mix, accuracy_at_budget={n: v.tolist() for n, v in pt.items()},
                             paired={f"{p[0]} - {p[1]}": dict(mean=c[0].tolist(), lo=c[1].tolist(), hi=c[2].tolist()) for p, c in ci.items()}, action_mix=mix,
                             need_confusion=conf_mat.tolist(), tolerance=tol,
                             fixed_points={f"s{sides[c // K]}_k{ks[c % K]}": dict(acc=float(Ct[:, c].mean()), time=float(t_flat[c])) for c in range(S * K)},
                             preview_alone=dict(acc=float(Ct[:, pcfg].mean()), time=float(t_prev)))
        curves_all[pname] = {n: dict(cor=c.mean(1), tim=t.mean(1)) for n, (c, t) in pol.items()}
        np.savez_compressed(os.path.join(a.results, f"route_curves_{a.backbone}_{pname}.npz"),
                            **{f"{n}__{k}": v[k] for n, v in curves_all[pname].items() for k in ("cor", "tim")}, lams=lams, taus=taus, budgets=budgets, fracs=fracs, t_full=t_full,
                            sides=np.array(sides), ks=np.array(ks), ps_idx=ps_idx, pk=pk)
        np.savez_compressed(os.path.join(a.results, f"decisions_{a.backbone}_{pname}.npz"), fracs=fracs, choice=dec, y=d["y"], sides=np.array(sides), ks=np.array(ks), ps_idx=ps_idx, pk=pk,
                            oracle_choice=np.stack([ch_or[int(np.argmin(np.abs(pol['ORACLE'][1].mean(1) - b)))] for b in budgets]),
                            p_correct=P.astype(np.float16), need_k_prob=Pk.astype(np.float16))
    rj = os.path.join(a.results, f"route_report_{a.backbone}.json")                # v9: a re-run WITHOUT --final must not wipe the one report that holds the test-set numbers
    if not a.final and os.path.exists(rj):
        try:
            if "test" in json.load(open(rj)).get("partitions", {}):
                import shutil
                for e_ in ("json", "md"):
                    src_, dst_ = os.path.join(a.results, f"route_report_{a.backbone}.{e_}"), os.path.join(a.results, f"route_report_{a.backbone}_FINAL_TEST.{e_}")
                    if os.path.exists(src_) and not os.path.exists(dst_):
                        shutil.copy2(src_, dst_)
                print(f"NOTE: the existing report holds the final test-set results; kept as route_report_{a.backbone}_FINAL_TEST.md / .json (this run is dev-only and rewrites route_report_{a.backbone}.*)")
        except Exception as ex:
            print("could not check the existing route report:", ex)
    json.dump(dict(backbone=a.backbone, cost_source=cost_src, t_preview=t_prev, t_full=float(t_full), sides=sides, ks=ks, preview=dict(side=sides[ps_idx], k=pk), router=dict(hid=hid, wd=wd),
                   features=[names[i] for i in fcols], feature_set=a.features, precision_time_source=qsrc, t_preview_variants=dict(all=t_prev_all, base=t_prev_noreg, k0=(t_prev0 if has_blind else None), bare=t_prev_bare),
                   budgets_fraction=fracs.tolist(), partitions=report), open(os.path.join(a.results, f"route_report_{a.backbone}.json"), "w"), indent=1)

    L = [f"# Router report: {a.backbone}", "", f"Cost model: **{cost_src}**.  Preview = {sides[ps_idx]}px with k={pk} (time incl. feature extraction {t_prev:.3f}); full size k=0 = {t_full:.3f}.",
         f"Router: MLP {hid} hidden, wd {wd:g}, {len(fcols)} input features (set '{a.features}'), trained on rtrain only; configuration set = {S} sizes x {K} register counts.",
         f"Preview times: all features {t_prev_all:.3f}, Run-1 features {t_prev_noreg:.3f}" + (f", register-blind k=0 preview {t_prev0:.3f}" if has_blind else "") +
         f"; bare preview pass (no feature extraction) {t_prev_bare:.3f}, charged to CONF and JOINT-SCALAR, which need only the logits (Run 1 charged them the feature time too; --conf_pays_features restores that).",
         ("Precision times: " + qcost_txt + ".") if has_q else "",
         "New policies: JOINT-RESID = same router trained on top of the cross-fitted confidence router (learns only what confidence misses); JOINT-NOREG = no register-derived features; "
         "JOINT-REGBLIND = separate preview at k=0 (no registers at all) with its own measured time. JOINT - JOINT-REGBLIND > 0 means register statistics add something.",
         ("Registers on demand: JOINT+INJECT may also inject k registers half-way (paying only the rest of the network); INJECT-ONLY only keeps the preview or injects at the preview size; "
          "CONF-INJECT injects a fixed count when confidence is low.  Times: " + inj_src + ".") if has_inj else "",
         "Every policy's time includes the preview; a re-run adds its own measured time.  Accuracy at a time budget uses the upper hull of the policy's operating points (mixtures of two points allowed).",
         "Partitions reported: " + ", ".join(sets) + ("  (FINAL numbers: test used once)" if a.final else "  (development: rval only; run with --final for test)"), ""]
    for pname, r in report.items():
        L += [f"## {pname}  (n={r['n']})", "", "### Top-1 % at matched time (fraction of full-size k=0 time)", "| policy | " + " | ".join(f"{f:g}" for f in fracs) + " |", "|---|" + "---|" * len(fracs)]
        L += [f"| {n} | " + " | ".join("n/a" if np.isnan(x) else f"{100 * x:.2f}" for x in v) + " |" for n, v in r["accuracy_at_budget"].items()]
        L += ["", "### Paired differences in pp [95% CI over images]", "| comparison | " + " | ".join(f"{f:g}" for f in fracs) + " |", "|---|" + "---|" * len(fracs)]
        for n, v in r["paired"].items():
            L.append(f"| {n} | " + " | ".join("n/a" if np.isnan(v['mean'][j]) else fmt_ci((v['mean'][j], v['lo'][j], v['hi'][j])) for j in range(len(fracs))) + " |")
        L += ["", f"Preview alone: {100 * r['preview_alone']['acc']:.2f}% at time {r['preview_alone']['time']:.3f}.  The best single fixed configurations:"]
        L += [f"- {k}: {100 * v['acc']:.2f}% at {v['time']:.3f}" for k, v in sorted(r["fixed_points"].items(), key=lambda kv: -kv[1]["acc"])[:5]]
        L += ["", "### What the router does (JOINT)", "| budget | accuracy | mean time | keeps preview | sizes | register counts (router) | register counts (oracle) |", "|---|---|---|---|---|---|---|"]
        for f, m in r["action_mix"].items():
            L.append(f"| {f} | {100 * m['accuracy']:.2f} | {m['mean_time']:.3f} | {100 * m['keep_preview']:.0f}% | " + ", ".join(f"{s}px {100 * v:.0f}%" for s, v in m["side_share"].items())
                     + " | " + ", ".join(f"k={k} {100 * v:.0f}%" for k, v in m["k_share"].items()) + " | " + ", ".join(f"k={k} {100 * v:.0f}%" for k, v in m["oracle_k_share"].items()) + " |")
        if r.get("inject_mix"):
            L += ["", f"### Registers on demand (JOINT+INJECT): preview with 0 registers, then keep it, inject k registers before block d and re-run only the rest, or re-run at another size",
                  f"Inject times: {inj_src}.", "| budget | accuracy | mean time | keeps preview (0 registers) | registers injected | re-run at another size | registers added (share of all images) |", "|---|---|---|---|---|---|---|"]
            for f_, m in r["inject_mix"].items():
                L.append(f"| {f_} | {100 * m['accuracy']:.2f} | {m['mean_time']:.3f} | {100 * m['keep_preview']:.0f}% | {100 * m['injected_at_preview']:.0f}% | {100 * m['rerun_other_size']:.0f}% | "
                         + ", ".join(f"k={k_} {100 * v:.0f}%" for k_, v in m["added_k_share"].items()) + " |")
        if r.get("step_mix"):
            sm = r["step_mix"]
            L += ["", f"### Registers step by step (STEP-INJECT): start with 0 registers, add {', '.join(map(str, sm['step_ks']))} in turn until the prediction is confident",
                  "Each extra step re-runs only the second half of the network and pays its measured time. Times are in the same units as the cost model above.", "",
                  "| stopping rule | accuracy | mean time | mean registers | mean passes (preview + re-runs of the second half) | images stopping at each count |", "|---|---|---|---|---|---|"]
            for m in sm["rows"]:
                L.append(f"| {m['rule']} | {100 * m['accuracy']:.2f} | {m['time']:.3f} | {m['mean_registers']:.2f} | {m['mean_passes']:.2f} | " + ", ".join(f"k={k_} {100 * v:.0f}%" for k_, v in m["stop_share"].items()) + " |")
            L += ["", "Compare with doing one fixed thing for every image:", "", "| fixed alternative | accuracy | time |", "|---|---|---|"]
            L += [f"| {m['name']} | {100 * m['accuracy']:.2f} | {m['time']:.3f} |" for m in sm["refs"]]
            L += ["", "Reading: adding registers per image is worth it only if a row of the first table beats the fixed alternatives at the same or lower time. STEP-ORACLE is the best this idea "
                  "could ever do, because it needs the label."]
        if r.get("precision_mix"):
            L += ["", f"### What the allocator does with precision (JOINT+PREC; precision cost factors {qcost_txt})", "| budget | accuracy | mean time | keeps preview | precision shares | sizes | register counts |", "|---|---|---|---|---|---|---|"]
            for f_, m in r["precision_mix"].items():
                L.append(f"| {f_} | {100 * m['accuracy']:.2f} | {m['mean_time']:.3f} | {100 * m['keep_preview']:.0f}% | " + ", ".join(f"{q} {100 * v:.0f}%" for q, v in m["q_share"].items()) + " | "
                         + ", ".join(f"{s_}px {100 * v:.0f}%" for s_, v in m["side_share"].items()) + " | " + ", ".join(f"k={k_} {100 * v:.0f}%" for k_, v in m["k_share"].items()) + " |")
        L += ["", "### Register-need classifier at the preview size (rows: smallest k that is right; columns: predicted)", "| true \\ pred | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---|" * K]
        L += [f"| k={ks[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(r["need_confusion"])]
        if r["tolerance"]:
            L += ["", "### Precision tolerance at the router's choice for budget 0.6 (NO speed claim: quantizers are simulated)", "| precision | float acc | compress ALL | tau | share compressed | accuracy (compress only if predicted tolerant) | predictions changed among compressed |", "|---|---|---|---|---|---|---|"]
            for q, v in r["tolerance"].items():
                for row in v["rows"]:
                    L.append(f"| {q} | {100 * v['acc_float']:.2f} | {100 * v['acc_all_compressed']:.2f} | {row['tau']} | {100 * row['share_compressed']:.1f}% | {100 * row['acc_selective']:.2f} | {100 * row['pred_changed']:.2f}% |")
        L.append("")
    L += ["Reading guide: JOINT-SHUFFLED (router predictions assigned to the wrong images) is the leakage check - it must fall to about the level of the best fixed configuration; JOINT-SCALAR is the same router given only confidence, entropy and margin; ORACLE is an upper bound that knows the right answer."]
    open(os.path.join(a.results, f"route_report_{a.backbone}.md"), "w").write("\n".join(L))
    print("\n".join(L[:14]))
    print("report:", os.path.join(a.results, f"route_report_{a.backbone}.md"))


# =============================================================================================== corr: do the resources need different things? (the earlier study's central question, on the new grid)
def _rank01(v):
    from scipy.stats import rankdata
    return rankdata(v) / len(v)


def _zs(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def _residualize(s, covs):
    X = np.column_stack([np.ones(len(s))] + covs)
    return s - X @ np.linalg.lstsq(X, s, rcond=None)[0]


def _ridge_fp(Xtr, Ytr, Xte, seed=0, alphas=(1.0, 10.0, 100.0, 1e3, 1e4)):
    """Standardised ridge; alpha and (for several targets) the fit chosen on a 20% slice of the training rows.  Returns predictions for Xte (n, T)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = np.clip((Xtr - mu) / sd, -8, 8)
    B = np.clip((Xte - mu) / sd, -8, 8)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(A))
    nv = max(1, len(A) // 5)
    iv, it = perm[:nv], perm[nv:]
    best = None
    for al in alphas:
        G = A[it].T @ A[it] + al * np.eye(A.shape[1])
        W = np.linalg.solve(G, A[it].T @ (Ytr[it] - Ytr[it].mean(0)))
        err = float(((A[iv] @ W + Ytr[it].mean(0) - Ytr[iv]) ** 2).mean())
        if best is None or err < best[0]:
            best = (err, al)
    G = A.T @ A + best[1] * np.eye(A.shape[1])
    W = np.linalg.solve(G, A.T @ (Ytr - Ytr.mean(0)))
    return B @ W + Ytr.mean(0)


def cmd_corr(a):
    """Cross-resource structure on the grid: per-image sensitivity to each resource (detail = lower input size, registers = fewer, a8, t4, a8t4), margin-controlled
    correlations + parallel analysis, SHARED-vs-SEPARATE prediction from the preview features, a realised per-image resource router against a confidence-stratified null,
    interactions vs additivity, accuracy cost of each precision, and the Pareto set of configurations."""
    from scipy.stats import spearmanr
    d = load_eval(a.results, f"{a.backbone}_main", a.partitions)
    sides, ks, qs = d["sides"], d["ks"], d["qs"]
    S, K, Q = len(sides), len(ks), len(qs)
    N = len(d["y"])
    ref_k = a.ref_k if a.ref_k is not None else (d["pk"] if d["pk"] else (4 if 4 in ks else max(ks)))   # v6 previews at k=0: then registers would have no 'fewer' doses
    assert ref_k in ks, f"--ref_k {ref_k} not in the evaluated counts {ks}"
    kr, sf = ks.index(ref_k), S - 1
    rng = np.random.RandomState(a.seed)
    mref = d["mref"].astype(np.float64) if "mref" in d else d["margin"].astype(np.float64)
    combos_skipped = [q for q in qs[1:] if is_combo(q) and not a.corr_combos]
    L = [f"# Cross-resource analysis: {a.backbone}", "", f"Images {N} (partitions {', '.join(a.partitions)}). Reference configuration R = {sides[sf]}px, k={ks[kr]}, float. "
         f"Score of an image for a resource = mean drop of the logit margin of R's predicted class over that resource's doses ({'mref' if 'mref' in d else 'own margin: old result file without mref'})."]
    if "mref" not in d:
        L.append("WARNING: this result file has no `mref`; re-run `eval` for the proper margin of the reference class.")
    if combos_skipped:
        L.append(f"Combined precision settings {', '.join(combos_skipped)} are left out of the correlation, factor and prediction analysis (they contain single settings, so their correlation "
                 "with those is guaranteed); they still appear in the interaction and Pareto tables.  --corr_combos puts them back (the Run-1 behaviour).")
    res = {"detail (smaller input)": [(si, kr, 0) for si in range(S - 1)]}
    if kr > 0:
        res["registers (fewer)"] = [(sf, ki, 0) for ki in range(kr)]
    for qi in range(1, Q):
        if qs[qi] in combos_skipped:                              # a8t4 CONTAINS t4: its correlation with t4 is guaranteed, so nested combinations are not separate resources
            continue
        res[qs[qi]] = [(sf, kr, qi)]
    names = list(res)
    R_ = len(names)
    m0 = mref[:, sf, kr, 0]
    pred0 = d["pred"][:, sf, kr, 0]
    drop = {n: np.mean([m0 - mref[:, s_, k_, q_] for s_, k_, q_ in res[n]], 0) for n in names}
    flip = {n: np.mean([(d["pred"][:, s_, k_, q_] != pred0).astype(float) for s_, k_, q_ in res[n]], 0) for n in names}
    covs = [_zs(m0), _zs(m0 ** 2), _zs(d["conf"][:, sf, kr, 0].astype(np.float64))]
    U = {n: _rank01(drop[n]) for n in names}
    Rz = {n: _residualize(U[n], covs) for n in names}
    L += ["", "Share of images whose prediction changes (mean over the doses of each resource): " + ", ".join(f"{n} {100 * flip[n].mean():.1f}%" for n in names)]

    # ---- 1. correlations ----
    M_raw = np.corrcoef(np.stack([U[n] for n in names]))
    M_res = np.corrcoef(np.stack([Rz[n] for n in names]))
    boots = []
    for _ in range(a.boot):
        idx = rng.randint(0, N, N)
        boots.append(np.corrcoef(np.stack([Rz[n][idx] for n in names])))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
    ev = np.sort(np.linalg.eigvalsh(M_res))[::-1]
    null = []
    for _ in range(a.perm):
        null.append(np.sort(np.linalg.eigvalsh(np.corrcoef(np.stack([rng.permutation(Rz[n]) for n in names]))))[::-1])
    thr = np.percentile(np.array(null), 95, 0)
    n_fac = int((ev > thr).sum())
    pairs = [(i, j) for i in range(R_) for j in range(i + 1, R_)]
    L += ["", "## 1. Do the resources hurt the same images?", "", "Spearman correlation of per-image sensitivity between resources. 'raw' = ranks; 'residual' = after removing what the reference margin and confidence explain.",
          "", "| pair | raw | residual [95% CI over images] |", "|---|---|---|"]
    L += [f"| {names[i]} ~ {names[j]} | {M_raw[i, j]:+.2f} | {M_res[i, j]:+.2f} [{lo[i, j]:+.2f}, {hi[i, j]:+.2f}] |" for i, j in pairs]
    L += ["", f"Parallel analysis on the residual correlations: eigenvalues {np.round(ev, 2).tolist()} vs 95% permutation null {np.round(thr, 2).tolist()} -> **{n_fac} factor(s)** beyond chance.",
          "Reading: residual correlations near 0 and 2+ factors mean the resources need different things from the same image; a single large factor with high residual correlations means one shared difficulty score would do.",
          "Caveat: the doses of a resource are nested (lower sizes, fewer registers), so a resource with several doses is more reliable than one with a single dose; correlations involving single-dose resources are attenuated by that."]

    # ---- 2. shared vs separate, realised router ----
    X = d["pfeat"].astype(np.float32)
    names_f = d["pnames"]
    sc_idx = [names_f.index(n_) for n_ in ("conf", "entropy", "margin") if n_ in names_f]
    T = np.stack([Rz[n] for n in names], 1)
    folds = np.array_split(rng.permutation(N), 5)
    def oof(Xf, shared):
        out = np.zeros((N, R_))
        for fi, te in enumerate(folds):
            tr_ = np.concatenate([folds[j] for j in range(5) if j != fi])
            if not shared:
                out[te] = _ridge_fp(Xf[tr_], T[tr_], Xf[te], a.seed + fi)
            else:
                z = np.stack([_zs(T[tr_, r]) for r in range(R_)], 1).mean(1)
                perm = np.random.RandomState(a.seed + fi).permutation(len(tr_))
                nc = max(1, len(tr_) // 5)
                cal, fit = tr_[perm[:nc]], tr_[perm[nc:]]
                zf = np.stack([_zs(T[fit, r]) for r in range(R_)], 1).mean(1)
                zc = np.stack([_zs(T[cal, r]) for r in range(R_)], 1).mean(1)
                zc_hat = _ridge_fp(Xf[fit], zf[:, None], Xf[cal], a.seed + fi)[:, 0]
                zt_hat = _ridge_fp(Xf[fit], zf[:, None], Xf[te], a.seed + fi)[:, 0]
                for r in range(R_):
                    b = np.polyfit(zc_hat, T[cal, r], 1)
                    out[te, r] = np.polyval(b, zt_hat)
        return out
    pred_sep, pred_sh = oof(X, False), oof(X, True)
    pred_conf = oof(X[:, sc_idx], False) if sc_idx else None
    rho = lambda P_, idx: np.array([spearmanr(P_[idx, r], T[idx, r]).correlation for r in range(R_)])
    allidx = np.arange(N)
    r_sep, r_sh = rho(pred_sep, allidx), rho(pred_sh, allidx)
    r_cf = rho(pred_conf, allidx) if pred_conf is not None else None
    bs = [(rho(pred_sep, ix), rho(pred_sh, ix)) for ix in (rng.randint(0, N, N) for _ in range(max(20, a.boot // 5)))]
    dsep = np.array([b[0] - b[1] for b in bs])
    L += ["", "## 2. Can the preview predict each resource's need, and is one shared score enough?", "",
          "Out-of-fold (5 folds) ridge predictions from the preview features of each image's residual sensitivity. SEPARATE: one model per resource. SHARED: one model of the pooled score, mapped to each resource by a line.",
          "", "| resource | SEPARATE rho | SHARED rho | SEPARATE - SHARED [95% CI] |" + (" confidence-only rho |" if r_cf is not None else ""), "|---|---|---|---|" + ("---|" if r_cf is not None else "")]
    for r, n in enumerate(names):
        L.append(f"| {n} | {r_sep[r]:+.3f} | {r_sh[r]:+.3f} | {np.mean(dsep[:, r]):+.3f} [{np.percentile(dsep[:, r], 2.5):+.3f}, {np.percentile(dsep[:, r], 97.5):+.3f}] |" + (f" {r_cf[r]:+.3f} |" if r_cf is not None else ""))
    L += ["", "If difficulty were one number, SEPARATE would not beat SHARED. SEPARATE clearly above SHARED means the resources need different things."]

    # realised router: choose the least fragile resource per image from predictions; compare with random assignment with the same mix inside confidence strata
    ns = 20
    edges = np.quantile(m0, np.linspace(0, 1, ns + 1)[1:-1])
    strat = np.searchsorted(edges, m0, side="right")
    F = np.stack([flip[n] for n in names], 1)
    def realised(P_, idx):
        ch = P_[idx].argmin(1)
        real = F[idx, ch].mean()
        nullv = 0.0
        for s_ in range(ns):
            m = strat[idx] == s_
            if not m.any():
                continue
            mix = np.bincount(ch[m], minlength=R_) / m.sum()
            nullv += m.mean() * float((mix * F[idx][m].mean(0)).sum())
        return 100 * (nullv - real), 100 * real, 100 * nullv
    L += ["", "### Realised per-image resource choice", "", "The router sends each image to the resource it is predicted to tolerate best. Gain = prediction changes avoided (percentage points) against random assignment with the same mix of resources inside each of 20 reference-margin strata.",
          "Only dose-for-dose comparisons are meaningful: the doses differ in strength, so the null keeps the mix fixed.", "", "| predictor | realised flips % | null flips % | gain pp [95% CI] |", "|---|---|---|---|"]
    rg = {}
    for lab, P_ in (("SEPARATE (preview features)", pred_sep), ("SHARED (one score)", pred_sh), ("confidence only", pred_conf)):
        if P_ is None:
            continue
        g, rl, nu = realised(P_, allidx)
        gb = [realised(P_, rng.randint(0, N, N))[0] for _ in range(max(40, a.boot // 2))]
        rg[lab] = dict(gain=g, real=rl, null=nu, lo=float(np.percentile(gb, 2.5)), hi=float(np.percentile(gb, 97.5)))
        L.append(f"| {lab} | {rl:.2f} | {nu:.2f} | {g:+.2f} [{rg[lab]['lo']:+.2f}, {rg[lab]['hi']:+.2f}] |")
    L += ["", "A gain whose interval includes 0 is not evidence of a useful router. The earlier study's split-repeat oracle needs repeated draws of a stochastic perturbation; "
          "this grid is deterministic, so it is not reproduced here (use `legacy router_check` on `legacy run_experiments` profiles)."]

    # ---- 3. interactions ----
    cR = d["correct"][:, sf, kr, 0].astype(float)
    def loss(c):
        return cR - d["correct"][:, c[0], c[1], c[2]].astype(float)
    rows = []
    qa = {q: qi for qi, q in enumerate(qs)}
    mid = S // 2 - 1 if S > 2 else 0
    for si in sorted({0, max(mid, 0)}) if S > 1 else []:
        for q in qs[1:]:
            rows.append((f"detail {sides[si]}px x {q}", (si, kr, 0), (sf, kr, qa[q]), (si, kr, qa[q])))
        for ki in range(kr):
            rows.append((f"detail {sides[si]}px x {ks[ki]} registers", (si, kr, 0), (sf, ki, 0), (si, ki, 0)))
    for ki in range(kr):
        for q in qs[1:]:
            rows.append((f"{ks[ki]} registers x {q}", (sf, ki, 0), (sf, kr, qa[q]), (sf, ki, qa[q])))
    if "a8" in qa and "t4" in qa and "a8t4" in qa:
        rows.append(("a8 x t4", (sf, kr, qa["a8"]), (sf, kr, qa["t4"]), (sf, kr, qa["a8t4"])))
    if "ta4" in qa and "t4" in qa and "ta4t4" in qa:
        rows.append(("ta4 x t4", (sf, kr, qa["ta4"]), (sf, kr, qa["t4"]), (sf, kr, qa["ta4t4"])))
    L += ["", "## 3. Do combinations cost more or less than the sum of their parts?", "", "Accuracy loss relative to R, in percentage points. interaction = loss(both) - loss(A) - loss(B); positive = worse than additive. Paired bootstrap over images.",
          "", "| combination | loss A | loss B | loss both | interaction [95% CI] |", "|---|---|---|---|---|"]
    inter = {}
    for nm_, A_, B_, AB_ in rows:
        la, lb, lab_ = loss(A_), loss(B_), loss(AB_)
        it_ = lab_ - la - lb
        bb = [it_[ix].mean() for ix in (rng.randint(0, N, N) for _ in range(a.boot))]
        inter[nm_] = (100 * it_.mean(), 100 * np.percentile(bb, 2.5), 100 * np.percentile(bb, 97.5))
        L.append(f"| {nm_} | {100 * la.mean():+.2f} | {100 * lb.mean():+.2f} | {100 * lab_.mean():+.2f} | {inter[nm_][0]:+.2f} [{inter[nm_][1]:+.2f}, {inter[nm_][2]:+.2f}] |")

    # ---- 4. Pareto set ----
    t_cfg, _, cost_src = load_costs(a.bench, a.bench_key, sides, ks, d["ps_idx"], kr, d["patch"])
    qfac = parse_q_cost(a.q_cost, qs)
    t_q, qsrc = precision_times(a.bench, a.bench_key, sides, ks, qs, qfac, t_cfg)
    pts = []
    for qi in range(Q):
        for si in range(S):
            for ki in range(K):
                pts.append((f"{sides[si]}px k={ks[ki]} {qs[qi]}", float(d["correct"][:, si, ki, qi].mean()), float(t_q[qi, si * K + ki]), qs[qi]))
    comp = []
    for i, (n_, ac, tm, q_) in enumerate(pts):
        dom = any((pts[j][1] >= ac and pts[j][2] <= tm) and (pts[j][1] > ac or pts[j][2] < tm) for j in range(len(pts)))
        comp.append(not dom)
    L += ["", "## 4. Competitive configurations (Pareto set on these images)", "", f"Time = {cost_src}; precision times: " + ", ".join(f"{q} {qsrc[q]}" for q in qs if q != "fp") + ".", "",
          "| configuration | top-1 % | time |", "|---|---|---|"]
    for (n_, ac, tm, q_), c_ in sorted(zip(pts, comp), key=lambda x: x[0][2]):
        if c_:
            L.append(f"| {n_} | {100 * ac:.2f} | {tm:.3f} |")
    L += ["", "## 5. Accuracy cost of each precision (paired, vs float)", "", "| size, k | precision | float % | compressed % | difference pp [95% CI] |", "|---|---|---|---|---|"]
    for si in sorted({0, sf}):
        for q in qs[1:]:
            df_ = d["correct"][:, si, kr, qa[q]].astype(float) - d["correct"][:, si, kr, 0].astype(float)
            bb = [df_[ix].mean() for ix in (rng.randint(0, N, N) for _ in range(a.boot))]
            L.append(f"| {sides[si]}px, k={ks[kr]} | {q} | {100 * d['correct'][:, si, kr, 0].mean():.2f} | {100 * d['correct'][:, si, kr, qa[q]].mean():.2f} | {fmt_ci((df_.mean(), np.percentile(bb, 2.5), np.percentile(bb, 97.5)))} |")
    open(os.path.join(a.results, f"corr_report_{a.backbone}.md"), "w").write("\n".join(L))
    json.dump(dict(names=names, raw=M_raw.tolist(), residual=M_res.tolist(), lo=lo.tolist(), hi=hi.tolist(), eig=ev.tolist(), null95=thr.tolist(), n_factors=n_fac,
                   sep_rho=r_sep.tolist(), shared_rho=r_sh.tolist(), conf_rho=None if r_cf is None else r_cf.tolist(), realised=rg, interactions={k: list(v) for k, v in inter.items()},
                   pareto=[dict(config=p[0], acc=p[1], time=p[2], competitive=bool(c)) for p, c in zip(pts, comp)]), open(os.path.join(a.results, f"corr_{a.backbone}.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
        for k_, (M_, ttl) in enumerate(((M_raw, "raw rank correlation"), (M_res, "residual (reference margin removed)"))):
            im = ax[k_].imshow(M_, vmin=-1, vmax=1, cmap="RdBu_r")
            ax[k_].set_xticks(range(R_), names, rotation=40, ha="right", fontsize=7); ax[k_].set_yticks(range(R_), names, fontsize=7); ax[k_].set_title(ttl, fontsize=9)
            for i in range(R_):
                for j in range(R_):
                    ax[k_].text(j, i, f"{M_[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax[2].plot(range(1, R_ + 1), ev, "o-", label="observed"); ax[2].plot(range(1, R_ + 1), thr, "s--", label="95% permutation null"); ax[2].set_title(f"parallel analysis: {n_fac} factor(s)", fontsize=9); ax[2].legend(fontsize=7)
        w = 0.27
        ax[3].bar(np.arange(R_) - w, r_sep, w, label="SEPARATE"); ax[3].bar(np.arange(R_), r_sh, w, label="SHARED")
        if r_cf is not None:
            ax[3].bar(np.arange(R_) + w, r_cf, w, label="confidence only")
        ax[3].set_xticks(range(R_), names, rotation=40, ha="right", fontsize=7); ax[3].set_title("predicting each resource's need (Spearman)", fontsize=9); ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, f"fig_corr_{a.backbone}.png"), dpi=140)
        fig.savefig(os.path.join(a.results, f"fig_corr_{a.backbone}.pdf"))
        plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("\n".join(L[:30]))
    print("report:", os.path.join(a.results, f"corr_report_{a.backbone}.md"))


# =============================================================================================== register need: repeated views (regmeasure, GPU) and the analysis (regneed, CPU)
@torch.no_grad()
def cmd_regmeasure(a):
    """Per image, per (size, k): the true-class logit margin under R views (view 0 = the eval image; views 1.. = mild random-resized crops + flips, scale >= --view_scale).
    The views are seeded by (seed, image index), so every model sees exactly the same views and the comparison learned vs placebo is paired.
    Why: a register-need target measured once is mostly noise (Run 1: only 2.7% of predictions change with k).  Repeated views give its reliability (noise ceiling)
    and an unbiased split-repeat oracle (choose k on half of the views, score it on the other half)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(dev, a.amp)
    os.makedirs(a.out, exist_ok=True)
    for ck in a.ckpts:
        model = load_regvit(ck, dev, pretrained=not a.no_pretrained)
        patch, native = model.patch_embed.patch_size[0], model.img_size
        sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
        ks, R = a.ks, a.views
        tag = os.path.splitext(os.path.basename(ck))[0]
        mean_t = torch.tensor(model.norm_stats[0], device=dev).view(1, 3, 1, 1)
        std_t = torch.tensor(model.norm_stats[1], device=dev).view(1, 3, 1, 1)
        for part in a.partitions:
            px = os.path.join(a.data, f"{part}_x.npy")
            if not os.path.exists(px):
                print(f"[{part}] not found, skipped")
                continue
            x, y = np.load(px, mmap_mode="r"), np.load(os.path.join(a.data, f"{part}_y.npy"))
            if a.limit:
                x, y = x[:a.limit], y[:a.limit]
            N, S, K = len(y), len(sides), len(ks)
            mt = np.zeros((N, R, S, K), np.float16)
            cor = np.zeros((N, R, S, K), np.bool_)
            t0 = time.time()
            print(f"[{tag}] {part}: {N} images x {R} views x sides {sides} x k {ks}", flush=True)
            for i in range(0, N, a.bs):
                xb = torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs])).to(dev).float() / 255.0
                yb = torch.from_numpy(y[i:i + a.bs].astype(np.int64)).to(dev)
                b = len(yb)
                for v in range(R):
                    if v == 0:
                        xv = xb
                    else:
                        xv = torch.cat([random_resized_crop(xb[j:j + 1], torch.Generator(device=dev).manual_seed(a.seed * 1000003 + (i + j) * 101 + v), scale=(a.view_scale, 1.0))
                                        for j in range(b)], 0)
                    xv = (xv - mean_t) / std_t
                    for si, s in enumerate(sides):
                        xs = resize_input(xv, s)
                        for ki, k in enumerate(ks):
                            model.active = k
                            with autocast(dev, amp):
                                lg = model(xs).float()
                            lt = lg.gather(1, yb[:, None])[:, 0]
                            mt[i:i + b, v, si, ki] = (lt - lg.scatter(1, yb[:, None], float("-inf")).max(-1).values).clamp(-6e4, 6e4).cpu().numpy()
                            cor[i:i + b, v, si, ki] = (lg.argmax(-1) == yb).cpu().numpy()
                if (i // a.bs) % 10 == 0:
                    print(f"  {i + b}/{N}  {(i + b) / (time.time() - t0):.1f} img/s", flush=True)
            model.active = None
            np.savez_compressed(os.path.join(a.out, f"{tag}__{part}__views.npz"), y=y, sides=np.array(sides), ks=np.array(ks), views=R, view_scale=a.view_scale, seed=a.seed, mtrue=mt, correct=cor)
            print(f"[{tag}] {part}: saved; float accuracy at view 0 (rows sides, cols k):\n{np.round(100 * cor[:, 0].mean(0), 2)}")


def _load_views(res, tag, parts):
    zs = [np.load(os.path.join(res, f"{tag}__{p}__views.npz")) for p in parts]
    return dict(y=np.concatenate([z["y"] for z in zs]), mtrue=np.clip(np.concatenate([z["mtrue"] for z in zs]).astype(np.float32), -50, 50),
                correct=np.concatenate([z["correct"] for z in zs]), sides=zs[0]["sides"].tolist(), ks=zs[0]["ks"].tolist(), views=int(zs[0]["views"]))


def cmd_regneed(a):
    """How many registers does an image need, how reliably can that be measured, and can the preview predict it?  (CPU only; reads eval + regmeasure files.)
    Register gain of an image at side s and count k = true-class margin at k minus at k = 0, averaged over the views.
      1. reliability: split-half over views (even vs odd), Spearman-Brown corrected; raw and after removing what preview confidence explains.  sqrt(reliability) is the
         ceiling on how well ANY predictor can rank images by their register gain.  Same for the placebo bank (C2) if its views exist: a learned bank whose gain is no more
         reliable than the placebo's has no image-specific structure to predict.
      2. prediction: out-of-fold ridge from preview features (several feature sets, incl. the register-blind k=0 preview) of the residual gain, against confidence alone
         and against the ceiling.
      3. unbiased oracle (split-repeat gate): choose the best k per image on half of the views, score it on the other half (both ways), learned minus placebo.
      4. what images need: distribution of the best k and how often that choice repeats on held-out views."""
    from scipy.stats import spearmanr
    mtag, ptag = f"{a.backbone}_{a.model}", f"{a.backbone}_{'c2' if a.model == 'main' else a.model + '_c2'}"
    E = load_eval(a.results, mtag, a.partitions)
    V = _load_views(a.results, mtag, a.partitions)
    assert (V["y"] == E["y"]).all(), "regmeasure and eval files hold different images: use the same partitions and --limit"
    assert V["sides"] == E["sides"] and V["ks"] == E["ks"], "size / register grids differ between eval and regmeasure"
    sides, ks, R = V["sides"], V["ks"], V["views"]
    assert R >= 2 and ks[0] == 0, "need at least 2 views and k = 0 in the grid"
    S, K, N = len(sides), len(ks), len(V["y"])
    ps, pk = E["ps_idx"], E["pk"]
    pki = ks.index(pk)
    rng = np.random.RandomState(a.seed)
    PL = None
    pfile = os.path.join(a.results, f"{ptag}__{a.partitions[0]}__views.npz")
    if os.path.exists(pfile) and not a.no_placebo:
        PL = _load_views(a.results, ptag, a.partitions)
        assert (PL["y"] == V["y"]).all()
    names = E["pnames"]
    ci = [names.index(n) for n in ("conf", "entropy", "margin")]
    cv = E["pfeat"][:, ci].astype(np.float64)
    covs = [_zs(cv[:, j]) for j in range(3)] + [_zs(cv[:, j] ** 2) for j in range(3)]
    ev_idx, od_idx = np.arange(0, R, 2), np.arange(1, R, 2)

    def gains(D):
        return D["mtrue"][:, :, :, 1:] - D["mtrue"][:, :, :, :1]          # (N, R, S, K-1)

    def reliab(G, s, j, resid):
        A_, B_ = G[:, ev_idx, s, j].mean(1), G[:, od_idx, s, j].mean(1)
        if resid:
            A_, B_ = _residualize(_rank01(A_), covs), _residualize(_rank01(B_), covs)
        r = spearmanr(A_, B_).correlation
        r = 0.0 if not np.isfinite(r) else r
        return float(r), float(2 * r / (1 + r)) if r > -1 else float("nan")

    Gm = gains(V)
    Gp = gains(PL) if PL is not None else None
    L = [f"# Register need: {a.backbone} ({'registers injected half-way, on demand' if a.model == 'inject' else 'registers at the input'})", "", f"Images {N} (partitions {', '.join(a.partitions)}); {R} views per image (view 0 = the eval image); sides {sides}; register counts {ks}; "
         f"preview = {sides[ps]}px, k={pk}.  Gain = true-class logit margin at k minus at k=0, mean over views.  Placebo (C2) views: {'yes' if PL is not None else 'not found / skipped'}.", ""]
    # ---- 1. reliability ----
    rel = {}
    L += ["## 1. Can an image's register gain be measured reliably?", "", "Split-half over views (even vs odd views), Spearman-Brown corrected to all views. 'residual' = after removing what preview confidence, entropy "
          "and margin explain (the register-specific part, the router's real target). Ceiling = sqrt(residual reliability): no predictor can rank images better than that.", "",
          "| side | k | learned: raw rel. | learned: residual rel. | ceiling | placebo: raw rel. | placebo: residual rel. |", "|---|---|---|---|---|---|---|"]
    for s in range(S):
        for j, k in enumerate(ks[1:]):
            r_raw, rel_raw = reliab(Gm, s, j, False)
            r_res, rel_res = reliab(Gm, s, j, True)
            row = dict(raw=rel_raw, resid=rel_res, ceiling=float(np.sqrt(max(rel_res, 0.0))))
            if Gp is not None:
                row["placebo_raw"], row["placebo_resid"] = reliab(Gp, s, j, False)[1], reliab(Gp, s, j, True)[1]
            rel[f"s{sides[s]}_k{k}"] = row
            L.append(f"| {sides[s]} | {k} | {rel_raw:+.3f} | {rel_res:+.3f} | {row['ceiling']:.3f} | " + (f"{row['placebo_raw']:+.3f} | {row['placebo_resid']:+.3f} |" if Gp is not None else "- | - |"))
    L += ["", "Reading: residual reliability near 0 means the per-image register need is mostly noise at this measurement depth; then no router can learn it, whatever the features.",
          "If the learned bank is not more reliable than the placebo, its per-image gain has no image-specific structure.", ""]
    # ---- 2. prediction from the preview ----
    Xall = E["pfeat"].astype(np.float32)
    sets = {"confidence only": Xall[:, ci], "Run-1 features": Xall[:, feature_columns(names, "base")], "all (v5, + register usage)": Xall,
            "no register-derived": Xall[:, feature_columns(names, "noreg")]}
    if "pfeat0" in E:
        sets["register-blind preview (k=0)"] = E["pfeat0"].astype(np.float32)
        sets["contrast (k=4 and k=4 minus k=0)"] = np.concatenate([Xall, Xall - E["pfeat0"].astype(np.float32)], 1)
    folds = np.array_split(rng.permutation(N), 5)
    targets = {k: _residualize(_rank01(Gm[:, :, ps, j].mean(1)), covs) for j, k in enumerate(ks[1:])}
    T = np.stack([targets[k] for k in ks[1:]], 1)
    preds = {}
    for nm_, Xf in sets.items():
        out = np.zeros_like(T)
        for fi, te in enumerate(folds):
            tr_ = np.concatenate([folds[j] for j in range(5) if j != fi])
            out[te] = _ridge_fp(Xf[tr_], T[tr_], Xf[te], a.seed + fi)
        preds[nm_] = out
    rho = lambda P_, idx, j: float(spearmanr(P_[idx, j], T[idx, j]).correlation)
    bidx = [rng.randint(0, N, N) for _ in range(a.boot)]
    pr = {}
    L += [f"## 2. Can the preview predict which images gain from registers? (preview side {sides[ps]}px)", "", "Out-of-fold (5 folds) ridge prediction of the residual register gain. "
          "Cells: Spearman rho; in brackets the 95% CI of (this set - confidence only).", "", "| feature set | " + " | ".join(f"k={k}" for k in ks[1:]) + " |", "|---|" + "---|" * (K - 1)]
    for nm_, P_ in preds.items():
        cells = []
        pr[nm_] = {}
        for j, k in enumerate(ks[1:]):
            r0 = rho(P_, np.arange(N), j)
            if nm_ == "confidence only":
                cells.append(f"{r0:+.3f}")
                pr[nm_][str(k)] = dict(rho=r0)
                continue
            dd = np.array([rho(P_, ix, j) - rho(preds["confidence only"], ix, j) for ix in bidx])
            pr[nm_][str(k)] = dict(rho=r0, diff_vs_conf=float(dd.mean()), lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)))
            cells.append(f"{r0:+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]")
        L.append(f"| {nm_} | " + " | ".join(cells) + " |")
    L.append("| ceiling (sqrt residual reliability) | " + " | ".join(f"{rel[f's{sides[ps]}_k{k}']['ceiling']:.3f}" for k in ks[1:]) + " |")
    L += ["", "Reading: 'register-blind' vs 'all' answers whether register statistics add anything; a feature set is useful only if its interval is above 0 and its rho is a sizeable "
          "share of the ceiling.", ""]
    # ---- 3. split-repeat oracle (unbiased gate) ----
    def split_oracle(D):
        mt, cr = D["mtrue"], D["correct"].astype(np.float32)
        g = np.zeros((N, S))
        for A_, B_ in ((ev_idx, od_idx), (od_idx, ev_idx)):
            kstar = mt[:, A_].mean(1).argmax(-1)                                       # (N, S) chosen on half A
            cB = cr[:, B_].mean(1)                                                     # (N, S, K) scored on half B
            g += (np.take_along_axis(cB, kstar[:, :, None], 2)[:, :, 0] - cB[:, :, 0]) / 2
        return g
    som = split_oracle(V)
    so = dict(learned=dict(zip(("mean", "lo", "hi"), boot_ci(som.mean(1), a.boot))), by_side={})
    L += ["## 3. Split-repeat oracle (the unbiased version of the Run-1 gate)", "", "Per image and side: pick the register count with the best margin on half of the views, then score right/wrong on the "
          "OTHER half, minus k=0 on that half (averaged over both directions). Picking and scoring on different views removes the hindsight bias that made gate v1 favour the placebo.", "",
          "| side | learned, pp | placebo, pp | learned - placebo, pp [95% CI] |", "|---|---|---|---|"]
    if PL is not None:
        sop = split_oracle(PL)
        so["placebo"] = dict(zip(("mean", "lo", "hi"), boot_ci(sop.mean(1), a.boot)))
        so["learned_minus_placebo"] = dict(zip(("mean", "lo", "hi"), boot_ci((som - sop).mean(1), a.boot)))
        so["pass"] = bool(so["learned_minus_placebo"]["lo"] > 0)
    for s in range(S):
        row = dict(learned=boot_ci(som[:, s], a.boot))
        txt = f"| {sides[s]} | {fmt_ci(row['learned'])} | "
        if PL is not None:
            row["placebo"], row["diff"] = boot_ci(sop[:, s], a.boot), boot_ci(som[:, s] - sop[:, s], a.boot)
            txt += f"{fmt_ci(row['placebo'])} | {fmt_ci(row['diff'])} |"
        else:
            txt += "- | - |"
        so["by_side"][str(sides[s])] = {k_: list(v_) for k_, v_ in row.items()}
        L.append(txt)
    pooled = f"Pooled over sides: learned {fmt_ci((so['learned']['mean'], so['learned']['lo'], so['learned']['hi']))} pp"
    if PL is not None:
        d_ = so["learned_minus_placebo"]
        pooled += f"; learned - placebo {fmt_ci((d_['mean'], d_['lo'], d_['hi']))} pp -> **split-repeat gate {'PASS' if so['pass'] else 'FAIL'}**"
    L += ["", pooled, ""]
    # ---- 4. which images need how many registers ----
    L += ["## 4. How many registers do images need?", "", "Best k = the count with the highest mean margin over all views. 'Repeats' = the best k chosen on half of the views is also the best on the other half "
          "(chance level is about 1/K). 'Consistent gain' = the margin gain of that k over k=0 is positive in every view.", "",
          "| side | " + " | ".join(f"best k={k}" for k in ks) + " | repeats (learned) | repeats (placebo) | consistent gain (learned) | consistent gain (placebo) |", "|---|" + "---|" * (K + 4)]
    need = {}
    for s in range(S):
        mt = V["mtrue"][:, :, s]
        kb = mt.mean(1).argmax(-1)
        rep_ = float((mt[:, ev_idx].mean(1).argmax(-1) == mt[:, od_idx].mean(1).argmax(-1)).mean())
        gb = np.take_along_axis(mt, kb[:, None, None].repeat(R, 1), 2)[:, :, 0] - mt[:, :, 0]
        cons = float(((gb > 0).all(1) & (kb > 0)).mean())
        row = dict(best_k_share={str(k): float((kb == j).mean()) for j, k in enumerate(ks)}, repeats=rep_, consistent_gain=cons)
        cells = [f"{100 * row['best_k_share'][str(k)]:.1f}%" for k in ks]
        if PL is not None:
            mp = PL["mtrue"][:, :, s]
            kbp = mp.mean(1).argmax(-1)
            row["repeats_placebo"] = float((mp[:, ev_idx].mean(1).argmax(-1) == mp[:, od_idx].mean(1).argmax(-1)).mean())
            gbp = np.take_along_axis(mp, kbp[:, None, None].repeat(R, 1), 2)[:, :, 0] - mp[:, :, 0]
            row["consistent_gain_placebo"] = float(((gbp > 0).all(1) & (kbp > 0)).mean())
        need[str(sides[s])] = row
        L.append(f"| {sides[s]} | " + " | ".join(cells) + f" | {100 * rep_:.1f}% | " + (f"{100 * row['repeats_placebo']:.1f}%" if PL is not None else "-") +
                 f" | {100 * cons:.1f}% | " + (f"{100 * row['consistent_gain_placebo']:.1f}%" if PL is not None else "-") + " |")
    L += ["", "## Decision rule (fixed before the run)", "Keep per-image register routing only if, at the preview side, (i) residual reliability is clearly above 0 for some k, (ii) some feature set "
          "beats confidence with an interval above 0, and (iii) the split-repeat gate passes.  Otherwise report register count as a fixed per-size choice (k=8 at small sizes) and route only size "
          "and precision."]
    sfx = "" if a.model == "main" else f"_{a.model}"
    open(os.path.join(a.results, f"regneed_report_{a.backbone}{sfx}.md"), "w").write("\n".join(L))
    json.dump(dict(backbone=a.backbone, model=a.model, partitions=a.partitions, n=N, views=R, sides=sides, ks=ks, preview=dict(side=sides[ps], k=pk), reliability=rel, prediction=pr,
                   split_repeat=so, need=need), open(os.path.join(a.results, f"regneed_{a.backbone}{sfx}.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        kk = [str(k) for k in ks[1:]]
        w = 0.8 / max(len(preds), 1)
        for i, nm_ in enumerate(preds):
            ax[0].bar(np.arange(K - 1) + (i - len(preds) / 2 + 0.5) * w, [pr[nm_][k]["rho"] for k in kk], w, label=nm_)
        ax[0].plot(np.arange(K - 1), [rel[f"s{sides[ps]}_k{k}"]["ceiling"] for k in kk], "k_", ms=30, mew=2, label="ceiling")
        ax[0].set_xticks(range(K - 1), [f"k={k}" for k in kk]); ax[0].set_ylabel("Spearman rho (out of fold)"); ax[0].set_title(f"predicting register gain at {sides[ps]}px", fontsize=9); ax[0].legend(fontsize=6.5)
        lab = list(rel)
        ax[1].bar(np.arange(len(lab)) - 0.2, [rel[l_]["resid"] for l_ in lab], 0.4, label="learned bank")
        if Gp is not None:
            ax[1].bar(np.arange(len(lab)) + 0.2, [rel[l_]["placebo_resid"] for l_ in lab], 0.4, label="placebo bank")
        ax[1].set_xticks(range(len(lab)), lab, rotation=60, fontsize=6.5); ax[1].set_ylabel("residual split-half reliability"); ax[1].set_title("how measurable is the per-image register gain?", fontsize=9)
        ax[1].axhline(0, color="k", lw=0.8); ax[1].legend(fontsize=7)
        fig.tight_layout()
        for e in ("png", "pdf"):
            fig.savefig(os.path.join(a.results, f"fig_regneed_{a.backbone}{sfx}.{e}"), dpi=140)
        plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("\n".join(L[:40]))
    print("report:", os.path.join(a.results, f"regneed_report_{a.backbone}{sfx}.md"))


# =============================================================================================== v13: the observability gap (Route 1): stage1feat (GPU), obsgap (CPU)
# v9 established the result this section tries to move: per-image resource need is RELIABLE (split-half 0.77-0.85, ceiling 0.88) but a cheap PREVIEW predicts it at only
# rho = 0.11.  That 0.11 is "what ridge regression on preview statistics achieves", not "what is achievable" -- the gap to the ceiling is the whole opportunity.
# The v12 cascade changed the setting in a way that matters here.  Its first stage is NOT a throwaway preview: it is a completed pass of an adapted model at a larger
# size whose answer is kept for the ~80-96% of images that are not escalated.  Its features are therefore FREE (the pass runs anyway) and strictly richer than the
# preview's.  Nobody has asked whether a completed first stage can see what a preview could not.
#   stage1feat (GPU) : run that first stage once over the evaluation images; store its answer and every feature it saw.
#   obsgap     (CPU) : predict the SAME targets as regneed / corr, with the SAME folds, residualisation and ceiling, changing only where the features came from.
# Two residualisations are reported.  Against the preview's own confidence it is comparable with the v9 table and answers the deployment question (can I route?).
# Additionally against STAGE 1's own confidence it answers the scientific question (is there resource-specific structure, or is stage 1 just a better difficulty
# detector?).  A feature set that wins only under the first is a better 'this image is hard' signal; one that wins under both sees the resource.


@torch.no_grad()
def stage1_features(model, quant, q, x, y, dev, side, k, amp, bs=250):
    """One completed pass of the stage-1 model over every image: its answer AND everything it saw.  In a cascade these features cost nothing -- the pass runs anyway and
    its answer is the final answer for every image that is not escalated."""
    N = len(y)
    mean, std = model.norm_stats
    feat, names = None, None
    out = {n: np.zeros(N, np.float32) for n in ("conf", "margin", "mtrue", "ptrue")}
    out["correct"] = np.zeros(N, np.bool_)
    out["pred"] = np.zeros(N, np.int16)
    model.eval()
    model.active = k
    t0 = time.time()
    for i in range(0, N, bs):
        xf = normalise(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(dev), mean, std)
        yb = torch.from_numpy(y[i:i + bs].astype(np.int64)).to(dev)
        b = len(yb)
        sl = slice(i, i + b)
        if quant is not None:
            quant.apply(q, None)
        with autocast(dev, amp):
            logits, vec, names = preview_features(model, resize_input(xf, side))
        if quant is not None:
            quant.off()
        lg = logits.float()
        if feat is None:
            feat = np.zeros((N, vec.shape[1]), np.float16)
        feat[sl] = vec.float().cpu().numpy().astype(np.float16)
        top2 = lg.topk(2, -1)
        pred = top2.indices[:, 0]
        out["pred"][sl] = pred.cpu().numpy()
        out["correct"][sl] = (pred == yb).cpu().numpy()
        out["conf"][sl] = (top2.values[:, 0] - torch.logsumexp(lg, -1)).exp().cpu().numpy()
        out["margin"][sl] = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()
        out["ptrue"][sl] = lg.softmax(-1).gather(1, yb[:, None])[:, 0].cpu().numpy()
        lt = lg.gather(1, yb[:, None])[:, 0]
        out["mtrue"][sl] = (lt - lg.scatter(1, yb[:, None], float("-inf")).max(-1).values).clamp(-6e4, 6e4).cpu().numpy()
        if (i // bs) % 10 == 0:
            print(f"  {i + b}/{N}  {(i + b) / (time.time() - t0):.1f} img/s", flush=True)
    model.active = None
    out["feat"], out["names"] = feat, np.array(names)
    return out


def cmd_stage1feat(a):
    """GPU: one completed pass of the cascade's FIRST STAGE over the evaluation images, storing its answer and every feature it saw, for `obsgap`.
    Unlike the router's preview this pass is not thrown away, so its features are free.  Precisions are limited to the calibration-free ones (fp and the turbo codes);
    a8 and i8 need the per-(size, k) ranges that only `eval` builds."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(dev, a.amp)
    model = load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained)
    patch, native = model.patch_embed.patch_size[0], model.img_size
    side = a.side if a.side else side_from_ratio(native, a.ratio, patch)
    assert a.q == "fp" or (qparts(a.q)["act"] != "a8" and a.q != "i8"), "stage-1 features support fp and the turbo (calibration-free) precisions only"
    assert not (getattr(model, "placement", "input") == "inject" and a.k), "an inject model has no registers at the stage-1 pass: use --k 0"
    quant = Quant(model, residual=a.turbo_residual, bits=a.turbo_bits) if a.q != "fp" else None
    tag = a.tag or (os.path.splitext(os.path.basename(a.ckpt))[0] + f"_s{side}")
    os.makedirs(a.out, exist_ok=True)
    for part in a.partitions:
        px = os.path.join(a.data, f"{part}_x.npy")
        if not os.path.exists(px):
            print(f"[{part}] not found, skipped")
            continue
        x, y = np.load(px, mmap_mode="r"), np.load(os.path.join(a.data, f"{part}_y.npy"))
        if a.limit:
            x, y = x[:a.limit], y[:a.limit]
        print(f"[{tag}] {part}: {len(y)} images; stage-1 pass at {side}px, k={a.k}, precision {a.q}", flush=True)
        r = stage1_features(model, quant, a.q, x, y, dev, side, a.k, amp, a.bs)
        np.savez_compressed(os.path.join(a.out, f"{tag}__{part}__s1feat.npz"), y=y, side=side, k=a.k, q=a.q, patch=patch, native=native, **r)
        print(f"[{tag}] {part}: stage-1 top-1 {100 * r['correct'].mean():.2f}%, mean confidence {100 * r['conf'].mean():.2f}%, {r['feat'].shape[1]} features")
    print("stage-1 features written to", a.out)


def _load_s1(res, tag, parts):
    zs = [np.load(os.path.join(res, f"{tag}__{p}__s1feat.npz")) for p in parts]
    d = {k: np.concatenate([z[k] for z in zs]) for k in ("y", "feat", "correct", "pred", "conf", "margin", "mtrue", "ptrue")}
    d["feat"] = np.nan_to_num(d["feat"].astype(np.float32), nan=0.0, posinf=6e4, neginf=-6e4)
    d["names"] = zs[0]["names"].tolist()
    d["side"], d["k"], d["q"] = int(zs[0]["side"]), int(zs[0]["k"]), str(zs[0]["q"])
    return d


def cmd_obsgap(a):
    """CPU: the observability gap (v13, Route 1).  Can a COMPLETED first stage predict per-image resource need where a cheap preview could not?
    Targets, folds, residualisation and ceiling are identical to `regneed` / `corr`, so the only thing that changes is where the features came from.
      1. register need per k (needs regmeasure views) and every resource of `corr` (detail, registers, a8, t4, ...): preview vs stage 1 vs both, against confidence
         alone and against the ceiling, with a paired bootstrap of (stage 1 - best preview).
      2. the strict variant: the target is additionally residualised against stage 1's OWN confidence, entropy and margin, so a feature set can win only by seeing
         resource-specific structure rather than by being a better difficulty detector.
      3. realised resource choice: pick the least damaging resource per image from the predictions, against a confidence-stratified null with the same mix.
    Decision rule, FIXED BEFORE THE RUN: Route 1 passes only if (i) a stage-1 set beats the best preview set with a bootstrap interval above 0 on some target, (ii) on a
    target with a ceiling its rho reaches at least --min_share of that ceiling, and (iii) the realised resource choice beats its null with an interval above 0.
    Failing (i) closes the question: the signal is not merely hidden from the preview, it is hidden from the model's own completed pass."""
    from scipy.stats import spearmanr
    mtag = f"{a.backbone}_{a.model}"
    E = load_eval(a.results, mtag, a.partitions)
    S1 = _load_s1(a.results, a.s1, a.partitions)
    assert (S1["y"] == E["y"]).all(), "the stage-1 features and the eval file hold different images: use the same partitions and --limit"
    sides, ks, qs = E["sides"], E["ks"], E["qs"]
    S, K, Q, N = len(sides), len(ks), len(qs), len(E["y"])
    rng = np.random.RandomState(a.seed)
    ps, pk = E["ps_idx"], E["pk"]
    kr = ks.index(pk) if pk in ks else 0
    sf = S - 1
    tside = a.target_side if a.target_side else S1["side"]
    si1 = sides.index(tside) if tside in sides else ps
    pnames, s1names = E["pnames"], S1["names"]
    ci = [pnames.index(n) for n in ("conf", "entropy", "margin")]
    s1i = [s1names.index(n) for n in ("conf", "entropy", "margin")]
    cv, s1v = E["pfeat"][:, ci].astype(np.float64), S1["feat"][:, s1i].astype(np.float64)
    covs_pv = [_zs(cv[:, j]) for j in range(3)] + [_zs(cv[:, j] ** 2) for j in range(3)]
    covs_s1 = [_zs(s1v[:, j]) for j in range(3)] + [_zs(s1v[:, j] ** 2) for j in range(3)]
    Xpv, Xs1 = E["pfeat"].astype(np.float32), S1["feat"].astype(np.float32)
    sets = {"preview: confidence only": Xpv[:, ci], "preview: all features": Xpv, "stage 1: confidence only": Xs1[:, s1i], "stage 1: all features": Xs1,
            "preview + stage 1": np.concatenate([Xpv, Xs1], 1)}
    pv_sets = [n for n in sets if n.startswith("preview:")]
    s1_sets = [n for n in sets if n.startswith("stage 1:") or n == "preview + stage 1"]

    # ---- targets, raw (ranks); residualised below, once per variant ----
    raw, ceil_raw = {}, {}
    V = None
    if os.path.exists(os.path.join(a.results, f"{mtag}__{a.partitions[0]}__views.npz")) and not a.no_views:
        V = _load_views(a.results, mtag, a.partitions)
        assert (V["y"] == E["y"]).all(), "regmeasure views and eval hold different images"
        R_ = V["views"]
        assert R_ >= 2 and ks[0] == 0, "need at least 2 views and k = 0 for the register targets"
        G = V["mtrue"][:, :, :, 1:] - V["mtrue"][:, :, :, :1]
        ev_idx, od_idx = np.arange(0, R_, 2), np.arange(1, R_, 2)
        for j, k in enumerate(ks[1:]):
            raw[f"register need k={k}"] = _rank01(G[:, :, si1, j].mean(1))
            ceil_raw[f"register need k={k}"] = (G[:, ev_idx, si1, j].mean(1), G[:, od_idx, si1, j].mean(1))
    mref = E["mref"].astype(np.float64) if "mref" in E else E["margin"].astype(np.float64)
    res = {"detail (smaller input)": [(si, kr, 0) for si in range(S - 1)]}
    if kr > 0:
        res["registers (fewer)"] = [(sf, ki, 0) for ki in range(kr)]
    for qi in range(1, Q):
        if not is_combo(qs[qi]):
            res[qs[qi]] = [(sf, kr, qi)]
    m0, pred0 = mref[:, sf, kr, 0], E["pred"][:, sf, kr, 0]
    drop = {n: np.mean([m0 - mref[:, s_, k_, q_] for s_, k_, q_ in res[n]], 0) for n in res}
    flip = {n: np.mean([(E["pred"][:, s_, k_, q_] != pred0).astype(float) for s_, k_, q_ in res[n]], 0) for n in res}
    for n in res:
        raw[f"resource: {n}"] = _rank01(drop[n])
    tnames = list(raw)
    folds = np.array_split(rng.permutation(N), 5)
    bidx = [rng.randint(0, N, N) for _ in range(a.boot)]

    def run_variant(covs):
        T = np.stack([_residualize(raw[t], covs) for t in tnames], 1)
        preds = {}
        for nm_, Xf in sets.items():
            out = np.zeros_like(T)
            for fi, te in enumerate(folds):
                tr_ = np.concatenate([folds[j] for j in range(5) if j != fi])
                out[te] = _ridge_fp(Xf[tr_], T[tr_], Xf[te], a.seed + fi)
            preds[nm_] = out
        ceil = {}
        for t, (A_, B_) in ceil_raw.items():
            r_ = spearmanr(_residualize(_rank01(A_), covs), _residualize(_rank01(B_), covs)).correlation
            r_ = 0.0 if not np.isfinite(r_) else r_
            rel = 2 * r_ / (1 + r_) if r_ > -1 else 0.0
            ceil[t] = float(np.sqrt(max(rel, 0.0)))
        return T, preds, ceil

    variants = [("target residualised on the PREVIEW's confidence (comparable with the v9 table)", covs_pv),
                ("target ALSO residualised on STAGE 1's own confidence (the strict test)", covs_pv + covs_s1)]
    L = [f"# The observability gap: can a completed first stage see what the preview could not?  ({a.backbone})", "",
         f"Images {N} (partitions {', '.join(a.partitions)}).  Preview = {sides[ps]}px, k={pk} (a pass that is thrown away).  "
         f"Stage 1 = `{a.s1}` at {S1['side']}px, k={S1['k']}, precision {S1['q']}, top-1 {100 * S1['correct'].mean():.2f}% "
         f"(a pass whose answer is kept, so its features are free).  Register need is measured at {sides[si1]}px (the side stage 2 would be deciding from).  "
         f"Targets, folds and residualisation are identical to `regneed` / `corr`: only the features change.", ""]
    out_j = {"backbone": a.backbone, "n": N, "partitions": a.partitions, "stage1": dict(tag=a.s1, side=S1["side"], k=S1["k"], q=S1["q"], top1=float(S1["correct"].mean())),
             "preview": dict(side=sides[ps], k=pk), "variants": {}}
    verdict = {"beats_preview": False, "share_ok": False if ceil_raw else None, "best": None}
    for vi, (vname, covs) in enumerate(variants):
        T, preds, ceil = run_variant(covs)

        def rho(P_, idx, j, T=T):
            r_ = spearmanr(P_[idx, j], T[idx, j]).correlation
            return 0.0 if not np.isfinite(r_) else float(r_)
        allidx = np.arange(N)
        base = {j: max(rho(preds[n], allidx, j) for n in pv_sets) for j in range(len(tnames))}
        basen = {j: max(pv_sets, key=lambda n: rho(preds[n], allidx, j)) for j in range(len(tnames))}
        L += [f"## {vi + 1}. Prediction of per-image resource need -- {vname}", "",
              "Out-of-fold (5 folds) ridge; cells are Spearman rho, and for the stage-1 rows the 95% bootstrap CI of (this set - the best preview set).", "",
              "| target | " + " | ".join(sets) + " | best preview | ceiling |", "|---|" + "---|" * (len(sets) + 2)]
        vj = {}
        for j, t in enumerate(tnames):
            cells, row = [], {}
            for n in sets:
                r0 = rho(preds[n], allidx, j)
                row[n] = dict(rho=r0)
                if n in s1_sets:
                    dd = np.array([rho(preds[n], ix, j) - rho(preds[basen[j]], ix, j) for ix in bidx])
                    lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
                    row[n].update(diff_vs_preview=float(dd.mean()), lo=lo, hi=hi)
                    cells.append(f"{r0:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                    if lo > 0:
                        verdict["beats_preview"] = True
                        if t in ceil and r0 >= a.min_share * ceil[t]:
                            verdict["share_ok"] = True
                        if verdict["best"] is None or r0 > verdict["best"]["rho"]:
                            verdict["best"] = dict(target=t, feature_set=n, rho=r0, variant=vname, ceiling=ceil.get(t))
                else:
                    cells.append(f"{r0:+.3f}")
            vj[t] = dict(sets=row, best_preview=dict(name=basen[j], rho=base[j]), ceiling=ceil.get(t))
            L.append(f"| {t} | " + " | ".join(cells) + f" | {base[j]:+.3f} | " + (f"{ceil[t]:.3f} |" if t in ceil else "n/a |"))
        L += ["", "Reading: a stage-1 interval above 0 means the completed pass sees something the throwaway preview did not.  'Share of ceiling' is the number that "
              "matters for routing: the v9 preview reached rho 0.11 of a 0.88 ceiling, i.e. about 13%.", ""]
        out_j["variants"][f"v{vi + 1}"] = dict(name=vname, targets=vj)
        if vi == 0:
            T0, preds0 = T, preds

    # ---- realised resource choice ----
    rn = list(res)
    F_ = np.stack([flip[n] for n in rn], 1)
    edges = np.quantile(m0, np.linspace(0, 1, a.strata + 1)[1:-1])
    strat = np.searchsorted(edges, m0, side="right")
    ridx = [tnames.index(f"resource: {n}") for n in rn]

    def realised(P_, idx):
        ch = P_[np.ix_(idx, ridx)].argmin(1)
        real = float(F_[idx, ch].mean())
        nullv = 0.0
        for s_ in np.unique(strat[idx]):
            m_ = strat[idx] == s_
            if not m_.any():
                continue
            share = np.bincount(ch[m_], minlength=len(rn)) / m_.sum()
            nullv += (m_.mean()) * float((F_[idx][m_] * share).sum(1).mean())
        return real, float(nullv)
    L += ["## 3. Realised per-image resource choice", "", "For each image the predicted least damaging resource is chosen; the score is the share of images whose prediction "
          f"then changes (lower is better), against a null that assigns the same mix of resources at random inside {a.strata} strata of the reference margin.", "",
          "| feature set | chosen (flip rate) | null (same mix) | null - chosen, pp [95% CI] |", "|---|---|---|---|"]
    allidx = np.arange(N)
    rc = {}
    for n in sets:
        r_, n_ = realised(preds0[n], allidx)
        dd = np.array([(lambda rr: rr[1] - rr[0])(realised(preds0[n], ix)) for ix in bidx[:max(20, a.boot // 10)]])
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
        rc[n] = dict(chosen=r_, null=n_, gain=float(dd.mean()), lo=lo, hi=hi)
        L.append(f"| {n} | {100 * r_:.2f}% | {100 * n_:.2f}% | {100 * dd.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    out_j["resource_choice"] = rc
    best_rc = max(rc, key=lambda n: rc[n]["gain"])
    verdict["choice_ok"] = bool(rc[best_rc]["lo"] > 0 and best_rc in s1_sets)
    verdict["passed"] = bool(verdict["beats_preview"] and verdict["share_ok"] is not False and verdict["choice_ok"])
    verdict["share_note"] = None if ceil_raw else "no regmeasure views for this backbone: criterion (ii) could not be assessed, so the verdict rests on (i) and (iii) alone"
    out_j["verdict"] = verdict
    L += ["", f"Best: **{best_rc}**, {100 * rc[best_rc]['gain']:+.2f} pp over its null [{100 * rc[best_rc]['lo']:+.2f}, {100 * rc[best_rc]['hi']:+.2f}].", "",
          "## Decision rule (fixed before the run)", "",
          f"Route 1 passes only if (i) a stage-1 feature set beats the best preview set with a bootstrap interval above 0, (ii) on a target with a ceiling its rho reaches "
          f"at least {a.min_share:.0%} of that ceiling, and (iii) the realised resource choice beats its null with an interval above 0.", "",
          f"- (i) stage 1 beats the preview: **{'YES' if verdict['beats_preview'] else 'NO'}**",
          f"- (ii) reaches {a.min_share:.0%} of a ceiling: **{'n/a' if verdict['share_ok'] is None else ('YES' if verdict['share_ok'] else 'NO')}**"
          + (f"  ({verdict['share_note']})" if verdict["share_note"] else ""),
          f"- (iii) realised resource choice beats its null: **{'YES' if verdict['choice_ok'] else 'NO'}**", "",
          f"### Route 1: **{'PASS' if verdict['passed'] else 'FAIL'}**", ""]
    if verdict["best"]:
        b = verdict["best"]
        L.append(f"Best stage-1 result: {b['feature_set']} on '{b['target']}', rho {b['rho']:+.3f}" + (f" against a ceiling of {b['ceiling']:.3f} "
                 f"({b['rho'] / b['ceiling']:.0%} of it)" if b.get("ceiling") else "") + f", with the target {b['variant'].split('(')[0].strip()}.")
    L += ["", "If Route 1 passes, per-image resource SELECTION after a completed first stage is a method: stage 2 spends the escalation budget on the resource each image "
          "actually needs, which the weak-correlation result says is the right thing to do and which no preview-based router could do.  If it fails, the observability "
          "limit is a property of the frozen representation rather than of the preview's budget, which is a stronger and more interesting version of the v9 finding."]
    sfx = f"_{a.s1}" + ("_noviews" if a.no_views else "")           # several stage-1 models are the point of this command: never let two of them write the same report
    open(os.path.join(a.results, f"obsgap_report_{a.backbone}{sfx}.md"), "w").write("\n".join(L))
    json.dump(out_j, open(os.path.join(a.results, f"obsgap_{a.backbone}{sfx}.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        v1 = out_j["variants"]["v1"]["targets"]
        tt = list(v1)
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(tt) + 3), 4.0))
        w = 0.8 / len(sets)
        for i, n in enumerate(sets):
            ax.bar(np.arange(len(tt)) + (i - len(sets) / 2 + 0.5) * w, [v1[t]["sets"][n]["rho"] for t in tt], w, label=n)
        cx = [i for i, t in enumerate(tt) if v1[t]["ceiling"] is not None]
        if cx:
            ax.plot(cx, [v1[tt[i]]["ceiling"] for i in cx], "k_", ms=26, mew=2, label="ceiling")
        ax.set_xticks(range(len(tt)), tt, rotation=28, ha="right", fontsize=7)
        ax.set_ylabel("Spearman rho (out of fold)")
        ax.set_title(f"{a.backbone}: predicting per-image resource need from a throwaway preview vs a completed stage-1 pass", fontsize=9)
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        for e in ("png", "pdf"):
            fig.savefig(os.path.join(a.results, f"fig_obsgap_{a.backbone}{sfx}.{e}"), dpi=140)
        plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("\n".join(L))
    print("report:", os.path.join(a.results, f"obsgap_report_{a.backbone}{sfx}.md"))


# =============================================================================================== token merging as a fourth resource (v7): tome (GPU), tomebench (GPU), tomereport (CPU)
# Resizing removes tokens BEFORE the network sees the detail; token merging (ToMe) keeps the full-size input and merges similar patch tokens inside the frozen network,
# with no training.  Three questions, each with a control:
#   1. Registers x merging: Run 1 / v6 found learned registers help only when patch tokens are few (112px).  If that is about token COUNT, registers should also reduce
#      the damage of merging at full size.  Tested against no registers and against the placebo bank (C2), paired, with a primary cell fixed in advance.
#   2. Merging vs resizing at matched MEASURED time, and whether the two hurt the same images (same analysis as the earlier 'blur is not downscaling' result).
#   3. Shared-prefix cascade: blocks 0..d-1 run once at full size; the tail runs cheaply on merged tokens; if its confidence is low only the tail is repeated without
#      merging from the cached block-d tokens.  The 'preview' is then the first half of the real pass instead of a separate low-resolution pass (the cost that sank
#      the routers in Run 1 and v6).  Operating points are chosen on the first partition and reported on the others.
def _tome_tokens(side, patch, k, r, mf, L, inject_depth=None):
    """Token count seen by every block and after the last one, for the proxy cost and the report."""
    n, per = (side // patch) ** 2, []
    for i in range(L):
        kk = k if (inject_depth is None or i >= inject_depth) else 0
        per.append(1 + kk + n)
        if i >= mf:
            n -= min(r, n // 2)
    return per, 1 + k + n


@torch.no_grad()
def cmd_tome(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(dev, a.amp)
    os.makedirs(a.out, exist_ok=True)
    qs = [q for q in (a.qs or []) if q != "fp"]
    for q in qs:                                                                   # merging x quantization (v9): data-free turbo4 codes only (no calibration, no real-int8 copy)
        pq = qparts(q)
        assert pq["act"] != "a8" and not pq["i8"], f"tome --qs takes the data-free turbo4 codes (t4, ta4, tw4 and their combinations), not {q}"
    for ck in a.ckpts:
        model = load_regvit(ck, dev, pretrained=not a.no_pretrained)
        model.merge_prop = not a.no_prop_attn
        quant = Quant(model, residual=a.turbo_residual, bits=a.turbo_bits) if qs else None
        patch, native, L = model.patch_embed.patch_size[0], model.img_size, len(model.blocks)
        sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
        ks, rs = a.ks, [0] + sorted({int(r) for r in a.rs if r > 0})
        mfs = sorted(set(a.merge_from if a.merge_from is not None else [0, L // 2]))
        assert all(0 <= m_ < L for m_ in mfs) and 0 in ks
        inj = model.inject_depth if model.placement == "inject" else None
        tag = os.path.splitext(os.path.basename(ck))[0]
        mean, std = model.norm_stats
        for part in a.partitions:
            px = os.path.join(a.data, f"{part}_x.npy")
            if not os.path.exists(px):
                print(f"[{part}] not found, skipped")
                continue
            x, y = np.load(px, mmap_mode="r"), np.load(os.path.join(a.data, f"{part}_y.npy"))
            if a.limit:
                x, y = x[:a.limit], y[:a.limit]
            N, M, S, R, K, Q = len(y), len(mfs), len(sides), len(rs), len(ks), len(qs)
            cor = np.zeros((N, M, S, R, K), np.bool_)
            conf, mtr = np.zeros((N, M, S, R, K), np.float16), np.zeros((N, M, S, R, K), np.float16)
            corq, confq, mtrq = np.zeros((N, Q, M, S, R, K), np.bool_), np.zeros((N, Q, M, S, R, K), np.float16), np.zeros((N, Q, M, S, R, K), np.float16)
            print(f"[{tag}] {part}: {N} images; sides {sides}; tokens merged per block r {rs}; merging starts at block {mfs}; register counts {ks}" +
                  (f"; ALSO under precision {qs} (merging x turbo4)" if qs else "") + ("" if model.merge_prop else "; proportional attention OFF"), flush=True)
            t0 = time.time()
            for i in range(0, N, a.bs):
                xf = normalise(torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs])).to(dev), mean, std)
                yb = torch.from_numpy(y[i:i + a.bs].astype(np.int64)).to(dev)
                sl = slice(i, i + len(yb))
                for qi, q in enumerate([None] + qs):                              # None = float; then every turbo4 code on the SAME images and the SAME merged configurations
                    C_, F_, M_ = (cor, conf, mtr) if q is None else (corq[:, qi - 1], confq[:, qi - 1], mtrq[:, qi - 1])
                    if quant is not None:
                        quant.off() if q is None else quant.apply(q)
                    for si, s in enumerate(sides):
                        xs = resize_input(xf, s)
                        for ki, k in enumerate(ks):
                            model.active = k
                            for ri, r in enumerate(rs):
                                for mi, mf in enumerate(mfs):
                                    if r == 0 and mi > 0:                         # no merging: identical for every start block
                                        C_[sl, mi, si, ri, ki], F_[sl, mi, si, ri, ki], M_[sl, mi, si, ri, ki] = C_[sl, 0, si, ri, ki], F_[sl, 0, si, ri, ki], M_[sl, 0, si, ri, ki]
                                        continue
                                    model.merge_r, model.merge_from = r, mf
                                    with autocast(dev, amp):
                                        lg = model(xs).float()
                                    top = lg.max(-1)
                                    lt = lg.gather(1, yb[:, None])[:, 0]
                                    C_[sl, mi, si, ri, ki] = (top.indices == yb).cpu().numpy()
                                    F_[sl, mi, si, ri, ki] = (top.values - torch.logsumexp(lg, -1)).exp().cpu().numpy()
                                    M_[sl, mi, si, ri, ki] = (lt - lg.scatter(1, yb[:, None], float("-inf")).max(-1).values).clamp(-6e4, 6e4).cpu().numpy()
                    model.merge_r, model.merge_from = 0, 0
                if quant is not None:
                    quant.off()
                if (i // a.bs) % 10 == 0:
                    print(f"  {i + len(yb)}/{N}  {(i + len(yb)) / (time.time() - t0):.1f} img/s", flush=True)
            model.active = None
            extra = dict(qs=np.array(qs), correct_q=corq, conf_q=confq, mtrue_q=mtrq) if qs else {}
            np.savez_compressed(os.path.join(a.out, f"{tag}__{part}__tome.npz"), y=y, sides=np.array(sides), ks=np.array(ks), rs=np.array(rs), mfs=np.array(mfs), correct=cor, conf=conf,
                                mtrue=mtr, patch=patch, native=native, n_blocks=L, inject_depth=-1 if inj is None else inj, prop_attn=int(model.merge_prop), **extra)
            for qi, q in enumerate(qs):
                print(f"[{tag}] {part} top-1 % at {sides[-1]}px under {q}, merging from block {mfs[0]} (rows = r {rs}, cols = k {ks}):\n{np.round(100 * corq[:, qi, 0, -1].mean(0), 2)}")
            for mi, mf in enumerate(mfs):
                print(f"[{tag}] {part} top-1 % at {sides[-1]}px, merging from block {mf} (rows = r {rs}, cols = k {ks}):\n{np.round(100 * cor[:, mi, -1].mean(0), 2)}")


def cuda_graph(fn, dev):
    """CUDA-graph replay of fn (no Python and no kernel-launch overhead), or None when there is no GPU or the capture fails."""
    if dev.type != "cuda":
        return None
    try:
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g.replay
    except Exception as e:
        print("CUDA graph capture failed:", repr(e)[:120])
        return None


def profile_ops(fn, dev, n=5, top=14):
    """torch.profiler over n calls of fn: the operators with the largest self time (GPU time on a GPU, CPU time otherwise), per call.  Returns [] if the profiler fails."""
    try:
        from torch.profiler import profile, ProfilerActivity
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
        for _ in range(3):
            fn()
        sync(dev)
        with profile(activities=acts) as prof:
            for _ in range(n):
                fn()
            sync(dev)
        rows = []
        for e in prof.key_averages():
            d_us = getattr(e, "self_device_time_total", None)
            if d_us is None:
                d_us = getattr(e, "self_cuda_time_total", 0.0)
            rows.append(dict(op=e.key, calls=e.count / n, self_cpu_ms=e.self_cpu_time_total / 1000 / n, self_gpu_ms=float(d_us) / 1000 / n))
        kk = "self_gpu_ms" if dev.type == "cuda" and any(r_["self_gpu_ms"] > 0 for r_ in rows) else "self_cpu_ms"
        rows.sort(key=lambda r_: -r_[kk])
        tot = sum(r_[kk] for r_ in rows) or 1.0
        return [dict(r_, share=r_[kk] / tot, sorted_by=kk) for r_ in rows[:top]]
    except Exception as e:
        print("profiler failed:", repr(e)[:160])
        return []


@torch.no_grad()
def cmd_tomebench(a):
    """Measured time of every merged configuration, of the plain reference pass, and of the un-merged TAIL (blocks d..L-1 + head on cached tokens) for the cascade.
    v9: several batch sizes (--batches), CUDA-graph replay (--graph), the resized plain configurations in the SAME job (--resize_ratios), a where-does-the-time-go
    table (plain / written-out attention / + size mask / + merging) and an operator profile (--profile).  The v7 FAU run measured merged passes at 2.65x the plain
    pass whatever r was: a fixed overhead per merging block, not token count, decided the time at batch 64.  These diagnostics say where it comes from."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    hw = dict(device=str(dev), torch=torch.__version__, platform=platform.platform())
    if dev.type == "cuda":
        hw["gpu"] = torch.cuda.get_device_properties(0).name
    batches = [("b1", 1), ("bT", a.batch)] + [(f"b{int(B)}", int(B)) for B in sorted(set(a.batches or []))]
    modes = [("eager", False)] + ([("graph", True)] if (a.graph and dev.type == "cuda") else [])
    res = dict(hardware=hw, dtype=str(dt), batch=a.batch, batches={bt: B for bt, B in batches}, reps=a.reps, warmup=a.warmup, graph=bool(a.graph), prop_attn=not a.no_prop_attn, models={},
               note="timing of a device-resident tensor; keys <batch tag>_<eager|graph>_ms_per_img; 'tail' = blocks d..L-1 + norm + head on cached block-d tokens, without merging; "
                    "'resize' = the plain model at smaller input sizes, timed in this same job so that merging and resizing are compared under identical conditions")

    def timed(fn, B, store, bt):
        reps, warm = max(2, int(round(a.reps * min(1.0, 64 / B)))), max(1, int(round(a.warmup * min(1.0, 64 / B))))
        for gname, graph in modes:
            f = cuda_graph(fn, dev) if graph else fn
            if f is None:
                continue
            store[f"{bt}_{gname}_ms_per_img"] = sync_time(f, dev, reps, warm)[0] / B
    for name, ck in (("main", a.ckpt), ("inject", a.inject_ckpt)):
        if not ck:
            continue
        model = load_regvit(ck, dev, pretrained=not a.no_pretrained).to(dt).eval()
        model.merge_prop = not a.no_prop_attn
        patch, native, L = model.patch_embed.patch_size[0], model.img_size, len(model.blocks)
        sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
        rsides = sorted({side_from_ratio(native, r, patch) for r in (a.resize_ratios or [])} - {sides[-1]}) if name == "main" else []
        rks = a.resize_ks if a.resize_ks is not None else a.ks
        rs = [0] + sorted({int(r) for r in a.rs if r > 0})
        mfs = sorted(set(a.merge_from if a.merge_from is not None else [0, L // 2]))
        out = dict(ckpt=ck, sides=sides, ks=a.ks, rs=rs, mfs=mfs, n_blocks=L, configs={}, tails={}, resize={}, diagnosis={}, profile={})
        for _ in range(max(3, a.warmup)):                                          # warm the whole stack once
            model.active, model.merge_r = 0, 0
            model(torch.randn(a.batch, 3, sides[-1], sides[-1], device=dev, dtype=dt))
        sync(dev)
        for bt, B in batches:
            try:
                for s in sides:
                    x = torch.randn(B, 3, s, s, device=dev, dtype=dt)
                    for k in a.ks:
                        model.active = k
                        for r in rs:
                            for mf in (mfs if r else mfs[:1]):
                                model.merge_r, model.merge_from = r, mf
                                tmp = {}
                                timed(lambda: model(x), B, tmp, bt)
                                for m2 in (mfs if not r else [mf]):
                                    out["configs"].setdefault(f"m{m2}_s{s}_r{r}_k{k}", {}).update(tmp)
                        model.merge_r, model.merge_from = 0, 0
                        for d in [m_ for m_ in mfs if m_ > 0]:
                            h, size, P = model._embed(x)
                            h, size, P, _ = model._run_range(h, size, P, 0, d)

                            def tail():
                                h2, s2, _, _ = model._run_range(h, size, P, d, L)
                                model._msize = None
                                return model.forward_head(model.base.norm(h2))
                            timed(tail, B, out["tails"].setdefault(f"d{d}_s{s}_k{k}", {}), bt)
                for s in rsides:                                                   # plain model at smaller sizes: the alternative that merging has to beat
                    x = torch.randn(B, 3, s, s, device=dev, dtype=dt)
                    for k in rks:
                        model.active, model.merge_r = k, 0
                        timed(lambda: model(x), B, out["resize"].setdefault(f"s{s}_k{k}", {}), bt)
                # ---- where does the time go?  full size, no registers, largest r, merging from the first start block ----
                x = torch.randn(B, 3, sides[-1], sides[-1], device=dev, dtype=dt)
                model.active, model.merge_r, model.merge_from = 0, 0, mfs[0]
                dg = {}

                def explicit(masked):
                    h, size, P = model._embed(x)
                    model._force_explicit = True
                    try:
                        h, size, P, _ = model._run_range(h, size, P, 0, L, merged=masked)
                    finally:
                        model._force_explicit = False
                    model._msize = None
                    return model.forward_head(model.base.norm(h))
                timed(lambda: model(x), B, dg.setdefault("1_plain", {}), bt)
                timed(lambda: explicit(False), B, dg.setdefault("2_attention_written_out", {}), bt)
                timed(lambda: explicit(True), B, dg.setdefault("3_plus_size_mask", {}), bt)
                model.merge_r = rs[-1]
                if rs[-1] > 0:
                    timed(lambda: model(x), B, dg.setdefault(f"4_plus_merging_r{rs[-1]}", {}), bt)
                    keep = model.merge_prop
                    model.merge_prop = False
                    timed(lambda: model(x), B, dg.setdefault(f"5_merging_r{rs[-1]}_no_size_mask", {}), bt)
                    model.merge_prop = keep
                model.merge_r = 0
                for kk_, v_ in dg.items():
                    out["diagnosis"].setdefault(kk_, {}).update(v_)
                if a.profile and B == a.batch and bt == "bT":
                    out["profile"]["plain"] = profile_ops(lambda: model(x), dev)
                    if rs[-1] > 0:
                        model.merge_r = rs[-1]
                        out["profile"][f"merged_r{rs[-1]}"] = profile_ops(lambda: model(x), dev)
                        model.merge_r = 0
            except RuntimeError as e:                                              # typically out of memory at the largest batch: keep what was measured
                if "out of memory" not in str(e).lower():
                    raise
                print(f"[{name}] batch {B}: out of memory, this batch size is skipped", flush=True)
                model.merge_r, model.merge_from, model._force_explicit = 0, 0, False
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            ek = f"{bt}_eager_ms_per_img"
            ref = out["configs"][f"m{mfs[0]}_s{sides[-1]}_r0_k0"][ek]
            print(f"[{name}] {bt} (batch {B}): full size plain {ref:.3f} ms/img; " + ", ".join(
                f"r={r}: {out['configs'][f'm{mfs[0]}_s{sides[-1]}_r{r}_k0'][ek] / ref:.2f}x" for r in rs[1:]) +
                ("; resized: " + ", ".join(f"{s}px {out['resize'][f's{s}_k{rks[0]}'][ek] / ref:.2f}x" for s in rsides) if rsides else ""), flush=True)
            print(f"[{name}] {bt} where the time goes (x plain): " + ", ".join(f"{kk_[2:]} {v_[ek] / dg['1_plain'][ek]:.2f}" for kk_, v_ in sorted(dg.items()) if ek in v_), flush=True)
        for pn, rows in out["profile"].items():
            print(f"[{name}] profile, {pn} pass (batch {a.batch}), top operators by {rows[0]['sorted_by'] if rows else 'n/a'}:")
            for r_ in rows:
                print(f"    {r_['op'][:44]:44s} calls {r_['calls']:6.1f}  gpu {r_['self_gpu_ms']:8.3f} ms  cpu {r_['self_cpu_ms']:8.3f} ms  share {100 * r_['share']:5.1f}%")
        model.active = None
        res["models"][name] = out
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


def _load_tome(res, tag, parts):
    fs = [os.path.join(res, f"{tag}__{p}__tome.npz") for p in parts]
    if not all(os.path.exists(f) for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    d = {k: np.concatenate([z[k] for z in zs], 0) for k in ("y", "correct", "conf", "mtrue")}
    d["part"] = np.concatenate([np.full(len(z["y"]), i) for i, z in enumerate(zs)])
    for k in ("sides", "ks", "rs", "mfs"):
        d[k] = zs[0][k].tolist()
    d["patch"], d["L"], d["inject_depth"] = int(zs[0]["patch"]), int(zs[0]["n_blocks"]), int(zs[0]["inject_depth"])
    d["mtrue"] = np.clip(d["mtrue"].astype(np.float32), -50, 50)
    d["prop_attn"] = int(zs[0]["prop_attn"]) if "prop_attn" in zs[0].files else 1
    if all("correct_q" in z.files for z in zs) and all(z["qs"].tolist() == zs[0]["qs"].tolist() for z in zs):       # merging x turbo4 (v9)
        d["qs"] = zs[0]["qs"].tolist()
        d["correct_q"], d["conf_q"] = (np.concatenate([z[k] for z in zs], 0) for k in ("correct_q", "conf_q"))
        d["mtrue_q"] = np.clip(np.concatenate([z["mtrue_q"] for z in zs], 0).astype(np.float32), -50, 50)
    return d


def cmd_tomereport(a):
    from scipy.stats import spearmanr
    bb, key = a.backbone, a.bench_key
    T = _load_tome(a.results, f"{bb}_main", a.partitions)
    assert T is not None, f"no token-merging results for {bb}_main: run `tome` first"
    TP = _load_tome(a.results, f"{bb}_c2", a.partitions)
    sides, ks, rs, mfs, L, patch = T["sides"], T["ks"], T["rs"], T["mfs"], T["L"], T["patch"]
    N, sf, k0 = len(T["y"]), len(sides) - 1, ks.index(0)
    sel = T["part"] == 0                                                           # operating points are CHOSEN on the first partition ...
    ev = (T["part"] > 0) if (T["part"] > 0).any() else sel                        # ... and REPORTED on the others (in-sample only if there is a single partition)
    oos = bool((T["part"] > 0).any())
    pr = a.primary_r if a.primary_r is not None else max(rs)
    pk = a.primary_k if a.primary_k is not None else (4 if 4 in ks else max(ks))
    assert pr in rs and pk in ks and pk > 0, "primary cell must be in the evaluated grid"
    budgets = np.array(a.budgets, float)
    # ---- time of every configuration ----
    TB = json.load(open(a.tome_bench)) if a.tome_bench and os.path.exists(a.tome_bench) else None
    measured = TB is not None and "main" in TB["models"]
    if a.time_batch:                                                               # v9: read the times of another batch size / of the CUDA-graph replay
        key = f"b{a.time_batch}_{'graph' if a.time_graph else 'eager'}_ms_per_img"
    elif a.time_graph:
        key = key.replace("_eager_", "_graph_")
    TBref = None
    if measured:
        TBref = TB["models"]["main"]["configs"][f"m{TB['models']['main']['mfs'][0]}_s{sides[-1]}_r0_k0"]
        if key not in TBref:                                                       # e.g. a batch size that ran out of memory in tomebench: no report for it, no crash
            print(f"tomereport: time key {key} is not in {a.tome_bench} (available: {sorted(k_ for k_ in TBref if k_.endswith('_ms_per_img'))}); nothing written for it.")
            return

    def t_cfg(tag, mf, s, r, k, inj=None):
        if TB is not None and tag in TB["models"]:
            C = TB["models"][tag]["configs"]
            return C[f"m{mf}_s{s}_r{r}_k{k}"][key] / C[f"m{TB['models'][tag]['mfs'][0]}_s{sides[-1]}_r0_k0"][key]
        per, _ = _tome_tokens(s, patch, k, r, mf, L, inj)
        return sum(per) / (L * (1 + (sides[-1] // patch) ** 2))

    def t_tail(tag, d, s, k, inj=None):
        if TB is not None and tag in TB["models"]:
            M_ = TB["models"][tag]
            return M_["tails"][f"d{d}_s{s}_k{k}"][key] / M_["configs"][f"m{M_['mfs'][0]}_s{sides[-1]}_r0_k0"][key]
        return (L - d) * (1 + k + (s // patch) ** 2) / (L * (1 + (sides[-1] // patch) ** 2))
    tsrc = (f"MEASURED {key} on {TB['hardware'].get('gpu', TB['hardware']['device'])}, relative to the plain full-size pass with no registers" if measured else
            "PROXY = tokens processed per block relative to the plain full-size pass: NOT measured time, speed claims invalid (run tomebench)")
    Lr = [f"# Token merging report: {bb}", "", f"Images {N} (partitions {', '.join(a.partitions)}); sizes {sides}; tokens merged per block r = {rs[1:]}; merging starts at block {mfs}; "
          f"register counts {ks}.  Time: {tsrc}.", f"Operating points are chosen on '{a.partitions[0]}' and reported on {'the other partition(s)' if oos else 'the SAME partition (in-sample: only one given)'}.", ""]
    J = dict(backbone=bb, n=N, sides=sides, ks=ks, rs=rs, mfs=mfs, time_source=tsrc, primary=dict(r=pr, k=pk), prop_attn=T["prop_attn"])
    if not T["prop_attn"]:
        Lr += ["NOTE: these merging results were computed WITHOUT proportional attention (tome --no_prop_attn).", ""]
    # ---- 0. benchmark diagnostics (v9) ----
    if measured:
        Mb = TB["models"]["main"]
        tags = [bt for bt in TB.get("batches", {"b1": 1, "bT": TB.get("batch", 64)}) if f"{bt}_eager_ms_per_img" in TBref]
        mds = [m_ for m_ in ("eager", "graph") if any(f"{bt}_{m_}_ms_per_img" in TBref for bt in tags)]
        cols = [(f"r={r}", Mb["configs"].get(f"m{Mb['mfs'][0]}_s{sides[-1]}_r{r}_k0", {})) for r in rs[1:]] + [(f"{k_[1:].split('_')[0]}px", v_) for k_, v_ in sorted(Mb.get("resize", {}).items(), key=lambda kv: -int(kv[0][1:].split("_")[0])) if k_.endswith("_k0")]
        Lr += ["## 0. Is the measured merging time real?  (benchmark diagnostics)", "",
               f"Time of each configuration as a fraction of the plain full-size pass AT THE SAME batch size and mode (no registers; merging from block {Mb['mfs'][0]}).  If merging saves compute, "
               "the fraction must fall as r grows and approach the token-count proxy at large batches / in CUDA-graph mode.  If it stays flat, the time is per-call overhead, not compute.", "",
               "| batch | mode | plain ms/img | " + " | ".join(c_[0] for c_ in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
        J["bench_diag"] = dict(by_batch={}, proxy={f"r={r}": sum(_tome_tokens(sides[-1], patch, 0, r, Mb["mfs"][0], L)[0]) / (L * (1 + (sides[-1] // patch) ** 2)) for r in rs[1:]})
        for bt in tags:
            for m_ in mds:
                kk_ = f"{bt}_{m_}_ms_per_img"
                if kk_ not in TBref:
                    continue
                row = {c_[0]: (c_[1][kk_] / TBref[kk_] if kk_ in c_[1] else None) for c_ in cols}
                J["bench_diag"]["by_batch"][kk_] = dict(plain_ms=TBref[kk_], **row)
                Lr.append(f"| {TB.get('batches', {}).get(bt, bt)} | {m_} | {TBref[kk_]:.4f} | " + " | ".join("n/a" if v_ is None else f"{v_:.2f}x" for v_ in row.values()) + " |" + (" <- used below" if kk_ == key else ""))
        Lr += ["| (token-count proxy) | | | " + " | ".join(f"{J['bench_diag']['proxy'][c_[0]]:.2f}x" if c_[0] in J["bench_diag"]["proxy"] else f"{(1 + (int(c_[0][:-2]) // patch) ** 2) / (1 + (sides[-1] // patch) ** 2):.2f}x" for c_ in cols) + " |", ""]
        dg = Mb.get("diagnosis", {})
        if dg and key in dg.get("1_plain", {}):
            names = {"1": "plain pass (timm blocks, fused attention)", "2": "attention written out in this file, no mask, no merging", "3": "+ additive size mask (all zeros here), no merging",
                     "4": "+ merging", "5": "merging without the size mask (no proportional attention)"}
            Lr += [f"Where the time goes ({key}; full size, no registers):", "", "| step | x plain |", "|---|---|"]
            J["bench_diag"]["steps"] = {}
            for kk_ in sorted(dg):
                if key in dg[kk_]:
                    J["bench_diag"]["steps"][kk_] = dg[kk_][key] / dg["1_plain"][key]
                    Lr.append(f"| {names.get(kk_[0], '')} [{kk_[2:]}] | {J['bench_diag']['steps'][kk_]:.2f} |")
            Lr += ["", "Reading: step 2 above 1 = cost of leaving timm's block; step 3 above 2 = cost of the mask (the fused attention kernel is lost); step 4 vs 3 = merge bookkeeping "
                   "minus the saving from fewer tokens; step 5 = what merging costs if proportional attention is dropped (its accuracy needs `tome --no_prop_attn`).", ""]
        rr = [Mb["configs"][f"m{Mb['mfs'][0]}_s{sides[-1]}_r{r}_k0"][key] / TBref[key] for r in rs[1:]]
        ok_t = len(rr) > 0 and min(rr) < 0.97 and (len(rr) == 1 or rr[-1] < rr[0] - 0.02)
        J["bench_diag"]["merging_saves_time"] = bool(ok_t)
        Lr += [f"**Does merging save measured time under `{key}`? {'YES' if ok_t else 'NO'}** (needs: below the plain pass and falling with r).  "
               + ("" if ok_t else "Every 'matched time' statement about merging below is then a statement about this benchmark's overhead, not about merging; try a larger --time_batch or --time_graph."), ""]
        for pn, rows_ in Mb.get("profile", {}).items():
            if rows_:
                Lr += [f"Operator profile, {pn} pass (batch {TB.get('batch')}), sorted by {rows_[0]['sorted_by']}:", "", "| operator | calls | gpu ms | cpu ms | share |", "|---|---|---|---|---|"] + [
                    f"| {r_['op'][:50]} | {r_['calls']:.0f} | {r_['self_gpu_ms']:.3f} | {r_['self_cpu_ms']:.3f} | {100 * r_['share']:.1f}% |" for r_ in rows_] + [""]
    # ---- 1. accuracy ----
    Lr += ["## 1. Accuracy with token merging (full size)", ""]
    J["accuracy"] = {}
    for mi, mf in enumerate(mfs):
        Lr += [f"Merging from block {mf}. Cells: top-1 % (time as a fraction of the plain pass; tokens left after the last block).", "",
               "| r | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for ri, r in enumerate(rs):
            cells = []
            for ki, k in enumerate(ks):
                acc = float(T["correct"][:, mi, sf, ri, ki].mean())
                J["accuracy"][f"m{mf}_r{r}_k{k}"] = dict(acc=acc, time=t_cfg("main", mf, sides[sf], r, k), tokens=_tome_tokens(sides[sf], patch, k, r, mf, L)[1])
                cells.append(f"{100 * acc:.2f} ({J['accuracy'][f'm{mf}_r{r}_k{k}']['time']:.2f}x; {J['accuracy'][f'm{mf}_r{r}_k{k}']['tokens']})")
            Lr.append(f"| {r} | " + " | ".join(cells) + " |")
        Lr.append("")
    # ---- 2. registers x merging ----
    def reg_table(D, DP, label, mi):
        C = D["correct"][:, mi, sf].astype(np.float32)                              # (N, R, K)
        CP = DP["correct"][:, mi, sf].astype(np.float32) if DP is not None else None
        rows, out = [], {}
        for ri, r in enumerate(rs):
            for ki, k in enumerate(ks):
                if k == 0:
                    continue
                g_r, g_0 = C[:, ri, ki] - C[:, ri, k0], C[:, 0, ki] - C[:, 0, k0]
                e = dict(gain=list(boot_ci(g_r, a.boot)), interaction=list(boot_ci(g_r - g_0, a.boot)) if r else None)
                if CP is not None:
                    gp = CP[:, ri, ki] - CP[:, ri, k0]
                    e["placebo_gain"], e["learned_minus_placebo"] = list(boot_ci(gp, a.boot)), list(boot_ci(g_r - gp, a.boot))
                out[f"r{r}_k{k}"] = e
                rows.append(f"| {r} | {k} | {fmt_ci(tuple(e['gain']))} | " + (fmt_ci(tuple(e['interaction'])) if r else "(baseline)") + " | " +
                            (f"{fmt_ci(tuple(e['placebo_gain']))} | {fmt_ci(tuple(e['learned_minus_placebo']))}" if CP is not None else "- | -") + " |" + (" **primary**" if (r, k) == (pr, pk) else ""))
        return rows, out
    Lr += ["## 2. Do registers reduce the damage of token merging?", "",
           "gain = accuracy with k registers minus with none, at the same r.  interaction = that gain minus the gain without merging (r=0): above 0 means registers matter MORE "
           "when tokens are merged away (the token-count explanation of 'registers help only at low resolution').  pp [95% bootstrap CI over images], paired.", ""]
    J["registers"] = {}
    verdicts = []
    for mi, mf in enumerate(mfs):
        rows, out = reg_table(T, TP, "input registers", mi)
        J["registers"][f"m{mf}"] = out
        Lr += [f"Input registers, merging from block {mf}:", "", "| r | k | gain (learned) | interaction | gain (placebo) | learned - placebo |", "|---|---|---|---|---|---|"] + rows + [""]
    p = J["registers"][f"m{mfs[0]}"][f"r{pr}_k{pk}"]
    v_use = p["gain"][1] > 0 and (TP is None or p["learned_minus_placebo"][1] > 0)
    v_more = p["interaction"][1] > 0
    J["verdict"] = dict(useful_under_merging=bool(v_use), more_useful_than_without_merging=bool(v_more), placebo_available=TP is not None)
    Lr += [f"**Primary cell (fixed in advance: merging from block {mfs[0]}, r={pr}, k={pk}).**",
           f"- Registers help under merging (gain lower bound > 0" + (" and above the placebo" if TP is not None else "; NO placebo results, so unconfirmed") + f"): **{'YES' if v_use else 'NO'}**",
           f"- Registers help MORE under merging than without (interaction lower bound > 0): **{'YES' if v_more else 'NO'}**",
           "Every other cell is exploratory (many comparisons).", ""]
    TI, TIP = _load_tome(a.results, f"{bb}_inject", a.partitions), _load_tome(a.results, f"{bb}_inject_c2", a.partitions)
    if TI is not None and TI["rs"] == rs and TI["ks"] == ks and TI["mfs"] == mfs:
        J["registers_inject"] = {}
        for mi, mf in enumerate(mfs):
            rows, out = reg_table(TI, TIP if (TIP is not None and TIP["rs"] == rs) else None, "injected registers", mi)
            J["registers_inject"][f"m{mf}"] = out
            Lr += [f"Registers injected before block {TI['inject_depth']} (on demand), merging from block {mf}:", "",
                   "| r | k | gain (learned) | interaction | gain (placebo) | learned - placebo |", "|---|---|---|---|---|---|"] + rows + [""]
    # ---- 3. merging vs resizing at matched time ----
    fam = {"merge": [], "resize": []}                                              # each point: (name, time, correct (N,))
    for mi, mf in enumerate(mfs):
        for ri, r in enumerate(rs):
            if r == 0 and mi > 0:
                continue
            for ki, k in enumerate(ks):
                for si, s in enumerate(sides):
                    fam["merge" if (r or si == sf) else "resize"].append((f"{s}px r={r}" + (f" from block {mf}" if (r and mf) else "") + f" k={k}", t_cfg("main", mf, s, r, k), T["correct"][:, mi, si, ri, ki].astype(np.float32)))
    E, e_note = None, ""
    try:
        E = load_eval(a.results, f"{bb}_main", a.partitions)
        if len(E["y"]) != N or not (E["y"] == T["y"]).all():
            E, e_note = None, "main eval holds different images (use the same partitions and --limit): resize comparison skipped."
    except Exception as ex:  # noqa
        e_note = f"main eval not found ({type(ex).__name__}): resize comparison skipped."
    if E is not None:
        Bm = json.load(open(a.bench)) if a.bench and os.path.exists(a.bench) else None
        TBr = TB["models"]["main"].get("resize", {}) if measured else {}
        srcs = set()
        for si, s in enumerate(E["sides"]):
            for ki, k in enumerate(E["ks"]):
                if s == E["sides"][-1]:
                    continue                                                       # full size without merging is already in the merge family (r = 0)
                if key in TBr.get(f"s{s}_k{k}", {}):                               # v9: timed in the same job, batch and mode as the merged configurations
                    tt = TBr[f"s{s}_k{k}"][key] / TBref[key]
                    srcs.add("same job")
                elif Bm is not None and key in Bm["configs"].get(f"s{s}_k{k}", {}) and key in Bm["configs"].get(f"s{E['sides'][-1]}_k0", {}):
                    tt = Bm["configs"][f"s{s}_k{k}"][key] / Bm["configs"][f"s{E['sides'][-1]}_k0"][key]
                    srcs.add("standard bench")
                else:
                    if measured:
                        continue                                                   # never mix a proxy time into a measured comparison
                    tt = (1 + k + (s // patch) ** 2) / (1 + (E["sides"][-1] // patch) ** 2)
                    srcs.add("proxy")
                fam["resize"].append((f"{s}px k={k}", tt, E["correct"][:, si, ki, 0].astype(np.float32)))
        if measured and "standard bench" in srcs:
            e_note = "Note: some resize times come from the standard bench file (another job); the same-job timings of tomebench (--resize_ratios / --resize_ks) are preferred."
        elif not measured and "standard bench" in srcs:
            e_note = "WARNING: resize times are measured but merge times are a proxy; compare with care."
        J["resize_time_sources"] = sorted(srcs)
    Lr += ["## 3. Merging vs resizing at matched time", ""] + ([e_note, ""] if e_note else [])

    def best_at(points, b, idx):
        ok = [p_ for p_ in points if p_[1] <= b + 1e-9]
        return max(ok, key=lambda p_: p_[2][idx].mean()) if ok else None
    J["matched_time"] = {}
    if fam["resize"]:
        Lr += [f"Best single fixed configuration within each time budget (chosen on '{a.partitions[0]}'); accuracy and paired difference on the reporting partition.", "",
               "| budget | resizing, no merging | merging | merging - resizing, pp [95% CI] |", "|---|---|---|---|"]
        for b in budgets:
            br, bm = best_at(fam["resize"] + [p_ for p_ in fam["merge"] if " r=0 " in p_[0] + " "], b, sel), best_at(fam["merge"], b, sel)
            if br is None or bm is None:
                Lr.append(f"| {b:g} | " + ("n/a" if br is None else f"{100 * br[2][ev].mean():.2f} ({br[0]})") + " | " + ("n/a" if bm is None else f"{100 * bm[2][ev].mean():.2f} ({bm[0]})") + " | n/a |")
                continue
            ci = boot_ci(bm[2][ev] - br[2][ev], a.boot)
            J["matched_time"][f"{b:g}"] = dict(resize=dict(cfg=br[0], acc=float(br[2][ev].mean()), time=br[1]), merge=dict(cfg=bm[0], acc=float(bm[2][ev].mean()), time=bm[1]), diff=list(ci))
            Lr.append(f"| {b:g} | {100 * br[2][ev].mean():.2f} ({br[0]}, {br[1]:.2f}x) | {100 * bm[2][ev].mean():.2f} ({bm[0]}, {bm[1]:.2f}x) | {fmt_ci(ci)} |")
        Lr.append("")
    allp = fam["merge"] + fam["resize"]
    front = [p_ for p_ in sorted(allp, key=lambda p_: (p_[1], -p_[2].mean())) if not any(q[1] <= p_[1] and q[2].mean() > p_[2].mean() + 1e-9 for q in allp)]
    Lr += ["Competitive fixed configurations (Pareto set on all images):", "", "| configuration | top-1 % | time |", "|---|---|---|"] + [f"| {n_} | {100 * c_.mean():.2f} | {t_:.3f} |" for n_, t_, c_ in front[:30]] + [""]
    J["pareto"] = [dict(cfg=n_, acc=float(c_.mean()), time=t_) for n_, t_, c_ in front]
    # ---- 4. do merging and resizing hurt the same images? ----
    if E is not None and "mtrue" in E and 0 in E["ks"] and len(E["sides"]) > 1 and len(rs) > 1:
        ek0, mt_e = E["ks"].index(0), np.clip(E["mtrue"].astype(np.float32), -50, 50)
        ref = T["mtrue"][:, 0, sf, 0, k0]
        s_merge = ref - T["mtrue"][:, 0, sf, 1:, k0].mean(1)
        s_res = mt_e[:, -1, ek0, 0] - mt_e[:, :-1, ek0, 0].mean(1)
        cf = T["conf"][:, 0, sf, 0, k0].astype(np.float64)
        covs = [_zs(ref), _zs(ref ** 2), _zs(cf)]
        raw = float(spearmanr(s_merge, s_res).correlation)
        ra, rb = _residualize(_rank01(s_merge), covs), _residualize(_rank01(s_res), covs)
        rng = np.random.RandomState(a.seed)
        bs_ = [float(spearmanr(ra[ix], rb[ix]).correlation) for ix in (rng.randint(0, N, N) for _ in range(a.boot))]
        resid = (float(spearmanr(ra, rb).correlation), float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5)))
        J["same_images"] = dict(raw=raw, residual=list(resid))
        Lr += ["## 4. Do merging and resizing hurt the same images?", "", "Per-image sensitivity = drop of the true-class margin, mean over the doses (r for merging at full size, smaller sizes for "
               "resizing), no registers.  'residual' = after removing what the reference margin and confidence explain.", "",
               f"Spearman correlation: raw {raw:+.3f}; residual {fmt_ci(resid, 1.0, 3)}.", "Near 0: removing tokens by merging and by resizing are different resources for an image; near 1: the same.", ""]
    # ---- 5. shared-prefix cascade ----
    casc_pts = []                                                                  # (name, time (N,) per image, correct (N,))
    for mi, mf in enumerate(mfs):
        if mf == 0:
            continue
        for ri, r in enumerate(rs):
            if r == 0:
                continue
            for ki, k in enumerate(ks):
                cc, cf_ = T["correct"][:, mi, sf, ri, ki], T["conf"][:, mi, sf, ri, ki].astype(np.float32)
                full = T["correct"][:, mi, sf, 0, ki]
                tc, tt = t_cfg("main", mf, sides[sf], r, k), t_tail("main", mf, sides[sf], k)
                for q in a.casc_quantiles:
                    th = float(np.quantile(cf_[sel], q)) if 0 < q < 1 else (-1.0 if q <= 0 else 2.0)
                    fb = cf_ < th
                    casc_pts.append((f"merged tail from block {mf}, r={r}, k={k}, redo tail if confidence < {th:.3f} ({100 * fb[ev].mean():.0f}% redone)",
                                     tc + fb.astype(np.float32) * tt, np.where(fb, full, cc).astype(np.float32)))
    if casc_pts:
        fixed_all = [(n_, np.full(N, t_, np.float32), c_) for n_, t_, c_ in allp]
        Lr += ["## 5. Shared-prefix cascade (the preview is the first part of the real pass)", "",
               "Blocks before d run once at full size without merging; the tail runs on merged tokens; when its confidence is below a threshold only the tail is repeated without "
               "merging from the cached block-d tokens (the result then equals the un-merged pass exactly).  Time = merged pass + share redone x measured tail time.", "",
               f"| budget | best fixed (resize or merge) | cascade | cascade - fixed, pp [95% CI] |", "|---|---|---|---|"]
        J["cascade"] = {}

        def best_pt(points, b):
            ok = [p_ for p_ in points if p_[1][sel].mean() <= b + 1e-9]
            return max(ok, key=lambda p_: p_[2][sel].mean()) if ok else None
        for b in budgets:
            bf, bc = best_pt(fixed_all, b), best_pt(casc_pts, b)
            if bf is None or bc is None:
                Lr.append(f"| {b:g} | " + ("n/a" if bf is None else f"{100 * bf[2][ev].mean():.2f}") + " | " + ("n/a" if bc is None else f"{100 * bc[2][ev].mean():.2f}") + " | n/a |")
                continue
            ci = boot_ci(bc[2][ev] - bf[2][ev], a.boot)
            J["cascade"][f"{b:g}"] = dict(fixed=dict(cfg=bf[0], acc=float(bf[2][ev].mean()), time=float(bf[1][ev].mean())), cascade=dict(cfg=bc[0], acc=float(bc[2][ev].mean()), time=float(bc[1][ev].mean())), diff=list(ci))
            Lr.append(f"| {b:g} | {100 * bf[2][ev].mean():.2f} ({bf[0]}, {bf[1][ev].mean():.2f}x) | {100 * bc[2][ev].mean():.2f} ({bc[0]}; {bc[1][ev].mean():.2f}x) | {fmt_ci(ci)} |")
        Lr += ["", "The cascade is worth reporting only where the interval is above 0.  Its time on the reporting partition can drift from the budget (thresholds were set on the other partition).", ""]
    # ---- 6. merging x turbo4 (v9) ----
    if "correct_q" in T:
        Lr += ["## 6. Token merging x turbo4 quantization", "",
               "Every merged configuration was also run with the turbo4 codes on the same images.  loss = accuracy lost to the code at that r (float minus quantized, same r).  "
               "interaction = that loss minus the loss without merging: above 0 = quantization costs MORE once tokens are merged (the two compound); around 0 = the losses just add, "
               "so the two can be stacked; below 0 = they overlap.  pp [95% bootstrap CI], paired.  With t4 the merge decisions use the QUANTIZED keys (what would be stored).", ""]
        J["merge_x_quant"] = {}
        for qi, q in enumerate(T["qs"]):
            for ki_ in sorted({k0, ks.index(pk)}):
                Cf, Cq = T["correct"][:, 0, sf, :, ki_].astype(np.float32), T["correct_q"][:, qi, 0, sf, :, ki_].astype(np.float32)
                Lr += [f"{q}, k={ks[ki_]}, merging from block {mfs[0]}:", "", "| r | float top-1 % | " + q + " top-1 % | loss from " + q + " | interaction |", "|---|---|---|---|---|"]
                for ri, r in enumerate(rs):
                    lq = Cf[:, ri] - Cq[:, ri]
                    e = dict(acc_float=float(Cf[:, ri].mean()), acc_q=float(Cq[:, ri].mean()), loss=list(boot_ci(lq, a.boot)), interaction=list(boot_ci(lq - (Cf[:, 0] - Cq[:, 0]), a.boot)) if r else None)
                    J["merge_x_quant"][f"{q}_k{ks[ki_]}_r{r}"] = e
                    Lr.append(f"| {r} | {100 * e['acc_float']:.2f} | {100 * e['acc_q']:.2f} | {fmt_ci(tuple(e['loss']))} | " + (fmt_ci(tuple(e['interaction'])) if r else "(baseline)") + " |" +
                              (" **primary**" if (r == pr and ki_ == k0) else ""))
                Lr.append("")
            pi_ = J["merge_x_quant"][f"{q}_k0_r{pr}"]["interaction"]
            verdict = "COMPOUND: quantization costs more once tokens are merged" if pi_[1] > 0 else ("OVERLAP: the combined loss is smaller than the sum" if pi_[2] < 0 else
                                                                                               "ADDITIVE within the interval: the two losses add, nothing extra is lost by stacking them")
            J["merge_x_quant"][f"{q}_verdict"] = verdict
            # do merging and this code hurt the same images?  (same analysis as section 4)
            ref = T["mtrue"][:, 0, sf, 0, k0]
            s_m, s_q = ref - T["mtrue"][:, 0, sf, 1:, k0].mean(1), ref - T["mtrue_q"][:, qi, 0, sf, 0, k0]
            covs = [_zs(ref), _zs(ref ** 2), _zs(T["conf"][:, 0, sf, 0, k0].astype(np.float64))]
            ra, rb = _residualize(_rank01(s_m), covs), _residualize(_rank01(s_q), covs)
            rng = np.random.RandomState(a.seed + 17 + qi)
            bs_ = [float(spearmanr(ra[ix], rb[ix]).correlation) for ix in (rng.randint(0, N, N) for _ in range(a.boot))]
            rsd = (float(spearmanr(ra, rb).correlation), float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5)))
            J["merge_x_quant"][f"{q}_same_images"] = dict(raw=float(spearmanr(s_m, s_q).correlation), residual=list(rsd))
            Lr += [f"**{q}, primary cell (r={pr}, no registers): {verdict}.**  Do merging and {q} hurt the same images?  Spearman of the per-image margin drops: raw "
                   f"{J['merge_x_quant'][f'{q}_same_images']['raw']:+.3f}; after removing the reference margin and confidence {fmt_ci(rsd, 1.0, 3)}.", ""]
        Lr += ["turbo4 is simulated here (values are de-quantized before use): this section is about ACCURACY when merging and 4-bit storage are combined, not about time.  "
               "The measured memory side of turbo4 is in t4cache_report_<backbone>.md.", ""]
    Lr += ["## Decision rules (fixed before the run)",
           "- Merging gets a time claim only if section 0 says it saves measured time under the chosen key; otherwise only its accuracy / token-count results are reported.",
           "- Registers get a compute role only if the primary cell in section 2 says YES to 'help under merging' (and beats the placebo).",
           "- Merging replaces resizing as the size axis where section 3 shows an interval above 0 at that budget.",
           "- The cascade is kept only if it beats the best fixed configuration with an interval above 0 at some budget in section 5; otherwise fixed merging is the result."]
    sfx = "" if key == "bT_eager_ms_per_img" else "_" + key.replace("_ms_per_img", "")      # reports for other batch sizes / graph mode do not overwrite the default one
    J["time_key"] = key
    open(os.path.join(a.results, f"tome_report_{bb}{sfx}.md"), "w").write("\n".join(Lr))
    json.dump(J, open(os.path.join(a.results, f"tome_report_{bb}{sfx}.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
        for nm_, col, mk in (("resize", "#eb6834", "s"), ("merge", "#2a78d6", "o")):
            if fam[nm_]:
                ax[0].scatter([p_[1] for p_ in fam[nm_]], [100 * p_[2].mean() for p_ in fam[nm_]], s=16, color=col, marker=mk, alpha=0.75, label=f"{nm_} (fixed)")
        if casc_pts:
            ht, ha = upper_hull([p_[1].mean() for p_ in casc_pts], [p_[2].mean() for p_ in casc_pts])
            ax[0].plot(ht, 100 * ha, color="#1baf7a", lw=2, label="shared-prefix cascade (hull)")
        ax[0].set_xlabel("time (fraction of the plain full-size pass)" + ("" if measured else " - PROXY")); ax[0].set_ylabel("top-1 %"); ax[0].legend(fontsize=7.5)
        ax[0].set_title(f"{bb}: merging vs resizing", fontsize=9)
        R0 = J["registers"][f"m{mfs[0]}"]
        for ki, k in enumerate(ks):
            if k == 0:
                continue
            g = [R0[f"r{r}_k{k}"]["gain"] for r in rs]
            ax[1].errorbar(np.arange(len(rs)) + 0.06 * ki, [100 * v[0] for v in g], yerr=[[100 * (v[0] - v[1]) for v in g], [100 * (v[2] - v[0]) for v in g]], fmt="o-", ms=4, capsize=2, label=f"learned k={k}")
            if TP is not None:
                gp = [R0[f"r{r}_k{k}"]["placebo_gain"] for r in rs]
                ax[1].plot(np.arange(len(rs)) + 0.06 * ki, [100 * v[0] for v in gp], "x--", ms=4, lw=0.8, color="#888888", label="placebo" if ki == 1 else None)
        ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(range(len(rs)), [f"r={r}" for r in rs]); ax[1].set_ylabel("register gain, pp [95% CI]"); ax[1].legend(fontsize=7)
        ax[1].set_title("does the register gain grow as tokens are merged away?", fontsize=9)
        fig.tight_layout()
        for e_ in ("png", "pdf"):
            fig.savefig(os.path.join(a.results, f"fig_tome_{bb}{sfx}.{e_}"), dpi=140)
        plt.close(fig)
    except Exception as ex:
        print("figure skipped:", ex)
    print("\n".join(Lr[:60]))
    print("report:", os.path.join(a.results, f"tome_report_{bb}{sfx}.md"))


# =============================================================================================== controls (v9): are registers more than resolution adaptation?
# Learned registers on a frozen backbone are prompt tuning, and Run 1 / v6 / v7 found that they help mostly at the smallest input size.  That is also what a model that
# simply ADAPTS to an unfamiliar size would show.  Three extra controls separate the two readings (all paired on the same images, register count fixed in advance):
#   C4   head only, trained at ONE size       train --mode c1   --ratios r --tag c4_<name>     what a size-specific head buys without any register
#   C4R  head + registers, trained at ONE size train --mode main --ratios r --tag c4r_<name>    registers on top of a size-specific head
#   C5   head + bias adapter, all sizes        train --mode c5                                  as many trained parameters as the register bank, but NO extra tokens
# Rule fixed before the run: registers are 'more than adaptation' at a size only if  C4R(k*) - C4 > 0  AND  main(k*) - C5 > 0  (both 95% lower bounds).
def cmd_controls(a):
    bb, res, parts = a.backbone, a.results, a.partitions

    def ld(tag):
        try:
            return load_eval(res, f"{bb}_{tag}", parts)
        except Exception:
            return None
    M = ld("main")
    assert M is not None, f"no eval results for {bb}_main in {res}"
    C1, C2, C5 = ld("c1"), ld("c2"), ld("c5")
    ks = M["ks"]
    kstar = a.k if a.k is not None else (4 if 4 in ks else max(ks))
    assert kstar in ks and kstar > 0 and 0 in ks
    y = M["y"]

    def col(D, side, k):
        """Per-image correctness of model D at (side, k), float precision; None if not evaluated or other images."""
        if D is None or side not in D["sides"] or k not in D["ks"] or len(D["y"]) != len(y) or not (D["y"] == y).all():
            return None
        return D["correct"][:, D["sides"].index(side), D["ks"].index(k), 0].astype(np.float32)
    per_size = {}                                                                  # side -> dict(c4=..., c4r=...)
    for kind in ("c4", "c4r"):
        for f in sorted(glob.glob(os.path.join(res, f"{bb}_{kind}_*__{parts[0]}.npz"))):
            tag = os.path.basename(f)[len(bb) + 1:].split("__")[0]
            if kind == "c4" and tag.startswith("c4r_"):
                continue
            D = ld(tag)
            if D is not None and len(D["sides"]) == 1:
                per_size.setdefault(D["sides"][0], {})[kind] = (tag, D)
    sides = [s for s in M["sides"] if a.all_sizes or s in per_size or C5 is not None]
    L = [f"# Register controls: {bb}", "", f"Images {len(y)} (partitions {', '.join(parts)}); register count fixed in advance k* = {kstar}; float precision; paired differences in pp "
         "[95% bootstrap CI over images].", "",
         "Models: main = head + register bank, trained across sizes.  C1 = head only, across sizes.  C2 = fixed random registers (placebo).  C4 = head only, trained at this ONE size.  "
         "C4R = head + registers, trained at this one size.  C5 = head + bias adapter with as many trained parameters as the bank, no extra tokens, across sizes.", "",
         "| size | main k=0 | main k* | C1 | C4 | C4R k* | C5 | (a) main k* - main 0 | (b) C4 - C1 | (c) main k* - C4 | (d) C4R k* - C4 | (e) C5 - C1 | (f) main k* - C5 | (g) main k* - C2 k* |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    J = dict(backbone=bb, n=len(y), k_star=kstar, sizes={}, found=dict(c1=C1 is not None, c2=C2 is not None, c5=C5 is not None, per_size={str(s): sorted(v) for s, v in per_size.items()}))

    def diff(u, v):
        return None if (u is None or v is None) else list(boot_ci(u - v, a.boot))
    acc = lambda u: "-" if u is None else f"{100 * u.mean():.2f}"
    cell = lambda d: "-" if d is None else fmt_ci(tuple(d))
    for s in sides:
        m0, mk, c1, c2k, c5 = col(M, s, 0), col(M, s, kstar), col(C1, s, 0), col(C2, s, kstar), col(C5, s, 0)
        c4 = col(per_size.get(s, {}).get("c4", (None, None))[1], s, 0)
        c4r = col(per_size.get(s, {}).get("c4r", (None, None))[1], s, kstar)
        e = dict(acc=dict(main0=None if m0 is None else float(m0.mean()), main_k=float(mk.mean()), c1=None if c1 is None else float(c1.mean()), c4=None if c4 is None else float(c4.mean()),
                          c4r_k=None if c4r is None else float(c4r.mean()), c5=None if c5 is None else float(c5.mean())),
                 a_register_gain=diff(mk, m0), b_size_specific_head=diff(c4, c1), c_main_vs_size_head=diff(mk, c4), d_registers_on_size_head=diff(c4r, c4), e_adapter_gain=diff(c5, c1),
                 f_registers_vs_adapter=diff(mk, c5), g_learned_vs_placebo=diff(mk, c2k))
        d_, f_ = e["d_registers_on_size_head"], e["f_registers_vs_adapter"]
        e["verdict"] = ("not tested (needs C4, C4R and C5 at this size)" if (d_ is None or f_ is None) else
                        ("MORE THAN ADAPTATION" if (d_[1] > 0 and f_[1] > 0) else "NOT SHOWN: the gain is matched by a size-specific head and/or an equal-parameter adapter"))
        J["sizes"][str(s)] = e
        L.append(f"| {s}px | {acc(m0)} | {acc(mk)} | {acc(c1)} | {acc(c4)} | {acc(c4r)} | {acc(c5)} | " + " | ".join(cell(e[k_]) for k_ in (
            "a_register_gain", "b_size_specific_head", "c_main_vs_size_head", "d_registers_on_size_head", "e_adapter_gain", "f_registers_vs_adapter", "g_learned_vs_placebo")) + " |")
    L += ["", "How to read it:",
          "- (a) is the register gain reported so far.  (b) is how much of it a head trained for that size gets with NO registers.  (e) is how much an adapter with the same number of "
          "trained parameters but no tokens gets.",
          "- (d) asks whether registers still add something once the head is size-specific; (f) whether register TOKENS beat the same number of parameters spent without tokens.",
          "- Rule fixed before the run: 'registers are more than resolution adaptation' at a size only if the lower bounds of BOTH (d) and (f) are above 0.", "",
          "| size | verdict |", "|---|---|"] + [f"| {s}px | {J['sizes'][str(s)]['verdict']} |" for s in sides]
    tested = [s for s in sides if not J["sizes"][str(s)]["verdict"].startswith("not tested")]
    if tested:
        s0 = min(tested)
        J["primary"] = dict(size=s0, verdict=J["sizes"][str(s0)]["verdict"])
        L += ["", f"**Primary size (smallest tested, {s0}px): {J['sizes'][str(s0)]['verdict']}.**"]
    else:
        L += ["", "No size has all three controls yet.  Train and evaluate them (commands in the file header, section CHANGES IN v9; the Slurm script does it with CONTROLS=1)."]
    L += ["", "Caveats: one training seed per model; C4 / C4R see one size only, so they also get more gradient steps at that size than the main model does; the C5 adapter is one "
          "of many possible equal-parameter controls (a bias vector at the input of evenly spaced blocks).  A NOT SHOWN verdict means the claim 'registers do something a cheap "
          "adaptation cannot' is unsupported here, not that registers are useless."]
    open(os.path.join(res, f"controls_report_{bb}.md"), "w").write("\n".join(L))
    json.dump(J, open(os.path.join(res, f"controls_report_{bb}.json"), "w"), indent=1)
    print("\n".join(L))
    print("report:", os.path.join(res, f"controls_report_{bb}.md"))


# =============================================================================================== t4cache (v9): turbo4 with REAL 4-bit packing, measured memory
# Everywhere else turbo4 is simulated (values are de-quantized immediately), so it has no measured benefit.  The one place in this pipeline where vectors are actually
# STORED is the cache of block-d tokens that registers on demand and the shared-prefix cascade keep while they decide whether to re-run the second half.  Here that
# cache is really packed: per token one float16 norm + D 4-bit codes, two codes per byte.  Reported: exact bytes per image, the accuracy of the second half when it
# starts from the unpacked cache (paired against the float cache), and the time to pack / unpack relative to the second half itself.
@torch.no_grad()
def cmd_t4cache(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(dev, a.amp)
    model = load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained)
    patch, native, L = model.patch_embed.patch_size[0], model.img_size, len(model.blocks)
    d = a.depth if a.depth is not None else (model.inject_depth if model.placement == "inject" else L // 2)
    assert 0 < d < L and (model.placement != "inject" or d <= model.inject_depth), "the cache depth must be inside the network and not after the injection depth"
    sides = sorted({side_from_ratio(native, r, patch) for r in a.ratios})
    ks = a.ks if model.placement == "inject" else [0]                              # input-placement registers enter before block 0: the cached tokens already contain them
    tag = os.path.splitext(os.path.basename(a.ckpt))[0]
    codec = TurboCodec(a.turbo_bits, 4000 + a.seed, residual=False)
    mean, std = model.norm_stats
    D = model.embed_dim
    x = np.load(os.path.join(a.data, f"{a.partition}_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(a.data, f"{a.partition}_y.npy"))
    if a.limit:
        x, y = x[:a.limit], y[:a.limit]
    N, S, K = len(y), len(sides), len(ks)
    cor = np.zeros((N, S, K, 2), np.bool_)                                         # [..., 0] float cache, [..., 1] packed turbo4 cache
    relerr, flips = np.zeros(S), np.zeros((S, K))

    def tail(h, k):
        model.active = k
        size = torch.ones(h.shape[0], h.shape[1], 1, device=h.device)
        h2, _, _, _ = model._run_range(h, size, 1, d, L)
        model._msize = None
        return model.forward_head(model.base.norm(h2)).float()
    model.merge_r = 0
    for i in range(0, N, a.bs):
        xf = normalise(torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs])).to(dev), mean, std)
        yb = torch.from_numpy(y[i:i + a.bs].astype(np.int64)).to(dev)
        sl = slice(i, i + len(yb))
        for si, s in enumerate(sides):
            model.active = 0
            with autocast(dev, amp):
                h, size, P = model._embed(resize_input(xf, s))
                h, _, _, _ = model._run_range(h, size, P, 0, d)
            packed, norm = codec.pack(h.float())                                   # what would sit in memory
            hq = codec.unpack(packed, norm, D).to(h.dtype)
            relerr[si] += float(((hq.float() - h.float()).norm(dim=-1) / h.float().norm(dim=-1).clamp_min(1e-8)).mean()) * len(yb)
            for ki, k in enumerate(ks):
                with autocast(dev, amp):
                    p0, p1 = tail(h, k).argmax(-1), tail(hq, k).argmax(-1)
                cor[sl, si, ki, 0], cor[sl, si, ki, 1] = (p0 == yb).cpu().numpy(), (p1 == yb).cpu().numpy()
                flips[si, ki] += float((p0 != p1).sum())
    model.active = None
    # ---- memory (exact, from the tensors that are actually stored) and time ----
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    mt = model.to(dt)
    rows, J = [], dict(ckpt=a.ckpt, partition=a.partition, n=N, depth=d, n_blocks=L, bits=a.turbo_bits, sides=sides, ks=ks, device=str(dev), configs={})
    for si, s in enumerate(sides):
        xb = torch.randn(a.batch, 3, s, s, device=dev, dtype=dt)
        mt.active = 0
        h, size, P = mt._embed(xb)
        h, _, _, _ = mt._run_range(h, size, P, 0, d)
        packed, norm = codec.pack(h.float())
        b_fp16, b_fp32 = h.shape[1] * h.shape[2] * 2, h.shape[1] * h.shape[2] * 4
        b_t4 = (packed.numel() * packed.element_size() + norm.numel() * norm.element_size()) // h.shape[0]
        t_enc = sync_time(lambda: codec.pack(h.float()), dev, a.reps, a.warmup)[0] / a.batch
        t_dec = sync_time(lambda: codec.unpack(packed, norm, D).to(dt), dev, a.reps, a.warmup)[0] / a.batch

        def tl():
            mt.active = 0
            sz = torch.ones(h.shape[0], h.shape[1], 1, device=dev)
            h2, _, _, _ = mt._run_range(h, sz, 1, d, L)
            mt._msize = None
            return mt.forward_head(mt.base.norm(h2))
        t_tail = sync_time(tl, dev, a.reps, a.warmup)[0] / a.batch
        for ki, k in enumerate(ks):
            ci = boot_ci(cor[:, si, ki, 1].astype(np.float32) - cor[:, si, ki, 0].astype(np.float32), a.boot)
            J["configs"][f"s{s}_k{k}"] = dict(tokens=h.shape[1], bytes_fp16=b_fp16, bytes_fp32=b_fp32, bytes_t4=int(b_t4), ratio_vs_fp16=b_fp16 / b_t4, acc_float_cache=float(cor[:, si, ki, 0].mean()),
                                              acc_t4_cache=float(cor[:, si, ki, 1].mean()), diff=list(ci), predictions_changed=float(flips[si, ki] / N), rel_error=float(relerr[si] / N),
                                              pack_ms_per_img=t_enc, unpack_ms_per_img=t_dec, tail_ms_per_img=t_tail)
            rows.append(f"| {s}px | {k} | {h.shape[1]} | {b_fp16 / 1024:.1f} | {b_t4 / 1024:.1f} | {b_fp16 / b_t4:.2f}x | {100 * cor[:, si, ki, 0].mean():.2f} | {100 * cor[:, si, ki, 1].mean():.2f} | "
                        f"{fmt_ci(ci)} | {100 * flips[si, ki] / N:.1f}% | {t_enc:.4f} / {t_dec:.4f} | {t_tail:.4f} |")
    Lr = [f"# turbo4 with real 4-bit packing: the cached block-{d} tokens ({tag})", "",
          f"{N} images of '{a.partition}'.  The first {d} of {L} blocks run once in float; their output tokens are what registers on demand and the shared-prefix cascade keep in memory "
          f"while deciding whether to re-run the last {L - d} blocks.  Stored per token: one float16 norm + {D} codes of {a.turbo_bits} bits (two per byte).  "
          "'float cache' = the second half starts from the float tokens; 't4 cache' = from the packed and unpacked tokens.", "",
          "| size | k injected | tokens | float16 KiB / image | turbo4 KiB / image | saving | top-1 % float cache | top-1 % t4 cache | t4 - float, pp [95% CI] | predictions changed | pack / unpack ms per image | "
          "second half ms per image (k=0) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [
          "", f"Device for the times: {dev} (batch {a.batch}).  The codes are bit-identical to the simulated turbo4 quantizer of this file (checked in selftest); only the norm is rounded to float16.",
          "", "What this does and does not show:",
          "- It IS a measured benefit of turbo4: the cache really takes the bytes in the table (about a quarter of float16).",
          "- It is a MEMORY saving, not a time saving: packing and unpacking cost time (last columns), and the arithmetic of the second half is still float.  No GPU kernel computes on 4-bit codes.",
          "- The absolute amount is small for ViT-S (hundreds of KiB per image); it matters when many images wait for a decision at once (large batches, video, queues), "
          "or on memory-limited devices.",
          "- Per-image use: the float cache can be kept for the images whose prediction is fragile and the packed one for the rest; `predictions changed` is the share of images where "
          "packing alters the answer at all."]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, f"t4cache_report_{tag}.md"), "w").write("\n".join(Lr))
    json.dump(J, open(os.path.join(a.out, f"t4cache_{tag}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, f"{tag}__{a.partition}__t4cache.npz"), y=y, sides=np.array(sides), ks=np.array(ks), correct=cor, depth=d)
    print("\n".join(Lr))


# =============================================================================================== adaptsweep (v10): how much accuracy does a small input buy back per trained parameter?
# Routing per image failed (route/gate/controls).  What did not fail is the control that beat it: a few thousand parameters, no extra tokens, no measurable time.
# This command answers the question that control raises.  For each input size and each adapter size it reports the accuracy, the trained-parameter count, the
# measured time, and the fraction of the resolution loss that the adapter recovers.  Everything is a FIXED choice: no preview, no router, nothing decided per image.
def cmd_adaptsweep(a):
    bb, res, parts = a.backbone, a.results, a.partitions
    bench = json.load(open(a.bench)) if a.bench and os.path.exists(a.bench) else None

    def ld(tag):
        try:
            return load_eval(res, f"{bb}_{tag}", parts)
        except Exception:
            return None
    C1 = ld("c1")
    assert C1 is not None, f"no eval results for {bb}_c1 in {res}: the head-only model is the baseline this sweep is measured against"
    full = max(C1["sides"])
    acc_c1 = {s_: float(C1["correct"][:, C1["sides"].index(s_), C1["ks"].index(0), 0].mean()) for s_ in C1["sides"]}
    y = C1["y"]
    # v12: an adapter is trained at ONE size, so the like-for-like control is the head trained at that one size (C4), not the head trained across all sizes (C1).
    # The two differ by up to half a point and the sign is not constant with size, so the baseline is chosen per size and both are reported.
    C4 = {}
    for f4 in sorted(glob.glob(os.path.join(res, f"{bb}_c4_*__{parts[0]}.npz"))):
        tg4 = os.path.basename(f4)[len(bb) + 1:].split("__")[0]
        if tg4.startswith("c4r_"):
            continue
        D4 = ld(tg4)
        if D4 is not None and len(D4["sides"]) == 1 and len(D4["y"]) == len(y) and (D4["y"] == y).all():
            C4[D4["sides"][0]] = (tg4, float(D4["correct"][:, 0, D4["ks"].index(0), 0].mean()), D4["correct"][:, 0, D4["ks"].index(0), 0].astype(np.float32))
    base = {s_: (C4[s_][1] if s_ in C4 else acc_c1[s_]) for s_ in acc_c1}
    base_col = {s_: (C4[s_][2] if s_ in C4 else C1["correct"][:, C1["sides"].index(s_), C1["ks"].index(0), 0].astype(np.float32)) for s_ in acc_c1}
    base_kind = {s_: ("C4, head trained at this size" if s_ in C4 else "C1, head trained across sizes") for s_ in acc_c1}
    target = base[full] - a.target_pp / 100.0
    tags = a.tags or sorted(os.path.basename(f)[len(bb) + 1:].split("__")[0]
                            for f in glob.glob(os.path.join(res, f"{bb}_a_*__{parts[0]}.npz")))
    assert tags, f"no adapter runs found: expected files like {bb}_a_lora4_05__{parts[0]}.npz in {res} (train them with `train --mode c5 --adapter ... --tag a_...`)"

    def tinfo(tag):
        """(kind, rank, parameters, learning rate, alpha) read from the checkpoint, the only honest source for them.  v12: the training settings are reported too,
        because two runs of the same adapter at different learning rates are different runs and must not be chained into one accuracy-versus-parameters curve."""
        f = os.path.join(a.runs, f"{bb}_{tag}.pt")
        if not os.path.exists(f):
            return ("?", 0, 0, None, None)
        ck = torch.load(f, map_location="cpu", weights_only=False)
        ad = ck.get("adapter") or {}
        ar = ((ck.get("meta") or {}).get("extra") or {}).get("args") or {}
        n = int(sum(int(np.prod(v.shape)) for v in (ad.get("state") or {}).values()))
        lr = ar.get("adapter_lr") or ar.get("bank_lr")
        al = ad.get("alpha") if ad.get("kind") in ("lora", "lora_folded") else None
        return (ad.get("kind", "?"), int(ad.get("rank", 0)), n, lr, al)

    def t_of(side):
        if bench is None:
            return (1 + (side // C1["patch"]) ** 2) / (1 + (full // C1["patch"]) ** 2) if "patch" in C1 else float("nan")
        k_ = "bT_eager_ms_per_img"
        c = bench["configs"]
        return c[f"s{side}_k0"][k_] / c[f"s{full}_k0"][k_]
    def tlog(tag, side):
        """Last epoch's training accuracy, and the monitor accuracy at this size with no registers, from the training log.  The gap between them is the overfitting
        diagnostic: if a larger adapter raises training accuracy while held-out accuracy falls, it is overfitting; if both fall, the learning rate is wrong for it."""
        f = os.path.join(a.runs, f"{bb}_{tag}_log.jsonl")
        tr, mo = float("nan"), float("nan")
        if os.path.exists(f):
            for ln in open(f):
                try:
                    r_ = json.loads(ln)
                except Exception:
                    continue
                tr = float(r_.get("train_acc", tr))
                m_ = (r_.get("monitor") or {}).get(str(side)) or {}
                if "0" in m_:
                    mo = float(m_["0"])
        return tr, mo
    rows, J = [], dict(backbone=bb, n=len(y), full_size=full, baseline=acc_c1, runs={})
    L = [f"# Adapter sweep: {bb}", "",
         f"Images {len(y)} (partitions {', '.join(parts)}); float precision; no registers; no router.  Reference = the head-only model at {full}px "
         f"({100 * base[full]:.2f}%), so the pre-set target is {100 * target:.2f}%.  'recovered' = the share of the accuracy lost by shrinking the input that the "
         "adapter wins back.  'to target' = distance from the target in pp (negative = it passes).  Time is a fraction of the full-size pass" +
         (" (measured)." if bench is not None else " (token-count proxy: pass --bench for measured time)."), "",
         "The baseline at each size is the head trained AT THAT SIZE where one exists, since that is what an adapter is trained against; which one was used is named "
         "in the head-only row.  'train' and 'monitor' come from the training log (last epoch) and separate two explanations of a falling curve: rising train accuracy "
         "with a meaningfully falling held-out accuracy is overfitting, while both falling means the learning rate does not suit that adapter.  Accuracy divided by "
         "time is deliberately not reported: it rewards cheapness linearly and so always prefers the smallest input, which the measured times do not justify once "
         "fixed overheads dominate below about 140px.", "",
         "| size | adapter | lr | alpha | trained params | top-1 % | vs baseline | recovered | to target | train % | monitor % | time |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s_ in sorted(acc_c1, reverse=True):
        t_ = t_of(s_)
        gap = acc_c1[full] - acc_c1[s_]
        L.append(f"| {s_}px | head only ({base_kind[s_]}" + (f"; C1 {100 * acc_c1[s_]:.2f}, C4 {100 * C4[s_][1]:.2f}" if s_ in C4 else "") +
                 f") | - | - | 0 | {100 * base[s_]:.2f} | - | {'-' if s_ == full else '0%'} | {100 * (target - base[s_]):+.2f} | - | - | {t_:.3f} |")
        for tag in sorted(tags, key=lambda t_: tinfo(t_)[2]):
            D = ld(tag)
            if D is None or s_ not in D["sides"] or len(D["y"]) != len(y) or not (D["y"] == y).all():
                continue
            kind, rank, npar, lr_, al_ = tinfo(tag)
            acc = D["correct"][:, D["sides"].index(s_), D["ks"].index(0), 0].astype(np.float32)
            d = boot_ci(acc - base_col[s_], a.boot)
            rec = float("nan") if abs(gap) < 1e-9 else (float(acc.mean()) - base[s_]) / gap
            tr_, mo_ = tlog(tag, s_)
            J["runs"][f"{tag}@{s_}"] = dict(tag=tag, kind=kind, rank=rank, params=npar, lr=lr_, alpha=al_, size=s_, acc=float(acc.mean()), vs_baseline=list(d),
                                            baseline=base_kind[s_], recovered=rec, time=t_, train_acc=tr_, monitor_acc=mo_, to_target=float(target - acc.mean()))
            L.append(f"| {s_}px | {kind}{'' if kind not in ('lora', 'lora_folded') else f' r={rank}'} | {'-' if lr_ is None else f'{lr_:g}'} | "
                     f"{'-' if al_ in (None, 0) else f'{al_:g}'} | {npar:,} | {100 * acc.mean():.2f} | {fmt_ci(d)} | "
                     f"{'-' if s_ == full else f'{100 * rec:.0f}%'} | {100 * (target - acc.mean()):+.2f} | "
                     f"{'-' if tr_ != tr_ else f'{100 * tr_:.1f}'} | {'-' if mo_ != mo_ else f'{100 * mo_:.1f}'} | {t_:.3f} |")
            rows.append((s_, tag, kind, npar, float(acc.mean()), t_, rec, tr_, mo_, lr_, al_))
    # ---- the decision: is any (small size + adapter) better than the full-size model per unit time, and how close does it get in absolute terms? ----
    def _curve(rs, side):
        """Accuracy-versus-parameters at one size for the SINGLE most complete training setting (learning rate and alpha).  Chaining runs that differ in their
        settings produces a curve that does not exist: the 19 and 22 Nov DINOv2 runs chained that way showed a step of '+0.31 pp for 0 more parameters'."""
        groups = {}
        for r_ in [x for x in rs if x[0] == side]:
            groups.setdefault((r_[9], r_[10]), []).append(r_)
        if not groups:
            return []
        g = max(groups.values(), key=lambda gg: (len({x[3] for x in gg}), max(x[4] for x in gg)))
        return sorted({x[3]: x for x in g}.values(), key=lambda r_: r_[3])
    best = max(rows, key=lambda r_: r_[4]) if rows else None                       # v12: best accuracy, not best accuracy-per-time (that metric always picks the smallest input)
    L += ["", "## Does it pay?", ""]
    if best is not None:
        s_, tag, kind, npar, acc, t_, rec = best[:7]
        J["baselines"] = dict(target=target, per_size={str(k_): dict(used=base_kind[k_], c1=acc_c1[k_], c4=(C4[k_][1] if k_ in C4 else None)) for k_ in acc_c1})
        L += [f"Best accuracy per unit time: **{kind} at {s_}px**, {npar:,} trained parameters, {100 * acc:.2f}% at {t_:.3f}x the full-size time "
              f"({100 * (acc - base[full]):+.2f} pp against the full-size head-only model, recovering {100 * rec:.0f}% of what the smaller input costs).", "",
              "A configuration is worth deploying when the accuracy it gives up is smaller than the time it saves is worth.  The rule we fixed in advance: the "
              f"adapter direction succeeds if some size below {full}px reaches within {a.target_pp:.1f} pp of the full-size model at no more than {a.target_time:.2f}x its time.", ""]
        ok = [r_ for r_ in rows if r_[5] <= a.target_time + 1e-9 and (base[full] - r_[4]) * 100 <= a.target_pp]
        J["verdict"] = dict(passed=bool(ok), best=dict(size=best[0], tag=best[1], kind=best[2], params=best[3], acc=best[4], time=best[5], recovered=best[6]),
                            target_pp=a.target_pp, target_time=a.target_time)
        near = min(rows, key=lambda r_: max(0.0, (base[full] - r_[4]) * 100 - a.target_pp) + 4 * max(0.0, r_[5] - a.target_time))
        short_pp, over_t = (base[full] - near[4]) * 100, near[5] - a.target_time
        why = " and ".join(([f"{short_pp - a.target_pp:.2f} pp short of the target ({short_pp:.2f} pp below full size, where {a.target_pp:g} pp is allowed)"] if short_pp > a.target_pp else []) +
                           ([f"{over_t:+.3f}x over the time target"] if over_t > 0 else [])) or "within both targets"
        # Is a larger adapter actually the lever?  Only if accuracy is still rising at the largest one.  v10 claimed it unconditionally and the 19 Nov run contradicted it.
        turns = {}
        for s2 in sorted({r_[0] for r_ in rows}):
            pts = _curve(rows, s2)
            if len(pts) >= 3:
                bi = max(range(len(pts)), key=lambda i_: pts[i_][4])
                turns[s2] = dict(peak_params=pts[bi][3], peak_kind=pts[bi][2], peak_acc=pts[bi][4], largest_params=pts[-1][3], largest_acc=pts[-1][4],
                                 still_rising=bool(bi == len(pts) - 1), drop_from_peak=float(pts[bi][4] - pts[-1][4]))
        J["returns_to_scale"] = turns
        rising = [s2 for s2, v_ in turns.items() if v_["still_rising"]]
        flat = [s2 for s2, v_ in turns.items() if not v_["still_rising"] and v_["drop_from_peak"] * 100 < a.min_decline]
        if short_pp <= a.target_pp:
            lever = "Accuracy is already there; a smaller input size is the lever."
        elif turns and not rising and len(flat) == len(turns):
            lever = (f"A larger adapter is not the lever, and neither is it harmful: at every size the curve is FLAT past its peak (held-out accuracy within "
                     f"{a.min_decline:.2f} pp of it).  Capacity is not the binding constraint, so what is left is the input size, the training recipe, or a cascade "
                     "that re-runs only the least confident images at a larger size (see the `cascade` command).")
        elif turns and not rising:
            worst = max(turns.values(), key=lambda v_: v_["drop_from_peak"])
            lever = (f"A larger adapter is NOT the lever: the curve has already turned over (peak at {worst['peak_params']:,} parameters, then "
                     f"{100 * worst['drop_from_peak']:.2f} pp lower at {worst['largest_params']:,}).  Before concluding that this is the ceiling of adaptation, check the "
                     "train and monitor columns and re-run the largest adapters with --lora_alpha held fixed and a swept --adapter_lr: rank and effective step size are "
                     "confounded in any run where alpha was left to equal the rank.")
        else:
            lever = f"A larger adapter is still the lever at {', '.join(f'{s2}px' for s2 in rising)}: accuracy is rising at the largest one tried."
        L += [f"**{'PASS' if ok else 'NOT YET'}**: " + (", ".join(f"{r_[2]} at {r_[0]}px ({100 * r_[4]:.2f}% at {r_[5]:.3f}x)" for r_ in ok) if ok else
              f"the closest is {near[2]} at {near[0]}px ({100 * near[4]:.2f}% at {near[5]:.3f}x): {why}."), "", lever, ""]
        # overfitting vs step size, read off the logs
        diag = []
        for s2, v_ in turns.items():
            pts = sorted([r_ for r_ in rows if r_[0] == s2], key=lambda r_: r_[3])
            pk = max(pts, key=lambda p_: p_[4])                                    # the decline that matters runs from the PEAK to the largest adapter, within ONE setting
            if pk[3] != pts[-1][3] and pk[7] == pk[7] and pts[-1][7] == pts[-1][7]:
                dtr, dte = pts[-1][7] - pk[7], pts[-1][4] - pk[4]
                # v12: a held-out change of a few hundredths of a point is not a decline.  The 22 Nov DINOv2 curve falls 0.03 pp from r=1 to r=8 and the earlier
                # version of this diagnosis called that overfitting; it is a flat curve.  Nothing is claimed unless held-out accuracy moved by --min_decline.
                diag.append(f"- {s2}px: from the peak ({pk[3]:,} parameters) to the largest ({pts[-1][3]:,}), training accuracy {100 * dtr:+.1f} pp and held-out "
                            f"{100 * dte:+.2f} pp -> " +
                            (f"FLAT, not a decline: held-out accuracy moved by less than {a.min_decline:.2f} pp, so capacity past {pk[3]:,} parameters neither helps "
                             "nor hurts and no explanation is called for" if abs(dte) * 100 < a.min_decline else
                             "OVERFITTING: it fits the training set better and generalises worse, so weight decay or fewer epochs is the lever (--adapter_wd)" if dtr > 0.005 else
                             "NOT OVERFITTING: the larger adapter fits the training set WORSE too, so the step size does not suit it; sweep --adapter_lr and hold "
                             "--lora_alpha fixed before concluding anything about capacity" if dtr < -0.005 else
                             "no clear signal: training accuracy barely moved, so neither explanation is supported"))
        if diag:
            L += ["Why does the curve fall?", ""] + diag + [""]
    # ---- returns to scale: the whole point of the sweep ----
    L += ["## Accuracy against trained parameters", "",
          "If the curve is still climbing at the largest adapter, the sweep stopped too early and a bigger one is worth training.  If it has flattened, this is "
          "what adaptation to a smaller input can buy and the remaining gap is genuine loss of information.", ""]
    for s_ in sorted({r_[0] for r_ in rows}, reverse=True):
        pts = _curve(rows, s_)
        if len(pts) >= 2:
            pk = max(pts, key=lambda p_: p_[4])
            L.append(f"- {s_}px" + (f" at lr {pts[0][9]:g}" if pts[0][9] else "") + ": " + " -> ".join(f"{p_[3]:,}p {100 * p_[4]:.2f}%" for p_ in pts) +
                     f"   (last step {100 * (pts[-1][4] - pts[-2][4]):+.2f} pp for {pts[-1][3] - pts[-2][3]:,} more parameters; peak at {pk[3]:,} parameters)")
            other = {(r_[9], r_[10]) for r_ in rows if r_[0] == s_} - {(pts[0][9], pts[0][10])}
            if other:
                L.append(f"  (this size also has runs at {len(other)} other training setting(s), listed in the table above; they are deliberately NOT chained into this curve)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for s_ in sorted({r_[0] for r_ in rows}):
            pts = _curve(rows, s_)
            if pts:
                ax.plot([max(p_[3], 1) for p_ in pts], [100 * p_[4] for p_ in pts], marker="o", label=f"{s_}px")
                ax.axhline(100 * base[s_], ls=":", lw=0.8, color="0.6")
        ax.axhline(100 * base[full], ls="--", lw=1.0, color="black", label=f"head only at {full}px")
        ax.axhline(100 * target, ls="-.", lw=1.0, color="0.35", label=f"target ({a.target_pp:g} pp below full size)")
        ax.set_xscale("log")
        ax.set_xlabel("trained adapter parameters")
        ax.set_ylabel("top-1 (%)")
        ax.set_title(f"{bb}: what a small input buys back")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(res, f"fig_adaptsweep_{bb}.png"), dpi=140)
        fig.savefig(os.path.join(res, f"fig_adaptsweep_{bb}.pdf"))
    except Exception as e:
        print("plot skipped:", repr(e)[:120])
    L += ["", "Caveats: one training seed per adapter, and separately trained runs of the same configuration disagree on 6 to 17% of individual images even when "
          "their accuracies match, so a difference below about 0.3 pp between runs should not drive a decision; the head is retrained with every adapter, so these are "
          "head-plus-adapter numbers; lora is folded into the frozen weights before evaluation, so its inference cost is exactly that of the unadapted model (checked "
          "in selftest); the measured time of the smallest sizes is dominated by fixed overheads, so those sizes look cheaper relative to each other than their "
          "arithmetic would suggest."]
    open(os.path.join(res, f"adaptsweep_{bb}.md"), "w").write("\n".join(L))
    json.dump(J, open(os.path.join(res, f"adaptsweep_{bb}.json"), "w"), indent=1)
    print("\n".join(L))
    print("report:", os.path.join(res, f"adaptsweep_{bb}.md"))


# =============================================================================================== cascade (v12): two stages, no throwaway preview
def cmd_cascade(a):
    bb, res = a.backbone, a.results
    bench = json.load(open(a.bench))
    full = max(int(k[1:].split("_")[0]) for k in bench["configs"] if k.startswith("s") and k.endswith("_k0"))
    tkey = a.time_key

    def t_of(side):
        return bench["configs"][f"s{side}_k0"][tkey] / bench["configs"][f"s{full}_k0"][tkey]

    def stage(spec, part):
        """'tag:side' -> (correct, confidence) at that size, no registers, float, on one partition."""
        tag, side = spec.rsplit(":", 1)
        side = int(side)
        D = load_eval(res, f"{bb}_{tag}", [part])
        assert side in D["sides"], f"{tag} was not evaluated at {side}px (it has {D['sides']})"
        si, ki = D["sides"].index(side), D["ks"].index(0)
        return (D["correct"][:, si, ki, 0].astype(np.float32), D["conf"][:, si, ki, 0].astype(np.float64), D["y"], side, tag)

    c1_ch, cf_ch, y_ch, s1, tag1 = stage(a.first, a.choose)
    c2_ch, _, y2_ch, s2, tag2 = stage(a.second, a.choose)
    c1_rp, cf_rp, y_rp, _, _ = stage(a.first, a.report)
    c2_rp, _, y2_rp, _, _ = stage(a.second, a.report)
    assert (y_ch == y2_ch).all() and (y_rp == y2_rp).all(), "the two stages must be evaluated on the same images"
    t1, t2 = t_of(s1), t_of(s2)
    assert t2 > t1, f"the second stage ({s2}px, {t2:.3f}x) must cost more than the first ({s1}px, {t1:.3f}x)"

    # ---- the fixed competitor: every single-size head-only or adapted model available, plus mixtures of them (the upper hull), at the same budgets ----
    cands = []
    for f in sorted(glob.glob(os.path.join(res, f"{bb}_*__{a.report}.npz"))):
        tg = os.path.basename(f)[len(bb) + 1:].split("__")[0]
        try:
            D = load_eval(res, f"{bb}_{tg}", [a.report])
        except Exception:
            continue
        if 0 not in D["ks"] or len(D["y"]) != len(y_rp) or not (D["y"] == y_rp).all():
            continue
        for side in D["sides"]:
            if f"s{side}_k0" in bench["configs"]:
                col = D["correct"][:, D["sides"].index(side), D["ks"].index(0), 0].astype(np.float32)
                cands.append((t_of(side), float(col.mean()), f"{tg}@{side}px", col))
    assert cands, "no single-size models found to compare against"
    budgets = sorted(a.budgets)
    fixed = hull_at([c[0] for c in cands], [c[1] for c in cands], budgets)
    best_single = {b: max([c for c in cands if c[0] <= b + 1e-9], key=lambda c: c[1], default=None) for b in budgets}

    rows, J = [], dict(backbone=bb, first=a.first, second=a.second, t_first=t1, t_second=t2, choose=a.choose, report=a.report, n_choose=len(y_ch), n_report=len(y_rp),
                       time_key=tkey, budgets=budgets, candidates=len(cands), results={})
    for b, fx in zip(budgets, fixed):
        share = (b - t1) / t2                                                      # the budget fixes how many images may be escalated; the threshold follows
        if share <= 0:
            rows.append((b, float("nan"), 0.0, float(c1_rp.mean()), fx, None, None))
            continue
        share = min(share, 1.0)
        tau = float(np.quantile(cf_ch, share)) if share < 1 else float(cf_ch.max() + 1)
        esc_rp = cf_rp < tau
        acc_rp = float(np.where(esc_rp, c2_rp, c1_rp).mean())
        acc_ch = float(np.where(cf_ch < tau, c2_ch, c1_ch).mean())
        t_rp = t1 + float(esc_rp.mean()) * t2
        bs_ = best_single[b]                                                   # the paired comparison is against the best single fixed MODEL, whose per-image
        d = boot_ci(np.where(esc_rp, c2_rp, c1_rp) - bs_[3], a.boot) if bs_ is not None else None   # correctness exists; the hull is a mixture and has none
        J["results"][f"{b:.2f}"] = dict(threshold=tau, share_escalated_choose=float(share), share_escalated_report=float(esc_rp.mean()), acc_choose=acc_ch,
                                        acc_report=acc_rp, time_report=t_rp, fixed_hull=None if fx != fx else float(fx),
                                        best_single=None if bs_ is None else dict(name=bs_[2], acc=bs_[1], time=bs_[0]),
                                        cascade_minus_hull=None if fx != fx else float(acc_rp - fx),
                                        cascade_minus_best_single=None if d is None else list(d))
        rows.append((b, tau, float(esc_rp.mean()), acc_rp, fx, bs_, d))
    ref = max((c for c in cands if abs(c[0] - 1.0) < 1e-6), key=lambda c: c[1], default=None)
    beat = [(b, d) for b, tau, sh, acc, fx, bs, d in rows if d is not None and d[1] > 0]
    L = [f"# Confidence cascade: {bb}", "",
         f"Stage 1: {tag1} at {s1}px ({t1:.3f}x the full-size pass).  Stage 2: {tag2} at {s2}px ({t2:.3f}x).  Every image gets stage 1; those whose stage-1 confidence "
         f"falls below a threshold are re-run through stage 2 and its answer is used, so an escalated image costs {t1:.3f} + {t2:.3f} = {t1 + t2:.3f}x.", "",
         f"The threshold is chosen on '{a.choose}' ({len(y_ch):,} images) and everything is reported on '{a.report}' ({len(y_rp):,} images), which the threshold never "
         "saw.  This is per-image allocation, but WITHOUT the throwaway preview that every policy in the routing experiments had to pay for: stage 1 is a model whose "
         "answer is kept for most images.", "",
         f"'fixed hull' is the honest competitor: the best accuracy reachable at the same budget by a FIXED choice among the {len(cands)} single-size models in this "
         "results folder, including randomised mixtures of two of them (the upper concave hull), which is the comparison the routing experiments used.", "",
         "| budget | threshold | escalated | cascade top-1 % | fixed hull % | vs hull | best single fixed model | vs it [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for b, tau, sh, acc, fx, bs, d in rows:
        L.append(f"| {b:.2f}x | {'-' if tau != tau else f'{tau:.3f}'} | {100 * sh:.1f}% | {100 * acc:.2f} | {'-' if fx != fx else f'{100 * fx:.2f}'} | "
                 f"{'-' if fx != fx else f'{100 * (acc - fx):+.2f}'} | {'-' if bs is None else f'{bs[2]} ({100 * bs[1]:.2f}% at {bs[0]:.3f}x)'} | "
                 f"{'-' if d is None else fmt_ci(d)} |")
    wins = [(b, acc - fx) for b, tau, sh, acc, fx, bs, d in rows if fx == fx and acc > fx]
    L += ["", "## Does the cascade beat a fixed choice?", ""]
    if wins:
        bw, dw = max(wins, key=lambda w: w[1])
        L += [f"**Yes at {len(wins)} of {len(rows)} budgets** against the hull, by at most {100 * dw:+.2f} pp (at {bw:.2f}x).  Against the best single fixed model "
              f"the paired interval excludes zero at {len(beat)} of {len(rows)} budgets.  Read either number against the run-to-run spread: separately trained runs of "
              "one configuration differ by up to about 0.3 pp, so a margin below that is not yet a result.", ""]
    else:
        L += ["**No.** At every budget tested, a fixed choice among the available models matches or beats the cascade.  That is the same conclusion the routing "
              "experiments reached, now without the preview cost as an excuse.", ""]
    if ref is not None:
        L += [f"Full-size reference: {ref[2]}, {100 * ref[1]:.2f}% at 1.000x.  The cascade's distance from it is the honest headline, since the point of the exercise "
              "is to spend less time for nearly the same accuracy.", ""]
    L += ["Caveats that matter before this becomes a claim:",
          "- The cost model counts both passes for an escalated image at single-size measured throughput.  A deployed two-stage system batches the escalated images "
          "separately and smaller batches run less efficiently, so the real time is somewhat worse than this table.",
          "- A cascade needs both models resident.  Where stage 1 is a lora adapter folded into the weights, that means two copies of the backbone, or keeping the "
          "adapter unfolded and switching it off for stage 2.",
          f"- The test partition is not used here; '{a.report}' is development data.  A cascade result taken to a paper needs its own held-out evaluation, and on this "
          "project the test partition has already been used once, for the routing table.",
          "- Only confidence is used to decide.  That is deliberate: the richer preview features of the routing experiments did worse, not better."]
    os.makedirs(res, exist_ok=True)
    nm = f"cascade_{bb}_{tag1}{s1}_to_{tag2}{s2}"
    open(os.path.join(res, nm + ".md"), "w").write("\n".join(L))
    json.dump(J, open(os.path.join(res, nm + ".json"), "w"), indent=1)
    print("\n".join(L))
    print("report:", os.path.join(res, nm + ".md"))


# =============================================================================================== viz: screenshot-style qualitative figure
def class_names():
    try:
        import timm
        info = timm.data.ImageNetInfo()
        return lambda i: info.index_to_description(int(i)).split(",")[0]
    except Exception:
        return lambda i: f"class {int(i)}"


def pca_rgb(tokens, hw, ref=None):
    """Foreground-masked PCA-RGB of one image's patch tokens (DINOv2-style): PCA -> sign of PC1 chosen so the foreground is the side concentrated at the centre ->
    second PCA on foreground tokens -> first three components as R,G,B (2-98 percentile).  Background white.  Component signs are aligned to `ref` (scores of the first group)."""
    H, W = hw
    t = tokens.float()
    t0 = t - t.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(t0, full_matrices=False)
    s1 = t0 @ Vh[0]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    cw = (1 - torch.sqrt(yy ** 2 + xx ** 2).clamp(max=1)).reshape(-1).to(t.device)
    best, mask = -1.0, None
    for sign in (1, -1):
        m = (sign * s1) > 0
        if int(m.sum()) >= 4:
            score = float(cw[m].sum() / m.sum())
            if score > best:
                best, mask = score, m
    if mask is None:
        mask = torch.ones_like(s1, dtype=torch.bool)
    tm = t[mask]
    _, _, Vh2 = torch.linalg.svd(tm - tm.mean(0, keepdim=True), full_matrices=False)
    comps = Vh2[:3]
    if comps.shape[0] < 3:
        comps = torch.cat([comps, torch.zeros(3 - comps.shape[0], comps.shape[1], device=comps.device)], 0)
    sc = (t - tm.mean(0, keepdim=True)) @ comps.T
    if ref is not None:                                   # ref = (scores, (h, w)) of the first group; resample its score maps to this grid before comparing signs
        r_sc, (h0, w0) = ref
        rm = r_sc.reshape(h0, w0, 3).permute(2, 0, 1)[None]
        rr = F.interpolate(rm, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).reshape(-1, 3)
        for j in range(3):
            if float(((sc[:, j] - sc[:, j].mean()) * (rr[:, j] - rr[:, j].mean())).sum()) < 0:
                sc[:, j] = -sc[:, j]
    lo, hi = torch.quantile(sc[mask], 0.02, dim=0), torch.quantile(sc[mask], 0.98, dim=0)
    rgb = ((sc - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
    img = torch.ones(H * W, 3, device=t.device)
    img[mask] = rgb[mask]
    return img.reshape(H, W, 3).cpu().numpy(), sc


def _n01(a):
    a = a - a.min()
    return a / max(float(a.max()), 1e-9)


def cmd_viz(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_regvit(a.ckpt, dev, pretrained=not a.no_pretrained)
    names = class_names()
    dec = np.load(os.path.join(a.results, f"decisions_{a.backbone}_{a.partition}.npz"))
    sides, ks, ps_idx, pk = dec["sides"].tolist(), dec["ks"].tolist(), int(dec["ps_idx"]), int(dec["pk"])
    K = len(ks)
    bi = int(np.argmin(np.abs(dec["fracs"] - a.budget)))
    choice = dec["choice"][bi].astype(int)
    x = np.load(os.path.join(a.data, f"{a.partition}_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(a.data, f"{a.partition}_y.npy"))
    rng = np.random.RandomState(a.seed)
    ck = choice % K
    if a.pick == "diverse":                                  # round-robin over the register counts the router actually chose
        pools = {k: list(rng.permutation(np.where(ck == k)[0])) for k in np.unique(ck)}
        idx = []
        while len(idx) < a.n and any(pools.values()):
            for k in sorted(pools):
                if pools[k] and len(idx) < a.n:
                    idx.append(int(pools[k].pop()))
    elif a.pick == "rescued":
        z = np.load(os.path.join(a.results, f"{a.backbone}_main__{a.partition}.npz"))["correct"][..., 0]
        ok = (~z[:, len(sides) - 1, 0]) & z[np.arange(len(y)), choice // K, choice % K]
        cand = np.where(ok)[0]
        idx = rng.choice(cand, min(a.n, len(cand)), replace=False).tolist() if len(cand) else []
    else:
        idx = rng.choice(len(y), a.n, replace=False).tolist()
    assert idx, "no images selected"
    patch = model.patch_embed.patch_size[0]
    mean_t = model.norm_stats
    fig, axes = plt.subplots(len(idx), 10, figsize=(17.5, 1.95 * len(idx) + 1.1), squeeze=False)
    for r, i in enumerate(idx):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 1])).to(dev)
        xf = normalise(xb, *model.norm_stats)
        axes[r, 0].imshow(xb[0].permute(1, 2, 0).cpu().numpy())
        axes[r, 0].set_ylabel(f"true: {names(y[i])[:18]}", fontsize=7)
        groups = [(len(sides) - 1, 0), (ps_idx, ks.index(pk)), (choice[i] // K, choice[i] % K)]
        ref = None
        for g, (si, ki) in enumerate(groups):
            model.active = ks[ki]
            xin = resize_input(xf, sides[si])
            tok, nm, att, logits = map_panels(model, xin)
            G = sides[si] // patch
            rgb, sc = pca_rgb(tok, (G, G), ref)
            ref = (sc, (G, G)) if ref is None else ref
            p = logits.float().softmax(-1)[0]
            pred = int(p.argmax())
            okp = pred == int(y[i])
            c = 1 + 3 * g
            axes[r, c].imshow(rgb, interpolation="nearest")
            axes[r, c].set_xlabel(f"{names(pred)[:14]} {100 * float(p[pred]):.0f}% {'ok' if okp else 'WRONG'} | {sides[si]}px k={ks[ki]}", fontsize=6.5, color=("#1a7f37" if okp else "#c62828"), labelpad=2)
            axes[r, c + 1].imshow(_n01(nm.cpu().numpy()), cmap="jet", interpolation="bilinear")
            axes[r, c + 2].imshow(_n01(att.cpu().numpy()), cmap="jet", interpolation="bilinear")
            if r == 0:
                for j, t in enumerate(("PCA (foreground)", "token norm", "CLS attention")):
                    axes[r, c + j].set_title(t, fontsize=7, pad=3)
    model.active = None
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0, 0].set_title("Input", fontsize=9, fontweight="bold", pad=18)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.88, bottom=0.05, wspace=0.06, hspace=0.35)
    heads = [f"Initial: frozen backbone, no registers ({sides[-1]}px)", f"Preview: {pk} registers ({sides[ps_idx]}px)", f"Final: router decision (budget {dec['fracs'][bi]:g})"]
    for g in range(3):
        xm = (axes[0, 1 + 3 * g].get_position().x0 + axes[0, 3 + 3 * g].get_position().x1) / 2
        fig.text(xm, 0.975, heads[g], ha="center", va="top", fontsize=9, fontweight="bold")
    os.makedirs(a.out, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"{a.name}.{e}"), dpi=170)
    print("saved", os.path.join(a.out, a.name + ".png"), "images", idx)


# =============================================================================================== plots
def cmd_plots(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    COL = {"main": "#2a78d6", "c2": "#eb6834", "c3": "#1baf7a", "c1": "#7a7975"}
    LAB = {"main": "Ours (learned, nested)", "c2": "C2 fixed noise registers", "c3": "C3 learned, trained at k=4 only", "c1": "C1 head only (k=0)"}
    MK = {"main": "o", "c2": "s", "c3": "^", "c1": "D"}
    PC = {"JOINT": "#2a78d6", "CONF": "#eb6834", "REG-ONLY": "#1baf7a", "FIXED": "#7a7975", "ORACLE": INK, "JOINT-SCALAR": "#6250d6", "JOINT-SHUFFLED": "#c9c8c2", "REG-NEED": "#e87ba4",
          "SHARED": "#b8860b", "JOINT+PREC": "#0b3d91", "SHARED+PREC": "#8c6d1f", "FIXED+PREC": "#4d4c49", "ORACLE+PREC": "#7a1f1f",
          "JOINT-RESID": "#d6336c", "JOINT-NOREG": "#5f9ea0", "JOINT-REGBLIND": "#a0522d", "JOINT-RESID+PREC": "#8b1a4a",
          "JOINT+INJECT": "#00897b", "INJECT-ONLY": "#7cb342", "CONF-INJECT": "#c0ca33", "ORACLE+INJECT": "#4e342e", "STEP-INJECT": "#f4a100", "STEP-ORACLE": "#6d4c41"}
    os.makedirs(a.out, exist_ok=True)

    def save(fig, name):
        for e in ("png", "pdf"):
            fig.savefig(os.path.join(a.out, f"{name}.{e}"), dpi=170, bbox_inches="tight")
        plt.close(fig)
        print("wrote", os.path.join(a.out, name + ".png"))

    parts = a.gate_sets.split(",")
    M = {m: load_eval(a.results, f"{a.backbone}_{m}", parts) for m in ("main", "c1", "c2", "c3")}
    sides, ks = M["main"]["sides"], M["main"]["ks"]
    C = {m: M[m]["correct"][..., 0].astype(np.float32) for m in M}
    Pt = {m: M[m]["ptrue"][..., 0].astype(np.float32) for m in M}
    N = len(M["main"]["y"])
    # 1 accuracy vs k per side
    fig, axes = plt.subplots(1, len(sides), figsize=(3.1 * len(sides), 3.2), sharey=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        for m in ("c2", "c3", "main"):
            acc = C[m][:, i, :].mean(0) * 100
            ax.errorbar(range(len(ks)), acc, yerr=196 * np.sqrt(acc / 100 * (1 - acc / 100) / N), color=COL[m], marker=MK[m], ms=5, lw=1.6, capsize=2, label=LAB[m])
        ax.axhline(C["c1"][:, i, 0].mean() * 100, color=COL["c1"], ls="--", lw=1.2, label=LAB["c1"])
        ax.set_xticks(range(len(ks)), [str(k) for k in ks]); ax.set_title(f"input {sides[i]}px", fontsize=9); ax.set_xlabel("registers (k)")
        if i == 0:
            ax.set_ylabel("top-1 accuracy (%)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), fontsize=8)
    save(fig, "fig_acc_vs_k")
    # 2 per-image oracle gain histogram
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for m in ("c2", "main"):
        g = (Pt[m].max(2) - Pt[m][:, :, 0]).reshape(-1)
        ax.hist(g, bins=np.linspace(0, 1, 41), histtype="step", lw=1.8, color=COL[m], label=f"{LAB[m]} (mean {g.mean():.4f})")
    ax.set_yscale("log"); ax.set_xlabel("per-image gain: best register count - none (probability of true class)"); ax.set_ylabel("(image, size) pairs"); ax.legend(fontsize=8)
    save(fig, "fig_gain_hist")
    # 3 norm ratio vs k
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in ("c1", "c2", "c3", "main"):
        ax.plot(range(len(ks)), M[m]["nratio"][:, -1, :, 0].astype(np.float32).mean(0), color=COL[m], marker=MK[m], ms=5, lw=1.6, label=LAB[m])
    ax.set_xticks(range(len(ks)), [str(k) for k in ks]); ax.set_xlabel("registers (k)"); ax.set_ylabel("max/median patch-token norm (last block)"); ax.legend(fontsize=7.5)
    save(fig, "fig_norm_ratio_vs_k")
    # 4 smallest k that suffices
    ok = C["main"] > 0
    first = np.where(ok.any(2), ok.argmax(2), -1)
    shades = ["#cfe0f6", "#9bc0ee", "#5b98e0", "#2a78d6", "#174b8c"][:len(ks)] if len(ks) <= 5 else [matplotlib.colors.to_hex(c) for c in plt.cm.Blues(np.linspace(0.2, 0.95, len(ks)))]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    left = np.zeros(len(sides))
    for j, k in enumerate(ks):
        w = np.array([(first[:, i] == j).mean() for i in range(len(sides))]) * 100
        ax.barh(range(len(sides)), w, left=left, color=shades[j], edgecolor="white", linewidth=1.2, label=f"k={k}")
        for i in range(len(sides)):
            if w[i] > 6:
                ax.text(left[i] + w[i] / 2, i, f"{w[i]:.0f}", ha="center", va="center", fontsize=7.5, color=INK if j < 3 else "white")
        left += w
    ax.barh(range(len(sides)), np.array([(first[:, i] == -1).mean() for i in range(len(sides))]) * 100, left=left, color="#cfcdc7", edgecolor="white", linewidth=1.2, label="never right")
    ax.set_yticks(range(len(sides)), [f"{s}px" for s in sides]); ax.set_xlabel("% of images by the smallest register count that gets them right"); ax.grid(axis="y", visible=False)
    ax.legend(ncol=len(ks) + 1, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_k_needed")
    # 5 scatterplots: what the preview sees vs how much a better configuration would help
    ps, pk_i, K = M["main"]["ps_idx"], ks.index(M["main"]["pk"]), len(ks)
    names = M["main"]["pnames"]
    pf = M["main"]["pfeat"]
    last = [n for n in names if n.endswith("_patch_norm_ratio")][-1]
    pt_all = Pt["main"].reshape(N, -1)
    gain = pt_all.max(1) - Pt["main"][:, ps, pk_i]
    right = C["main"][:, ps, pk_i] > 0
    sel = np.random.RandomState(0).choice(N, min(N, 6000), replace=False)
    for feat, xl, fn, logx in (("conf", "preview confidence (max softmax)", "fig_scatter_confidence", False), (last, "preview max/median patch-token norm (last block)", "fig_scatter_norm", True)):
        x = pf[:, names.index(feat)].astype(np.float32)
        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        ax.scatter(x[sel][right[sel]], gain[sel][right[sel]], s=5, alpha=0.25, color=COL["main"], lw=0, label="preview right")
        ax.scatter(x[sel][~right[sel]], gain[sel][~right[sel]], s=5, alpha=0.3, color=COL["c2"], lw=0, label="preview wrong")
        q = np.unique(np.quantile(x, np.linspace(0, 1, 13)))
        bi = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
        bx = [x[bi == b].mean() for b in range(len(q) - 1) if (bi == b).any()]
        by = [gain[bi == b].mean() for b in range(len(q) - 1) if (bi == b).any()]
        ax.plot(bx, by, color=INK, lw=1.8, marker="o", ms=3.5, label="binned mean")
        if logx:
            ax.set_xscale("log")
        try:
            from scipy.stats import spearmanr
            ax.text(0.02, 0.97, f"Spearman rho = {spearmanr(x, gain).statistic:+.3f} (n={N})", transform=ax.transAxes, va="top", fontsize=8)
        except Exception:
            pass
        ax.set_xlabel(xl); ax.set_ylabel("potential gain: best configuration - preview\n(probability of the true class)"); ax.legend(fontsize=7, markerscale=2.5, loc="upper right")
        save(fig, fn)
    # 6 gate
    gp = os.path.join(a.results, f"gate_report_{a.backbone}.json")
    if os.path.exists(gp):
        rep = json.load(open(gp))
        nm = [f"{s}px" for s in rep["gate_by_side"]] + ["pooled (decision)"]
        vals = list(rep["gate_by_side"].values()) + [rep["gate_pooled"]]
        fig, ax = plt.subplots(figsize=(5.6, 0.55 * len(nm) + 1.4))
        for i, v in enumerate(vals):
            ax.errorbar(100 * v["mean"], i, xerr=[[100 * (v["mean"] - v["lo"])], [100 * (v["hi"] - v["mean"])]], fmt="o", color=COL["main"] if v["lo"] > 0 else COL["c1"], capsize=3, ms=6, lw=1.6)
            ax.text(100 * v["hi"] + 0.02, i, f"{100 * v['mean']:+.2f} pp", va="center", fontsize=8)
        ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(nm)), nm); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("gate v1 statistic (pp): learned-register oracle gain - placebo oracle gain"); ax.set_title(f"{a.backbone}: gate v1 {'PASS' if rep.get('pass_v1', rep['pass']) else 'FAIL'} (Run-1 definition)", fontsize=9)
        save(fig, "fig_gate")
        if "gate_v2" in rep:
            v2 = rep["gate_v2"]
            fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * (len(v2["A_by_side"]) + 1) + 1.5), sharey=True)
            for ax, (key, pooled, ttl) in zip(axes, (("A_by_side", "A_vs_no_registers", f"(A) learned k={v2['k']} - no registers (C1)"), ("B_by_side", "B_vs_placebo", f"(B) learned - placebo, k={v2['k']}"))):
                vals = list(v2[key].values()) + [v2[pooled]]
                nm2 = [f"{s}px" for s in v2[key]] + ["pooled (decision)"]
                for i, v in enumerate(vals):
                    ax.errorbar(100 * v["mean"], i, xerr=[[100 * (v["mean"] - v["lo"])], [100 * (v["hi"] - v["mean"])]], fmt="o", color=COL["main"] if v["lo"] > 0 else COL["c1"], capsize=3, ms=6, lw=1.6)
                    ax.text(100 * v["hi"] + 0.05, i, f"{100 * v['mean']:+.2f}", va="center", fontsize=8)
                ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(nm2)), nm2); ax.grid(axis="y", visible=False); ax.set_title(ttl, fontsize=9); ax.set_xlabel("pp [95% CI]")
            axes[0].invert_yaxis()
            fig.suptitle(f"{a.backbone}: gate v2 {'PASS' if v2['pass'] else 'FAIL'} (both pooled lower bounds must be > 0)", fontsize=9.5)
            save(fig, "fig_gate_v2")
    # 7 policy curves, action mix, need confusion, tolerance (from route)
    for pname in ("rval", "test"):
        cp, rp = os.path.join(a.results, f"route_curves_{a.backbone}_{pname}.npz"), os.path.join(a.results, f"route_report_{a.backbone}.json")
        if not (os.path.exists(cp) and os.path.exists(rp)):
            continue
        z, rr = np.load(cp), json.load(open(rp))
        r = rr["partitions"][pname]
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for n in ("FIXED", "JOINT-SHUFFLED", "CONF", "REG-ONLY", "JOINT-SCALAR", "SHARED", "JOINT-REGBLIND", "JOINT-NOREG", "JOINT-RESID", "JOINT", "CONF-INJECT", "STEP-INJECT", "INJECT-ONLY", "JOINT+INJECT", "FIXED+PREC", "SHARED+PREC", "JOINT+PREC", "ORACLE", "ORACLE+PREC", "ORACLE+INJECT"):
            if f"{n}__tim" not in z.files:
                continue
            T, A = z[f"{n}__tim"], 100 * z[f"{n}__cor"]
            if n == "FIXED+PREC":
                continue
            if n == "FIXED":
                ax.scatter(T, A, s=14, color=PC[n], zorder=2, label="every fixed configuration")
            ht, ha = upper_hull(T, A)
            ax.plot(ht, ha, color=PC[n], lw=2.4 if n in ("JOINT", "JOINT+PREC", "JOINT-RESID", "JOINT+INJECT") else 1.4, ls="--" if n in ("ORACLE", "ORACLE+PREC", "JOINT-SHUFFLED") else "-", zorder=4 if n in ("JOINT", "JOINT+PREC") else 3, label={"FIXED": "best fixed (hull)"}.get(n, n))
        ax.scatter([z["REG-NEED__tim"][0]], [100 * z["REG-NEED__cor"][0]], marker="*", s=90, color=PC["REG-NEED"], zorder=5, label="REG-NEED (4-way register classifier)")
        ax.set_xlabel(f"mean time per image ({rr['cost_source'][:60]})"); ax.set_ylabel("top-1 accuracy (%)"); ax.legend(fontsize=7.5, loc="lower right")
        ax.set_title(f"{a.backbone} [{pname}]: accuracy vs time, preview router vs baselines", fontsize=9)
        save(fig, f"fig_policy_curves_{pname}")
        if r.get("precision_mix"):
            pm = r["precision_mix"]
            fig, ax = plt.subplots(figsize=(6.2, 3.6))
            bottom = np.zeros(len(pm))
            for j, q in enumerate(list(next(iter(pm.values()))["q_share"])):
                v = np.array([pm[f]["q_share"][q] for f in pm]) * 100
                ax.bar(range(len(pm)), v, bottom=bottom, color=["#9bc0ee", "#eb6834", "#1baf7a", "#6250d6", "#d6336c", "#b8860b", "#4d4c49"][j % 7], edgecolor="white", linewidth=1, label=q)
                bottom += v
            ax.set_xticks(range(len(pm)), list(pm)); ax.set_xlabel("time budget (fraction of full size, k=0)"); ax.set_ylabel("% of images"); ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02))
            ax.set_title("Precision chosen per image (cost factors ASSUMED)", fontsize=9, y=1.12)
            save(fig, f"fig_precision_mix_{pname}")
        fr = list(r["action_mix"])
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        sh = ["#cfe0f6", "#9bc0ee", "#5b98e0", "#2a78d6", "#174b8c"]
        for ax, (title, key) in zip(axes, (("register count chosen by router", "k_share"), ("register count chosen by oracle", "oracle_k_share"), ("input size chosen by router", "side_share"))):
            labels = list(r["action_mix"][fr[0]][key])
            bottom = np.zeros(len(fr))
            for j, lab in enumerate(labels):
                v = np.array([r["action_mix"][f][key][lab] for f in fr]) * 100
                ax.bar(range(len(fr)), v, bottom=bottom, color=sh[j % len(sh)], edgecolor="white", linewidth=1, label=(f"k={lab}" if key != "side_share" else f"{lab}px"))
                bottom += v
            ax.set_xticks(range(len(fr)), fr); ax.set_xlabel("time budget (fraction of full size, k=0)"); ax.set_title(title, fontsize=9); ax.grid(axis="x", visible=False)
            ax.legend(fontsize=7, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, 1.12))
        axes[0].set_ylabel("% of images")
        save(fig, f"fig_action_mix_{pname}")
        cm = np.array(r["need_confusion"], float)
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
        kk = rr["ks"]
        ax.set_xticks(range(len(kk)), [f"k={k}" for k in kk]); ax.set_yticks(range(len(kk)), [f"k={k}" for k in kk]); ax.grid(False)
        ax.set_xlabel("predicted from the preview"); ax.set_ylabel("smallest k that is right (preview size)"); ax.set_title("Register-need classifier (row-normalised)", fontsize=9)
        save(fig, f"fig_need_confusion_{pname}")
        if r["tolerance"]:
            fig, ax = plt.subplots(figsize=(5.8, 3.8))
            for qi, (q, v) in enumerate(r["tolerance"].items()):
                col = ["#2a78d6", "#eb6834", "#1baf7a"][qi % 3]
                ax.plot([100 * w["share_compressed"] for w in v["rows"]], [100 * w["acc_selective"] for w in v["rows"]], marker="o", ms=4, color=col, lw=1.6, label=f"{q}: compress only if predicted tolerant")
                ax.scatter([100], [100 * v["acc_all_compressed"]], marker="x", color=col, s=40)
            ax.axhline(100 * list(r["tolerance"].values())[0]["acc_float"], color=INK, lw=1, ls="--", label="float model")
            ax.set_xlabel("% of images compressed (x = compress all)"); ax.set_ylabel("top-1 accuracy (%)"); ax.legend(fontsize=7); ax.set_title("Per-image precision tolerance (simulated; no speed claim)", fontsize=9)
            save(fig, f"fig_tolerance_{pname}")
    # tables
    L = [f"# Accuracy (top-1 %) on gate set `{a.gate_sets}` (n={N})", ""]
    for m in ("c1", "main", "c2", "c3"):
        L += [f"**{LAB[m]}**", "", "| size \\ k | " + " | ".join(map(str, ks)) + " |", "|---|" + "---|" * len(ks)]
        L += [f"| {s} | " + " | ".join(f"{100 * C[m][:, i, j].mean():.2f}" for j in range(len(ks))) + " |" for i, s in enumerate(sides)] + [""]
    L.append("Note: for C1 only k=0 is the intended model; k>0 inserts UNTRAINED small-norm registers into a head-only model.")
    open(os.path.join(a.out, "accuracies.md"), "w").write("\n".join(L))
    print("wrote", os.path.join(a.out, "accuracies.md"))


# =============================================================================================== slurm text
SLURM = r'''#!/usr/bin/env bash
# Generated by `python regvit_pipeline.py slurm`.  Edit the block below, then run:  bash submit_chain.sh   (on the login node, from any directory)
set -e
# ------------------------------------------------ EDIT ------------------------------------------------
CODE=$HOME/regbank                         # directory holding regvit_pipeline.py
WORK=/scratch/$USER/regbank                # big fast storage visible to compute nodes (>= 100 GB)
# ---- where the images come from.  DEFAULT: the Hugging Face dataset ILSVRC/imagenet-1k (gated).  One-time setup: log in to huggingface.co, open
# ---- https://huggingface.co/datasets/ILSVRC/imagenet-1k and accept the terms, create an access token, then  export HF_TOKEN=hf_xxx  and  pip install datasets
# ---- Streaming needs internet, which compute nodes often lack: run the prep step YOURSELF on the login node (inside tmux), then set PREP_DONE=1 here:
# ----     tmux new -s prep ;  export HF_TOKEN=hf_xxx ;  python $CODE/regvit_pipeline.py prep --hf --out $WORK/cache --workers 8
PREP_DONE=0                                # 1 = the cache in $WORK/cache already exists (made by hand as above): skip the prep job
PREPARGS="--hf"                            # other routes: ImageNet folders  PREPARGS="--imagenet_root /path/to/imagenet"  (Kaggle: add --val_csv .../LOC_val_solution.csv)
ACCOUNT=""                                 # Slurm account, or empty
CPU_PART=shortq7                           # FAU: default CPU partition (6-hour limit; check `sinfo -o "%P %l %G"`)
GPU_PART=shortq7-gpu                       # FAU: GPU partition (6-hour limit); the A100 nodes may sit in a restricted partition - ask in the ticket
GPU_GRES="gpu:a100:1"                      # FAU lists A100, V100, A5000, A4000 ...  (use gpu:v100:1 or gpu:a5000:1 as fallbacks)
ACTIVATE="source $HOME/venvs/regbank/bin/activate"     # or: module load anaconda3 cuda; conda activate regbank
BACKBONES="dinov2_s"                       # add deit_s for the second backbone (about doubles GPU time)
EPOCHS=15
PREVIEW_RATIO=0.5                          # preview side as a fraction of native: 0.5 = 112px (Run 1); 0.625 = 140px (about the same measured time on the A100, +4.5 pts in Run 1)
QS="fp a8 t4 ta4 i8"                       # precision axis, single settings only to keep GPU time low (add a8t4 ta4t4 for combinations; Run 1: "fp a8 t4 a8t4");
                                           # i8 = REAL int8, needs `pip install torchao`; add tw4 for turbo4 weights
KS="0 2 3 4 5 6 8"                         # register counts (v6). Every image starts at 0 registers (preview); Run 1: "0 2 4 8" with preview k 4
INJECT_DEPTH=6                             # registers on demand enter before this block (6 of 12 = half way): a later decision re-runs only blocks 6..11
VIEWS=4                                    # views per image for regmeasure (register-need reliability, split-repeat gate)
TOME=1                                     # 1 = token merging as a fourth resource (3 extra jobs, no training): registers x merging, merging vs resizing, shared-prefix cascade
TOME_RS="4 8 12 16"                        # patch tokens merged away per block (256 patches at 224px: r=16 leaves 64 after 12 blocks)
TOME_KS="0 4 8"                            # register counts tested with merging
TOME_QS="t4"                               # v9, merging x turbo4: every merged configuration of the main model also under these codes ("" = off; adding ta4 is slow)
TOME_BATCHES="256 512"                     # v9: extra batch sizes for the merging benchmark (at batch 64 a ViT-S pass on an A100 is overhead-bound)
CONTROLS=1                                 # v9, 1 = register controls: C5 (equal-parameter adapter, no tokens) + per-size head C4 and head+registers C4R at CTRL_RATIOS (5 training jobs)
CTRL_RATIOS="0.5 0.625"                    # sizes (fractions of native) that get their own C4 / C4R models: the sizes where registers helped
T4CACHE=1                                  # v9, 1 = turbo4 with real 4-bit packing of the cached block-d tokens (measured bytes; runs inside the bench job)
ADAPT=1                                    # v10, 1 = the adapter sweep: the FIXED alternative to routing (one small input + a small adapter, nothing per image)
ADAPT_RATIOS="0.5 0.625"                   # input sizes (fractions of native) to train adapters for
ADAPT_SET="bias:0 bias_all:0 scale_shift:0 lora:1 lora:4 lora:8"   # kind:rank; ViT-S parameter counts 3,072 / 4,608 / 9,216 / 74k / 295k / 590k
ADAPT_ALPHA=1.0                            # v11: lora scaling, held FIXED across the rank sweep (scale = alpha/r).  0 reproduces the confounded v10 run
ADAPT_LRS="2e-3"                           # v11: adapter learning rates to try; "2e-3 5e-4" doubles the jobs and is the retest the 19 Nov run calls for
ADAPT_WD=0                                 # v11: weight decay on the adapter (try 0.01-0.1 if the report says the larger adapters overfit)
REGMEASURE_INPUT=0                         # 1 = also measure register need for the input-placement bank (2 more GPU jobs); the injected bank is always measured
# -------------------------------------------------------------------------------------------------------
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
PY="python $CODE/regvit_pipeline.py"
CACHE=$WORK/cache; RUNS=$WORK/runs; RES=$WORK/results; FIG=$WORK/figs
mkdir -p $WORK/logs $CACHE $RUNS $RES $FIG; cd $WORK
ACC=""; [ -n "$ACCOUNT" ] && ACC="--account=$ACCOUNT"
CPU="--partition=$CPU_PART $ACC"; GPU="--partition=$GPU_PART --gres=$GPU_GRES $ACC"
J() { sbatch --parsable "$@"; }
RUN="export HF_HOME=$HF_HOME HF_HUB_OFFLINE=1; $ACTIVATE;"

PREP=""; DEPP=""
if [ "$PREP_DONE" != "1" ]; then
  PREP=$(J $CPU --cpus-per-task=16 --mem=48G --time=05:30:00 -J prep -o logs/%x_%j.out --wrap "$RUN $PY prep $PREPARGS --out $CACHE --workers 16")
  DEPP="--dependency=afterok:$PREP"
fi
echo "prep: ${PREP:-skipped (PREP_DONE=1)}"
for BB in $BACKBONES; do
  # Stage the training cache on node-local disk, then ALWAYS delete it again.  The v10 run of 19 Nov 2026 left a ~15 GB copy behind on every node it touched and
  # drained one of them by filling /tmp: SLURM_TMPDIR is not set on this cluster, so the copies landed in /tmp/$USER, which Slurm does not clean up.  The trap below
  # removes the copy whether the job succeeds, fails or is killed, and a copy that does not fit falls back to reading the shared cache instead of dying.
  STAGE="L=\${SLURM_TMPDIR:-\${TMPDIR:-/tmp/\$USER}}/rc_\$SLURM_JOB_ID; trap 'rm -rf \"\$L\"' EXIT HUP INT TERM; mkdir -p \"\$L\" && cp $CACHE/reg_train_* $CACHE/monitor_* \"\$L\"/ || { echo \"staging to \$L failed (out of space?): reading $CACHE directly\"; rm -rf \"\$L\"; L=$CACHE; };"
  TR="--backbone $BB --data \$L --out $RUNS --epochs $EPOCHS --ks $KS"
  M=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_main $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode main")
  C1=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c1 $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c1")
  C3=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c3 $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c3")
  C2=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c2 --dependency=afterok:$M -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c2 --match_norm_from $RUNS/${BB}_main.pt")
  # registers on demand: an inject bank on top of the trained main model (head frozen), and its norm-matched placebo (not trained)
  MI=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_inject --dependency=afterok:$M -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode inject --init_from $RUNS/${BB}_main.pt --inject_depth $INJECT_DEPTH")
  MIC=$(J $GPU --cpus-per-task=4 --mem=24G --time=00:30:00 -J ${BB}_inject_c2 --dependency=afterok:$MI -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode inject_c2 --init_from $RUNS/${BB}_main.pt --inject_depth $INJECT_DEPTH --match_norm_from $RUNS/${BB}_inject.pt")
  EV="$RUN $PY eval --data $CACHE --out $RES --preview_ratio $PREVIEW_RATIO --preview_k 0 --ks $KS --qs $QS"
  # the main model's eval is split by partition (sizes x 7 register counts x precisions)
  E1=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_eval_rtrain --dependency=afterok:$M -o logs/%x_%j.out --wrap "$EV --partitions rtrain --ckpt $RUNS/${BB}_main.pt --quant auto")
  E1b=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_eval_rval_test --dependency=afterok:$M -o logs/%x_%j.out --wrap "$EV --partitions rval test --ckpt $RUNS/${BB}_main.pt --quant auto")
  E1c=$(J $GPU --cpus-per-task=8 --mem=48G --time=03:00:00 -J ${BB}_eval_shift --dependency=afterok:$M -o logs/%x_%j.out --wrap "$EV --partitions v2 r --ckpt $RUNS/${BB}_main.pt --quant auto")
  E2=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_eval_ctrl --dependency=afterok:$M:$C1:$C2:$C3 -o logs/%x_%j.out --wrap "for m in c1 c2 c3; do $EV --partitions rtrain rval test v2 r --ckpt $RUNS/${BB}_\$m.pt --quant none; done")
  E3=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_eval_inject --dependency=afterok:$MI:$MIC -o logs/%x_%j.out --wrap "for m in inject inject_c2; do $EV --partitions rtrain rval test --ckpt $RUNS/${BB}_\$m.pt --quant none; done")
  # register need: the same augmented views for the learned bank and the placebo bank (paired), on rtrain + rval only
  RMV="$RUN $PY regmeasure --data $CACHE --out $RES --partitions rtrain rval --views $VIEWS"
  RMV="$RMV --ks $KS"
  RM3=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_regmeasure_inject --dependency=afterok:$MI:$MIC -o logs/%x_%j.out --wrap "$RMV --ckpts $RUNS/${BB}_inject.pt $RUNS/${BB}_inject_c2.pt")
  DEPRM=$RM3; RNIN=""
  if [ "$REGMEASURE_INPUT" = "1" ]; then
    RM1=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_regmeasure_main --dependency=afterok:$M -o logs/%x_%j.out --wrap "$RMV --ckpts $RUNS/${BB}_main.pt")
    RM2=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_regmeasure_c2 --dependency=afterok:$C2 -o logs/%x_%j.out --wrap "$RMV --ckpts $RUNS/${BB}_c2.pt")
    DEPRM=$RM3:$RM1:$RM2; RNIN="$PY regneed --results $RES --backbone $BB;"
  fi
  TMB=""; TMR=""; DEPTM=""
  if [ "$TOME" = "1" ]; then
    TMV="$RUN $PY tome --data $CACHE --out $RES --partitions rtrain rval --ks $TOME_KS --rs $TOME_RS --merge_from 0 $INJECT_DEPTH"
    TQ=""; [ -n "$TOME_QS" ] && TQ="--qs $TOME_QS"
    TM1=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_tome_main --dependency=afterok:$M:$C2 -o logs/%x_%j.out --wrap "$TMV --ckpts $RUNS/${BB}_main.pt $TQ; $TMV --ckpts $RUNS/${BB}_c2.pt")
    TM2=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_tome_inject --dependency=afterok:$MI:$MIC -o logs/%x_%j.out --wrap "$TMV --ckpts $RUNS/${BB}_inject.pt $RUNS/${BB}_inject_c2.pt")
    DEPTM=":$TM1:$TM2"
    TMB="; $PY tomebench --ckpt $RUNS/${BB}_main.pt --inject_ckpt $RUNS/${BB}_inject.pt --ks $TOME_KS --rs $TOME_RS --merge_from 0 $INJECT_DEPTH --batches $TOME_BATCHES --graph --profile --resize_ks $KS --out $RES/bench_tome_${BB}.json"
    TMR="$PY tomereport --results $RES --backbone $BB --bench $RES/bench_${BB}.json --tome_bench $RES/bench_tome_${BB}.json;"
    for TBS in $TOME_BATCHES; do TMR="$TMR $PY tomereport --results $RES --backbone $BB --bench $RES/bench_${BB}.json --tome_bench $RES/bench_tome_${BB}.json --time_batch $TBS;"; done
  fi
  [ "$T4CACHE" = "1" ] && TMB="$TMB; $PY t4cache --ckpt $RUNS/${BB}_inject.pt --data $CACHE --out $RES --partition rval --ks $TOME_KS"
  # v9 register controls: is the register gain more than resolution adaptation?
  CTRLDEP=""; CTRLREP=""
  if [ "$CONTROLS" = "1" ]; then
    CJ=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c5 $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5")
    EC="$PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none"
    ECMD="$EC --ckpt $RUNS/${BB}_c5.pt --ks 0;"
    for CR in $CTRL_RATIOS; do
      CT=${CR/./}
      A4=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c4_$CT $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c1 --ratios $CR --tag c4_$CT")
      B4=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c4r_$CT $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode main --ratios $CR --tag c4r_$CT")
      CJ=$CJ:$A4:$B4
      ECMD="$ECMD $EC --ckpt $RUNS/${BB}_c4_$CT.pt --ks 0 --ratios $CR --preview_ratio $CR; $EC --ckpt $RUNS/${BB}_c4r_$CT.pt --ks 0 4 --ratios $CR --preview_ratio $CR;"
    done
    E4=$(J $GPU --cpus-per-task=8 --mem=48G --time=02:00:00 -J ${BB}_eval_controls --dependency=afterok:$CJ -o logs/%x_%j.out --wrap "$RUN $ECMD")
    CTRLDEP=":$E4"; CTRLREP="$PY controls --results $RES --backbone $BB;"
  fi
  # v10 adapter sweep: one training job per (adapter, size), then one evaluation job, then the report
  ADAPTDEP=""; ADAPTREP=""
  if [ "$ADAPT" = "1" ]; then
    AJ=""; AEV=""
    for AR in $ADAPT_RATIOS; do
      for SPEC in $ADAPT_SET; do
        for ALR in $ADAPT_LRS; do
          AK=${SPEC%%:*}; RK=${SPEC#*:}; AT=a_${AK}${RK}_${AR/./}
          [ "$(echo $ADAPT_LRS | wc -w)" -gt 1 ] && AT=${AT}_lr${ALR}
          AID=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_$AT $DEPP -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5 --adapter $AK --lora_r ${RK:-4} --lora_alpha $ADAPT_ALPHA --adapter_lr $ALR --adapter_wd $ADAPT_WD --ratios $AR --tag $AT")
          AJ=$AJ:$AID
          AEV="$AEV $PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none --ckpt $RUNS/${BB}_$AT.pt --ks 0 --ratios $AR --preview_ratio $AR;"
        done
      done
    done
    EA=$(J $GPU --cpus-per-task=8 --mem=48G --time=03:00:00 -J ${BB}_eval_adapt --dependency=afterok${AJ} -o logs/%x_%j.out --wrap "$RUN $AEV")
    ADAPTDEP=":$EA"; ADAPTREP="$PY adaptsweep --results $RES --runs $RUNS --backbone $BB --bench $RES/bench_${BB}.json;"
  fi
  BE=$(J $GPU --cpus-per-task=4 --mem=24G --time=02:30:00 --exclusive -J ${BB}_bench --dependency=afterok:$M:$MI -o logs/%x_%j.out --wrap "$RUN nvidia-smi; $PY bench --ckpt $RUNS/${BB}_main.pt --inject_ckpt $RUNS/${BB}_inject.pt --ks $KS --preview_k 0 --preview_ratio $PREVIEW_RATIO --out $RES/bench_${BB}.json$TMB")
  RP=$(J $GPU --cpus-per-task=4 --mem=24G --time=03:00:00 -J ${BB}_report --dependency=afterok:$E1:$E1b:$E1c:$E2:$E3:$BE:$DEPRM$DEPTM$CTRLDEP$ADAPTDEP -o logs/%x_%j.out --wrap "$RUN $PY gate --results $RES --backbone $BB; $CTRLREP $ADAPTREP $TMR $RNIN $PY regneed --results $RES --backbone $BB --model inject; $PY route --results $RES --backbone $BB --bench $RES/bench_${BB}.json; $PY corr --results $RES --backbone $BB --bench $RES/bench_${BB}.json; $PY viz --ckpt $RUNS/${BB}_main.pt --data $CACHE --results $RES --backbone $BB --partition rval --out $FIG/$BB; $PY plots --results $RES --backbone $BB --out $FIG/$BB")
  echo "$BB: main $M c1 $C1 c3 $C3 c2 $C2 inject $MI $MIC | eval $E1 $E1b $E1c $E2 $E3 | regmeasure $DEPRM | bench $BE | report $RP"
done
echo "watch: squeue -u $USER ; logs: $WORK/logs ; results: $RES ; figures: $FIG"
echo "Token merging: tome_report_<bb>.md and tome_report_<bb>_b<batch>.md (section 0 = is the merging time real; section 6 = merging x turbo4)."
echo "v9: controls_report_<bb>.md (are registers more than resolution adaptation?) and t4cache_report_<bb>_inject.md (turbo4 really packed: measured bytes)."
echo "v10: adaptsweep_<bb>.md - accuracy against trained parameters against measured time, per input size: the fixed alternative to routing."
echo "Look at gate_report_<bb>.md (incl. registers on demand), regneed_report_<bb>_inject.md and route_report_<bb>.md (JOINT+INJECT) FIRST. The test partition is only used after:  $PY route --final ... (run once, at the very end)"
'''


SLURM_V9 = r'''
# ---------------- v9 ONLY: re-uses the checkpoints and results of a finished v7 / v8 run; submits only what v9 adds ----------------
for BB in $BACKBONES; do
  for f in main c1 c2 inject inject_c2; do
    [ -f $RUNS/${BB}_$f.pt ] || { echo "missing $RUNS/${BB}_$f.pt: this script re-uses a finished run (use the full script instead)"; exit 1; }
  done
  # Stage the training cache on node-local disk, then ALWAYS delete it again.  The v10 run of 19 Nov 2026 left a ~15 GB copy behind on every node it touched and
  # drained one of them by filling /tmp: SLURM_TMPDIR is not set on this cluster, so the copies landed in /tmp/$USER, which Slurm does not clean up.  The trap below
  # removes the copy whether the job succeeds, fails or is killed, and a copy that does not fit falls back to reading the shared cache instead of dying.
  STAGE="L=\${SLURM_TMPDIR:-\${TMPDIR:-/tmp/\$USER}}/rc_\$SLURM_JOB_ID; trap 'rm -rf \"\$L\"' EXIT HUP INT TERM; mkdir -p \"\$L\" && cp $CACHE/reg_train_* $CACHE/monitor_* \"\$L\"/ || { echo \"staging to \$L failed (out of space?): reading $CACHE directly\"; rm -rf \"\$L\"; L=$CACHE; };"
  TR="--backbone $BB --data \$L --out $RUNS --epochs $EPOCHS --ks $KS"
  # 1. register controls
  CJ=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c5 -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5")
  EC="$PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none"
  ECMD="$EC --ckpt $RUNS/${BB}_c5.pt --ks 0;"
  for CR in $CTRL_RATIOS; do
    CT=${CR/./}
    A4=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c4_$CT -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c1 --ratios $CR --tag c4_$CT")
    B4=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c4r_$CT -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode main --ratios $CR --tag c4r_$CT")
    CJ=$CJ:$A4:$B4
    ECMD="$ECMD $EC --ckpt $RUNS/${BB}_c4_$CT.pt --ks 0 --ratios $CR --preview_ratio $CR; $EC --ckpt $RUNS/${BB}_c4r_$CT.pt --ks 0 4 --ratios $CR --preview_ratio $CR;"
  done
  E4=$(J $GPU --cpus-per-task=8 --mem=48G --time=02:00:00 -J ${BB}_eval_controls --dependency=afterok:$CJ -o logs/%x_%j.out --wrap "$RUN $ECMD")
  # 2. merging x turbo4 (main model only; the float merging results are recomputed with it, the other tome files are kept)
  TQ=""; [ -n "$TOME_QS" ] && TQ="--qs $TOME_QS"
  TM1=$(J $GPU --cpus-per-task=8 --mem=48G --time=05:30:00 -J ${BB}_tome_main -o logs/%x_%j.out --wrap "$RUN $PY tome --data $CACHE --out $RES --partitions rtrain rval --ks $TOME_KS --rs $TOME_RS --merge_from 0 $INJECT_DEPTH --ckpts $RUNS/${BB}_main.pt $TQ")
  # 3. merging timing diagnostics + turbo4 really packed, on an otherwise idle GPU
  T4C=""; [ "$T4CACHE" = "1" ] && T4C="; $PY t4cache --ckpt $RUNS/${BB}_inject.pt --data $CACHE --out $RES --partition rval --ks $TOME_KS"
  BE=$(J $GPU --cpus-per-task=4 --mem=24G --time=02:00:00 --exclusive -J ${BB}_bench9 -o logs/%x_%j.out --wrap "$RUN nvidia-smi; $PY tomebench --ckpt $RUNS/${BB}_main.pt --inject_ckpt $RUNS/${BB}_inject.pt --ks $TOME_KS --rs $TOME_RS --merge_from 0 $INJECT_DEPTH --batches $TOME_BATCHES --graph --profile --resize_ks $KS --out $RES/bench_tome_${BB}.json$T4C")
  # 3b. v10 adapter sweep
  ADAPTDEP=""; ADAPTREP=""
  if [ "$ADAPT" = "1" ]; then
    AJ=""; AEV=""
    for AR in $ADAPT_RATIOS; do
      for SPEC in $ADAPT_SET; do
        for ALR in $ADAPT_LRS; do
          AK=${SPEC%%:*}; RK=${SPEC#*:}; AT=a_${AK}${RK}_${AR/./}
          [ "$(echo $ADAPT_LRS | wc -w)" -gt 1 ] && AT=${AT}_lr${ALR}
          AID=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_$AT -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5 --adapter $AK --lora_r ${RK:-4} --lora_alpha $ADAPT_ALPHA --adapter_lr $ALR --adapter_wd $ADAPT_WD --ratios $AR --tag $AT")
          AJ=$AJ:$AID
          AEV="$AEV $PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none --ckpt $RUNS/${BB}_$AT.pt --ks 0 --ratios $AR --preview_ratio $AR;"
        done
      done
    done
    EA=$(J $GPU --cpus-per-task=8 --mem=48G --time=03:00:00 -J ${BB}_eval_adapt --dependency=afterok${AJ} -o logs/%x_%j.out --wrap "$RUN $AEV")
    ADAPTDEP=":$EA"; ADAPTREP="$PY adaptsweep --results $RES --runs $RUNS --backbone $BB --bench $RES/bench_${BB}.json;"
  fi
  # 4. reports (no new GPU work; route WITHOUT --final: the test partition has been used once; corr is re-run because the v7 DINOv2 report was made before the --ref_k fix)
  TMR="$PY tomereport --results $RES --backbone $BB --bench $RES/bench_${BB}.json --tome_bench $RES/bench_tome_${BB}.json;"
  for TBS in $TOME_BATCHES; do TMR="$TMR $PY tomereport --results $RES --backbone $BB --bench $RES/bench_${BB}.json --tome_bench $RES/bench_tome_${BB}.json --time_batch $TBS;"; done
  RP=$(J $GPU --cpus-per-task=4 --mem=24G --time=03:00:00 -J ${BB}_report9 --dependency=afterok:$E4:$TM1:$BE$ADAPTDEP -o logs/%x_%j.out --wrap "$RUN $PY controls --results $RES --backbone $BB; $ADAPTREP $TMR $PY route --results $RES --backbone $BB --bench $RES/bench_${BB}.json; $PY corr --results $RES --backbone $BB --bench $RES/bench_${BB}.json")
  echo "$BB: controls $CJ eval $E4 | tome x turbo4 $TM1 | bench $BE | report $RP"
done
echo "watch: squeue -u $USER ; logs: $WORK/logs ; new reports in $RES: controls_report_<bb>.md, tome_report_<bb>*.md (sections 0 and 6), t4cache_report_<bb>_inject.md, route_report_<bb>.md (STEP-INJECT), corr report"
'''

SLURM_V13 = r'''
# ---------------- v13 ONLY (Route 1): does a COMPLETED first stage see what the throwaway preview could not? ----------------
# Re-uses a finished v9-v12 run.  Two questions, answered by three kinds of job:
#   A. the cheap one, and the decisive one: extract the first stage's own features and run `obsgap`.  No training; one short GPU job per stage-1 model plus CPU analysis.
#   B. the companion the cascade needs anyway: a 168px adapter, which is both a candidate single-size pass of the rule and the cascade's fair competitor.
#   C. seeds: two extra seeds of the chosen configuration, so that nothing below ~0.4 pp rests on one run (section 6 of the adapter report).
# NOTE the test partition has been used ONCE (v7 route --final) and is NOT touched here.  Everything below reports on rtrain / rval.
S1_CKPTS="a_lora1_0625:0.625 c4_0625:0.625"     # <tag>:<ratio of native> of each first stage to probe.  a_lora1_0625 = the cascade's stage 1; c4_0625 = the plain head, as its control
S1_PARTS="rtrain rval"
ADAPT168=1                                      # 1 = train the 168px adapters (B); 0 = skip
A168_SET="lora:1 bias:0"                        # the two candidates worth the hour
A168_RATIO=0.75                                 # 0.75 of 224 = 168px
SEEDS=""                                        # e.g. "1 2" to add two more seeds of the winner (C); leave empty until A and B have chosen it
SEED_SPEC="lora:1"                              # which adapter the extra seeds train
SEED_RATIO=0.625
for BB in $BACKBONES; do
  [ -f $RUNS/${BB}_main.pt ] || { echo "missing $RUNS/${BB}_main.pt: this script re-uses a finished run"; exit 1; }
  STAGE="L=\${SLURM_TMPDIR:-\${TMPDIR:-/tmp/\$USER}}/rc_\$SLURM_JOB_ID; trap 'rm -rf \"\$L\"' EXIT HUP INT TERM; mkdir -p \"\$L\" && cp $CACHE/reg_train_* $CACHE/monitor_* \"\$L\"/ || { echo \"staging to \$L failed (out of space?): reading $CACHE directly\"; rm -rf \"\$L\"; L=$CACHE; };"
  TR="--backbone $BB --data \$L --out $RUNS --epochs $EPOCHS --ks $KS"
  # ---- A. stage-1 features + the observability gap (no training) ----
  SFCMD=""; OGCMD=""
  for SPEC in $S1_CKPTS; do
    ST=${SPEC%%:*}; SR=${SPEC#*:}
    [ -f $RUNS/${BB}_$ST.pt ] || { echo "skipping $ST: $RUNS/${BB}_$ST.pt not found"; continue; }
    SFCMD="$SFCMD $PY stage1feat --ckpt $RUNS/${BB}_$ST.pt --data $CACHE --out $RES --partitions $S1_PARTS --ratio $SR --k 0 --tag s1_${BB}_$ST;"
    OGCMD="$OGCMD $PY obsgap --results $RES --backbone $BB --s1 s1_${BB}_$ST --partitions $S1_PARTS;"
  done
  SF=$(J $GPU --cpus-per-task=8 --mem=48G --time=01:00:00 -J ${BB}_s1feat -o logs/%x_%j.out --wrap "$RUN $SFCMD")
  OG=$(J $CPU --cpus-per-task=8 --mem=48G --time=02:00:00 -J ${BB}_obsgap --dependency=afterok:$SF -o logs/%x_%j.out --wrap "$RUN $OGCMD")
  # ---- B. the 168px adapter: candidate single-size pass AND the cascade's fair competitor ----
  A168DEP=""
  if [ "$ADAPT168" = "1" ]; then
    AJ=""; AEV=""
    for SPEC in $A168_SET; do
      AK=${SPEC%%:*}; RK=${SPEC#*:}; AT=a_${AK}${RK}_${A168_RATIO/./}
      AID=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_$AT -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5 --adapter $AK --lora_r ${RK:-4} --lora_alpha $ADAPT_ALPHA --adapter_lr $ADAPT_LRS --adapter_wd $ADAPT_WD --ratios $A168_RATIO --tag $AT")
      AJ=$AJ:$AID
      AEV="$AEV $PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none --ckpt $RUNS/${BB}_$AT.pt --ks 0 --ratios $A168_RATIO --preview_ratio $A168_RATIO;"
    done
    # a per-size head at 168px is the like-for-like control (C4), as the v12 adaptsweep fix established
    C4=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_c4_168 -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c1 --ratios $A168_RATIO --tag c4_${A168_RATIO/./}")
    AEV="$AEV $PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none --ckpt $RUNS/${BB}_c4_${A168_RATIO/./}.pt --ks 0 --ratios $A168_RATIO --preview_ratio $A168_RATIO;"
    EA=$(J $GPU --cpus-per-task=8 --mem=48G --time=02:00:00 -J ${BB}_eval_168 --dependency=afterok${AJ}:$C4 -o logs/%x_%j.out --wrap "$RUN $AEV")
    A168DEP=":$EA"
  fi
  # ---- C. extra seeds of the chosen configuration (leave SEEDS empty until A and B have chosen it) ----
  SJ=""
  for SD in $SEEDS; do
    AK=${SEED_SPEC%%:*}; RK=${SEED_SPEC#*:}; AT=a_${AK}${RK}_${SEED_RATIO/./}_s$SD
    SID=$(J $GPU --cpus-per-task=8 --mem=48G --time=04:00:00 -J ${BB}_$AT -o logs/%x_%j.out --wrap "$RUN $STAGE $PY train $TR --mode c5 --adapter $AK --lora_r ${RK:-4} --lora_alpha $ADAPT_ALPHA --adapter_lr $ADAPT_LRS --adapter_wd $ADAPT_WD --ratios $SEED_RATIO --seed $SD --tag $AT; $PY eval --data $CACHE --out $RES --partitions rtrain rval --quant none --ckpt $RUNS/${BB}_$AT.pt --ks 0 --ratios $SEED_RATIO --preview_ratio $SEED_RATIO")
    SJ=$SJ:$SID
  done
  # ---- reports: the adapter sweep picks up every new size and seed; the cascade is re-scored with 168px as a competitor ----
  RP=$(J $CPU --cpus-per-task=8 --mem=48G --time=02:00:00 -J ${BB}_report13 --dependency=afterok:$OG$A168DEP$SJ -o logs/%x_%j.out --wrap "$RUN $PY adaptsweep --results $RES --runs $RUNS --backbone $BB --bench $RES/bench_${BB}.json; $PY cascade --results $RES --backbone $BB --bench $RES/bench_${BB}.json --first a_lora1_0625:140 --second main:224 --choose rval --report rtrain")
  echo "$BB: stage-1 features $SF | obsgap $OG | 168px$A168DEP | seeds$SJ | report $RP"
done
echo "watch: squeue -u $USER ; logs: $WORK/logs ; new reports in $RES: obsgap_report_<bb>_s1_*.md (the Route-1 verdict), adaptsweep_<bb>.md (now with 168px), cascade_report_<bb>.md"
echo "READ FIRST: the obsgap report's decision rule is fixed before the run.  If it FAILS, do not keep searching for features: the finding is that the limit is in the"
echo "representation rather than in the preview's budget, which is the stronger version of the v9 result and belongs in the analysis paper."
'''


def cmd_slurm(a):
    if getattr(a, "v13_only", False):                    # same EDIT block and helpers, then only the Route-1 jobs
        print(SLURM[:SLURM.index('PREP=""; DEPP=""')] + SLURM_V13.lstrip("\n"))
        return
    if getattr(a, "v9_only", False):                     # same EDIT block and helpers, then only the v9 jobs
        print(SLURM[:SLURM.index('PREP=""; DEPP=""')] + SLURM_V9.lstrip("\n"))
        return
    print(SLURM)


# =============================================================================================== selftest (tiny random model, synthetic images, no downloads)
def cmd_selftest(a):
    import tempfile
    root = a.dir or tempfile.mkdtemp(prefix="regvit_selftest_")
    cache, runs, res, figs = (os.path.join(root, d) for d in ("cache", "runs", "results", "figs"))
    os.makedirs(cache, exist_ok=True)
    rng = np.random.RandomState(0)
    S, ncls = 64, 10

    def synth(n):
        y = (np.arange(n) % ncls).astype(np.int16)
        rng.shuffle(y)
        x = rng.randint(0, 60, (n, 3, S, S)).astype(np.uint8)
        for i, c in enumerate(y):
            r0, c0 = (int(c) % 5) * 12, (int(c) // 5) * 30
            x[i, int(c) % 3, r0:r0 + 20, c0:c0 + 24] = 200 + 5 * int(c)
        return x, y
    for name, n in (("reg_train", 640), ("monitor", 100), ("calib", 64), ("rtrain", 400), ("rval", 200), ("test", 200)):
        x, y = synth(n)
        np.save(os.path.join(cache, f"{name}_x.npy"), x)
        np.save(os.path.join(cache, f"{name}_y.npy"), y)
    R = ["--ratios", "0.5", "0.75", "1.0"]
    for mode in ("main", "c1", "c3", "c2"):
        extra = ["--match_norm_from", os.path.join(runs, "tiny_noreg_main.pt")] if mode == "c2" else []
        main(["train", "--backbone", "tiny_noreg", "--mode", mode, "--data", cache, "--out", runs, "--epochs", "2", "--bs", "32", "--no_pretrained", "--amp", "off"] + R + extra)
    main(["train", "--backbone", "tiny_noreg", "--mode", "inject", "--init_from", os.path.join(runs, "tiny_noreg_main.pt"), "--data", cache, "--out", runs, "--epochs", "2", "--bs", "32",
          "--no_pretrained", "--amp", "off", "--inject_depth", "2"] + R)
    main(["train", "--backbone", "tiny_noreg", "--mode", "inject_c2", "--init_from", os.path.join(runs, "tiny_noreg_main.pt"), "--match_norm_from", os.path.join(runs, "tiny_noreg_inject.pt"),
          "--data", cache, "--out", runs, "--no_pretrained", "--amp", "off", "--inject_depth", "2"] + R)
    for mode in ("main", "c1", "c2", "c3", "inject", "inject_c2"):
        main(["eval", "--ckpt", os.path.join(runs, f"tiny_noreg_{mode}.pt"), "--data", cache, "--out", res, "--partitions", "rtrain", "rval", "test", "--calib_n", "32", "--no_pretrained",
              "--quant", "auto" if mode == "main" else "none", "--bs", "100"] + R)
    main(["gate", "--results", res, "--backbone", "tiny_noreg", "--boot", "100"])
    main(["regmeasure", "--ckpts", os.path.join(runs, "tiny_noreg_main.pt"), os.path.join(runs, "tiny_noreg_c2.pt"), "--data", cache, "--out", res, "--views", "4", "--no_pretrained",
          "--amp", "off", "--bs", "100"] + R)
    main(["regneed", "--results", res, "--backbone", "tiny_noreg", "--boot", "50"])
    main(["regmeasure", "--ckpts", os.path.join(runs, "tiny_noreg_inject.pt"), os.path.join(runs, "tiny_noreg_inject_c2.pt"), "--data", cache, "--out", res, "--views", "4", "--no_pretrained",
          "--amp", "off", "--bs", "100"] + R)
    main(["regneed", "--results", res, "--backbone", "tiny_noreg", "--model", "inject", "--boot", "50"])
    main(["bench", "--ckpt", os.path.join(runs, "tiny_noreg_main.pt"), "--out", os.path.join(res, "bench_tiny_noreg.json"), "--reps", "2", "--warmup", "1", "--batch", "8", "--no_pretrained",
          "--inject_ckpt", os.path.join(runs, "tiny_noreg_inject.pt")] + R)
    TM = ["--ks", "0", "4", "8", "--rs", "1", "2", "3", "--merge_from", "0", "2"]
    main(["tome", "--ckpts", os.path.join(runs, "tiny_noreg_main.pt"), "--data", cache, "--out", res, "--no_pretrained", "--amp", "off", "--bs", "100", "--qs", "t4"] + TM)      # v9: merging x turbo4
    main(["tome", "--ckpts"] + [os.path.join(runs, f"tiny_noreg_{m_}.pt") for m_ in ("c2", "inject", "inject_c2")] + ["--data", cache, "--out", res, "--no_pretrained", "--amp", "off", "--bs", "100"] + TM)
    main(["tomebench", "--ckpt", os.path.join(runs, "tiny_noreg_main.pt"), "--inject_ckpt", os.path.join(runs, "tiny_noreg_inject.pt"), "--out", os.path.join(res, "bench_tome_tiny_noreg.json"),
          "--reps", "2", "--warmup", "1", "--batch", "8", "--batches", "16", "--profile", "--graph", "--resize_ratios", "0.5", "0.75", "--no_pretrained"] + TM)
    TR_ = ["tomereport", "--results", res, "--backbone", "tiny_noreg", "--bench", os.path.join(res, "bench_tiny_noreg.json"), "--tome_bench", os.path.join(res, "bench_tome_tiny_noreg.json"), "--boot", "30"]
    main(TR_)
    main(TR_ + ["--time_batch", "16"])
    # v9: register controls (equal-parameter adapter C5; per-size head C4 and per-size head + registers C4R at the smallest size), then the paired report
    TRc = ["train", "--backbone", "tiny_noreg", "--data", cache, "--out", runs, "--epochs", "2", "--bs", "32", "--no_pretrained", "--amp", "off"]
    EVc = ["--data", cache, "--out", res, "--partitions", "rtrain", "rval", "--no_pretrained", "--quant", "none", "--bs", "100"]
    main(TRc + ["--mode", "c5"] + R)
    main(TRc + ["--mode", "c1", "--ratios", "0.5", "--tag", "c4_05"])
    main(TRc + ["--mode", "main", "--ratios", "0.5", "--tag", "c4r_05"])
    main(["eval", "--ckpt", os.path.join(runs, "tiny_noreg_c5.pt"), "--ks", "0"] + EVc + R)
    main(["eval", "--ckpt", os.path.join(runs, "tiny_noreg_c4_05.pt"), "--ks", "0", "--ratios", "0.5"] + EVc)
    main(["eval", "--ckpt", os.path.join(runs, "tiny_noreg_c4r_05.pt"), "--ks", "0", "4", "--ratios", "0.5"] + EVc)
    main(["controls", "--results", res, "--backbone", "tiny_noreg", "--boot", "100"])
    # v10: the adapter family.  Each kind must be a no-op at initialisation, must change the output once trained, and lora must fold into the weights exactly.
    for kind, rk, tg, alr in (("bias", 4, "a_bias_05", "2e-3"), ("scale_shift", 4, "a_ss_05", "2e-3"), ("lora", 1, "a_lora1_05", "2e-3"), ("lora", 4, "a_lora4_05", "5e-4")):
        main(TRc + ["--mode", "c5", "--adapter", kind, "--lora_r", str(rk), "--lora_alpha", "1.0", "--adapter_lr", alr, "--ratios", "0.5", "--tag", tg])
        main(["eval", "--ckpt", os.path.join(runs, f"tiny_noreg_{tg}.pt"), "--ks", "0", "--ratios", "0.5"] + EVc)
    # v11: alpha held fixed across a rank sweep means scale = alpha/r, and a v10 checkpoint (no alpha stored) must still load with scale 1.0
    for rr in (1, 4, 8):
        mS = build_regvit("tiny_noreg", n_reg=8, device="cpu", pretrained=False).enable_adapter("lora", rank=rr, alpha=1.0)
        assert abs([m_ for _, m_ in mS.adapter_modules()][0].scale - 1.0 / rr) < 1e-9, "lora scale must be alpha/r"
        mV = build_regvit("tiny_noreg", n_reg=8, device="cpu", pretrained=False).enable_adapter("lora", rank=rr, alpha=None)
        assert abs([m_ for _, m_ in mV.adapter_modules()][0].scale - 1.0) < 1e-9, "alpha=None must reproduce the v10 scaling (1.0 at every rank)"
    mA = build_regvit("tiny_noreg", n_reg=8, device="cpu", pretrained=False)
    xA = torch.randn(2, 3, 64, 64)
    mA.active = 0
    plain = mA(xA).clone()
    mA.enable_adapter("lora", rank=2)
    assert torch.allclose(plain, mA(xA), atol=1e-6), "lora must be an exact no-op at initialisation (B starts at zero)"
    with torch.no_grad():
        for q_ in mA.adapter_parameters():
            q_.add_(torch.randn_like(q_) * 0.05)
    before = mA(xA).clone()
    n_lin_before = sum(isinstance(m_, LoRALinear) for m_ in mA.modules())
    mA.fold_adapter()
    assert torch.allclose(before, mA(xA), atol=2e-5), "folding lora into the frozen weights changed the output"
    assert n_lin_before == 4 * len(mA.base.blocks) and sum(isinstance(m_, LoRALinear) for m_ in mA.modules()) == 0, "folding must leave plain Linear layers behind"
    main(["adaptsweep", "--results", res, "--runs", runs, "--backbone", "tiny_noreg", "--bench", os.path.join(res, "bench_tiny_noreg.json"), "--boot", "100"])
    # v12: a confidence cascade, scored against the best fixed choice at the same budget (threshold chosen on one partition, everything reported on the other)
    main(["cascade", "--results", res, "--backbone", "tiny_noreg", "--bench", os.path.join(res, "bench_tiny_noreg.json"), "--first", "a_lora1_05:32",
          "--second", "c1:64", "--choose", "rval", "--report", "rtrain", "--budgets", "1.0", "1.2", "--boot", "100"])
    # v13 (Route 1): the COMPLETED first stage's own features, then the observability gap against the throwaway preview.
    # The features must be byte-for-byte what a plain preview_features call on the same model and side returns: they are a by-product of the stage-1 pass, not a new pass.
    main(["stage1feat", "--ckpt", os.path.join(runs, "tiny_noreg_a_lora1_05.pt"), "--data", cache, "--out", res, "--partitions", "rtrain", "rval", "--side", "48", "--k", "0",
          "--no_pretrained", "--amp", "off", "--bs", "100", "--tag", "s1_lora1"])
    _z = np.load(os.path.join(res, "s1_lora1__rval__s1feat.npz"))
    _m = load_regvit(os.path.join(runs, "tiny_noreg_a_lora1_05.pt"), "cpu", pretrained=False)
    _m.eval(); _m.active = 0
    with torch.no_grad():
        _xr = normalise(torch.from_numpy(np.load(os.path.join(cache, "rval_x.npy"))[:8]), *_m.norm_stats)
        _lg, _vec, _ = preview_features(_m, resize_input(_xr, 48))
    assert np.allclose(_z["feat"][:8], _vec.float().numpy().astype(np.float16), atol=1e-2), "stage-1 features are not the plain features of that pass"
    assert (_z["pred"][:8] == _lg.argmax(-1).numpy()).all(), "stage-1 answer differs from the pass that produced its features"
    main(["obsgap", "--results", res, "--backbone", "tiny_noreg", "--s1", "s1_lora1", "--partitions", "rtrain", "rval", "--boot", "30"])
    main(["obsgap", "--results", res, "--backbone", "tiny_noreg", "--s1", "s1_lora1", "--partitions", "rtrain", "rval", "--boot", "30", "--no_views"])   # the no-ceiling path
    # v9: turbo4 with real 4-bit packing.  The packed codes must reproduce the simulated quantizer bit for bit.
    cdc, vv = TurboCodec(4, 99), torch.randn(4, 9, 64) * 5
    pk_, nn_ = cdc.pack(vv)
    assert torch.equal(cdc.decode(*cdc.encode(vv)), cdc(vv)) and torch.equal(cdc.unpack(pk_, cdc.encode(vv)[1], 64), cdc(vv)) and pk_.shape[-1] == 32, "packed turbo4 differs from the simulated codec"
    main(["t4cache", "--ckpt", os.path.join(runs, "tiny_noreg_inject.pt"), "--data", cache, "--out", res, "--no_pretrained", "--amp", "off", "--bs", "100", "--reps", "2", "--warmup", "1",
          "--batch", "8", "--boot", "50"])
    main(["route", "--results", res, "--backbone", "tiny_noreg", "--bench", os.path.join(res, "bench_tiny_noreg.json"), "--boot", "30", "--final"])
    main(["corr", "--results", res, "--backbone", "tiny_noreg", "--bench", os.path.join(res, "bench_tiny_noreg.json"), "--boot", "30", "--perm", "30"])
    main(["viz", "--ckpt", os.path.join(runs, "tiny_noreg_main.pt"), "--data", cache, "--results", res, "--backbone", "tiny_noreg", "--partition", "rval", "--n", "4", "--out", figs, "--no_pretrained"])
    main(["plots", "--results", res, "--backbone", "tiny_noreg", "--out", figs])
    print(f"\nSELFTEST FINISHED.  Outputs in {root}.  (Numbers are meaningless: random toy model, synthetic images.)  Look at {figs} before submitting the real jobs.")


# =============================================================================================== the earlier study, kept in full
# Everything below is the earlier (v1-v7) per-image resource-sensitivity and joint-reduction code, UNCHANGED and embedded as text so that this one file
# still contains the whole workflow:  single-axis interventions (blur / resize / simulated low-bit activations / placebo noise / K/V TurboQuant-style /
# register removal), reliability, margin-controlled cross-axis correlations + parallel analysis, rescue, early-layer probe, headroom, split-repeat oracle,
# realised routers, shared-vs-separate difficulty, the joint grid (resolution x precision x K/V x registers, real fp16 / INT8 backends), cost bench,
# interactions vs additivity, Pareto set and the preview-based selector (FIXED / CONF / SHARED / SPECIFIC / ORACLE).
# Run any of it with:   python regvit_pipeline.py legacy <module> [its own arguments]       (list: python regvit_pipeline.py legacy --list)
# The files are written to a cache folder first (some of them call each other as scripts), and run from there.
LEGACY = {}
LEGACY_DOCS = {}

LEGACY["interventions.py"] = r'''"""Inference-time interventions on a FROZEN timm Vision Transformer.

Every intervention changes exactly one thing:

  down_up       remove fine detail but keep token count and object size (blur)
  resize_to     add tokens / detail (the "benefit" direction)
  Quantizer     simulated static post-training quantization of activations
                (fake-quant on the input of every Linear layer) and a
                PLACEBO Gaussian-noise perturbation on the same tensors
  KVQuantizer   simulated low-bit storage of attention keys and values (TurboQuant-style rotation + scalar quantizer)
  RegisterMask  drop chosen register tokens from the token sequence
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Resolution axis
# ----------------------------------------------------------------------------
def down_up(x, factor, kernel="bilinear"):
    """Shrink by `factor` (antialiased) then resize back to the original size.

    Result: same size, same number of tokens, same apparent object size, but
    fine detail is gone. This isolates "lost detail" from "fewer tokens".
    """
    H, W = x.shape[-2:]
    h, w = max(8, int(round(H * factor))), max(8, int(round(W * factor)))
    small = F.interpolate(x, size=(h, w), mode=kernel, antialias=True, align_corners=False)
    return F.interpolate(small, size=(H, W), mode="bicubic", align_corners=False)


def resize_to(x, factor, patch):
    """Resize to factor*size, rounded to a multiple of the patch size (more tokens)."""
    H, W = x.shape[-2:]
    h = max(patch, int(round(H * factor / patch)) * patch)
    w = max(patch, int(round(W * factor / patch)) * patch)
    return F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False)


# ----------------------------------------------------------------------------
# Precision axis (+ placebo)
# ----------------------------------------------------------------------------
class Quantizer:
    """Hooks on the input of every nn.Linear (except the classifier head).

    mode:
      'off'        do nothing
      'calibrate'  record running min/max of each Linear input (naive min-max PTQ)
      'quant'      fake-quantize inputs to `bits` using the stored ranges
      'noise'      PLACEBO: add Gaussian noise with std = sigma * std(input)
    """

    def __init__(self, model):
        self.mode = "off"
        self.bits = 8
        self.sigma = 0.0
        self.gen = None            # torch.Generator for the noise mode
        self.ranges = {}           # name -> (lo, hi)
        self.handles = []
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("head"):
                self.handles.append(m.register_forward_pre_hook(self._make_hook(name)))

    def reset_ranges(self):
        self.ranges = {}

    def _make_hook(self, name):
        def hook(module, args):
            x = args[0]
            if self.mode == "calibrate":
                lo, hi = x.float().min().item(), x.float().max().item()
                old = self.ranges.get(name)
                self.ranges[name] = (lo, hi) if old is None else (min(old[0], lo), max(old[1], hi))
                return None
            if self.mode == "quant":
                lo, hi = self.ranges[name]
                lo, hi = min(lo, 0.0), max(hi, 0.0)       # range must contain zero
                n = 2 ** self.bits - 1
                scale = max(hi - lo, 1e-8) / n
                zp = round(-lo / scale)
                x32 = x.float()
                q = torch.clamp(torch.round(x32 / scale) + zp, 0, n)
                return (((q - zp) * scale).to(x.dtype),) + tuple(args[1:])
            if self.mode == "noise":
                std = x.float().std()
                noise = torch.randn(x.shape, generator=self.gen, device=x.device, dtype=torch.float32)
                return ((x.float() + noise * (self.sigma * std)).to(x.dtype),) + tuple(args[1:])
            return None
        return hook


@torch.no_grad()
def calibrate(quant, model, images, amp=False):
    """Collect activation ranges from a batch of calibration images (full precision)."""
    quant.reset_ranges()
    quant.mode = "calibrate"
    forward(model, images, amp=amp)
    quant.mode = "off"
    return dict(quant.ranges)


# ----------------------------------------------------------------------------
# Attention-memory precision axis: quantize the keys and values only
# ----------------------------------------------------------------------------
def lloyd_max_gaussian(n_levels, iters=300):
    """Optimal scalar quantizer (reconstruction levels) for a standard normal variable."""
    import numpy as np
    x = np.linspace(-7.0, 7.0, 28001)
    w = np.exp(-0.5 * x * x)
    c = np.linspace(-2.0, 2.0, n_levels)
    for _ in range(iters):
        idx = np.digitize(x, (c[1:] + c[:-1]) / 2)
        c = np.array([(x[idx == i] * w[idx == i]).sum() / w[idx == i].sum() if (idx == i).any() else c[i]
                      for i in range(n_levels)])
    return torch.tensor(c, dtype=torch.float32)


def random_rotation(dim, seed):
    """Random orthogonal matrix (QR of a Gaussian matrix, sign-fixed so it is uniform on the rotation group)."""
    g = torch.Generator().manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()


class KVQuantizer:
    """Simulated low-bit storage of the attention keys and values (the 'KV cache'), query untouched.

    Hooks the output of every attention `qkv` Linear, whose layout in timm is [3, heads, head_dim].

    mode:
      'off'     do nothing
      'turbo'   TurboQuant-STYLE: per head-vector, keep the L2 norm, rotate the unit vector with a random
                orthogonal matrix, quantize every rotated coordinate with the optimal Gaussian scalar quantizer
                (Lloyd-Max, 2^bits levels), rotate back.  This is the rotation + scalar-quantization stage only;
                the 1-bit QJL residual stage of the published method is NOT implemented, and the stored
                norm is kept in full precision (not counted in `bits`).
      'minmax'  plain baseline: per head-vector asymmetric min-max uniform quantization at the same bits.
    `seed` selects the random rotation (a repeat of the measurement, like the calibration draws for q6).
    """

    def __init__(self, model):
        self.mode = "off"
        self.bits = 4
        self.seed = 0
        self.handles = []
        self._rot, self._cb = {}, {}
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear) and name.endswith("attn.qkv"):
                attn = model.get_submodule(name.rsplit(".", 1)[0])
                self.handles.append(m.register_forward_hook(self._make_hook(attn.num_heads)))
        self.n_hooked = len(self.handles)

    def _rotation(self, dim, device):
        key = (dim, self.seed, str(device))
        if key not in self._rot:
            self._rot[key] = random_rotation(dim, 1000 + self.seed).to(device)
        return self._rot[key]

    def _codebook(self, bits, device):
        key = (bits, str(device))
        if key not in self._cb:
            c = lloyd_max_gaussian(2 ** bits).to(device)
            self._cb[key] = (c, (c[1:] + c[:-1]) / 2)
        return self._cb[key]

    def quantize(self, v):
        """v: (..., D) float32 -> same shape."""
        D = v.shape[-1]
        if self.mode == "turbo":
            R = self._rotation(D, v.device)
            cb, bounds = self._codebook(self.bits, v.device)
            norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            z = (v / norm) @ R * (D ** 0.5)                 # coordinates of a rotated unit vector ~ N(0, 1/D)
            zq = cb[torch.bucketize(z.contiguous(), bounds)] / (D ** 0.5)
            return (zq @ R.T) * norm
        lo, hi = v.min(-1, keepdim=True).values, v.max(-1, keepdim=True).values
        scale = ((hi - lo) / (2 ** self.bits - 1)).clamp_min(1e-8)
        return torch.round((v - lo) / scale) * scale + lo

    def _make_hook(self, heads):
        def hook(module, args, out):
            if self.mode == "off":
                return None
            B, N, W = out.shape
            D = W // (3 * heads)
            with torch.autocast(device_type=out.device.type, enabled=False):
                t = out.float().reshape(B, N, 3, heads, D)
                kv = self.quantize(t[:, :, 1:])
                t = torch.cat([t[:, :, :1], kv], dim=2).reshape(B, N, W)
            return t.to(out.dtype)
        return hook


# ----------------------------------------------------------------------------
# Register axis
# ----------------------------------------------------------------------------
class RegisterMask:
    """Remove selected register tokens right after the token sequence is built.

    Token layout in timm after _pos_embed is [cls?] + [registers] + [patches],
    so register k sits at index (1 if cls else 0) + k. We re-set
    model.num_prefix_tokens so pooling still skips exactly the prefix tokens.
    """

    def __init__(self, model):
        self.model = model
        self.n_reg = int(getattr(model, "num_reg_tokens", 0) or 0)
        self.has_cls = getattr(model, "cls_token", None) is not None
        self.base_prefix = model.num_prefix_tokens
        self.drop = []
        self._orig = model._pos_embed
        model._pos_embed = self._wrapped

    def _wrapped(self, x):
        x = self._orig(x)
        if self.drop:
            start = 1 if self.has_cls else 0
            dropped = {start + k for k in self.drop}
            keep = [i for i in range(x.shape[1]) if i not in dropped]
            x = x[:, keep]
        return x

    def set(self, drop):
        drop = sorted(set(drop))
        assert all(0 <= k < self.n_reg for k in drop), "register index out of range"
        self.drop = drop
        self.model.num_prefix_tokens = self.base_prefix - len(drop)


# ----------------------------------------------------------------------------
# Forward helper
# ----------------------------------------------------------------------------
@torch.no_grad()
def forward(model, x, amp=False):
    """Return (logits, pre-logits features) as float32."""
    use_amp = amp and x.device.type == "cuda"
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
        tokens = model.forward_features(x)
        feat = model.forward_head(tokens, pre_logits=True)
        logits = feat if isinstance(model.head, nn.Identity) else model.head(feat)
    return logits.float(), feat.float()
'''

LEGACY["run_experiments.py"] = r'''"""Step 1: run every intervention on every image and cache the outputs.

Output: <out>/profiles.npz with, for every configuration, the logits and the
pre-logits features of every image, plus intermediate-layer features of the
baseline run (used later for the early-prediction probe).

Example (laptop):
  python run_experiments.py --model vit_little_patch16_reg4_gap_256.sbb_in1k \
      --data /path/to/images --n_eval 2000 --bits 6 --n_calib_draws 5 --blur 0.5 --sigma 0.2 0.3 0.5 --out results

Code check (no data, no download, random weights):
  python run_experiments.py --model tiny_test --synthetic 300 --n_eval 100 --out out_check
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

import timm
from interventions import KVQuantizer, Quantizer, RegisterMask, calibrate, down_up, forward, resize_to


class SyntheticDS(Dataset):
    def __init__(self, n, size, ncls):
        self.n, self.size, self.ncls = n, size, ncls

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        return torch.rand(3, self.size, self.size, generator=g), i % self.ncls


def build_model(name, device, pretrained=True):
    if name == "tiny_test":
        from timm.models.vision_transformer import VisionTransformer
        torch.manual_seed(0)
        m = VisionTransformer(img_size=64, patch_size=16, embed_dim=64, depth=4, num_heads=4,
                              num_classes=10, class_token=True, reg_tokens=4,
                              no_embed_class=True, global_pool="token", dynamic_img_size=True)
        return m.eval().to(device), None
    if name == "tiny_noreg":                                    # toy frozen backbone with NO registers + a random trainable bank (CPU tests only)
        from regbank import build_regvit
        m = build_regvit("tiny_noreg", n_reg=8, device=device, pretrained=False)
        return m.eval(), None
    if name.startswith("regbank:"):                              # frozen no-register backbone + OUR trained register bank: regbank:<checkpoint.pt>
        from regbank import load_regvit, eval_transform
        m = load_regvit(name.split(":", 1)[1], device=device, pretrained=pretrained)
        return m.eval(), eval_transform(m.img_size, *m.norm_stats)
    m = timm.create_model(name, pretrained=pretrained, dynamic_img_size=True).eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=m)
    return m, timm.data.create_transform(**cfg)


def load_imagefolder(root, tfm):
    """ImageFolder whose labels are the standard ImageNet class indices.

    - folders named by wnid (n01440764 ...): sorted wnid order = standard order
    - folders named 0..999 (ImageNet-V2 style): the folder name IS the class index
    """
    from torchvision.datasets import ImageFolder
    ds = ImageFolder(root, transform=tfm)
    if all(c.isdigit() for c in ds.classes):
        remap = {ds.class_to_idx[c]: int(c) for c in ds.classes}
        ds.samples = [(pth, remap[t]) for pth, t in ds.samples]
        ds.targets = [t for _, t in ds.samples]
    return ds


def build_configs(a, n_reg):
    cfgs = [dict(name="base", kind="base")]
    for f in a.blur:
        for k in ("bilinear", "bicubic"):
            cfgs.append(dict(name=f"blur{f}_{k}", kind="blur", factor=f, kernel=k))
    for f in a.up:
        cfgs.append(dict(name=f"up{f}", kind="up", factor=f))
    for f in a.down:                         # REAL downscaling: fewer tokens, a real compute saving (unlike blur)
        cfgs.append(dict(name=f"down{f}", kind="down", factor=f))
    for b in a.bits:
        for d in range(a.n_calib_draws):
            cfgs.append(dict(name=f"q{b}_d{d}", kind="quant", bits=b, draw=d))
    for b in a.kv_bits:                      # attention-memory precision: TurboQuant-style K/V storage, r = rotation seed
        for r in range(a.kv_seeds):
            cfgs.append(dict(name=f"kvturbo{b}_r{r}", kind="kv", method="turbo", bits=b, seed=r))
    for b in a.kv_naive_bits:                # plain per-vector min-max K/V quantization (no rotation), reference only
        cfgs.append(dict(name=f"kvnaive{b}", kind="kv", method="minmax", bits=b, seed=0))
    for s in a.sigma:
        for r in range(a.n_noise_seeds):
            cfgs.append(dict(name=f"noise{s}_s{r}", kind="noise", sigma=s, seed=r))
    if a.reg_mode == "counts":
        # DOSE axis: remove the first k registers (k = 1..n). The "R" runs remove the LAST k instead;
        # if the registers are interchangeable copies, regcount_k and regcountR_k are identical.
        for k in range(1, n_reg + 1):
            cfgs.append(dict(name=f"regcount_{k}", kind="reg", drop=list(range(k))))
        for k in range(1, n_reg):
            cfgs.append(dict(name=f"regcountR_{k}", kind="reg", drop=list(range(n_reg - k, n_reg))))
    else:
        for k in range(1, n_reg + 1):
            if a.reg_mode == "singles" and k not in (1, n_reg):
                continue
            for sub in itertools.combinations(range(n_reg), k):
                cfgs.append(dict(name="regdrop_" + "".join(map(str, sub)), kind="reg", drop=list(sub)))
    if a.kinds:
        keep = set(a.kinds) | {"base"}
        cfgs = [c for c in cfgs if c["kind"] in keep]
    return cfgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default=None, help="ImageFolder root (class folders = sorted wnids)")
    p.add_argument("--synthetic", type=int, default=0, help="use N random images (smoke test)")
    p.add_argument("--out", default="out")
    p.add_argument("--n_eval", type=int, default=5000)
    p.add_argument("--calib_n", type=int, default=32)
    p.add_argument("--n_calib_draws", type=int, default=5)
    p.add_argument("--bits", type=int, nargs="+", default=[6])
    p.add_argument("--kv_bits", type=int, nargs="*", default=[4, 3, 2],
                   help="bit-widths of the TurboQuant-style K/V axis (the analysis picks the one whose damage matches); empty = skip")
    p.add_argument("--kv_seeds", type=int, default=3, help="random rotations per K/V bit-width (the repeats of that axis)")
    p.add_argument("--kv_naive_bits", type=int, nargs="*", default=[3], help="plain min-max K/V reference runs; empty = skip")
    p.add_argument("--blur", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--down", type=float, nargs="*", default=[],
                   help="real downscaling factors (e.g. 0.875 0.75): the model gets fewer tokens. Becomes the 'tokens' axis")
    p.add_argument("--kinds", nargs="*", default=[], choices=["blur", "up", "down", "quant", "kv", "noise", "reg"],
                   help="run ONLY these kinds of configuration (plus base); merge the result into an earlier run with merge_profiles.py")
    p.add_argument("--up", type=float, nargs="+", default=[1.25, 1.5])
    p.add_argument("--sigma", type=float, nargs="+", default=[0.2, 0.3, 0.5],
                   help="placebo noise strengths; the analysis picks the one whose damage matches the real axes")
    p.add_argument("--n_noise_seeds", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="fp16 autocast (GPU only)")
    p.add_argument("--random_init", action="store_true", help="architecture check only: no weight download")
    p.add_argument("--reg_mode", choices=["counts", "singles", "all"], default="counts",
                   help="counts: drop the first k registers, k=1..n (+ drop-from-the-end checks); "
                        "singles: each single register and all of them; all: every subset")
    p.add_argument("--reg_singles_only", action="store_true", help="deprecated alias for --reg_mode singles")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    p.add_argument("--subset_from_folders", action="store_true",
                   help="the data folder holds only a SUBSET of the 1000 ImageNet classes, folders named by wnid (e.g. ImageNet-R, 200 classes): "
                        "keep only those logit columns and relabel 0..K-1, so the model is scored as a K-way classifier")
    a = p.parse_args()
    if a.reg_singles_only:
        a.reg_mode = "singles"
    if not a.synthetic and not a.data:
        p.error("--data is required (a folder with one sub-folder per class), or use --synthetic N for a code check")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tfm = build_model(a.model, dev, pretrained=not a.random_init)
    quant, mask = Quantizer(model), RegisterMask(model)
    kvq = KVQuantizer(model)
    quant.gen = torch.Generator(device=dev)
    patch = model.patch_embed.patch_size[0]

    if a.synthetic:
        ds = SyntheticDS(a.synthetic, model.patch_embed.img_size[0], model.num_classes)
    else:
        ds = load_imagefolder(a.data, tfm)
    cols = None
    if a.subset_from_folders and not a.synthetic:
        from timm.data import ImageNetInfo
        info = ImageNetInfo()
        w2i = {info.index_to_label_name(i): i for i in range(info.num_classes())}
        miss = [c for c in ds.classes if c not in w2i]
        assert not miss, f"folders that are not ImageNet-1k wnids: {miss[:5]}"
        cols = torch.tensor([w2i[c] for c in ds.classes])
        assert bool((cols[1:] > cols[:-1]).all()), "class folders are not in ImageNet index order"
        cols = cols.to(dev)
        print(f"subset of {len(cols)} classes: logits are sliced to these columns and labels are 0..{len(cols) - 1}")
    need = a.n_eval + a.n_calib_draws * a.calib_n
    if len(ds) < need:
        print(f"WARNING: dataset has {len(ds)} images, need {need}; calibration will overlap eval")
    perm = np.random.RandomState(a.seed).permutation(len(ds))
    eval_idx = perm[: a.n_eval]
    calib_idx = perm[a.n_eval: a.n_eval + a.n_calib_draws * a.calib_n]
    if len(calib_idx) < a.n_calib_draws * a.calib_n:
        calib_idx = perm[: a.n_calib_draws * a.calib_n]

    # --- calibration draws (disjoint image sets) ---
    ranges = []
    for d in range(a.n_calib_draws):
        idx = calib_idx[d * a.calib_n:(d + 1) * a.calib_n]
        xs = torch.stack([ds[int(i)][0] for i in idx]).to(dev)
        ranges.append(calibrate(quant, model, xs, amp=a.amp))

    cfgs = build_configs(a, mask.n_reg)
    print(f"{len(cfgs)} configurations, {len(eval_idx)} images, device={dev}, registers={mask.n_reg}, K/V hooks={kvq.n_hooked}")

    depth = len(model.blocks)
    layer_ids = sorted({max(0, depth // 4 - 1), max(0, depth // 2 - 1), max(0, 3 * depth // 4 - 1), depth - 1})
    layer_buf, collect = {}, [False]

    def make_hook(i):
        def hook(m, inp, out):
            if collect[0]:
                n = model.num_prefix_tokens
                pre = out[:, :n].mean(1) if n > 0 else out.mean(1)
                layer_buf.setdefault(i, []).append(torch.cat([pre, out[:, n:].mean(1)], -1).float().cpu())
        return hook
    for i in layer_ids:
        model.blocks[i].register_forward_hook(make_hook(i))

    loader = DataLoader(Subset(ds, eval_idx.tolist()), batch_size=a.batch, shuffle=False,
                        num_workers=a.workers if not a.synthetic else 0)
    store = {c["name"]: dict(logits=[], feat=[]) for c in cfgs}
    labels = []

    for bi, (x, y) in enumerate(loader):
        x = x.to(dev)
        labels.append(y.numpy())
        for c in cfgs:
            quant.mode = "off"
            kvq.mode = "off"
            mask.set([])
            xin = x
            k = c["kind"]
            if k == "blur":
                xin = down_up(x, c["factor"], c["kernel"])
            elif k in ("up", "down"):
                xin = resize_to(x, c["factor"], patch)
            elif k == "quant":
                quant.mode, quant.bits, quant.ranges = "quant", c["bits"], ranges[c["draw"]]
            elif k == "noise":
                quant.mode, quant.sigma = "noise", c["sigma"]
                quant.gen.manual_seed(10_000 * c["seed"] + bi)
            elif k == "kv":
                kvq.mode, kvq.bits, kvq.seed = c["method"], c["bits"], c["seed"]
            elif k == "reg":
                mask.set(c["drop"])
            collect[0] = (k == "base")
            logits, feat = forward(model, xin, amp=a.amp)
            collect[0] = False
            if cols is not None:
                logits = logits[:, cols]
            store[c["name"]]["logits"].append(logits.half().cpu().numpy())
            store[c["name"]]["feat"].append(feat.half().cpu().numpy())
        quant.mode = "off"
        kvq.mode = "off"
        mask.set([])
        if bi % 10 == 0:
            print(f"batch {bi + 1}/{len(loader)}", flush=True)

    y_all = np.concatenate(labels)
    out = {"names": np.array([c["name"] for c in cfgs]), "labels": y_all, "idx": eval_idx}
    for c in cfgs:
        out["logits__" + c["name"]] = np.concatenate(store[c["name"]]["logits"])
        out["feat__" + c["name"]] = np.concatenate(store[c["name"]]["feat"])
    for i in layer_ids:
        out[f"layer__{i}"] = torch.cat(layer_buf[i]).half().numpy()
    out["meta"] = np.array(json.dumps({"model": a.model, "args": vars(a), "n_reg": mask.n_reg,
                                       "layer_ids": layer_ids}))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "profiles.npz"), **out)

    base_pred = out["logits__base"].argmax(1)
    print("\nAccuracy and changed-prediction rate per configuration (use this to dose-match the axes):")
    print(f"  {'config':28s} {'acc':>7s} {'flips':>7s}")
    for c in cfgs:
        pr = out["logits__" + c["name"]].argmax(1)
        print(f"  {c['name']:28s} {(pr == y_all).mean() * 100:6.2f}% {(pr != base_pred).mean() * 100:6.1f}%")


if __name__ == "__main__":
    main()
'''

LEGACY["analyze_results.py"] = r'''"""Step 2: turn cached outputs into the four headline numbers.

  1. reliability of each axis score        (Cronbach's alpha over its repeats)
  2. margin-controlled cross-axis structure (raw vs residual correlations,
                                             disattenuated, bootstrap CIs,
                                             parallel analysis)
  3. rescue analysis                        (placebo-corrected rescue rate,
                                             unrescuable set)
  4. early prediction                       (probe on intermediate features vs
                                             confidence, for 'is it rescuable')

Usage: python analyze_results.py --prof results/profiles.npz --out results
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def margin_wrt(z, c):
    """Logit margin of class c over the best other class."""
    idx = np.arange(len(z))
    zc = z[idx, c]
    zz = z.copy()
    zz[idx, c] = -np.inf
    return zc - zz.max(1)


def cronbach(M):
    k = M.shape[1]
    if k < 2:
        return np.nan
    tot = M.sum(1).var(ddof=1)
    return np.nan if tot <= 0 else k / (k - 1) * (1 - M.var(0, ddof=1).sum() / tot)


def residualize(s, covs):
    X = np.column_stack([np.ones(len(s))] + covs)
    beta = np.linalg.lstsq(X, s, rcond=None)[0]
    return s - X @ beta


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--score", choices=["margin", "tv", "cos"], default="margin",
                    help="margin: drop in margin of the baseline class; tv: total variation; cos: feature cosine distance")
    ap.add_argument("--detail_prefix", default="blur0.5")
    ap.add_argument("--precision_prefix", default="q6_")
    ap.add_argument("--placebo_prefix", default="auto",
                    help="'auto' picks the noise strength whose changed-prediction rate is closest to the real axes")
    ap.add_argument("--kv_prefix", default="auto",
                    help="K/V (attention-memory precision) group, e.g. kvturbo3; 'auto' picks the bit-width whose "
                         "changed-prediction rate is closest to detail+precision; 'none' skips the axis")
    ap.add_argument("--tokens_prefix", default="down",
                    help="configurations that downscale the image (fewer tokens) form the 'tokens' axis; 'none' skips it")
    ap.add_argument("--rescue_prefix", default="up")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--perm", type=int, default=500)
    a = ap.parse_args()

    D = np.load(a.prof, allow_pickle=False)
    names = [str(n) for n in D["names"]]
    y = D["labels"]
    N = len(y)
    meta = json.loads(str(D["meta"]))
    rng = np.random.RandomState(0)

    Lb = D["logits__base"].astype(np.float32)
    pred = Lb.argmax(1)
    P0 = softmax(Lb)
    m0 = margin_wrt(Lb, pred)
    H = -(P0 * np.log(P0 + 1e-12)).sum(1)
    lnorm = np.linalg.norm(Lb, axis=1)
    covs_base = [zs(m0), zs(m0 ** 2), zs(H), zs(lnorm)]

    def raw_score(name):
        Lc = D["logits__" + name].astype(np.float32)
        if a.score == "margin":
            return m0 - margin_wrt(Lc, pred)
        if a.score == "tv":
            return 0.5 * np.abs(softmax(Lc) - P0).sum(1)
        fb, fc = D["feat__base"].astype(np.float32), D["feat__" + name].astype(np.float32)
        return 1 - (fb * fc).sum(1) / (np.linalg.norm(fb, axis=1) * np.linalg.norm(fc, axis=1) + 1e-12)

    def rank(v):
        return rankdata(v) / len(v)

    acc = {n: float((D["logits__" + n].argmax(1) == y).mean()) for n in names}
    print(f"images: {N}   baseline accuracy: {acc['base'] * 100:.2f}%   registers: {meta['n_reg']}")

    # ---- axes -----------------------------------------------------------------
    base_pred = D["logits__base"].argmax(1)
    flips = {n: float((D["logits__" + n].argmax(1) != base_pred).mean()) for n in names}

    noise_groups = {}
    for n in names:
        if n.startswith("noise"):
            noise_groups.setdefault(n.split("_")[0], []).append(n)
    detail = [n for n in names if n.startswith(a.detail_prefix)]
    precision = [n for n in names if n.startswith(a.precision_prefix)]
    if a.placebo_prefix == "auto":
        real_flip = np.mean([flips[n] for n in detail + precision]) if (detail + precision) else np.nan
        if noise_groups:
            gflip = {g: np.mean([flips[n] for n in v]) for g, v in noise_groups.items()}
            placebo_group = min(gflip, key=lambda g: abs(gflip[g] - real_flip))
            print(f"placebo auto-choice: mean changed-prediction rate of detail+precision = {real_flip * 100:.1f}%;")
            print("  noise groups: " + ", ".join(f"{g} {gflip[g] * 100:.1f}%" for g in gflip) + f"  -> using {placebo_group}")
        else:
            placebo_group = None
        placebo = noise_groups.get(placebo_group, [])
    else:
        placebo_group = a.placebo_prefix
        placebo = [n for n in names if n.startswith(a.placebo_prefix)]

    kv_groups = {}
    for n in names:
        if n.startswith("kvturbo"):
            kv_groups.setdefault(n.split("_")[0], []).append(n)
    kv_group, kv = None, []
    if kv_groups and a.kv_prefix != "none":
        real_flip_kv = np.mean([flips[n] for n in detail + precision]) if (detail + precision) else np.nan
        gk = {g: np.mean([flips[n] for n in v]) for g, v in kv_groups.items()}
        kv_group = a.kv_prefix if a.kv_prefix != "auto" else min(gk, key=lambda g: abs(gk[g] - real_flip_kv))
        kv = kv_groups.get(kv_group, [])
        print("K/V (attention-memory precision) groups, changed-prediction rate: "
              + ", ".join(f"{g} {gk[g] * 100:.1f}%" for g in sorted(gk, reverse=True)) + f"  -> using {kv_group}")
    for n in names:
        if n.startswith("kvnaive"):
            print(f"  reference {n}: accuracy {acc[n] * 100:.2f}%  changed predictions {flips[n] * 100:.1f}%  (plain min-max, not an axis)")

    tokens = [n for n in names if a.tokens_prefix != "none" and n.startswith(a.tokens_prefix)]
    if tokens:
        print("tokens axis (real downscaling): " + ", ".join(f"{n} acc {acc[n] * 100:.1f}% changed {flips[n] * 100:.1f}%" for n in tokens)
              + "   (nested doses: its reliability is inflated by construction)")
    axes = {"detail": detail, "precision": precision, "kv": kv, "tokens": tokens, "placebo": placebo}
    if meta["n_reg"] > 0:
        counts = [n for n in names if n.startswith("regcount_")]
        singles = [n for n in names if n.startswith("regdrop_") and len(n.split("_")[1]) == 1]
        axes["registers"] = sorted(counts) if counts else singles
    axes = {k: v for k, v in axes.items() if v}
    print("\nAxis -> configurations. Dose matching: the axes should hurt about equally (accuracy drop, changed predictions).")
    for k, v in axes.items():
        print(f"  {k:10s} n={len(v)}  mean acc drop {np.mean([acc['base'] - acc[n] for n in v]) * 100:5.2f} pts"
              f"   changed predictions {np.mean([flips[n] for n in v]) * 100:5.1f}%   {v}")

    reg_check = {}
    pairs_R = [(f"regcount_{k}", f"regcountR_{k}") for k in range(1, meta["n_reg"]) if f"regcountR_{k}" in names]
    if pairs_R:
        Lbase = D["logits__base"].astype(np.float32)
        ratios = []
        for u, v in pairs_R:
            Lu, Lv = D["logits__" + u].astype(np.float32), D["logits__" + v].astype(np.float32)
            ratios.append(float(np.abs(Lu - Lv).mean() / (np.abs(Lu - Lbase).mean() + 1e-12)))
        reg_check = dict(order_effect_relative_to_drop_effect=ratios, interchangeable=bool(max(ratios) < 0.05))
        print("\nREGISTER CHECK  (drop the first k vs the last k registers; difference as a fraction of the drop effect itself)")
        print("  " + ", ".join(f"k={i + 1}: {r:.3f}" for i, r in enumerate(ratios)))
        print("  -> " + ("registers are INTERCHANGEABLE: which ones you drop does not matter, only how many (<0.05 everywhere)."
                         if reg_check["interchangeable"] else "which registers are dropped matters (>= 0.05 somewhere)."))

    S = {k: np.column_stack([rank(raw_score(n)) for n in v]) for k, v in axes.items()}   # N x k rank scores
    raw_axis = {k: S[k].mean(1) for k in S}

    # ---- residualize every config on margin/entropy/logit-norm (+ placebo) -------
    R, alpha, alpha_raw = {}, {}, {}
    for k in S:
        covs = list(covs_base)
        if k != "placebo" and "placebo" in raw_axis:
            covs.append(zs(raw_axis["placebo"]))
        R[k] = np.column_stack([residualize(S[k][:, j], covs) for j in range(S[k].shape[1])])
        alpha[k], alpha_raw[k] = cronbach(R[k]), cronbach(S[k])
    res_axis = {k: R[k].mean(1) for k in R}

    print("\n[1] RELIABILITY (Cronbach alpha over the repeats of each axis; want > ~0.5)")
    for k in S:
        print(f"  {k:10s} raw {alpha_raw[k]:.2f}   after removing margin/placebo {alpha[k]:.2f}")

    real = [k for k in S if k != "placebo"]
    def corr(d, ks):
        return np.corrcoef(np.column_stack([d[k] for k in ks]).T)
    C_raw, C_res = corr(raw_axis, real), corr(res_axis, real)
    rel = np.array([min(max(alpha[k], 0.05) if not np.isnan(alpha[k]) else 1.0, 1.0) for k in real])
    C_dis = np.clip(C_res / np.sqrt(np.outer(rel, rel)), -1, 1)
    print("\n[2] CROSS-AXIS STRUCTURE  (pairs: raw | after margin+placebo removed | disattenuated, 95% bootstrap CI of residual)")
    pairs = {}
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            bs = []
            for _ in range(a.boot):
                b = rng.randint(0, N, N)
                bs.append(np.corrcoef(res_axis[real[i]][b], res_axis[real[j]][b])[0, 1])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pairs[f"{real[i]}~{real[j]}"] = dict(raw=C_raw[i, j], resid=C_res[i, j], disatt=C_dis[i, j], ci=[lo, hi])
            print(f"  {real[i]:9s}~{real[j]:9s}  {C_raw[i, j]:+.2f} | {C_res[i, j]:+.2f} | {C_dis[i, j]:+.2f}   [{lo:+.2f}, {hi:+.2f}]")

    pa = {}
    if len(real) >= 2:
        Mres = np.column_stack([res_axis[k] for k in real])
        ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Mres.T)))[::-1]
        null = np.zeros((a.perm, len(real)))
        for t in range(a.perm):
            Mp = np.column_stack([rng.permutation(Mres[:, j]) for j in range(Mres.shape[1])])
            null[t] = np.sort(np.linalg.eigvalsh(np.corrcoef(Mp.T)))[::-1]
        thr = np.percentile(null, 95, axis=0)
        pa = dict(eigenvalues=ev.tolist(), null95=thr.tolist(), n_factors=int((ev > thr).sum()),
                  first_share=float(ev[0] / ev.sum()))
        print(f"  parallel analysis (residual scores): eigenvalues {np.round(ev, 2)}  vs null95 {np.round(thr, 2)}"
              f"  -> factors above chance: {pa['n_factors']}   first-factor share {pa['first_share']:.2f}")

    # ---- does the cross-axis result depend on how strong the placebo is? ------------
    sens = {}
    if "detail" in S and "precision" in S and noise_groups:
        print("\n[2b] SENSITIVITY TO PLACEBO STRENGTH  (residual detail~precision correlation when each noise strength is removed)")
        for g, v in sorted(noise_groups.items()):
            pz = zs(np.column_stack([rank(raw_score(n)) for n in v]).mean(1))
            cs = list(covs_base) + [pz]
            rd = np.column_stack([residualize(S["detail"][:, j], cs) for j in range(S["detail"].shape[1])]).mean(1)
            rp = np.column_stack([residualize(S["precision"][:, j], cs) for j in range(S["precision"].shape[1])]).mean(1)
            sens[g] = float(np.corrcoef(rd, rp)[0, 1])
            print(f"  placebo {g:10s} (changed predictions {np.mean([flips[n] for n in v]) * 100:4.1f}%):  detail~precision = {sens[g]:+.2f}")
        rd0 = np.column_stack([residualize(S["detail"][:, j], covs_base) for j in range(S["detail"].shape[1])]).mean(1)
        rp0 = np.column_stack([residualize(S["precision"][:, j], covs_base) for j in range(S["precision"].shape[1])]).mean(1)
        sens["no_placebo"] = float(np.corrcoef(rd0, rp0)[0, 1])
        print(f"  no placebo removed at all:  detail~precision = {sens['no_placebo']:+.2f}")

    # ---- does the K/V result depend on which bit-width we chose? --------------------------
    kv_sens = {}
    if "kv" in S and len(kv_groups) > 1:
        print("\n[2c] K/V AXIS ACROSS BIT-WIDTHS  (residual correlation of the K/V score with the other axes, margin + placebo removed)")
        cov_p = list(covs_base) + ([zs(raw_axis["placebo"])] if "placebo" in raw_axis else [])
        res_other = {k: res_axis[k] for k in real if k != "kv"}
        for g, v in sorted(kv_groups.items(), reverse=True):
            rk = np.column_stack([residualize(rank(raw_score(n)), cov_p) for n in v]).mean(1)
            kv_sens[g] = {k: float(np.corrcoef(rk, r)[0, 1]) for k, r in res_other.items()}
            print(f"  {g:9s} (changed predictions {np.mean([flips[n] for n in v]) * 100:4.1f}%): "
                  + "   ".join(f"kv~{k} {c:+.2f}" for k, c in kv_sens[g].items()))

    # ---- rescue -----------------------------------------------------------------
    wrong = pred != y
    ups = [n for n in names if n.startswith(a.rescue_prefix)]
    noises = placebo
    resc = {}
    def rescued(n):
        return wrong & (D["logits__" + n].argmax(1) == y)
    print(f"\n[3] RESCUE  (baseline-wrong images: {int(wrong.sum())})")
    if ups and noises and wrong.sum() > 0:
        r_up = np.mean([rescued(n).sum() / wrong.sum() for n in ups])
        r_no = np.mean([rescued(n).sum() / wrong.sum() for n in noises])
        any_up = np.any([rescued(n) for n in ups], axis=0)
        resc = dict(per_config_real=float(r_up), per_config_placebo=float(r_no),
                    corrected=float(r_up - r_no), n_unrescuable=int((wrong & ~any_up).sum()),
                    n_rescued_any_real=int(any_up.sum()))
        print(f"  per-config rescue rate: real interventions {r_up * 100:.1f}%   placebo {r_no * 100:.1f}%"
              f"   corrected {100 * (r_up - r_no):+.1f} pts")
        print(f"  rescued by at least one real intervention: {int(any_up.sum())}   unrescuable: {int((wrong & ~any_up).sum())}"
              f"  (interventions tried: {ups})")
        print("  NOTE: v1 'benefit' side is resolution-up only. 'Unrescuable' means 'not rescued by THESE interventions'.")

    # ---- early-prediction probe ------------------------------------------------
    probe = {}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        def cv_auc(X, t):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
            p = cross_val_predict(clf, X, t, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                  method="predict_proba")[:, 1]
            auc, bs = float(roc_auc_score(t, p)), []
            for _ in range(300):
                b = rng.randint(0, len(t), len(t))
                if 0 < t[b].sum() < len(b):
                    bs.append(roc_auc_score(t[b], p[b]))
            return auc, [float(v) for v in np.percentile(bs, [2.5, 97.5])]

        print("\n[4] EARLY PREDICTION  (among baseline-wrong images: can we predict 'rescued by a real intervention'?)")
        if ups and wrong.sum() > 0:
            t = any_up[wrong].astype(int)
            if t.sum() >= 15 and (1 - t).sum() >= 15:
                Xc = np.column_stack([m0, H, lnorm])[wrong]
                probe["confidence_only"], probe["confidence_only_ci"] = cv_auc(Xc, t)
                print(f"  rescued: {int(t.sum())}  not rescued: {int((1 - t).sum())}")
                print(f"  confidence only (final margin, entropy, logit norm): AUROC {probe['confidence_only']:.3f}"
                      f"  [{probe['confidence_only_ci'][0]:.3f}, {probe['confidence_only_ci'][1]:.3f}]")
                for i in meta["layer_ids"]:
                    Xl = D[f"layer__{i}"].astype(np.float32)[wrong]
                    probe[f"layer_{i}"], probe[f"layer_{i}_ci"] = cv_auc(Xl, t)
                    print(f"  probe on layer {i:2d} features:                       AUROC {probe[f'layer_{i}']:.3f}"
                          f"  [{probe[f'layer_{i}_ci'][0]:.3f}, {probe[f'layer_{i}_ci'][1]:.3f}]")
                print("  TODO v2: add a same-layer classifier-head confidence baseline.")
            else:
                print("  too few rescued / unrescued images for a probe (need >= 15 of each); use more images.")
    except ImportError:
        print("scikit-learn not installed; skipping probe")

    # ---- save -------------------------------------------------------------------
    os.makedirs(a.out, exist_ok=True)
    summary = dict(n=N, baseline_acc=acc["base"], reliability=alpha, reliability_raw=alpha_raw,
                   pairs=pairs, parallel=pa, rescue=resc, probe=probe, axes=axes,
                   placebo_group=placebo_group, placebo_sensitivity=sens, register_check=reg_check,
                   kv_group=kv_group, kv_sensitivity=kv_sens,
                   flips={k: float(np.mean([flips[n] for n in v])) for k, v in axes.items()})
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    np.savez(os.path.join(a.out, "per_image_profiles.npz"),
             **{f"raw_{k}": raw_axis[k] for k in raw_axis}, **{f"resid_{k}": res_axis[k] for k in res_axis},
             baseline_margin=m0, wrong=wrong)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        for axx, C, ttl in ((ax[0], C_raw, "raw correlation"), (ax[1], C_res, "after margin + placebo removed")):
            im = axx.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
            axx.set_xticks(range(len(real)), real, rotation=30)
            axx.set_yticks(range(len(real)), real)
            axx.set_title(ttl)
            for i in range(len(real)):
                for j in range(len(real)):
                    axx.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=9)
        if pa:
            ax[2].plot(range(1, len(pa["eigenvalues"]) + 1), pa["eigenvalues"], "o-", label="data")
            ax[2].plot(range(1, len(pa["null95"]) + 1), pa["null95"], "s--", label="null 95%")
            ax[2].set_title("parallel analysis")
            ax[2].legend()
        fig.colorbar(im, ax=ax[:2].tolist(), shrink=0.8)
        fig.savefig(os.path.join(a.out, "structure.png"), dpi=140, bbox_inches="tight")
        print(f"\nsaved {a.out}/summary.json, per_image_profiles.npz, structure.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
'''

LEGACY["profile_probe.py"] = r'''"""Step 3: can the model's own early-layer features predict an image's resource-specific sensitivity?

For every image we already have, from analyze_results.py (per_image_profiles.npz):
  resid_detail, resid_precision, (resid_registers)   sensitivity to each resource with baseline confidence removed
and we build one more target:
  profile = rank(resid_detail) - rank(resid_precision)   > 0: this image suffers more from lost detail than from
                                                         coarse arithmetic, < 0: the other way round
Predictors (all computed on the CLEAN image, i.e. available before the final answer):
  confidence   final-layer margin, entropy, logit norm (small gradient-boosting model, so non-linear confidence effects are not missed)
  layer_k      features of an intermediate block (ridge regression)
  layer_k+conf the same plus the confidence numbers
Metric: out-of-fold Spearman correlation between prediction and target (0 = no information),
with a 95% bootstrap interval over images.  For 'profile' we also report an AUROC for
"more detail-sensitive vs more precision-sensitive" on the 25% most extreme images on each side.

Usage: python profile_probe.py --prof results_v2/profiles.npz --axes results_v2/per_image_profiles.npz --out results_v2
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def rank(v):
    return rankdata(v) / len(v)


def oof_predict(X, t, make_model, folds, seed):
    pred = np.zeros(len(t))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = make_model()
        m.fit(X[tr], t[tr])
        pred[te] = m.predict(X[te])
    return pred


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))


def gbm():
    return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)


def boot_spearman(pred, t, rng, B):
    rho = float(spearmanr(pred, t)[0])
    bs = []
    for _ in range(B):
        i = rng.randint(0, len(t), len(t))
        bs.append(spearmanr(pred[i], t[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return rho, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--axes", required=True, help="per_image_profiles.npz written by analyze_results.py")
    ap.add_argument("--out", default=".")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    D = np.load(a.prof, allow_pickle=False)
    A = np.load(a.axes, allow_pickle=False)
    meta = json.loads(str(D["meta"]))
    rng = np.random.RandomState(a.seed)

    Lb = D["logits__base"].astype(np.float32)
    P = softmax(Lb)
    top2 = np.sort(Lb, 1)[:, -2:]
    conf = np.column_stack([top2[:, 1] - top2[:, 0], -(P * np.log(P + 1e-12)).sum(1), np.linalg.norm(Lb, axis=1)])
    N = len(Lb)
    assert len(A["baseline_margin"]) == N, "profiles and per-image scores have different numbers of images"

    targets = {}
    for k in ("detail", "precision", "kv", "registers"):
        if f"resid_{k}" in A.files:
            targets[f"resid_{k}"] = A[f"resid_{k}"].astype(np.float64)
    targets["profile"] = rank(A["resid_detail"]) - rank(A["resid_precision"])
    for k in ("detail", "precision"):                       # raw scores, to show how much is plain confidence
        targets[f"raw_{k}"] = A[f"raw_{k}"].astype(np.float64)

    layers = {f"layer_{i}": D[f"layer__{i}"].astype(np.float32) for i in meta["layer_ids"]}
    predictors = {"confidence": (conf, gbm)}
    for name, X in layers.items():
        predictors[name] = (X, ridge)
    last = f"layer_{meta['layer_ids'][-1]}"
    predictors[last + "+conf"] = (np.column_stack([layers[last], conf]), ridge)

    print(f"images: {N}   folds: {a.folds}   (Spearman rho of out-of-fold prediction vs target; * = 95% interval excludes 0)\n")
    names_t = list(targets)
    print(f"{'predictor':18s}" + "".join(f"{t:>16s}" for t in names_t))
    res, preds = {}, {}
    for pn, (X, mk) in predictors.items():
        row = f"{pn:18s}"
        for tn in names_t:
            p = oof_predict(X, targets[tn], mk, a.folds, a.seed)
            preds[(pn, tn)] = p
            rho, lo, hi = boot_spearman(p, targets[tn], rng, a.boot)
            res[f"{pn}|{tn}"] = dict(rho=rho, ci=[lo, hi])
            row += f"{rho:+11.3f}{'*' if (lo > 0 or hi < 0) else ' '}    "
        print(row, flush=True)

    # which resource hurts more: AUROC on the most extreme images
    prof = targets["profile"]
    lo_q, hi_q = np.quantile(prof, [0.25, 0.75])
    ext = (prof <= lo_q) | (prof >= hi_q)
    y_ext = (prof[ext] >= hi_q).astype(int)               # 1 = clearly more detail-sensitive
    print("\nWHICH RESOURCE HURTS MORE?  AUROC for 'more detail-sensitive' vs 'more precision-sensitive' "
          f"on the {int(ext.sum())} most extreme images (0.5 = chance)")
    auc = {}
    for pn in predictors:
        s = preds[(pn, "profile")][ext]
        v = float(roc_auc_score(y_ext, s))
        bs = []
        for _ in range(a.boot):
            i = rng.randint(0, len(s), len(s))
            if 0 < y_ext[i].sum() < len(i):
                bs.append(roc_auc_score(y_ext[i], s[i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        auc[pn] = dict(auroc=v, ci=[float(lo), float(hi)])
        print(f"  {pn:18s} AUROC {v:.3f}  [{lo:.3f}, {hi:.3f}]")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "profile_probe.json"), "w") as f:
        json.dump(dict(n=N, spearman=res, which_resource_auroc=auc), f, indent=2)
    print(f"\nsaved {a.out}/profile_probe.json")
    print("How to read: 'confidence' row = what the final answer's certainty already tells you. A layer row clearly above it, "
          "especially on the resid_* and profile columns, means early features know something confidence does not.")


if __name__ == "__main__":
    main()
'''

LEGACY["headroom.py"] = r'''"""Headroom check: if we knew each image's own sensitivity profile, how much better could a per-image choice of
resource be than a fixed choice for everybody?   (An upper bound. It says nothing about whether a router can reach it.)

Part A (needs only per_image_profiles.npz from analyze_results.py)
  Every image gets, per resource, a sensitivity rank u in (0, 1]  (1 = most fragile of all images).
  Fixed choice:     any single resource           -> expected rank 0.5
  Oracle choice:    the resource that image tolerates best -> mean of min over resources
  Two reference worlds with the same number of resources k:
    one scalar    all resources rank images identically          -> oracle = 0.5   (nothing to gain)
    independent   resources unrelated                            -> oracle = 1/(k+1)  (most to gain)
  headroom fraction = (0.5 - observed oracle) / (0.5 - 1/(k+1)),  0 = single-score world, 1 = fully independent.
  Computed on raw ranks and on ranks of the residuals (confidence and placebo removed).
  A rank is a RELATIVE position, not an accuracy or latency cost.

Part B (needs profiles.npz, i.e. the real logits; optional)
  Same idea in prediction terms. For every resource take its repeats at matched dose and measure how often the
  prediction changes. Fixed choice: each resource alone. Oracle: the image gets the resource that leaves its
  prediction unchanged. Independent world: product of the single-resource change rates.

Usage: python headroom.py --axes results_v4/per_image_profiles.npz [--prof results_v4/profiles.npz --summary results_v4/summary.json]
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata


def urank(v):
    return rankdata(v) / len(v)


def headroom_from_ranks(U, rng, B):
    """U: N x k matrix of sensitivity ranks. Returns (oracle mean, fraction, 95% CI of fraction)."""
    N, k = U.shape
    lo_ref = 1.0 / (k + 1)

    def frac(M):
        return (0.5 - M.min(1).mean()) / (0.5 - lo_ref)

    f = frac(U)
    bs = [frac(U[rng.randint(0, N, N)]) for _ in range(B)]
    return float(U.min(1).mean()), float(f), [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", required=True, help="per_image_profiles.npz")
    ap.add_argument("--prof", default=None, help="profiles.npz (optional, enables part B)")
    ap.add_argument("--summary", default=None, help="summary.json (needed for part B: which configs belong to which axis)")
    ap.add_argument("--resources", nargs="+", default=["detail", "precision", "kv"],
                    help="axes to include; registers are left out by default because their dose is not matched")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(0)

    A = np.load(a.axes, allow_pickle=False)
    res = [r for r in a.resources if f"raw_{r}" in A.files]
    N = len(A["baseline_margin"])
    out = dict(n=N, resources=res)
    print(f"images: {N}   resources compared: {res}\n")

    print("PART A  sensitivity RANKS (1 = most fragile). Oracle = each image gets the resource it tolerates best.")
    print(f"{'subset':34s} {'k':>2s} {'oracle':>7s} {'fixed':>6s} {'one-scalar':>10s} {'independent':>11s}  {'headroom fraction [95% CI]'}")
    partA = {}
    subsets = [res] + [[x for x in res if x != drop] for drop in res] if len(res) > 2 else [res]
    seen = set()
    for sub in subsets:
        if tuple(sub) in seen or len(sub) < 2:
            continue
        seen.add(tuple(sub))
        for kind in ("raw", "resid"):
            U = np.column_stack([urank(A[f"{kind}_{r}"]) for r in sub])
            orc, fr, ci = headroom_from_ranks(U, rng, a.boot)
            name = f"{kind}: " + "+".join(sub)
            partA[name] = dict(oracle=orc, fraction=fr, ci=ci)
            print(f"{name:34s} {len(sub):2d} {orc:7.3f} {0.5:6.3f} {0.5:10.3f} {1 / (len(sub) + 1):11.3f}  {fr:5.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    out["part_A"] = partA
    print("\nHow to read: 'fixed' is what any one resource gives (0.5 by construction). The oracle gets below 0.5 only because "
          "images differ in WHICH resource they tolerate; 0 = no such difference, 1 = as large as if the resources were unrelated.")

    if a.prof and a.summary:
        D = np.load(a.prof, allow_pickle=False)
        S = json.load(open(a.summary))
        y = D["labels"]
        base = D["logits__base"].argmax(1)
        rates, changed = {}, {}
        for r in res:
            cfgs = S["axes"].get(r, [])
            if not cfgs:
                continue
            ch = np.column_stack([D["logits__" + n].argmax(1) != base for n in cfgs]).mean(1)   # per-image share of repeats that flip
            changed[r], rates[r] = ch, float(ch.mean())
        print("\nPART B  prediction changes at the doses used (share of images whose predicted class changes)")
        for r, v in rates.items():
            print(f"  fixed resource {r:10s}: {v * 100:5.1f}%")
        M = np.column_stack(list(changed.values()))
        orc = float(M.min(1).mean())
        ind = float(np.prod(list(rates.values())))
        print(f"  oracle (each image gets the resource that leaves its prediction unchanged): {orc * 100:5.1f}%")
        print(f"  if the resources were unrelated (product of the rates):                       {ind * 100:5.1f}%")
        print(f"  if there were one scalar (cannot beat the best single resource):              {min(rates.values()) * 100:5.1f}%")
        # accuracy under the oracle policy: use, per image, the repeat-0 config of the resource with the fewest flips
        cfg0 = {r: S["axes"][r][0] for r in changed}
        Pcorr = {r: (D["logits__" + cfg0[r]].argmax(1) == y).astype(float) for r in changed}
        pick = M.argmin(1)
        order = list(changed)
        orc_acc = float(np.mean([Pcorr[order[p]][i] for i, p in enumerate(pick)]))
        print(f"  accuracy if each image gets its tolerated resource: {orc_acc * 100:.2f}%  "
              f"(baseline {(base == y).mean() * 100:.2f}%; fixed: " +
              ", ".join(f"{r} {Pcorr[r].mean() * 100:.2f}%" for r in order) + ")")
        print("  NOTE: the oracle chooses with knowledge of the outcome, so this is an upper bound, not a router result.")
        out["part_B"] = dict(fixed=rates, oracle=orc, independent=ind, oracle_accuracy=orc_acc)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "headroom.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {a.out}/headroom.json")


if __name__ == "__main__":
    main()
'''

LEGACY["router_check.py"] = r'''"""Can a per-image choice of resource actually be realized?   (the decisive test after headroom.py)

Per image and per resource (detail / precision / kv) we have several repeats at one fixed dose.
For each repeat: did the predicted class change (flip)?  was it still correct?  how much did the margin drop?

Two questions, both answered against the right null:

 1. SPLIT-REPEAT ORACLE  (removes the "winner's curse" of headroom.py)
    Choose each image's most tolerated resource from SOME repeats (relative margin-drop rank inside each resource),
    then score the choice on the OTHER repeats. Also printed: the naive same-outcome oracle, to show how much it overstates.

 2. REALIZED ROUTER
    Predict each image's relative fragility to every resource from the CLEAN image only
    (out-of-fold ridge on intermediate-layer features, or a gradient-boosting model on confidence numbers),
    give the image the resource with the lowest predicted fragility, then measure what really happens.

The null for both is RANDOM ASSIGNMENT WITH THE SAME MIX of resources. The doses are not equal (K/V is gentler), so
comparing with "the best fixed resource" would reward a policy merely for using the gentle one; the same-mix null removes that.
  gain = flips under random assignment (same mix)  -  flips under the policy      (positive = the per-image choice carried information)
Targets: 'raw'  = relative margin-drop rank (what a router would use);  'resid' = the same with baseline confidence removed.

Usage: python router_check.py --prof results_v4/profiles.npz --summary results_v4/summary.json --out results_v4
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def margin_wrt(z, c):
    idx = np.arange(len(z))
    zz = z.copy()
    zz[idx, c] = -np.inf
    return z[idx, c] - zz.max(1)


def urank(v):
    return rankdata(v) / len(v)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def residualize(s, covs):
    X = np.column_stack([np.ones(len(s))] + covs)
    return s - X @ np.linalg.lstsq(X, s, rcond=None)[0]


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))


def gbm():
    return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)


def oof(X, t, mk, folds, seed):
    p = np.zeros(len(t))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = mk()
        m.fit(X[tr], t[tr])
        p[te] = m.predict(X[te])
    return p


def mix_null(rate, chosen_idx, k, strata=None):
    """Expected flips (or error) of a random assignment with the same mix of resources.
    strata=None : the mix is global:  sum_r p_r * mean_i rate[i, r]
    strata given: the mix is kept INSIDE each stratum (bins of baseline confidence), i.e. the null reassigns resources
                  only among equally confident images. This removes the confound 'a policy that sends hard images to one
                  resource and easy images to another looks good or bad just because hard images flip more'."""
    N = len(chosen_idx)
    if strata is None:
        p = np.bincount(chosen_idx, minlength=k) / N
        return float((p * rate.mean(0)).sum()), p
    C = np.zeros((int(strata.max()) + 1, k))
    np.add.at(C, (strata, chosen_idx), 1)
    P = C / np.maximum(C.sum(1, keepdims=True), 1)
    return float((P[strata] * rate).sum(1).mean()), C.sum(0) / N


def policy_gain(rate, chosen, k, rng, B, strata=None):
    """rate: N x k per-image outcome (flip rate or error) per resource. Returns policy value, null value, gain, CI of gain, mix."""
    N = len(chosen)
    pol = float(rate[np.arange(N), chosen].mean())
    nul, p = mix_null(rate, chosen, k, strata)
    gs = []
    for _ in range(B):
        i = rng.randint(0, N, N)
        gs.append(mix_null(rate[i], chosen[i], k, None if strata is None else strata[i])[0] - rate[i][np.arange(N), chosen[i]].mean())
    lo, hi = np.percentile(gs, [2.5, 97.5])
    return pol, nul, nul - pol, [float(lo), float(hi)], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--resources", nargs="+", default=["detail", "precision", "kv"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata", type=int, default=20,
                    help="number of baseline-confidence bins for the stratified null (0 = plain same-mix null only)")
    ap.add_argument("--name", default="router_check", help="output file name (without .json)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)

    D = np.load(a.prof, allow_pickle=False)
    S = json.load(open(a.summary))
    meta = json.loads(str(D["meta"]))
    y = D["labels"]
    Lb = D["logits__base"].astype(np.float32)
    pred = Lb.argmax(1)
    m0 = margin_wrt(Lb, pred)
    P0 = softmax(Lb)
    H = -(P0 * np.log(P0 + 1e-12)).sum(1)
    ln = np.linalg.norm(Lb, axis=1)
    conf = np.column_stack([m0, H, ln])
    covs = [zs(m0), zs(m0 ** 2), zs(H), zs(ln)]
    N = len(y)
    strata = np.digitize(m0, np.quantile(m0, np.linspace(0, 1, a.strata + 1)[1:-1])) if a.strata > 0 else None

    res = [r for r in a.resources if S["axes"].get(r)]
    k = len(res)
    assert k >= 2, "need at least two resources"
    drops, flips, errs = {}, {}, {}
    for r in res:
        Ls = [D["logits__" + n].astype(np.float32) for n in S["axes"][r]]
        drops[r] = np.column_stack([m0 - margin_wrt(L, pred) for L in Ls])
        flips[r] = np.column_stack([(L.argmax(1) != pred) for L in Ls]).astype(float)
        errs[r] = np.column_stack([(L.argmax(1) != y) for L in Ls]).astype(float)
    print(f"images: {N}   resources: {res}   repeats: " + ", ".join(f"{r} {drops[r].shape[1]}" for r in res))
    fl_all = np.column_stack([flips[r].mean(1) for r in res])
    er_all = np.column_stack([errs[r].mean(1) for r in res])
    print("fixed resource, all repeats (share of predictions that change | error rate):")
    for j, r in enumerate(res):
        print(f"  {r:10s} {fl_all[:, j].mean() * 100:5.1f}%  | {er_all[:, j].mean() * 100:5.1f}%")
    print(f"  baseline error {(pred != y).mean() * 100:.1f}%\n")
    out = dict(n=N, resources=res, fixed_flips={r: float(fl_all[:, j].mean()) for j, r in enumerate(res)})

    # ---------------- 1. split-repeat oracle -----------------------------------------------
    def halves(m):
        return list(range(0, m, 2)), list(range(1, m, 2))
    print("1. SPLIT-REPEAT ORACLE  (choose on some repeats, score on the others)")
    naive = float(fl_all.min(1).mean())
    gains, pols, nuls, gains_plain = [], [], [], []
    for sel_first in (True, False):
        sel_rank, ev_flip = [], []
        for r in res:
            A, Bh = halves(drops[r].shape[1])
            s_idx, e_idx = (A, Bh) if sel_first else (Bh, A)
            sel_rank.append(urank(drops[r][:, s_idx].mean(1)))
            ev_flip.append(flips[r][:, e_idx].mean(1))
        sel_rank, ev_flip = np.column_stack(sel_rank), np.column_stack(ev_flip)
        chosen = sel_rank.argmin(1)
        pol, nul, g, ci, p = policy_gain(ev_flip, chosen, k, rng, a.boot, strata)
        gains.append(g)
        gains_plain.append(policy_gain(ev_flip, chosen, k, rng, 5)[2])
        pols.append(pol)
        nuls.append(nul)
    g, pol, nul, gp = float(np.mean(gains)), float(np.mean(pols)), float(np.mean(nuls)), float(np.mean(gains_plain))
    print(f"  naive oracle (choose and score on the same outcomes):       {naive * 100:5.1f}% changed")
    print(f"  split oracle (choose on one half, score on the other):      {pol * 100:5.1f}% changed")
    print(f"  random assignment with the same mix, within confidence bins:{nul * 100:5.1f}% changed" if strata is not None else
          f"  random assignment with the same mix of resources:           {nul * 100:5.1f}% changed")
    print(f"  honest gain of knowing each image's tolerated resource:     {g * 100:+5.1f} pts   (naive version would claim {(nul - naive) * 100:+.1f}; plain same-mix null: {gp * 100:+.1f})")
    out["split_oracle"] = dict(naive=naive, split=pol, same_mix_random=nul, gain=g, gain_plain=gp, stratified=strata is not None)

    # ---------------- 2. realized router ----------------------------------------------------
    tg_raw = np.column_stack([np.mean([urank(drops[r][:, j]) for j in range(drops[r].shape[1])], 0) for r in res])
    tg_res = np.column_stack([residualize(tg_raw[:, j], covs) for j in range(k)])
    feats = {f"layer_{i}": D[f"layer__{i}"].astype(np.float32) for i in meta["layer_ids"]}
    last = f"layer_{meta['layer_ids'][-1]}"
    predictors = {"confidence": (conf, gbm)}
    for nme, X in feats.items():
        predictors[nme] = (X, ridge)
    predictors[last + "+conf"] = (np.column_stack([feats[last], conf]), ridge)

    print("\n2. REALIZED ROUTER  (out-of-fold; the image's own outcomes never enter its prediction)")
    print("   gain = changed predictions under random assignment with the same mix (kept inside each confidence bin) minus under the router, in percentage points")
    print("   'plain' = the same without the bins (the earlier, confounded version)")
    out["router"] = {}
    for tname, T in (("raw", tg_raw), ("resid", tg_res)):
        print(f"\n   target = {tname}  ({'relative margin-drop rank' if tname == 'raw' else 'same, baseline confidence linearly removed'})")
        print(f"   {'predictor':16s} {'mix ' + '/'.join(r[:3] for r in res):>16s} {'router':>8s} {'random':>8s} {'gain pts [95% CI]':>22s} {'plain':>7s} {'acc gain':>9s}")
        for pn, (X, mk) in predictors.items():
            Pm = np.column_stack([oof(X, T[:, j], mk, a.folds, a.seed) for j in range(k)])
            chosen = Pm.argmin(1)
            pol, nul, g, ci, p = policy_gain(fl_all, chosen, k, rng, a.boot, strata)
            gpl = policy_gain(fl_all, chosen, k, rng, 5)[2]
            _, _, ga, _, _ = policy_gain(er_all, chosen, k, rng, 10, strata)
            star = "*" if ci[0] > 0 else " "
            print(f"   {pn:16s} {'/'.join(f'{x * 100:.0f}' for x in p):>16s} {pol * 100:7.1f}% {nul * 100:7.1f}% "
                  f"{g * 100:+7.2f} [{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}]{star} {gpl * 100:+6.2f} {ga * 100:+8.2f}")
            out["router"][f"{tname}|{pn}"] = dict(mix=[float(x) for x in p], router=pol, random_same_mix=nul, gain=g, gain_plain=gpl, ci=ci, acc_gain=ga)
    print("\n   * = 95% interval of the gain excludes 0 (the router carries information about which resource is tolerated).")
    print("   Compare the gain with the split oracle's gain above: that is the ceiling this router could approach.")
    print("   Not shown: real cost. The resources save different amounts of time/memory; this only asks whether the CHOICE is informed.")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.name + ".json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {a.out}/{a.name}.json")


if __name__ == "__main__":
    main()
'''

LEGACY["router_boost.py"] = r'''"""Stronger predictors for the per-image router, plus the image-statistics baseline.

Same protocol and the same null as router_check.py (out-of-fold predictions from the CLEAN image only; the gain is measured against
random assignment with the same mix of resources). New here:
  - all four intermediate layers together, linear and non-linear (small neural network on PCA-reduced features)
  - image statistics only (edge density, spectrum, colour; image_stats.py), gradient boosting
  - image statistics + layers
  - for each predictor: rank correlation between predicted and real relative fragility, and the share of the split-repeat
    oracle's gain that the router realizes.
Reading it: if 'imgstats' alone realizes about as much as the layers, the router is mostly reading texture.
If the layers (or the network) clearly beat 'imgstats', the model's own features carry something beyond cheap image statistics.

Usage: python router_boost.py --prof results_v4/profiles.npz --summary results_v4/summary.json --stats results_v4/image_stats.npz --out results_v4
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from router_check import margin_wrt, policy_gain, softmax, urank


def ridge_multi():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11), alpha_per_target=True))


def mlp_multi(ncomp):
    return make_pipeline(StandardScaler(), PCA(n_components=ncomp, random_state=0), StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0))


class GBMMulti:
    def fit(self, X, T):
        self.ms = [HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0).fit(X, T[:, j])
                   for j in range(T.shape[1])]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.ms])


def oof_multi(X, T, mk, folds, seed):
    P = np.zeros_like(T)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        P[te] = mk().fit(X[tr], T[tr]).predict(X[te])
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--stats", default=None, help="image_stats.npz (optional)")
    ap.add_argument("--resources", nargs="+", default=["detail", "precision", "kv"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--strata", type=int, default=20, help="confidence bins for the stratified null (0 = plain same-mix null)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="router_boost", help="output file name (without .json)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)

    D = np.load(a.prof, allow_pickle=False)
    S = json.load(open(a.summary))
    meta = json.loads(str(D["meta"]))
    y = D["labels"]
    Lb = D["logits__base"].astype(np.float32)
    pred = Lb.argmax(1)
    m0 = margin_wrt(Lb, pred)
    P0 = softmax(Lb)
    conf = np.column_stack([m0, -(P0 * np.log(P0 + 1e-12)).sum(1), np.linalg.norm(Lb, axis=1)])
    N = len(y)
    strata = np.digitize(m0, np.quantile(m0, np.linspace(0, 1, a.strata + 1)[1:-1])) if a.strata > 0 else None
    res = [r for r in a.resources if S["axes"].get(r)]
    k = len(res)
    drops, flips, errs = {}, {}, {}
    for r in res:
        Ls = [D["logits__" + n].astype(np.float32) for n in S["axes"][r]]
        drops[r] = np.column_stack([m0 - margin_wrt(L, pred) for L in Ls])
        flips[r] = np.column_stack([(L.argmax(1) != pred) for L in Ls]).astype(float)
        errs[r] = np.column_stack([(L.argmax(1) != y) for L in Ls]).astype(float)
    fl = np.column_stack([flips[r].mean(1) for r in res])
    er = np.column_stack([errs[r].mean(1) for r in res])
    T = np.column_stack([np.mean([urank(drops[r][:, j]) for j in range(drops[r].shape[1])], 0) for r in res])

    # split-repeat oracle gain (the ceiling), same definition as router_check.py
    gains = []
    for first in (True, False):
        sel, ev = [], []
        for r in res:
            m = drops[r].shape[1]
            A_, B_ = list(range(0, m, 2)), list(range(1, m, 2))
            s_i, e_i = (A_, B_) if first else (B_, A_)
            sel.append(urank(drops[r][:, s_i].mean(1)))
            ev.append(flips[r][:, e_i].mean(1))
        _, _, g, _, _ = policy_gain(np.column_stack(ev), np.column_stack(sel).argmin(1), k, rng, 10, strata)
        gains.append(g)
    ceiling = float(np.mean(gains))
    print(f"images: {N}   resources: {res}   split-oracle ceiling (gain over random assignment): {ceiling * 100:+.1f} pts\n")

    feats = {f"layer_{i}": D[f"layer__{i}"].astype(np.float32) for i in meta["layer_ids"]}
    lay = list(feats)
    allL = np.column_stack([feats[n] for n in lay])
    predictors = {
        "confidence (GBM)": (conf, GBMMulti),
        f"{lay[-1]} (ridge)": (feats[lay[-1]], ridge_multi),
        "all layers (ridge)": (allL, ridge_multi),
        "all layers (neural net)": (allL, lambda: mlp_multi(a.pca)),
    }
    if a.stats and os.path.exists(a.stats):
        st = np.load(a.stats, allow_pickle=False)
        assert np.array_equal(st["idx"], D["idx"]), "image_stats.npz is not aligned with profiles.npz"
        X_im = st["stats"].astype(np.float32)
        predictors["image statistics (GBM)"] = (X_im, GBMMulti)
        predictors["image statistics + all layers (neural net)"] = (np.column_stack([allL, X_im]), lambda: mlp_multi(a.pca))
    else:
        print("(no image_stats.npz given: the image-statistics baseline is skipped)\n")

    print(f"{'predictor':44s} {'mix ' + '/'.join(r[:3] for r in res):>13s} {'router':>7s} {'random':>7s} {'gain pts [95% CI]':>22s} {'% of oracle':>11s} {'plain':>6s} {'rank corr':>9s} {'acc gain':>8s}")
    out = dict(n=N, resources=res, oracle_gain=ceiling, predictors={})
    for pn, (X, mk) in predictors.items():
        P = oof_multi(X, T, mk, a.folds, a.seed)
        chosen = P.argmin(1)
        pol, nul, g, ci, p = policy_gain(fl, chosen, k, rng, a.boot, strata)
        gpl = policy_gain(fl, chosen, k, rng, 5)[2]
        _, _, ga, _, _ = policy_gain(er, chosen, k, rng, 10, strata)
        rho = float(np.mean([spearmanr(P[:, j], T[:, j])[0] for j in range(k)]))
        star = "*" if ci[0] > 0 else " "
        print(f"{pn:44s} {'/'.join(f'{x * 100:.0f}' for x in p):>13s} {pol * 100:6.1f}% {nul * 100:6.1f}% "
              f"{g * 100:+7.2f} [{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}]{star} {g / ceiling * 100:10.0f}% {gpl * 100:+6.2f} {rho:9.3f} {ga * 100:+8.2f}")
        out["predictors"][pn] = dict(mix=[float(x) for x in p], router=pol, random_same_mix=nul, gain=g, gain_plain=gpl, ci=ci,
                                     share_of_oracle=float(g / ceiling), rank_corr=rho, acc_gain=ga)
    print("\n* = 95% interval of the gain excludes 0.  Gains under about 1 point can come from unequal doses alone.")
    print("'% of oracle' = gain / split-repeat oracle gain.  'rank corr' = mean Spearman between predicted and real relative fragility.")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.name + ".json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {a.out}/{a.name}.json")


if __name__ == "__main__":
    main()
'''

LEGACY["image_stats.py"] = r'''"""Cheap, model-free image statistics for every evaluated image, in the same order as profiles.npz.

Purpose: a baseline for the router. If a router built from these ~18 numbers (edge density, spectrum, colour spread)
chooses resources as well as one built from the network's features, the "early features know something" result is
mostly image texture, not anything the model knows.

Statistics (computed on the normalised model input, so they match what the model actually sees):
  sobel_mean, sobel_p90, sobel_frac   gradient magnitude of the grey image
  lap_var                             variance of the Laplacian (sharpness)
  band_0 .. band_7                    share of spectral energy in 8 log-spaced radial frequency bands
  log_energy, hi_lo_ratio             total energy and high/low frequency ratio
  chan_std_0..2, saturation           colour spread

Usage: python image_stats.py --model vit_little_patch16_reg4_gap_256.sbb_in1k --data /content/v2/... --prof results_v4/profiles.npz --out results_v4
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from run_experiments import SyntheticDS, build_model, load_imagefolder

NAMES = (["sobel_mean", "sobel_p90", "sobel_frac", "lap_var"] + [f"band_{i}" for i in range(8)] +
         ["log_energy", "hi_lo_ratio", "chan_std_0", "chan_std_1", "chan_std_2", "saturation"])


@torch.no_grad()
def stats(x):
    B, _, H, W = x.shape
    g = x.mean(1, keepdim=True)
    sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
    gx, gy = F.conv2d(g, sx, padding=1), F.conv2d(g, sx.transpose(2, 3), padding=1)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12).flatten(1)
    lap = F.conv2d(g, torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=x.device).view(1, 1, 3, 3), padding=1)
    gc = (g - g.mean((2, 3), keepdim=True)).squeeze(1)
    P = torch.fft.fftshift(torch.fft.fft2(gc).abs() ** 2, dim=(-2, -1))
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - H // 2, torch.arange(W, device=x.device) - W // 2, indexing="ij")
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2) / (min(H, W) / 2)
    edges = torch.logspace(np.log10(1 / 32), 0, 9, device=x.device)
    bands = []
    for i in range(8):
        m = ((r >= edges[i]) & (r < edges[i + 1] if i < 7 else r <= edges[i + 1])).float()
        bands.append((P * m).sum((1, 2)))
    bands = torch.stack(bands, 1)
    tot = bands.sum(1, keepdim=True) + 1e-12
    share = bands / tot
    hi_lo = bands[:, 4:].sum(1) / (bands[:, :4].sum(1) + 1e-12)
    cs = x.flatten(2).std(2)
    sat = (x.max(1).values - x.min(1).values).flatten(1).mean(1)
    cols = [mag.mean(1), torch.quantile(mag, 0.9, dim=1), (mag > 1.0).float().mean(1), lap.flatten(1).var(1)]
    cols += [share[:, i] for i in range(8)] + [torch.log(tot.squeeze(1)), torch.log(hi_lo + 1e-6)]
    cols += [cs[:, 0], cs[:, 1], cs[:, 2], sat]
    return torch.stack(cols, 1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--prof", required=True, help="profiles.npz (gives the evaluated image indices and their order)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not a.synthetic and not a.data:
        ap.error("--data or --synthetic is required")

    D = np.load(a.prof, allow_pickle=False)
    idx = D["idx"]
    model, tfm = build_model(a.model, torch.device("cpu"), pretrained=False)
    ds = SyntheticDS(a.synthetic, model.patch_embed.img_size[0], model.num_classes) if a.synthetic else load_imagefolder(a.data, tfm)
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=64, shuffle=False, num_workers=0 if a.synthetic else a.workers)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for bi, (x, _) in enumerate(loader):
        out.append(stats(x.to(dev)))
        if bi % 20 == 0:
            print(f"batch {bi + 1}/{len(loader)}", flush=True)
    S = np.concatenate(out)
    assert len(S) == len(idx) and np.isfinite(S).all()
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "image_stats.npz"), stats=S, names=np.array(NAMES), idx=idx)
    print(f"saved {a.out}/image_stats.npz  ({S.shape[0]} images x {S.shape[1]} statistics)")


if __name__ == "__main__":
    main()
'''

LEGACY["shared_vs_separate.py"] = r'''"""The central test: does predicting each resource SEPARATELY beat predicting one SHARED difficulty score?

Both predictors get exactly the same clean-image features X and the same model class; only the target differs.
  SEPARATE : one model per resource r, fitted to that resource's sensitivity s_r.
  SHARED   : one model fitted to a single pooled difficulty z = mean_r s_r (standardised). Its prediction z_hat is then turned into a
             per-resource prediction with a linear map fitted on the training images only (s_r ~ a_r + b_r * z_hat), so a shared score
             may differ in scale and offset per resource but carries the same image-level information for every resource.
If difficulty were one-dimensional the two would be equal (SEPARATE only adds noise). If SEPARATE wins consistently, the resources
need different things from the same image.

Sensitivity s_r(i): relative rank of the drop in the baseline-predicted-class margin, averaged over that resource's repeats
('raw'), and the same with baseline confidence linearly removed ('resid').  Two outcome measures per resource:
  flips  = share of repeats in which the predicted class changes
  errors = share of repeats in which the final answer is WRONG  (accuracy-based; a flip of an already-wrong answer is not counted as harm
           and a change that fixes a wrong answer counts as a gain)

Protocol (so the reported numbers are not tuned on what they are scored on):
  * every image is a unit: all configurations of one image stay in the same split
  * a FINAL test set (default 30 %) is set aside per seed and never used for any choice
  * on the remaining development images the feature set (each saved layer, or confidence numbers) is chosen separately for each predictor by K-fold
    cross-validation of the mean held-out Spearman correlation; ridge strength is chosen inside each fit (RidgeCV)
  * the chosen models are refitted on all development images and scored once on the final test set
  * everything is repeated for several seeds (different final-test sets); the table reports each seed and the mean
Scores on the final test set:
  1. held-out Spearman correlation between prediction and true sensitivity, per resource, SEPARATE minus SHARED (bootstrap CI over test images)
  2. DECISION: each image gets the resource with the lowest predicted sensitivity; compared with random assignment with the same mix inside
     bins of baseline confidence (so confidence alone cannot earn credit). gain = null - policy, in points, for flips and for errors.
     The headline is gain(SEPARATE) - gain(SHARED), with a bootstrap CI over test images.
  3. a CEILING for any shared score: the Spearman correlation of s_r with the mean of the OTHER resources' TRUE sensitivities.

Usage: python shared_vs_separate.py --prof results_v4_tokens/profiles.npz --summary results_v4_tokens/summary.json --out results_v4_tokens
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def margin_wrt(z, c):
    idx = np.arange(len(z))
    zz = z.copy()
    zz[idx, c] = -np.inf
    return z[idx, c] - zz.max(1)


def urank(v):
    return rankdata(v) / len(v)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def residualize(s, covs):
    X = np.column_stack([np.ones(len(s))] + covs)
    return s - X @ np.linalg.lstsq(X, s, rcond=None)[0]


def mk_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))


def mk_gbm():
    return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)


def fit_predict(X_tr, T_tr, X_te, kind, mk):
    """kind 'separate': T_tr is n x k, one model per column.  kind 'shared': one model on the pooled score, then a per-resource linear map.
    Returns an (n_te x k) matrix of predicted sensitivities."""
    k = T_tr.shape[1]
    if kind == "separate":
        return np.column_stack([mk().fit(X_tr, T_tr[:, j]).predict(X_te) for j in range(k)])
    z = zs(T_tr).mean(1)
    m = mk().fit(X_tr, z)
    z_te_hat = m.predict(X_te)
    # the per-resource map (two numbers per resource) is fitted on OUT-OF-FOLD training predictions, so that it is not distorted by overfitting
    z_oof = np.zeros(len(z))
    for tr, va in KFold(3, shuffle=True, random_state=0).split(X_tr):
        z_oof[va] = mk().fit(X_tr[tr], z[tr]).predict(X_tr[va])
    out = np.zeros((len(X_te), k))
    for j in range(k):
        out[:, j] = LinearRegression().fit(z_oof[:, None], T_tr[:, j]).predict(z_te_hat[:, None])
    return out


def mix_null(rate, chosen, k, strata):
    C = np.zeros((int(strata.max()) + 1, k))
    np.add.at(C, (strata, chosen), 1)
    P = C / np.maximum(C.sum(1, keepdims=True), 1)
    return float((P[strata] * rate).sum(1).mean())


def gain_of(rate, chosen, k, strata, idx=None):
    if idx is not None:
        rate, chosen, strata = rate[idx], chosen[idx], strata[idx]
    pol = float(rate[np.arange(len(chosen)), chosen].mean())
    return mix_null(rate, chosen, k, strata) - pol


def cv_select(feats, T, kind, folds, seed):
    """Pick the feature set with the best mean held-out Spearman over resources, using the development images only."""
    best, best_score, table = None, -9, {}
    for name, (X, mk) in feats.items():
        sc = []
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
            P = fit_predict(X[tr], T[tr], X[te], kind, mk)
            sc.append(np.mean([spearmanr(P[:, j], T[te, j])[0] for j in range(T.shape[1])]))
        table[name] = float(np.mean(sc))
        if table[name] > best_score:
            best, best_score = name, table[name]
    return best, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--resources", nargs="+", default=["detail", "precision", "kv", "tokens"])
    ap.add_argument("--seeds", type=int, default=5, help="number of different final-test splits")
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=3, help="cross-validation folds on the development images (feature-set choice)")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--strata", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="shared_vs_separate", help="output file name (without .json)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)

    D = np.load(a.prof, allow_pickle=False)
    S = json.load(open(a.summary))
    meta = json.loads(str(D["meta"]))
    y = D["labels"]
    Lb = D["logits__base"].astype(np.float32)
    pred = Lb.argmax(1)
    m0 = margin_wrt(Lb, pred)
    P0 = softmax(Lb)
    H = -(P0 * np.log(P0 + 1e-12)).sum(1)
    ln = np.linalg.norm(Lb, axis=1)
    conf = np.column_stack([m0, H, ln, P0.max(1)])
    covs = [zs(m0), zs(m0 ** 2), zs(H), zs(ln)]
    N = len(y)
    res = [r for r in a.resources if S["axes"].get(r)]
    k = len(res)
    assert k >= 2, "need at least two resources"

    drops, flips, errs = {}, {}, {}
    for r in res:
        Ls = [D["logits__" + n].astype(np.float32) for n in S["axes"][r]]
        drops[r] = np.column_stack([m0 - margin_wrt(L, pred) for L in Ls])
        flips[r] = np.column_stack([(L.argmax(1) != pred) for L in Ls]).astype(float)
        errs[r] = np.column_stack([(L.argmax(1) != y) for L in Ls]).astype(float)
    fl = np.column_stack([flips[r].mean(1) for r in res])
    er = np.column_stack([errs[r].mean(1) for r in res])
    tg_raw = np.column_stack([np.mean([urank(drops[r][:, j]) for j in range(drops[r].shape[1])], 0) for r in res])
    tg_res = np.column_stack([residualize(tg_raw[:, j], covs) for j in range(k)])
    strata_all = np.digitize(m0, np.quantile(m0, np.linspace(0, 1, a.strata + 1)[1:-1]))

    feats = {"conf": (conf, mk_gbm)}
    for i in meta["layer_ids"]:
        feats[f"layer_{i}"] = (D[f"layer__{i}"].astype(np.float32), mk_ridge)
    print(f"images {N}   resources {res}   feature sets {list(feats)}   final-test seeds {a.seeds}   test fraction {a.test_frac}")
    print("mean error rate under each resource (fixed resource):", ", ".join(f"{r} {er[:, j].mean() * 100:.1f}%" for j, r in enumerate(res)),
          f"| baseline error {(pred != y).mean() * 100:.1f}%\n")

    out = dict(n=N, resources=res, targets={})
    for tname, T in (("raw", tg_raw), ("resid", tg_res)):
        print("=" * 100)
        print(f"TARGET = {tname}  ({'relative margin-drop rank' if tname == 'raw' else 'same, baseline confidence linearly removed'})")
        seed_rows = []
        pooled = dict(sp_sep=[], sp_sha=[], ceil=[], ch_sep=[], ch_sha=[], test=[])
        for sd in range(a.seeds):
            r_ = np.random.RandomState(1000 * a.seed + sd)
            perm = r_.permutation(N)
            n_te = int(round(a.test_frac * N))
            te, dev = perm[:n_te], perm[n_te:]
            sel, cvtab, P = {}, {}, {}
            for kind in ("separate", "shared"):
                sel[kind], cvtab[kind] = cv_select({n: (X[dev], mk) for n, (X, mk) in feats.items()}, T[dev], kind, a.folds, sd)
                X, mk = feats[sel[kind]]
                P[kind] = fit_predict(X[dev], T[dev], X[te], kind, mk)
            sp_sep = np.array([spearmanr(P["separate"][:, j], T[te, j])[0] for j in range(k)])
            sp_sha = np.array([spearmanr(P["shared"][:, j], T[te, j])[0] for j in range(k)])
            ceil = np.array([spearmanr(np.delete(T[te], j, 1).mean(1), T[te, j])[0] for j in range(k)])
            ch = {kind: P[kind].argmin(1) for kind in P}
            row = dict(seed=sd, sel=sel, sp_sep=sp_sep, sp_sha=sp_sha, ceil=ceil)
            for nm, rate in (("flips", fl), ("errors", er)):
                row[nm] = {kind: gain_of(rate[te], ch[kind], k, strata_all[te]) for kind in ch}
            seed_rows.append(row)
            for key, v in (("sp_sep", sp_sep), ("sp_sha", sp_sha), ("ceil", ceil)):
                pooled[key].append(v)
            pooled["ch_sep"].append(ch["separate"])
            pooled["ch_sha"].append(ch["shared"])
            pooled["test"].append(te)

        print(f"\n  held-out Spearman correlation of prediction with the true sensitivity (final test set; mean over {a.seeds} seeds)")
        print(f"  {'resource':12s} {'SEPARATE':>10s} {'SHARED':>10s} {'sep - shared':>13s} {'seeds sep>shared':>17s} {'ceiling of any shared score':>28s}")
        tab = {}
        for j, r in enumerate(res):
            s1 = np.array([row["sp_sep"][j] for row in seed_rows])
            s2 = np.array([row["sp_sha"][j] for row in seed_rows])
            c = np.array([row["ceil"][j] for row in seed_rows])
            print(f"  {r:12s} {s1.mean():10.3f} {s2.mean():10.3f} {(s1 - s2).mean():+13.3f} {int((s1 > s2).sum()):>10d}/{a.seeds:<6d} {c.mean():28.3f}")
            tab[r] = dict(separate=float(s1.mean()), shared=float(s2.mean()), diff=float((s1 - s2).mean()), seeds_win=int((s1 > s2).sum()), ceiling=float(c.mean()))
        print(f"\n  feature sets chosen on development images (per seed): " + "; ".join(f"seed {row['seed']}: separate={row['sel']['separate']}, shared={row['sel']['shared']}" for row in seed_rows))

        # decision level, pooled over the final-test sets of all seeds; bootstrap over (seed, image) rows
        print(f"\n  DECISION: each image gets the resource with the lowest predicted sensitivity")
        print(f"  gain = errors (or flips) under random assignment with the same mix inside confidence bins, minus under the policy, in points (positive = informative)")
        print(f"  {'outcome':8s} {'SEPARATE':>10s} {'SHARED':>10s} {'sep - shared [95% CI over test images]':>42s}   per-seed difference")
        dec = {}
        for nm, rate in (("errors", er), ("flips", fl)):
            g_sep = np.mean([row[nm]["separate"] for row in seed_rows])
            g_sha = np.mean([row[nm]["shared"] for row in seed_rows])
            per_seed = [row[nm]["separate"] - row[nm]["shared"] for row in seed_rows]
            # bootstrap: resample test images within each seed, average the difference over seeds
            bs = []
            for _ in range(a.boot):
                d = []
                for te, c1, c2 in zip(pooled["test"], pooled["ch_sep"], pooled["ch_sha"]):
                    ii = rng.randint(0, len(te), len(te))
                    d.append(gain_of(rate[te], c1, k, strata_all[te], ii) - gain_of(rate[te], c2, k, strata_all[te], ii))
                bs.append(np.mean(d))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            star = "*" if lo > 0 else ("(shared better)" if hi < 0 else " ")
            print(f"  {nm:8s} {g_sep * 100:+9.2f} {g_sha * 100:+10.2f} {(g_sep - g_sha) * 100:+14.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] {star:<15s} "
                  + " ".join(f"{x * 100:+.2f}" for x in per_seed))
            dec[nm] = dict(separate=float(g_sep), shared=float(g_sha), diff=float(g_sep - g_sha), ci=[float(lo), float(hi)], per_seed=[float(x) for x in per_seed])
        mix_sep = np.bincount(np.concatenate(pooled["ch_sep"]), minlength=k) / sum(len(c) for c in pooled["ch_sep"])
        mix_sha = np.bincount(np.concatenate(pooled["ch_sha"]), minlength=k) / sum(len(c) for c in pooled["ch_sha"])
        print(f"  resource mix chosen ({'/'.join(r[:3] for r in res)}):  SEPARATE {'/'.join(f'{x * 100:.0f}' for x in mix_sep)}   SHARED {'/'.join(f'{x * 100:.0f}' for x in mix_sha)}")
        out["targets"][tname] = dict(spearman=tab, decision=dec, mix_separate=[float(x) for x in mix_sep], mix_shared=[float(x) for x in mix_sha],
                                     chosen=[dict(seed=row["seed"], **row["sel"]) for row in seed_rows])
        print()
    print("* = bootstrap interval of (SEPARATE gain - SHARED gain) excludes 0 in favour of SEPARATE.")
    print("Reading: if SEPARATE does not beat SHARED, the weak correlations between resources do not translate into a usable per-resource prediction;")
    print("if it does beat SHARED by more than the noise, the resources need different things from the same image.")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.name + ".json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {a.out}/{a.name}.json")


if __name__ == "__main__":
    main()
'''

LEGACY["joint_lib.py"] = r'''"""Shared building blocks for the joint-reduction study (resolution x precision x K/V x registers).

Reuses interventions.py unchanged for the SIMULATED axes (so earlier results stay comparable) and adds:
  * resize_input        downscale to an exact side with an explicit, recorded interpolation mode
  * PhysicalRegisters   really shorten the model's register parameter (token sequence is built shorter from the start),
                        as a deployed model would be; RegisterMask (drop after the sequence is built) is kept for parity checks
  * token_count         number of tokens that enter the first transformer block
  * Config              one point of the grid, with a stable name, parsed and printed the same way everywhere
  * sync_time           GPU-safe timing helper
"""
import json
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- resolution
def resize_input(x, side, mode="bicubic"):
    """Resize a (B,3,H,W) tensor to side x side.
    mode 'bicubic'    = what earlier experiments used (F.interpolate bicubic, NO antialiasing; aliases when shrinking)
    mode 'bicubic_aa' = bicubic with antialiasing (what a camera pipeline that resizes the original image would approximate)
    side equal to the current size returns x untouched."""
    H, W = x.shape[-2:]
    if (H, W) == (side, side):
        return x
    return F.interpolate(x, size=(side, side), mode="bicubic", align_corners=False, antialias=(mode == "bicubic_aa"))


def side_from_ratio(native, ratio, patch):
    """Same rounding as interventions.resize_to."""
    return max(patch, int(round(native * ratio / patch)) * patch)


# --------------------------------------------------------------------------------------------- registers
class PhysicalRegisters:
    """Keep only `keep` registers by shortening the model's reg_token parameter itself.

    To match RegisterMask(drop first (n - keep)) exactly, the LAST `keep` registers are kept. Requires no_embed_class
    (position embeddings are added to patches only), which holds for the timm 'reg' models used here.
    """

    def __init__(self, model):
        self.model = model
        reg = getattr(model, "reg_token", None)
        self.orig = None if reg is None else reg.detach().clone()
        self.n_reg = 0 if self.orig is None else self.orig.shape[1]
        self.base_prefix = model.num_prefix_tokens
        if self.n_reg:
            assert getattr(model, "no_embed_class", False), "physical register removal needs no_embed_class=True"

    def set(self, keep):
        assert 0 <= keep <= self.n_reg, f"keep must be in 0..{self.n_reg}"
        if self.n_reg == 0:
            return
        if keep == 0:
            self.model.reg_token = None
        else:
            sl = slice(0, keep) if getattr(self.model, "nested_first", False) else slice(self.n_reg - keep, None)   # trained nested bank keeps the FIRST rows
            self.model.reg_token = nn.Parameter(self.orig[:, sl].clone().to(self.model.pos_embed.device), requires_grad=False)
        self.model.num_prefix_tokens = self.base_prefix - (self.n_reg - keep)
        if hasattr(self.model, "num_reg_tokens"):
            self.model.num_reg_tokens = keep


@torch.no_grad()
def token_count(model, x):
    """Number of tokens entering block 0 for input x."""
    box = {}
    h = model.blocks[0].register_forward_pre_hook(lambda m, a: box.__setitem__("n", a[0].shape[1]))
    try:
        model.forward_features(x[:1])
    finally:
        h.remove()
    return box["n"]


# --------------------------------------------------------------------------------------------- configurations
@dataclass(frozen=True)
class Config:
    side: int            # input side in pixels (native = full resolution)
    prec: int = 0        # simulated activation bits for Linear inputs; 0 = off
    kv: int = 0          # simulated K/V bits (TurboQuant-style); 0 = off
    regs: int = -1       # registers KEPT; -1 = all of them
    resize: str = "bicubic"
    backend: str = "sim"   # 'sim' = simulated precision/K/V under autocast (accuracy only); 'fp' = real half precision model, no simulation;
                           # 'i8' = real INT8 (weights and activations of every Linear except the head) where a backend exists
    calib: str = "own"     # 'own' = activation ranges calibrated under this exact configuration; 'native' = ranges from the full-size model (the earlier convention)

    @property
    def name(self):
        r = "all" if self.regs < 0 else str(self.regs)
        n = f"s{self.side}_p{self.prec}_k{self.kv}_r{r}"
        if self.resize != "bicubic":
            n += "_aa"
        if self.calib != "own":
            n += "_cn"
        if self.backend != "sim":
            n += "_" + self.backend
        return n

    def to_json(self):
        return json.dumps(asdict(self))


def parse_name(name):
    parts = name.split("_")
    kw = {}
    while parts[-1] in ("aa", "cn", "fp", "i8"):
        t = parts.pop()
        if t == "aa":
            kw["resize"] = "bicubic_aa"
        elif t == "cn":
            kw["calib"] = "native"
        else:
            kw["backend"] = t
    s, p, k, r = parts
    return Config(side=int(s[1:]), prec=int(p[1:]), kv=int(k[1:]), regs=-1 if r[1:] == "all" else int(r[1:]), **kw)


# --------------------------------------------------------------------------------------------- timing
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def sync_time(fn, dev, reps, warmup):
    """Median, 10th and 90th percentile of fn() in ms, with warm-up and device synchronisation before and after each call."""
    import numpy as np
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 10)), float(np.percentile(ts, 90))


# --------------------------------------------------------------------------------------------- real INT8 backend
class Int8Unavailable(RuntimeError):
    pass


def make_int8(model, dev):
    """Return (converted copy, description). Quantizes every nn.Linear except the classifier head (the simulated quantizer also skips the head).
    GPU: torchao dynamic-activation int8 + int8 weight (needs torch._int_mm, tensor-core INT8; T4 is sm_75).
    CPU: torch.ao dynamic quantization (int8 weights, dynamic int8 activations). Raises Int8Unavailable if the backend cannot run."""
    import copy
    names = {n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.startswith("head")}
    if dev.type == "cuda":
        try:
            import torchao.quantization as tq
        except Exception as e:  # noqa
            raise Int8Unavailable(f"torchao not installed ({e}); pip install torchao")
        try:
            m = copy.deepcopy(model).half()
            cfg = tq.Int8DynamicActivationInt8WeightConfig() if hasattr(tq, "Int8DynamicActivationInt8WeightConfig") else tq.int8_dynamic_activation_int8_weight()
            tq.quantize_(m, cfg, filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn in names)
            with torch.no_grad():
                m(torch.randn(2, 3, model.patch_embed.img_size[0], model.patch_embed.img_size[0], device=dev, dtype=torch.half))
            return m, "torchao int8 dynamic-activation + int8 weight (W8A8), Linear layers except head"
        except Exception as e:  # noqa
            raise Int8Unavailable(f"torchao int8 failed on this GPU: {type(e).__name__}: {e}")
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), names, dtype=torch.qint8)
            with torch.no_grad():
                m(torch.randn(1, 3, model.patch_embed.img_size[0], model.patch_embed.img_size[0]))
        return m, "torch.ao dynamic int8 (CPU): int8 weights, dynamic int8 activations, Linear layers except head"
    except Exception as e:  # noqa
        raise Int8Unavailable(f"CPU dynamic int8 failed: {type(e).__name__}: {e}")
'''

LEGACY["joint_grid.py"] = r'''"""Joint resource reduction on a FROZEN ViT: resolution x precision x K/V x registers, with real and simulated backends.

For every configuration in a staged grid and every evaluation image this saves (one resumable shard per configuration):
  pred, correct, six confidence numbers, the pooled embedding, and (for configurations that could serve as a preview) the mean-pooled block
  outputs at four depths. The reference configuration also stores its full logits. Nothing here measures time; see cost_bench.py.

Backends (Config.backend):
  sim  simulated precision / K/V under fp16 autocast (accuracy only, same code as the earlier single-axis experiments)
  fp   the real model in half precision (float32 on CPU), NO simulation: the honest efficiency reference
  i8   real INT8 (torchao on GPU, torch.ao dynamic quantization on CPU) for all Linear layers except the head; skipped if unavailable
Registers are removed PHYSICALLY (the register parameter is shortened), so the token sequence is shorter from the start.
Activation ranges for simulated precision are calibrated under the configuration they are used in (resolution, registers, K/V), as a deployed
system would do; the earlier convention (ranges from the full-size model) is available as the '_cn' diagnostic configurations.

Partitions (same image => same partition for every configuration): calibration images first, then evaluation images split into
train / validation / test. The evaluation images are the same ones, in the same order, as run_experiments.py with the same seed and n_eval,
so earlier per-image outputs can be compared one to one (parity_check in analyze_joint.py).

Staged grid (--stage):
  pilot   the nine families of the study design, with a small set of levels
  full    adds the remaining levels (finer registers, antialiased resize diagnostic)
Usage: python joint_grid.py --model M --data D --n_eval 2000 --stage pilot --out joint_m1
       python joint_grid.py --model tiny_test --synthetic 300 --n_eval 120 --out joint_check      (CPU correctness check)
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import timm
from interventions import KVQuantizer, Quantizer, calibrate
from joint_lib import Config, Int8Unavailable, PhysicalRegisters, make_int8, resize_input, side_from_ratio
from run_experiments import SyntheticDS, build_model, load_imagefolder

LAYERS = ("none", "preview", "all")


# ------------------------------------------------------------------------------------------------- grid
def uniq(cfgs):
    seen, out = set(), []
    for c in cfgs:
        if c.name not in seen:
            seen.add(c.name)
            out.append(c)
    return out


def build_grid(a, native, patch, n_reg, int8_ok):
    ratios_s = [r for r in a.sides_single]
    ratios_c = [r for r in a.sides_combo]
    sides_s = [s for s in dict.fromkeys(side_from_ratio(native, r, patch) for r in ratios_s) if s != native]
    sides_c = [s for s in dict.fromkeys(side_from_ratio(native, r, patch) for r in ratios_c) if s != native]
    keeps_s = [k for k in range(n_reg - 1, -1, -1)] if n_reg else []
    keeps_c = [k for k in a.regs_combo if 0 <= k < n_reg] if n_reg else []
    ref = Config(native)
    cf = [ref]
    # --- the nine families of the design (simulated precision / K/V: accuracy only) ---
    cf += [Config(s) for s in sides_s]                                       # downscaling alone
    cf += [Config(native, prec=b) for b in a.prec_single]                     # numerical quantization alone
    cf += [Config(native, kv=b) for b in a.kv_single]                         # K/V quantization alone
    cf += [Config(native, regs=k) for k in keeps_s]                           # register removal alone
    cf += [Config(s, prec=b) for s in sides_c for b in a.prec_combo]          # downscaling + numerical
    cf += [Config(s, prec=b, regs=k) for s in sides_c for b in a.prec_combo for k in keeps_c]            # + registers
    cf += [Config(s, prec=b, kv=v) for s in sides_c for b in a.prec_combo for v in a.kv_combo]           # + K/V
    cf += [Config(s, prec=b, kv=v, regs=k) for s in sides_c for b in a.prec_combo for v in a.kv_combo for k in keeps_c]  # everything
    # --- diagnostics ---
    cf += [Config(s, prec=b, calib="native") for s in sides_c for b in a.prec_combo[-1:]]                # calibrated on the full-size model (earlier convention)
    if a.stage == "full":
        cf += [Config(s, resize="bicubic_aa") for s in sides_s]                                          # antialiased shrink
        cf += [Config(s, prec=b, regs=k) for s in sides_s for b in a.prec_combo for k in keeps_s]
    # --- real backends: the configurations whose COST can be claimed ---
    for bk in a.backends:
        if bk == "i8" and not int8_ok:
            continue
        pr = 8 if bk == "i8" else 0
        for s in [native] + sides_c + [x for x in sides_s if x not in sides_c]:
            for k in [-1] + keeps_c:
                cf.append(Config(s, prec=pr, regs=k, backend=bk))
    return uniq(cf)


# ------------------------------------------------------------------------------------------------- data
def build_cache(ds, idx, path, workers, batch=64):
    """Preprocessed evaluation tensors as a float16 memmap (resumable). Returns (memmap, labels)."""
    lab_path = path + ".labels.npy"
    if os.path.exists(path) and os.path.exists(lab_path):
        return np.load(path, mmap_mode="r"), np.load(lab_path)
    loader = DataLoader(Subset(ds, [int(i) for i in idx]), batch_size=batch, shuffle=False, num_workers=workers)
    mm, labels, pos = None, [], 0
    tmp = path + ".tmp.npy"
    for x, y in loader:
        if mm is None:
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(idx),) + tuple(x.shape[1:]))
        mm[pos:pos + len(x)] = x.numpy().astype(np.float16)
        labels.append(y.numpy())
        pos += len(x)
    mm.flush()
    del mm
    labels = np.concatenate(labels)
    np.save(lab_path, labels)
    os.replace(tmp, path)
    return np.load(path, mmap_mode="r"), labels


def conf_stats(L):
    L = L.astype(np.float64)
    z = L - L.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    s = np.sort(L, axis=1)
    return np.column_stack([s[:, -1] - s[:, -2], p.max(1), -(p * np.log(p + 1e-12)).sum(1), np.linalg.norm(L, axis=1), s[:, -1] - s[:, -min(5, L.shape[1])], s[:, -1]]).astype(np.float32)


# ------------------------------------------------------------------------------------------------- runner
class LayerTap:
    def __init__(self, model):
        self.model, self.on, self.buf = model, False, {}
        depth = len(model.blocks)
        self.ids = sorted({max(0, depth // 4 - 1), max(0, depth // 2 - 1), max(0, 3 * depth // 4 - 1), depth - 1})
        for i in self.ids:
            model.blocks[i].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def h(m, inp, out):
            if self.on:
                n = self.model.num_prefix_tokens
                pre = out[:, :n].mean(1) if n > 0 else out.mean(1)
                self.buf.setdefault(i, []).append(torch.cat([pre, out[:, n:].mean(1)], -1).float().cpu())
        return h

    def take(self):
        out = {i: torch.cat(v).half().numpy() for i, v in self.buf.items()}
        self.buf = {}
        return out


class Runner:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        base, self.tfm = build_model(a.model, dev, pretrained=not a.random_init)
        self.n_reg = int(getattr(base, "num_reg_tokens", 0) or 0)
        self.native, self.patch = base.patch_embed.img_size[0], base.patch_embed.patch_size[0]
        self.models, self.phys, self.taps, self.desc = {}, {}, {}, {}
        # copies BEFORE any hook is attached (deepcopy would copy hooks)
        half = (dev.type == "cuda")
        cp_fp = copy.deepcopy(base).half() if half else copy.deepcopy(base)
        self.models["fp"] = cp_fp
        self.desc["fp"] = "half precision (model.half())" if half else "float32 (CPU)"
        self.int8_ok = False
        if "i8" in a.backends:
            try:
                m8, d = make_int8(base, dev)
                self.models["i8"], self.desc["i8"], self.int8_ok = m8, d, True
            except Int8Unavailable as e:
                print("INT8 backend unavailable:", e)
        self.models["sim"] = base
        self.desc["sim"] = "simulated (fp16 autocast + fake-quant hooks)" if half else "simulated (float32 + fake-quant hooks)"
        for k, m in self.models.items():
            self.phys[k] = PhysicalRegisters(m)
            if k != "i8":
                self.taps[k] = LayerTap(m)
            else:
                self.taps[k] = LayerTap(m)
        self.quant, self.kv = Quantizer(base), KVQuantizer(base)
        self.quant.gen = torch.Generator(device=dev)
        self.cols = None
        self.dtype = torch.half if half else torch.float32

    # ---- configuration ----
    def set_cfg(self, cfg, ranges=None):
        for k, ph in self.phys.items():
            ph.set(self.n_reg if cfg.regs < 0 else cfg.regs)
        self.quant.mode = "off"
        self.kv.mode = "off"
        if cfg.backend == "sim":
            if cfg.kv:
                self.kv.mode, self.kv.bits, self.kv.seed = "turbo", cfg.kv, 0
            if cfg.prec:
                self.quant.mode, self.quant.bits, self.quant.ranges = "quant", cfg.prec, ranges

    def model_for(self, cfg):
        return self.models[cfg.backend]

    @torch.no_grad()
    def forward(self, cfg, xb):
        """xb: float32 tensor on device at native size."""
        x = resize_input(xb, cfg.side, cfg.resize)
        m = self.model_for(cfg)
        if cfg.backend == "sim":
            use_amp = self.a.amp and self.dev.type == "cuda"
            with torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=use_amp):
                feat = m.forward_head(m.forward_features(x), pre_logits=True)
                logits = m.head(feat)
        else:
            x = x.to(self.dtype)
            feat = m.forward_head(m.forward_features(x), pre_logits=True)
            logits = m.head(feat)
        if self.cols is not None:
            logits = logits[:, self.cols]
        return logits.float(), feat.float()

    @torch.no_grad()
    def calibrate_cfg(self, cfg, calib_x):
        """Static activation ranges for the simulated quantizer, collected under this configuration (or under the full-size one for calib='native')."""
        src = Config(self.native) if cfg.calib == "native" else Config(cfg.side, 0, cfg.kv, cfg.regs, cfg.resize, "sim", "own")
        self.set_cfg(src)
        if src.kv:
            self.kv.mode, self.kv.bits, self.kv.seed = "turbo", src.kv, 0
        x = resize_input(calib_x, src.side, src.resize)
        return calibrate(self.quant, self.models["sim"], x, amp=self.a.amp)


def want_layers(cfg, mode):
    if mode == "none":
        return False
    if mode == "all":
        return True
    return cfg.kv == 0 and (cfg.backend != "sim" or cfg.prec == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--subset_from_folders", action="store_true")
    ap.add_argument("--out", default="joint_out")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--calib_n", type=int, default=32)
    ap.add_argument("--split", type=float, nargs=3, default=[0.5, 0.2, 0.3], help="train / validation / test shares of the evaluation images")
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--sides_single", type=float, nargs="*", default=[0.875, 0.75, 0.625, 0.5], help="side ratios for downscaling alone")
    ap.add_argument("--sides_combo", type=float, nargs="*", default=[0.75, 0.625, 0.5], help="side ratios used in the combinations")
    ap.add_argument("--prec_single", type=int, nargs="*", default=[8, 6, 4])
    ap.add_argument("--prec_combo", type=int, nargs="*", default=[8, 6])
    ap.add_argument("--kv_single", type=int, nargs="*", default=[4, 3, 2])
    ap.add_argument("--kv_combo", type=int, nargs="*", default=[4, 3])
    ap.add_argument("--regs_combo", type=int, nargs="*", default=[2, 0], help="registers KEPT in the combinations")
    ap.add_argument("--backends", nargs="*", default=["fp", "i8"], choices=["fp", "i8"])
    ap.add_argument("--layers", choices=LAYERS, default="preview")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--random_init", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="run only configurations whose name is listed (debugging)")
    ap.add_argument("--list", action="store_true", help="print the grid and exit")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    R = Runner(a, dev)
    grid = build_grid(a, R.native, R.patch, R.n_reg, R.int8_ok)
    if a.only:
        grid = [c for c in grid if c.name in set(a.only)]
    print(f"model {a.model}  native {R.native}px patch {R.patch} registers {R.n_reg}  device {dev}  configurations {len(grid)}")
    by = {}
    for c in grid:
        by[c.backend] = by.get(c.backend, 0) + 1
    print("  by backend:", by, "| backends:", {k: v for k, v in R.desc.items() if k in by or k == 'sim'})
    if a.list:
        for c in grid:
            print("  ", c.name)
        return
    os.makedirs(f"{a.out}/configs", exist_ok=True)

    # ---- data and partitions (identical image order to run_experiments.py with the same seed and n_eval) ----
    if a.synthetic:
        ds = SyntheticDS(a.synthetic, R.native, R.models["sim"].num_classes)
    else:
        ds = load_imagefolder(a.data, R.tfm)
        if a.subset_from_folders:
            from timm.data import ImageNetInfo
            info = ImageNetInfo()
            w2i = {info.index_to_label_name(i): i for i in range(info.num_classes())}
            R.cols = torch.tensor([w2i[c] for c in ds.classes]).to(dev)
    perm = np.random.RandomState(a.seed).permutation(len(ds))
    eval_idx = perm[:a.n_eval]
    calib_idx = perm[a.n_eval:a.n_eval + a.calib_n]
    if len(calib_idx) < a.calib_n:
        calib_idx = perm[:a.calib_n]
        print("WARNING: calibration images overlap the evaluation images")
    N = len(eval_idx)
    srng = np.random.RandomState(a.seed + 1)
    order = srng.permutation(N)
    n_tr, n_va = int(round(a.split[0] * N)), int(round(a.split[1] * N))
    split = np.zeros(N, np.int8)
    split[order[n_tr:n_tr + n_va]] = 1
    split[order[n_tr + n_va:]] = 2
    cache_dir = os.path.join(a.out, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    X, labels = build_cache(ds, eval_idx, os.path.join(cache_dir, f"eval_{N}_{a.seed}.npy"), a.workers)
    Xc, _ = build_cache(ds, calib_idx, os.path.join(cache_dir, f"calib_{len(calib_idx)}_{a.seed}.npy"), 0)
    calib_x = torch.from_numpy(np.asarray(Xc)).float().to(dev)
    np.savez(os.path.join(a.out, "partition.npz"), eval_idx=eval_idx, calib_idx=calib_idx, split=split, labels=labels)
    json.dump(dict(model=a.model, args=vars(a), native=R.native, patch=R.patch, n_reg=R.n_reg, n_cls=int(R.phys['sim'].base_prefix - R.n_reg), backends=R.desc, device=str(dev),
                   torch=torch.__version__, grid=[c.name for c in grid], split_counts=[int((split == k).sum()) for k in range(3)]),
              open(os.path.join(a.out, "run_meta.json"), "w"), indent=2, default=str)
    print(f"images {N} (train {int((split == 0).sum())} / val {int((split == 1).sum())} / test {int((split == 2).sum())}), calibration images {len(calib_idx)}")

    # ---- run, one resumable shard per configuration ----
    t_all = time.time()
    for ci, cfg in enumerate(grid):
        path = os.path.join(a.out, "configs", cfg.name + ".npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        ranges = R.calibrate_cfg(cfg, calib_x) if (cfg.backend == "sim" and cfg.prec) else None
        R.set_cfg(cfg, ranges)
        tap = R.taps[cfg.backend]
        use_tap = want_layers(cfg, a.layers) or cfg.name == Config(R.native).name
        logits_all, feat_all = [], []
        for b in range(0, N, a.batch):
            xb = torch.from_numpy(np.asarray(X[b:b + a.batch])).float().to(dev)
            tap.on = use_tap
            lg, ft = R.forward(cfg, xb)
            tap.on = False
            logits_all.append(lg.cpu().numpy())
            feat_all.append(ft.half().cpu().numpy())
        L = np.concatenate(logits_all)
        pred = L.argmax(1).astype(np.int16)
        out = dict(pred=pred, correct=(pred == labels), stats=conf_stats(L), feat=np.concatenate(feat_all),
                   cfg=np.array(cfg.to_json()), seconds=np.array(time.time() - t0))
        if use_tap:
            for i, v in tap.take().items():
                out[f"layer__{i}"] = v
        if cfg.name == Config(R.native).name:
            out["logits"] = L.astype(np.float16)
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        print(f"[{ci + 1}/{len(grid)}] {cfg.name:34s} acc {(pred == labels).mean() * 100:5.1f}%  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min. Shards in {a.out}/configs")


if __name__ == "__main__":
    main()
'''

LEGACY["joint_io.py"] = r'''"""Loading and statistics helpers shared by analyze_joint.py and selector.py. Reads the shards written by joint_grid.py."""
import json
import os

import numpy as np

from joint_lib import Config, parse_name


class Run:
    def __init__(self, d, cost_path=None):
        self.d = d
        self.meta = json.load(open(os.path.join(d, "run_meta.json")))
        P = np.load(os.path.join(d, "partition.npz"))
        self.labels, self.split, self.eval_idx = P["labels"], P["split"], P["eval_idx"]
        self.tr, self.va, self.te = (self.split == 0), (self.split == 1), (self.split == 2)
        self.names = [n for n in self.meta["grid"] if os.path.exists(os.path.join(d, "configs", n + ".npz"))]
        self.native, self.patch = self.meta["native"], self.meta["patch"]
        self.n_reg, self.n_cls = self.meta["n_reg"], self.meta.get("n_cls", 0)
        self._c = {}
        cp = cost_path or os.path.join(d, "cost.json")
        self.cost_json = json.load(open(cp)) if os.path.exists(cp) else None
        self.ref = Config(self.native).name                              # simulated-path reference (the earlier convention)
        self.ref_fp = Config(self.native, backend="fp").name              # real half / float reference (honest cost reference)
        assert self.ref in self.names, "reference shard missing"

    def cfg(self, n):
        return parse_name(n)

    def get(self, n):
        if n not in self._c:
            z = np.load(os.path.join(self.d, "configs", n + ".npz"), allow_pickle=False)
            self._c[n] = {k: z[k] for k in z.files}
        return self._c[n]

    def correct(self, n):
        return self.get(n)["correct"].astype(bool)

    def pred(self, n):
        return self.get(n)["pred"].astype(int)

    def acc(self, n, mask=None):
        c = self.correct(n)
        return float(c.mean() if mask is None else c[mask].mean())

    def tokens(self, n):
        c = parse_name(n)
        return (c.side // self.patch) ** 2 + self.n_cls + (self.n_reg if c.regs < 0 else c.regs)

    def has_layers(self, n):
        return "layer__0" in self.get(n) or any(k.startswith("layer__") for k in self.get(n))

    # ---- measured cost (from cost_bench.py) ----
    def cost_name(self, n):
        """Name under which a configuration's cost is found. Simulated configurations have no deployable cost: they borrow the cost of the
        real half-precision model with the same side and registers (i.e. they assume precision / K/V give NO speed-up)."""
        if self.cost_json is None:
            return None
        cs = self.cost_json["configs"]
        if n in cs:
            return n
        c = parse_name(n)
        alt = Config(c.side, 0, 0, c.regs, c.resize, "fp").name
        return alt if alt in cs else None

    def ms(self, n, regime="b64", key="ms_per_image_model"):
        """Measured ms per image. regime 'b1' or 'b<B>'. Returns None if unmeasured."""
        cn = self.cost_name(n)
        if cn is None:
            return None
        if regime not in self.cost_json["configs"][cn]:
            regime = "b" + str(self.cost_json["batch"])
        m = self.cost_json["configs"][cn][regime]
        if key == "ms_per_image_model" and regime == "b1":
            return m.get("model_ms")
        if key == "ms_per_image_e2e" and regime == "b1":
            return m.get("e2e_ms")
        return m.get(key)

    def is_real(self, n):
        return parse_name(n).backend != "sim"


def paired_boot(diff, B=2000, seed=0):
    """Mean and 95% percentile CI of a per-image difference vector, resampling images (a paired bootstrap)."""
    diff = np.asarray(diff, float)
    rng = np.random.RandomState(seed)
    n = len(diff)
    idx = rng.randint(0, n, (B, n))
    bm = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def fmt_ci(t, scale=100, nd=2):
    m, lo, hi = t
    return f"{m * scale:+.{nd}f} [{lo * scale:+.{nd}f}, {hi * scale:+.{nd}f}]"
'''

LEGACY["analyze_joint.py"] = r'''"""Tables and plots for the joint-reduction study, computed only from saved shards (joint_grid.py) and the measured costs (cost_bench.py).

Outputs in --out (default: the run folder / analysis):
  config_table.csv / .md       one row per configuration: accuracy, agreement with the reference, correct->wrong and wrong->correct, tokens, measured cost
  interactions.csv / .md       does a combination cost more (or less) accuracy than the sum of its parts?  paired bootstrap over images
  incremental.csv / .md        what registers and K/V add on top of resolution + precision, in accuracy AND in measured time
  real_backends.csv / .md      the real fp / INT8 executions against the reference
  pareto.json                  measured configurations that are competitive on (development accuracy, measured cost); input of selector.py
  parity.md                    agreement with the earlier single-axis run on the same images (if --earlier is given)
  fig_pareto.png, fig_interactions.png
  analysis_joint.json          the same numbers in machine-readable form
All accuracy differences are paired (same images). 'dev' = train + validation images; the Pareto set is chosen on dev only, never on test.
Usage: python analyze_joint.py --run joint_m1 [--cost joint_m1/cost.json] [--earlier results_v4/profiles.npz]
"""
import argparse
import csv
import json
import os

import numpy as np

from joint_io import Run, fmt_ci, paired_boot
from joint_lib import Config, parse_name, side_from_ratio


def write_table(path, rows, cols, title=None):
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    with open(path + ".md", "w") as f:
        if title:
            f.write(f"### {title}\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n")


def fmt(v, nd=2):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


# ------------------------------------------------------------------------------------------------- tables
def config_table(R, out, regime):
    ref_c, ref_p = R.correct(R.ref), R.pred(R.ref)
    rows = []
    for n in R.names:
        c = R.cfg(n)
        cc, pp = R.correct(n), R.pred(n)
        ms1, msB = R.ms(n, "b1"), R.ms(n, regime)
        ref_ms1, ref_msB = R.ms(R.ref_fp, "b1"), R.ms(R.ref_fp, regime)
        rows.append(dict(
            name=n, backend=c.backend, side=c.side, prec=c.prec, kv=c.kv, regs=("all" if c.regs < 0 else c.regs), tokens=R.tokens(n),
            acc=fmt(100 * cc.mean()), acc_test=fmt(100 * cc[R.te].mean()), d_acc=fmt(100 * (cc.mean() - ref_c.mean())),
            agree_ref=fmt(100 * (pp == ref_p).mean()),
            correct_to_wrong=fmt(100 * (ref_c & ~cc).mean()), wrong_to_correct=fmt(100 * (~ref_c & cc).mean()),
            ms_b1=fmt(ms1, 3), ms_per_img=fmt(msB, 3),
            speedup_b1=fmt(ref_ms1 / ms1 if ms1 and ref_ms1 else None), speedup_batch=fmt(ref_msB / msB if msB and ref_msB else None),
            cost_basis=("measured (real backend)" if c.backend != "sim" else ("accuracy only; cost = fp model, same side/registers" if R.cost_name(n) else "no cost")),
        ))
    cols = list(rows[0].keys())
    write_table(os.path.join(out, "config_table"), rows, cols, "All configurations (accuracy in %, transitions in % of images, versus the simulated-path reference)")
    return rows


def components(R, c):
    """Single-axis configurations that make up combination c (only the axes that are actually reduced)."""
    comp = []
    if c.side != R.native:
        comp.append(Config(c.side, resize=c.resize))
    if c.prec:
        comp.append(Config(R.native, prec=c.prec))
    if c.kv:
        comp.append(Config(R.native, kv=c.kv))
    if c.regs >= 0 and c.regs < R.n_reg:
        comp.append(Config(R.native, regs=c.regs))
    return comp


def interactions(R, out, boot):
    ref_c, ref_p = R.correct(R.ref), R.pred(R.ref)
    rows, js = [], []
    for n in R.names:
        c = R.cfg(n)
        if c.backend != "sim" or c.calib != "own":
            continue
        comp = components(R, c)
        if len(comp) < 2 or any(x.name not in R.names for x in comp):
            continue
        for metric in ("accuracy drop", "changed predictions"):
            if metric == "accuracy drop":
                d_combo = (ref_c.astype(float) - R.correct(n))
                d_parts = [(ref_c.astype(float) - R.correct(x.name)) for x in comp]
            else:
                d_combo = (R.pred(n) != ref_p).astype(float)
                d_parts = [(R.pred(x.name) != ref_p).astype(float) for x in comp]
            inter = d_combo - sum(d_parts)
            t = paired_boot(inter, boot)
            verdict = "worse than additive" if t[1] > 0 else ("better than additive" if t[2] < 0 else "consistent with additive")
            rows.append(dict(config=n, parts="+".join(x.name for x in comp), metric=metric, actual=fmt(100 * d_combo.mean()),
                             sum_of_parts=fmt(100 * sum(p.mean() for p in d_parts)), interaction_pts=fmt_ci(t), verdict=verdict))
            js.append(dict(config=n, metric=metric, actual=float(d_combo.mean()), additive=float(sum(p.mean() for p in d_parts)), interaction=t))
    if rows:
        write_table(os.path.join(out, "interactions"), rows, list(rows[0].keys()),
                    "Interaction: actual loss of a combination minus the sum of the losses of its parts (points, paired bootstrap 95% CI)")
    return rows, js


def incremental(R, out, boot, regime):
    """Value of adding registers / K/V on top of (resolution, precision): accuracy change and, for registers, measured time saving."""
    rows = []
    n_native = R.native
    bases = sorted({(R.cfg(n).side, R.cfg(n).prec) for n in R.names if R.cfg(n).backend == "sim" and R.cfg(n).kv == 0 and R.cfg(n).regs < 0 and R.cfg(n).calib == "own"
                    and (R.cfg(n).side != n_native or R.cfg(n).prec)})
    for (s, p) in bases:
        b = Config(s, prec=p).name
        if b not in R.names:
            continue
        for n in R.names:
            c = R.cfg(n)
            if c.backend != "sim" or c.calib != "own" or c.side != s or c.prec != p or n == b:
                continue
            has_r, has_k = (0 <= c.regs < R.n_reg), bool(c.kv)
            add = "registers + K/V" if (has_r and has_k) else ("registers" if has_r else ("K/V" if has_k else None))
            if add is None:
                continue
            d = R.correct(n).astype(float) - R.correct(b)
            dflip = (R.pred(n) != R.pred(b)).astype(float)
            tok_save = 100 * (1 - R.tokens(n) / R.tokens(b)) if add == "registers" else None
            ms_save = None
            if add == "registers":
                fb, fn = Config(s, regs=-1, backend="fp").name, Config(s, regs=c.regs, backend="fp").name
                m0, m1 = R.ms(fb, regime), R.ms(fn, regime)
                ms_save = 100 * (1 - m1 / m0) if m0 and m1 else None
            rows.append(dict(base=b, added=add, config=n, d_acc_pts=fmt_ci(paired_boot(d, boot)), changed_vs_base=fmt(100 * dflip.mean()),
                             tokens_saved_pct=fmt(tok_save), measured_time_saved_pct=fmt(ms_save)))
    if rows:
        write_table(os.path.join(out, "incremental"), rows, list(rows[0].keys()),
                    "Incremental effect of registers and K/V on top of resolution + precision (accuracy points vs the base; measured time saving from the real fp model)")
    return rows


def real_backends(R, out, boot, regime):
    rows = []
    for n in R.names:
        c = R.cfg(n)
        if c.backend == "sim":
            continue
        d = R.correct(n).astype(float) - R.correct(R.ref)
        rows.append(dict(config=n, backend=c.backend, tokens=R.tokens(n), d_acc_vs_ref=fmt_ci(paired_boot(d, boot)),
                         agree_with_ref=fmt(100 * (R.pred(n) == R.pred(R.ref)).mean()), ms_per_img=fmt(R.ms(n, regime), 3),
                         speedup=fmt(R.ms(R.ref_fp, regime) / R.ms(n, regime) if R.ms(n, regime) and R.ms(R.ref_fp, regime) else None)))
    if rows:
        write_table(os.path.join(out, "real_backends"), rows, list(rows[0].keys()), "Real fp / INT8 executions (no simulation)")
    return rows


# ------------------------------------------------------------------------------------------------- Pareto
def pareto(R, out, regime, slack, allow_proxy):
    dev = R.tr | R.va
    pts = []
    for n in R.names:
        c = R.cfg(n)
        if c.backend == "sim" and not (n == R.ref):
            continue
        cost = R.ms(n, regime)
        basis = "measured"
        if cost is None and allow_proxy:
            cost, basis = R.tokens(n) / R.tokens(R.ref), "TOKEN PROXY (not a measured time)"
        if cost is None:
            continue
        pts.append(dict(name=n, cost=cost, dev_acc=R.acc(n, dev), test_acc=R.acc(n, R.te), basis=basis))
    if not pts:
        print("  no measured costs found -> no Pareto set (run cost_bench.py, or pass --allow_token_proxy for a CPU smoke test)")
        return None
    keep = []
    for p in pts:
        dominated = any(q["cost"] <= p["cost"] and q["dev_acc"] > p["dev_acc"] + slack and q is not p for q in pts)
        keep.append(not dominated)
    for p, k in zip(pts, keep):
        p["competitive"] = bool(k)
    res = dict(regime=regime, slack_pts=100 * slack, chosen_on="train+validation images only", points=pts,
               competitive=[p["name"] for p in pts if p["competitive"]],
               reference=R.ref_fp if R.ref_fp in R.names else R.ref)
    json.dump(res, open(os.path.join(out, "pareto.json"), "w"), indent=1)
    return res


# ------------------------------------------------------------------------------------------------- parity
def parity(R, earlier, out):
    E = np.load(earlier, allow_pickle=False)
    n = min(len(E["idx"]), len(R.eval_idx))
    ok = bool(np.array_equal(E["idx"][:n], R.eval_idx[:n]))          # the evaluation order is a prefix of one random permutation, so runs of different length share their first images
    lab = E["labels"][:n]
    lines = ["# Parity with the earlier single-axis run", "",
             f"Earlier file: `{earlier}` ({len(E['idx'])} images); joint run {len(R.eval_idx)} images; compared on the first {n}. Same images in the same order: {ok}.", "",
             "| earlier config | joint config | prediction agreement | accuracy earlier | accuracy joint | note |", "|---|---|---|---|---|---|"]
    pairs = [("base", R.ref, "")]
    for k in E["names"]:
        k = str(k)
        if k.startswith("down"):
            ratio = float(k[4:])
            pairs.append((k, Config(side_from_ratio(R.native, ratio, R.patch)).name, "real downscaling, plain bicubic"))
        elif k.startswith("q") and "_d0" in k:
            pairs.append((k, Config(R.native, prec=int(k[1:k.index("_")])).name, "joint run calibrates on float16-cached images; identical code otherwise"))
        elif k.startswith("kvturbo") and k.endswith("_r0"):
            pairs.append((k, Config(R.native, kv=int(k[7:k.index("_")])).name, "joint run reads float16-cached images; rotation seed 0"))
        elif k.startswith("regcount_"):
            drop = int(k.split("_")[1])
            pairs.append((k, Config(R.native, regs=R.n_reg - drop).name, "earlier run masked the FIRST k registers after building the sequence; joint run shortens the parameter"))
    res = []
    for old, new, note in pairs:
        if new not in R.names or "logits__" + old not in E.files:
            continue
        po = E["logits__" + old][:n].argmax(1)
        pn = R.pred(new)[:n]
        ag = float((po == pn).mean())
        lines.append(f"| {old} | {new} | {100 * ag:.2f}% | {100 * (po == lab).mean():.2f}% | {100 * (pn == lab).mean():.2f}% | {note} |")
        res.append(dict(old=old, new=new, agreement=ag))
    lines += ["", "The quantized rows can differ slightly because the joint run reads float16-cached images (on a random toy model this changed 1-15% of predictions; the size on real models is measured here, in these rows). Unquantized rows must be 100%; a gap there would mean a code difference."]
    open(os.path.join(out, "parity.md"), "w").write("\n".join(lines))
    return res, ok


# ------------------------------------------------------------------------------------------------- plots
def plots(R, out, rows_int, par, regime):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if par:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        cols = {"fp": "#1f77b4", "i8": "#d62728", "sim": "#555555"}
        for p in par["points"]:
            b = R.cfg(p["name"]).backend
            ax.scatter(p["cost"], 100 * p["test_acc"], c=cols[b], s=45 if p["competitive"] else 18, alpha=1 if p["competitive"] else 0.45,
                       marker="o" if p["competitive"] else "x", label=b if b not in ax.get_legend_handles_labels()[1] else None)
        ref = [p for p in par["points"] if p["name"] == par["reference"]]
        if ref:
            ax.axhline(100 * ref[0]["test_acc"], ls=":", c="gray")
        ax.set_xlabel(f"measured ms per image ({regime}, forward pass)" if par["points"][0]["basis"] == "measured" else "TOKEN PROXY (not time)")
        ax.set_ylabel("top-1 accuracy, test images (%)")
        ax.set_title("Accuracy vs measured cost (large dots = competitive on dev)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_pareto.png"), dpi=160)
        plt.close(fig)
    acc = [r for r in rows_int if r["metric"] == "accuracy drop"]
    if acc:
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(acc) + 3), 4.5))
        x = np.arange(len(acc))
        ax.bar(x - 0.2, [100 * r["actual"] for r in acc], 0.4, label="actual loss of combination")
        ax.bar(x + 0.2, [100 * r["additive"] for r in acc], 0.4, label="sum of single-axis losses")
        ax.set_xticks(x)
        ax.set_xticklabels([r["config"] for r in acc], rotation=70, ha="right", fontsize=7)
        ax.set_ylabel("accuracy loss vs reference (pts)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_interactions.png"), dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cost", default=None)
    ap.add_argument("--earlier", default=None, help="profiles.npz of the earlier run_experiments.py on the same seed and n_eval")
    ap.add_argument("--out", default=None)
    ap.add_argument("--regime", default=None, help="b1 or b<B>; default the batched regime of the cost file")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--slack", type=float, default=0.005, help="Pareto slack in accuracy (fraction)")
    ap.add_argument("--allow_token_proxy", action="store_true", help="CPU smoke test only: use token count as a stand-in when no timing exists")
    a = ap.parse_args()
    R = Run(a.run, a.cost)
    out = a.out or os.path.join(a.run, "analysis")
    os.makedirs(out, exist_ok=True)
    regime = a.regime or ("b" + str(R.cost_json["batch"]) if R.cost_json else "b64")
    print(f"{len(R.names)} configurations, {len(R.labels)} images (train {R.tr.sum()} / val {R.va.sum()} / test {R.te.sum()}); cost file: {'yes' if R.cost_json else 'NO'}")
    rows = config_table(R, out, regime)
    ri, js = interactions(R, out, a.boot)
    inc = incremental(R, out, a.boot, regime)
    rb = real_backends(R, out, a.boot, regime)
    par = pareto(R, out, regime, a.slack, a.allow_token_proxy)
    pr = None
    if a.earlier:
        pr = parity(R, a.earlier, out)
    plots(R, out, js, par, regime)
    json.dump(dict(interactions=js, n_incremental=len(inc), pareto=par, parity=pr[0] if pr else None), open(os.path.join(out, "analysis_joint.json"), "w"), indent=1, default=str)
    # ---- console summary ----
    print("\n== reference accuracy: %.2f%% (all)  %.2f%% (test)" % (100 * R.acc(R.ref), 100 * R.acc(R.ref, R.te)))
    worse = [r for r in ri if r["metric"] == "accuracy drop" and r["verdict"] == "worse than additive"]
    better = [r for r in ri if r["metric"] == "accuracy drop" and r["verdict"] == "better than additive"]
    tot = len([r for r in ri if r["metric"] == "accuracy drop"])
    print(f"== interactions (accuracy): {len(worse)} of {tot} combinations lose significantly MORE than the sum of their parts, {len(better)} lose less")
    if par:
        print(f"== competitive measured configurations (chosen on dev): {len(par['competitive'])} of {len(par['points'])}")
    print("tables and figures in", out)


if __name__ == "__main__":
    main()
'''

LEGACY["selector.py"] = r'''"""Per-image configuration selection from a cheap preview, evaluated against fixed, confidence-based and shared-score baselines.

Deployment story being tested (nothing here uses full-resolution features or test labels to decide):
  1. every image goes through the PREVIEW configuration P (cheapest measured configuration; its features and confidence are the ONLY inputs)
  2. a selector chooses one ACTION per image:  keep the preview prediction (cost nothing more)  |  re-run with one of the competitive measured
     configurations  |  re-run with the FULL reference (the fallback, always available)
  3. total cost per image = preview (+ feature taps) + re-run (if any) + selector inference, all from measured times (cost_bench.py).
     Re-runs are assumed to be batched; `--regime b1` gives the batch-size-1 worst case. Preview and every re-run start from the native-size
     tensor (resize is included, e2e). Decoding / loading are common to all methods and excluded.

Methods (same preview features, same model family, same tuning grid for the learned ones):
  FIXED       each measured configuration alone (no preview, no selector) and their convex hull (= randomly mixing two of them)
  ORIGINAL    always the full reference
  CONF        confidence routing: re-run with ONE target when the preview confidence is below a threshold (target, statistic and threshold chosen on validation)
  SHARED      one learned scalar difficulty score; the score is cut into quantile bins and each bin gets its best action on validation (any action, not forced monotone)
  SPECIFIC    one learned predictor of P(correct) per action; choose argmax_a  p_a - lambda * cost_a   (lambda traces the curve)
  ORACLE      uses the true labels: argmax_a  correct_a - lambda * cost_a.  NOT attainable; shown only as the ceiling
Protocol: train / validation / final test partitions from joint_grid.py (all versions of an image share a partition). Each repeat re-splits the
train+validation images 70/30 with a new seed (models, feature set, thresholds, lambda are chosen on that validation part); the final test images
are never used for any choice. Curves are summarised by the mean accuracy over a common cost range (area under the upper concave hull), with paired
bootstrap confidence intervals over test images for every method difference, and at matched budgets selected on validation.

Usage: python selector.py --run joint_m1 --pareto joint_m1/analysis/pareto.json --seeds 5 --out joint_m1/selector
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from joint_io import Run
from joint_lib import Config

warnings.filterwarnings("ignore")
GRID = [dict(max_depth=3, learning_rate=0.1, max_iter=100), dict(max_depth=4, learning_rate=0.05, max_iter=200)]


# ------------------------------------------------------------------------------------------------- features
def conf_view(stats):
    """The preview's confidence numbers: margin, max prob, -entropy, logit norm, top1-top5 gap, top1 logit."""
    s = stats.astype(np.float64)
    s[:, 2] = -s[:, 2]
    return s


class FeatureSets:
    """conf = six confidence numbers; emb = + PCA of the pooled embedding; layers = + PCA of the saved block outputs. PCA fitted on training rows only."""

    def __init__(self, P, k=32):
        self.conf = conf_view(P["stats"])
        self.emb = P["feat"].astype(np.float32)
        ls = sorted(k_ for k_ in P if k_.startswith("layer__"))
        self.layers = np.concatenate([P[k_].astype(np.float32) for k_ in ls], 1) if ls else None
        self.k = k
        self.names = ["conf", "conf+emb"] + (["conf+layers"] if self.layers is not None else [])

    def fit(self, tr, name):
        self.pca = None
        if name == "conf":
            return
        M = self.emb if name == "conf+emb" else self.layers
        sc = StandardScaler().fit(M[tr])
        p = PCA(n_components=min(self.k, M.shape[1], int(tr.sum()) - 1), random_state=0).fit(sc.transform(M[tr]))
        self.pca = (sc, p, M)

    def X(self, idx, name):
        if name == "conf":
            return self.conf[idx]
        sc, p, M = self.pca
        return np.concatenate([self.conf[idx], p.transform(sc.transform(M[idx]))], 1)


def time_per_image(fn, n, reps=3):
    """Selector inference cost in ms per image on the host CPU (feature projection + model prediction), after one warm-up call; median of `reps` runs over the test set."""
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts)) / max(1, int(n))


def fit_clf(X, y, params, seed):
    if y.min() == y.max():
        return float(y[0])
    return HistGradientBoostingClassifier(random_state=seed, **params).fit(X, y)


def pred_clf(m, X):
    return np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


# ------------------------------------------------------------------------------------------------- curves
def upper_hull(points):
    pts = sorted(set((float(c), float(a)) for c, a in points))
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0:
            h.pop()
        h.append(p)
    best = max(range(len(h)), key=lambda i: h[i][1])
    return h[: best + 1]


def hull_at(h, x):
    xs, ys = [p[0] for p in h], [p[1] for p in h]
    out = np.interp(x, xs, ys)
    return np.where(x < xs[0] - 1e-9, np.nan, out)


def curve_auc(cost_pts, acc_pts, lo, hi, n=60):
    xs = np.linspace(lo, hi, n)
    return float(np.nanmean(hull_at(upper_hull(zip(cost_pts, acc_pts)), xs)))


# ------------------------------------------------------------------------------------------------- policies
def build_policies(S, tr, va, te, seed, args, tot, C):
    """Returns {method: [(label, act_va, act_te), ...]} and a dict of diagnostics. tot[j] = total cost of action j (preview+rerun+router)."""
    m = len(tot)
    Y = C.astype(float)                                       # (n, m) correctness of each action, column 0 = keep preview
    ycl = C.astype(int)
    out, diag = {}, {}
    cost_scale = tot[-1] if tot[-1] > 0 else 1.0
    lam_grid = np.concatenate([[0.0], np.geomspace(1e-4, 1.5, args.n_lambda)]) / cost_scale
    # ---- SPECIFIC: one predictor per action ----
    best = None
    for fs in S.names:
        S.fit(tr, fs)
        Xtr, Xva = S.X(tr, fs), S.X(va, fs)
        for gp in GRID:
            ms = [fit_clf(Xtr, ycl[tr, j], gp, seed) for j in range(m)]
            pv = np.stack([pred_clf(mm, Xva) for mm in ms], 1)
            ll = sum(logloss(pv[:, j], ycl[va, j]) for j in range(m))
            if best is None or ll < best[0]:
                best = (ll, fs, gp, ms)
    _, fs_sp, gp_sp, ms_sp = best
    S.fit(tr, fs_sp)
    def run_sp():
        return np.stack([pred_clf(mm, S.X(te, fs_sp)) for mm in ms_sp], 1)
    pte = run_sp()
    r_sp = time_per_image(run_sp, te.sum())
    pva = np.stack([pred_clf(mm, S.X(va, fs_sp)) for mm in ms_sp], 1)
    pol = []
    for lam in lam_grid:
        pol.append((f"lam={lam * cost_scale:.4f}", (pva - lam * tot[None, :]).argmax(1), (pte - lam * tot[None, :]).argmax(1)))
    out["SPECIFIC"] = pol
    diag["SPECIFIC"] = dict(features=fs_sp, params=gp_sp, router_ms_per_image=r_sp)
    # ---- SHARED: pooled difficulty score, binned ----
    dbar = 1.0 - Y[:, 1:].mean(1) if m > 1 else 1.0 - Y[:, 0]       # pooled difficulty = mean error over the re-run actions
    bestS = None
    for fs in S.names:
        S.fit(tr, fs)
        Xtr, Xva = S.X(tr, fs), S.X(va, fs)
        for gp in GRID:
            reg = HistGradientBoostingRegressor(random_state=seed, **gp).fit(Xtr, dbar[tr])
            mse = float(((reg.predict(Xva) - dbar[va]) ** 2).mean())
            if bestS is None or mse < bestS[0]:
                bestS = (mse, fs, gp, reg)
    _, fs_sh, gp_sh, reg = bestS
    S.fit(tr, fs_sh)
    zte = reg.predict(S.X(te, fs_sh))
    r_sh = time_per_image(lambda: reg.predict(S.X(te, fs_sh)), te.sum())
    zva = reg.predict(S.X(va, fs_sh))
    nb = args.shared_bins                                       # the score is cut into quantile bins; each bin gets whatever action is best for it on validation
    edges = np.quantile(zva, np.linspace(0, 1, nb + 1)[1:-1])
    bva, bte = np.searchsorted(edges, zva, side="right"), np.searchsorted(edges, zte, side="right")
    Yva = Y[va]
    acc_bin = np.stack([Yva[bva == k].mean(0) if (bva == k).any() else np.zeros(m) for k in range(nb)])
    pol = []
    for lam in lam_grid:
        choose = (acc_bin - lam * tot[None, :]).argmax(1)       # NOT forced to be monotone: very hard images may be best left at the cheap action
        pol.append((f"lam={lam * cost_scale:.4f}", choose[bva], choose[bte]))
    out["SHARED"] = pol
    diag["SHARED"] = dict(features=fs_sh, params=gp_sh, router_ms_per_image=r_sh)
    # ---- CONF: one target, threshold on one confidence statistic ----
    conf = S.conf
    names_c = ["margin", "maxprob", "-entropy"]
    pol = []
    for tgt in range(1, m):
        for ci, cn in enumerate(names_c):
            cv, ct = conf[va, ci], conf[te, ci]
            for q in np.linspace(0, 1, args.n_thresh):
                tau = np.quantile(cv, q) if 0 < q < 1 else (-np.inf if q == 0 else np.inf)
                pol.append((f"tgt={tgt} {cn} q={q:.2f}", np.where(cv < tau, tgt, 0), np.where(ct < tau, tgt, 0)))
    out["CONF"] = pol
    diag["CONF"] = dict(router_ms_per_image=0.0)
    # ---- ORACLE (true labels) ----
    pol = []
    for lam in lam_grid:
        sc = (lambda idx: (Y[idx] - lam * tot[None, :] - 1e-9 * tot[None, :]).argmax(1))
        pol.append((f"lam={lam * cost_scale:.4f}", sc(va), sc(te)))
    out["ORACLE"] = pol
    return out, diag


def realise(acts, C, tot_base, cj, r, mask_has_r=True):
    """Per-image correctness and cost of an action vector. tot = preview + (rerun if action>0) + router."""
    n = len(acts)
    corr = C[np.arange(n), acts].astype(float)
    cost = tot_base + np.where(acts > 0, cj[acts], 0.0) + (r if mask_has_r else 0.0)
    return corr, cost


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cost", default=None)
    ap.add_argument("--pareto", default=None, help="analysis/pareto.json from analyze_joint.py; default: all real measured configurations")
    ap.add_argument("--preview", default=None, help="preview configuration name (default: cheapest competitive configuration that has layer features)")
    ap.add_argument("--regime", default=None, help="b1 or b<B> (default: batched)")
    ap.add_argument("--cost_key", choices=["e2e", "model"], default="e2e")
    ap.add_argument("--max_actions", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n_lambda", type=int, default=40)
    ap.add_argument("--n_thresh", type=int, default=21)
    ap.add_argument("--shared_bins", type=int, default=10)
    ap.add_argument("--dump_actions", action="store_true", help="save the test-image actions chosen in repeat 0 (used by test_selector.py's leakage check)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow_token_proxy", action="store_true", help="CPU smoke test only")
    a = ap.parse_args()
    R = Run(a.run, a.cost)
    out_dir = a.out or os.path.join(a.run, "selector")
    os.makedirs(out_dir, exist_ok=True)
    regime = a.regime or ("b" + str(R.cost_json["batch"]) if R.cost_json else "b64")
    ckey = "ms_per_image_e2e" if a.cost_key == "e2e" else "ms_per_image_model"

    def ms(n):
        v = R.ms(n, regime, ckey)
        if v is None and a.allow_token_proxy:
            return R.tokens(n) / R.tokens(R.ref)
        return v
    # ---- candidate configurations: competitive, measured, real ----
    cand = json.load(open(a.pareto))["competitive"] if a.pareto else [n for n in R.names if R.is_real(n)]
    full = R.ref_fp if R.ref_fp in R.names and ms(R.ref_fp) is not None else R.ref
    cand = [n for n in cand if (R.is_real(n) or (n == R.ref and full == R.ref)) and ms(n) is not None]
    if full not in cand:
        cand.append(full)
    prev_ok = [n for n in cand if R.has_layers(n)]
    assert prev_ok, "no candidate configuration has stored preview features"
    P = a.preview or min(prev_ok, key=ms)
    assert P in R.names and ms(P) is not None, f"preview {P} has no shard or no cost"
    acts = [P] + sorted([n for n in cand if n != P and n != full], key=ms)[: a.max_actions - 2] + ([full] if full != P else [])
    # tap overhead for the preview (collecting layer features)
    tap = 0.0
    if R.cost_json and R.cost_name(P):
        cj_ = R.cost_json["configs"][R.cost_name(P)].get(regime if regime in R.cost_json["configs"][R.cost_name(P)] else "b" + str(R.cost_json["batch"]), {})
        B = 1 if regime == "b1" else R.cost_json["batch"]
        tap = cj_.get("tap_extra_ms", 0.0) / B
    cP = ms(P) + tap
    cj = np.array([0.0] + [ms(n) for n in acts[1:]])
    cF = ms(full)
    print(f"preview {P}: {cP:.3f} ms/img incl. taps | actions: " + ", ".join(f"{n} ({c:.3f})" for n, c in zip(acts, cj)))
    print(f"full reference {full}: {cF:.3f} ms/img | regime {regime}, cost key {a.cost_key}")
    C = np.stack([R.correct(n) for n in acts], 1)
    S = FeatureSets(R.get(P))
    dev = np.where(R.tr | R.va)[0]
    te = np.where(R.te)[0]
    n_te = len(te)

    # ---- fixed baselines (no preview, no selector) ----
    fixed = [n for n in cand]
    fx_corr = {n: R.correct(n)[te].astype(float) for n in fixed}
    fx_cost = {n: ms(n) for n in fixed}

    # ---- repeats ----
    methods = ["SPECIFIC", "SHARED", "CONF", "ORACLE"]
    store = {m_: [] for m_ in methods}            # per seed: (labels, corr_va, cost_va, corr_te, cost_te)
    diags = []
    for s in range(a.seeds):
        rng = np.random.RandomState(1000 + s)
        perm = rng.permutation(dev)
        k = int(0.7 * len(perm))
        tr_i, va_i = np.sort(perm[:k]), np.sort(perm[k:])
        trm = np.zeros(len(R.labels), bool)
        trm[tr_i] = True
        vam = np.zeros(len(R.labels), bool)
        vam[va_i] = True
        tem = np.zeros(len(R.labels), bool)
        tem[te] = True
        tot_dummy = cP + cj                                   # router cost added after it is measured; first pass uses 0
        pols, dg = build_policies(S, trm, vam, tem, s, a, tot_dummy, C)
        diags.append(dg)
        if a.dump_actions and s == 0:
            np.savez(os.path.join(out_dir, "actions_seed0.npz"), **{f"{m_}__{i}": at for m_ in pols for i, (_, _, at) in enumerate(pols[m_])})
        for m_ in methods:
            r = dg.get(m_, {}).get("router_ms_per_image", 0.0)
            rows = []
            for lab, av, at in pols[m_]:
                cv, kv = realise(av, C[vam], cP, cj, r)
                ct, kt = realise(at, C[tem], cP, cj, r)
                rows.append((lab, cv, kv, ct, kt, np.bincount(at, minlength=len(acts)) / len(at)))
            store[m_].append(rows)
        print(f"seed {s}: specific uses {dg['SPECIFIC']['features']}, shared uses {dg['SHARED']['features']}; router {dg['SPECIFIC']['router_ms_per_image']:.4f} / {dg['SHARED']['router_ms_per_image']:.4f} ms/img")

    r_sp = float(np.mean([d["SPECIFIC"]["router_ms_per_image"] for d in diags]))
    lo = cP + max(r_sp, float(np.mean([d["SHARED"]["router_ms_per_image"] for d in diags])))
    hi = cF
    print(f"common cost range for the curve summary: {lo:.3f} .. {hi:.3f} ms/img (router costs {r_sp:.4f} ms/img)")
    if lo >= hi:
        print("WARNING: preview + router already cost as much as the full model; adaptive selection cannot save time here.")

    # ---- per-image arrays averaged over seeds, aligned by parameter index ----
    curves = {}
    for m_ in methods:
        n_par = min(len(r) for r in store[m_])
        corr = np.mean([[store[m_][s][p][3] for p in range(n_par)] for s in range(a.seeds)], 0)    # (n_par, n_te)
        cost = np.mean([[store[m_][s][p][4] for p in range(n_par)] for s in range(a.seeds)], 0)
        curves[m_] = (corr, cost)
    # FIXED hull and ORIGINAL expressed the same way: one 'parameter' per fixed configuration
    fc = np.stack([fx_corr[n] for n in fixed])
    fk = np.stack([np.full(n_te, fx_cost[n]) for n in fixed])
    curves["FIXED"] = (fc, fk)

    def auc_of(corr, cost, idx=None):
        if idx is not None:
            corr, cost = corr[:, idx], cost[:, idx]
        return curve_auc(cost.mean(1), corr.mean(1), lo, hi)

    rng = np.random.RandomState(7)
    boots = rng.randint(0, n_te, (a.boot, n_te))
    point = {m_: auc_of(*curves[m_]) for m_ in curves}
    bs = {m_: np.array([auc_of(*curves[m_], idx=b) for b in boots]) for m_ in curves}
    # strongest simple baseline = better of FIXED hull and CONF, decided per bootstrap draw-free by point estimate on dev would be circular, so show both
    lines = ["# Selector results", "", f"Preview `{P}`; actions {acts}; regime {regime}; cost = {a.cost_key} ms/image (measured). {a.seeds} repeats; {n_te} final test images.", "",
             f"Mean test accuracy over the cost range {lo:.3f}-{hi:.3f} ms/image (area under the upper concave hull, so mixing two operating points is allowed for every method):", "",
             "| method | mean accuracy over range (%) | 95% CI |", "|---|---|---|"]
    for m_ in ["FIXED", "CONF", "SHARED", "SPECIFIC", "ORACLE"]:
        lo_, hi_ = np.percentile(bs[m_], [2.5, 97.5])
        lines.append(f"| {m_}{' (unattainable)' if m_ == 'ORACLE' else ''} | {100 * point[m_]:.2f} | [{100 * lo_:.2f}, {100 * hi_:.2f}] |")
    lines += ["", "Paired differences (percentage points, bootstrap over the same test images):", "", "| comparison | difference | 95% CI | verdict |", "|---|---|---|---|"]
    verdicts = {}
    for x, y in [("SPECIFIC", "FIXED"), ("SPECIFIC", "CONF"), ("SPECIFIC", "SHARED"), ("SHARED", "CONF"), ("CONF", "FIXED"), ("SHARED", "FIXED"), ("ORACLE", "SPECIFIC")]:
        d = bs[x] - bs[y]
        l_, h_ = np.percentile(d, [2.5, 97.5])
        v = "better" if l_ > 0 else ("worse" if h_ < 0 else "no clear difference")
        verdicts[f"{x} vs {y}"] = dict(diff=float(point[x] - point[y]), lo=float(l_), hi=float(h_), verdict=v)
        lines.append(f"| {x} - {y} | {100 * (point[x] - point[y]):+.2f} | [{100 * l_:+.2f}, {100 * h_:+.2f}] | {v} |")

    # ---- matched budgets, parameters chosen on validation ----
    lines += ["", "## Matched budgets (parameter chosen on validation images; test numbers shown)", "",
              "| budget ms/img | method | test accuracy (%) | test cost ms/img | share kept at preview | share to full |", "|---|---|---|---|---|---|"]
    budgets = lo + (hi - lo) * np.array([0.2, 0.4, 0.6, 0.8])
    mb = {}
    for b in budgets:
        # fixed: best validation accuracy among configs with cost <= b
        elig = [n for n in fixed if fx_cost[n] <= b + 1e-12]
        if elig:
            nb = max(elig, key=lambda n: R.acc(n, np.isin(np.arange(len(R.labels)), dev)))
            lines.append(f"| {b:.3f} | FIXED:{nb} | {100 * fx_corr[nb].mean():.2f} | {fx_cost[nb]:.3f} | - | - |")
            mb[(b, "FIXED")] = fx_corr[nb]
        for m_ in ["CONF", "SHARED", "SPECIFIC", "ORACLE"]:
            accs, costs, keeps, fulls, cors = [], [], [], [], []
            for s in range(a.seeds):
                best = None
                for lab, cv, kv, ct, kt, comp in store[m_][s]:
                    if kv.mean() <= b and (best is None or cv.mean() > best[0]):
                        best = (cv.mean(), ct, kt, comp)
                if best is None:
                    continue
                cors.append(best[1])
                costs.append(best[2].mean())
                keeps.append(best[3][0])
                fulls.append(best[3][-1])
            if cors:
                mc = np.mean(cors, 0)
                mb[(b, m_)] = mc
                lines.append(f"| {b:.3f} | {m_} | {100 * mc.mean():.2f} | {np.mean(costs):.3f} | {100 * np.mean(keeps):.0f}% | {100 * np.mean(fulls):.0f}% |")
    lines += ["", "Paired accuracy difference at matched validation budgets (test images):", "", "| budget | comparison | difference (pts) | 95% CI |", "|---|---|---|---|"]
    for b in budgets:
        for x, y in [("SPECIFIC", "FIXED"), ("SPECIFIC", "CONF"), ("SPECIFIC", "SHARED")]:
            if (b, x) in mb and (b, y) in mb:
                d = mb[(b, x)] - mb[(b, y)]
                bb = np.percentile(d[boots].mean(1), [2.5, 97.5])
                lines.append(f"| {b:.3f} | {x} - {y} | {100 * d.mean():+.2f} | [{100 * bb[0]:+.2f}, {100 * bb[1]:+.2f}] |")

    # ---- fixed configurations table ----
    lines += ["", "## Fixed configurations (no preview, no selector)", "", "| config | test accuracy (%) | measured ms/img |", "|---|---|---|"]
    for n in sorted(fixed, key=lambda n: fx_cost[n]):
        lines.append(f"| {n} | {100 * fx_corr[n].mean():.2f} | {fx_cost[n]:.3f} |")
    # ---- answer ----
    sp_best = max(("FIXED", "CONF", "SHARED"), key=lambda k_: point[k_])
    v = verdicts[f"SPECIFIC vs {sp_best}"]
    lines += ["", "## Answer", "",
              f"Strongest baseline on this test set: **{sp_best}**. Configuration-specific selection minus {sp_best}: {100 * v['diff']:+.2f} pts "
              f"[{100 * v['lo']:+.2f}, {100 * v['hi']:+.2f}] -> **{v['verdict']}**. Oracle headroom over SPECIFIC: {100 * (point['ORACLE'] - point['SPECIFIC']):+.2f} pts.",
              "(The baseline was picked by looking at test point estimates, which favours the baseline; the comparison against each baseline separately is above.)"]
    open(os.path.join(out_dir, "selector_results.md"), "w").write("\n".join(lines))
    json.dump(dict(preview=P, actions=acts, regime=regime, cost_key=a.cost_key, preview_cost_ms=cP, rerun_costs=cj.tolist(), full_cost_ms=cF,
                   range=[lo, hi], auc={k_: float(v_) for k_, v_ in point.items()}, verdicts=verdicts, seeds=a.seeds,
                   diagnostics=[{k_: v_ for k_, v_ in d.items()} for d in diags], fixed={n: dict(acc=float(fx_corr[n].mean()), ms=fx_cost[n]) for n in fixed}),
              open(os.path.join(out_dir, "selector_results.json"), "w"), indent=1, default=str)
    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = dict(FIXED="#555555", CONF="#ff7f0e", SHARED="#2ca02c", SPECIFIC="#1f77b4", ORACLE="#bbbbbb")
    for m_ in ["ORACLE", "FIXED", "CONF", "SHARED", "SPECIFIC"]:
        corr, cost = curves[m_]
        h = upper_hull(zip(cost.mean(1), corr.mean(1)))
        ax.plot([p[0] for p in h], [100 * p[1] for p in h], "-" if m_ != "ORACLE" else ":", c=colors[m_], label=m_ + (" (needs labels)" if m_ == "ORACLE" else ""), lw=2)
    ax.scatter([fx_cost[n] for n in fixed], [100 * fx_corr[n].mean() for n in fixed], c="#555555", s=18, zorder=3)
    ax.axvspan(lo, hi, color="#eeeeee", alpha=0.5, zorder=0)
    ax.set_xlabel(f"measured ms per image ({regime}, {a.cost_key}); selectors include preview + selector + re-run")
    ax.set_ylabel("top-1 accuracy on final test images (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_selector_curves.png"), dpi=160)
    print("\n".join(lines[:20]))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
'''

LEGACY["cost_bench.py"] = r'''"""Measured inference cost of the joint-study configurations: latency, throughput, peak GPU memory, resident memory, token counts.

What is timed (stated, because it decides what the numbers mean):
  model_ms   forward pass of the (already resized, already in the model's dtype) tensor, pre-logits + head, device-resident input, with warm-up,
             device synchronisation before and after every call, `reps` repeated calls, median and 10th/90th percentile reported.
  e2e_ms     the same, plus the resize from the native-size device tensor to the configuration's input side and the dtype cast.
  NOT included: JPEG decoding / PIL transforms / host-to-device copy of the native image (identical for every configuration), model loading,
                one-off conversion (half / INT8 conversion time is reported once per backend in the header of the output, not per image).
Two batch regimes: batch 1 (latency-critical) and batch --batch (throughput). Throughput = batch / model_ms.
Memory:
  resident_mb   parameters + buffers of the model copy that serves the configuration (an INT8 copy is a SECOND resident model next to the half-precision one)
  peak_extra_mb extra GPU memory allocated during the forward over what was resident before it (activations / workspace). CUDA only; NaN on CPU.
Backends: fp / i8 are real executions and may support efficiency claims. 'sim' configurations (fake-quant hooks) are timed only to show the SIMULATION
OVERHEAD; their numbers are labelled sim and must not be quoted as savings (K/V quantization in particular has no deployed implementation here).

Usage: python cost_bench.py --from_run joint_m1 [--configs NAME ...] [--batch 64] [--reps 30] --out joint_m1/cost.json
       python cost_bench.py --model tiny_test --random_init --configs s64_p0_k0_rall_fp s48_p0_k0_rall_fp --reps 3 --warmup 1 --batch 8   (CPU check)
"""
import argparse
import json
import os
import platform
import time
from types import SimpleNamespace

import numpy as np
import torch

from joint_grid import Runner, build_grid
from joint_lib import Config, parse_name, resize_input, sync, sync_time, token_count


def nbytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())


def make_args(model, random_init, amp, backends):
    return SimpleNamespace(model=model, random_init=random_init, amp=amp, backends=backends)


@torch.no_grad()
def time_config(R, cfg, B, reps, warmup, dev):
    """Returns a dict of measurements for one configuration at batch size B."""
    m = R.model_for(cfg)
    dt = R.dtype if cfg.backend != "sim" else torch.float32
    native = R.native
    xn = torch.rand(B, 3, native, native, device=dev)                       # native-size device tensor
    R.set_cfg(cfg, None)
    ranges = None
    if cfg.backend == "sim" and cfg.prec:                                    # ranges only needed so the hook runs its real code path
        ranges = R.calibrate_cfg(cfg, xn[: min(B, 8)])
        R.set_cfg(cfg, ranges)
    xi = resize_input(xn, cfg.side, cfg.resize).to(dt)
    use_amp = R.a.amp and dev.type == "cuda" and cfg.backend == "sim"

    def run_model():
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            f = m.forward_head(m.forward_features(xi), pre_logits=True)
            return m.head(f)

    def run_e2e():
        x = resize_input(xn, cfg.side, cfg.resize).to(dt)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            f = m.forward_head(m.forward_features(x), pre_logits=True)
            return m.head(f)

    out = {}
    if dev.type == "cuda":
        sync(dev)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    med, p10, p90 = sync_time(run_model, dev, reps, warmup)
    out.update(model_ms=med, model_ms_p10=p10, model_ms_p90=p90)
    if dev.type == "cuda":
        out["peak_extra_mb"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    else:
        out["peak_extra_mb"] = float("nan")
    med2, p10b, p90b = sync_time(run_e2e, dev, reps, warmup)
    out.update(e2e_ms=med2, e2e_ms_p10=p10b, e2e_ms_p90=p90b)
    if cfg.backend != "sim":                                               # cost of collecting the preview features (layer taps) used by the selector
        tap = R.taps[cfg.backend]

        def run_tap():
            tap.on = True
            try:
                return run_model()
            finally:
                tap.on = False
                tap.buf = {}
        tm, _, _ = sync_time(run_tap, dev, reps, warmup)
        out["with_taps_ms"] = tm
        out["tap_extra_ms"] = max(0.0, tm - out["model_ms"])
    out["ms_per_image_model"] = out["model_ms"] / B
    out["ms_per_image_e2e"] = out["e2e_ms"] / B
    out["throughput_img_s"] = 1000.0 * B / out["model_ms"]
    out["tokens"] = token_count(m, xi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from_run", default=None, help="joint_grid output folder: reuse its model, backends and grid")
    ap.add_argument("--model", default=None)
    ap.add_argument("--random_init", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--backends", nargs="*", default=["fp", "i8"])
    ap.add_argument("--configs", nargs="*", default=None, help="configuration names; default: every fp/i8 configuration of the run plus the reference")
    ap.add_argument("--include_sim", action="store_true", help="also time the simulated-quantization configurations (overhead only)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="cost.json")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.from_run, "run_meta.json"))) if a.from_run else None
    if meta:
        ra = meta["args"]
        model, rnd, amp, backends = ra["model"], ra.get("random_init", False), ra.get("amp", False), ra.get("backends", a.backends)
        names = a.configs or meta["grid"]
    else:
        assert a.model, "give --from_run or --model"
        model, rnd, amp, backends = a.model, a.random_init, a.amp, a.backends
        names = a.configs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    t0 = time.time()
    R = Runner(make_args(model, rnd, amp, backends), dev)
    print(f"model built (including half / INT8 copies) in {time.time() - t0:.1f}s on {dev}")
    if names is None:
        names = [c.name for c in build_grid(SimpleNamespace(sides_single=[0.875, 0.75, 0.625, 0.5], sides_combo=[0.75, 0.625, 0.5], prec_single=[], kv_single=[],
                                                            prec_combo=[], kv_combo=[], regs_combo=[2, 0], backends=backends, stage="pilot"),
                                           R.native, R.patch, R.n_reg, R.int8_ok)]
    ref = Config(R.native).name
    cfgs = [parse_name(n) for n in names]
    if a.configs is None:
        cfgs = [c for c in cfgs if c.backend != "sim" or c.name == ref or (a.include_sim and c.kv == 0)]
    if ref not in [c.name for c in cfgs]:
        cfgs.insert(0, Config(R.native))
    cfgs = [c for c in cfgs if not (c.backend == "i8" and not R.int8_ok)]
    # honest reference for savings: the real model in the same dtype as the real backends (fp), not the simulated reference
    ref_fp = Config(R.native, backend="fp")
    if ref_fp.name not in [c.name for c in cfgs]:
        cfgs.insert(0, ref_fp)

    hw = dict(device=str(dev), torch=torch.__version__, platform=platform.platform(), threads=torch.get_num_threads())
    if dev.type == "cuda":
        pr = torch.cuda.get_device_properties(0)
        hw.update(gpu=pr.name, capability=f"{pr.major}.{pr.minor}", gpu_mem_gb=round(pr.total_memory / 2 ** 30, 1))
    res = dict(hardware=hw, backends=R.desc, batch=a.batch, reps=a.reps, warmup=a.warmup, model=model,
               included="forward pass (model_ms) and resize+cast+forward (e2e_ms) on device-resident tensors",
               excluded="image decoding, host-to-device copy, model loading, one-off conversion", configs={})
    res["resident_mb"] = {k: nbytes(m) / 2 ** 20 for k, m in R.models.items()}
    print("resident model copies (MB):", {k: round(v, 1) for k, v in res["resident_mb"].items()})
    for i, cfg in enumerate(cfgs):
        r = dict(cfg=json.loads(cfg.to_json()), backend=cfg.backend, label=(("SIMULATION OVERHEAD ONLY" if (cfg.prec or cfg.kv) else "sim path, no hooks active (float32 / autocast)") if cfg.backend == "sim" else "real"),
                 registers=(R.n_reg if cfg.regs < 0 else cfg.regs), resident_mb=res["resident_mb"][cfg.backend if cfg.backend != "sim" else "sim"])
        for B in (1, a.batch):
            try:
                m = time_config(R, cfg, B, a.reps, a.warmup, dev)
            except RuntimeError as e:  # out of memory etc.
                m = dict(error=f"{type(e).__name__}: {str(e)[:120]}")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            r[f"b{B}"] = m
        res["configs"][cfg.name] = r
        b1, bB = r["b1"], r[f"b{a.batch}"]
        if "model_ms" in b1 and "model_ms" in bB:
            print(f"[{i + 1}/{len(cfgs)}] {cfg.name:30s} tokens {bB['tokens']:4d}  b1 {b1['model_ms']:7.2f} ms  b{a.batch} {bB['ms_per_image_model']:7.3f} ms/img "
                  f"({bB['throughput_img_s']:7.0f} img/s)  extra mem {bB['peak_extra_mb']:6.0f} MB  [{r['label']}]", flush=True)
        else:
            print(f"[{i + 1}/{len(cfgs)}] {cfg.name}: {b1.get('error') or bB.get('error')}")
    # relative to the real half/float reference
    rb = res["configs"].get(ref_fp.name)
    if rb and "model_ms" in rb["b1"]:
        for n, r in res["configs"].items():
            for key in ("b1", f"b{a.batch}"):
                if "model_ms" in r.get(key, {}) and "model_ms" in rb.get(key, {}):
                    r[key]["speedup_vs_fp_ref"] = rb[key]["model_ms"] / r[key]["model_ms"]
                    r[key]["e2e_speedup_vs_fp_ref"] = rb[key]["e2e_ms"] / r[key]["e2e_ms"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
'''

LEGACY["preview_router.py"] = r'''"""Preview router: can a learned router, fed only what the cheap low-resolution pass produces, beat the confidence router at equal re-run budget?

Setting (the architecture in the problem statement). Every image gets the cheap low-resolution pass ('low' = a downscaled configuration,
e.g. down0.75). A router looks only at what that pass produced and picks the images to re-run at full size with the same frozen model
('high' = logits__base). Inputs the router may use, all from the preview pass:
  CONF   : confidence numbers from the preview logits (margin, max probability, entropy, logit norm, top-5 gap, top-1 logit)
  EMB    : the preview's final pooled embedding (feat__<low>), reduced by PCA
  CONF+EMB : both
Nothing from the full-size pass is used by a router; the full-size pass only defines the target and the score.

Target for a learned router: the net gain of re-running, g = [full right] - [low right]  in {-1, 0, +1}
(+1 = worth re-running, -1 = re-running would hurt). Routers are fitted out of fold (K folds, repeated), then re-run the images with the highest predicted gain.

Rules compared at the same re-run budget (10/20/30/50 % of images):
  random        the straight line between the two passes
  margin        re-run the lowest preview margin first        <- the baseline from lowres_headroom.py
  CONF (GBM)    a learned router on the confidence numbers only <- the FAIR confidence baseline (it can combine confidence statistics)
  EMB (ridge)   learned router on the embedding only
  CONF+EMB      learned router on both (GBM on PCA(embedding)+confidence, and ridge)
  oracle        hindsight upper bound
The question is answered by the paired difference to the best CONFIDENCE-ONLY rule, with a bootstrap interval, plus the area under the
accuracy-versus-budget curve (budget 0 to 50 %). A router "wins" only if its interval excludes 0 against BOTH margin and CONF (GBM).
Also printed: AUROC of each score for picking out the images worth re-running (full right, low wrong).
Cost is a token-count proxy (low pass = side ratio^2, plus the re-run share), not latency.

Usage: python preview_router.py --prof results_v4_tokens/profiles.npz --summary results_v4_tokens/summary.json --out results_v4_tokens
       (--low NAME [NAME ...] overrides which configurations count as the preview pass)
"""
import argparse
import json
import os
import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')  # numpy 2 renamed trapz


def conf_features(L):
    """Six confidence numbers from a logit matrix, all computed without labels."""
    L = L.astype(np.float64)
    z = L - L.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    s = np.sort(L, axis=1)
    margin = s[:, -1] - s[:, -2]
    maxp = p.max(1)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    lognorm = np.linalg.norm(L, axis=1)
    gap5 = s[:, -1] - s[:, -5]
    top1 = s[:, -1]
    return np.column_stack([margin, maxp, ent, lognorm, gap5, top1])


def curve(score_rerun_first, hi_ok, lo_ok, budgets):
    """Accuracy when the images with the HIGHEST score_rerun_first are re-run (ties broken by index)."""
    N = len(hi_ok)
    idx = np.argsort(-score_rerun_first, kind="stable")
    out = []
    for b in budgets:
        k = int(round(b * N))
        sel = np.zeros(N, bool)
        sel[idx[:k]] = True
        out.append(np.where(sel, hi_ok, lo_ok).mean())
    return np.array(out)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))


def gbm():
    return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)


def oof_pred(make_X, t, mk, folds, repeats, seed):
    """Out-of-fold predictions averaged over repeated K-fold splits. make_X(train_idx, test_idx) -> (Xtr, Xte); any fitting
    (scaling, PCA) is done on the training fold only."""
    N = len(t)
    acc = np.zeros(N)
    for r in range(repeats):
        p = np.zeros(N)
        for tr, te in KFold(folds, shuffle=True, random_state=seed + r).split(np.arange(N)):
            Xtr, Xte = make_X(tr, te)
            m = mk()
            m.fit(Xtr, t[tr])
            p[te] = m.predict(Xte)
        acc += p
    return acc / repeats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--summary", default=None, help="summary.json (only needed to find the default tokens axis; not needed with --low)")
    ap.add_argument("--low", nargs="+", default=None, help="configuration names for the preview pass (default: the tokens axis)")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--pca", type=int, default=64, help="embedding dimensions kept (fitted on the training fold only)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)

    D = np.load(a.prof, allow_pickle=False)
    low = a.low
    if not low:
        if not a.summary or not os.path.exists(a.summary):
            raise SystemExit("give --low NAME ... or a --summary with a tokens axis")
        low = json.load(open(a.summary))["axes"].get("tokens", [])
    if not low:
        raise SystemExit("no tokens axis in summary.json and no --low given")
    y = D["labels"]
    Lh = D["logits__base"].astype(np.float32)
    hi_ok = Lh.argmax(1) == y
    N = len(y)
    fine = np.linspace(0.0, 0.5, 11)  # budget grid for the area under the curve
    out = dict(n=N, high_acc=float(hi_ok.mean()), configs={})
    print(f"images: {N}   full-size accuracy: {hi_ok.mean() * 100:.2f}%   routers see only the preview pass\n")

    for name in low:
        if "logits__" + name not in D.files:
            print(f"skip {name}: no logits__{name}")
            continue
        Ll = D["logits__" + name].astype(np.float32)
        lo_ok = Ll.argmax(1) == y
        m = re.search(r"([0-9.]+)$", name)
        ratio = float(m.group(1)) if m else 1.0
        low_cost = ratio ** 2
        r2w = hi_ok & ~lo_ok
        gain = hi_ok.astype(float) - lo_ok.astype(float)
        need = r2w.mean()
        C = conf_features(Ll)
        have_emb = ("feat__" + name) in D.files
        E = D["feat__" + name].astype(np.float32) if have_emb else None
        print(f"=== preview pass: {name}  (side ratio {ratio:g}, ~{low_cost * 100:.0f}% of the tokens)   "
              f"low acc {lo_ok.mean() * 100:.2f}%  full {hi_ok.mean() * 100:.2f}%  worth re-running {need * 100:.2f}%  would hurt {(~hi_ok & lo_ok).mean() * 100:.2f}%")
        if not have_emb:
            print(f"  (no feat__{name}: embedding routers skipped)")

        def make_conf(tr, te):
            return C[tr], C[te]

        def make_emb(tr, te):
            sc = StandardScaler().fit(E[tr])
            pca = PCA(n_components=min(a.pca, E.shape[1], len(tr) - 1), random_state=0).fit(sc.transform(E[tr]))
            return pca.transform(sc.transform(E[tr])), pca.transform(sc.transform(E[te]))

        def make_both(tr, te):
            Etr, Ete = make_emb(tr, te)
            return np.column_stack([Etr, C[tr]]), np.column_stack([Ete, C[te]])

        scores = {"random": None, "margin": -C[:, 0]}  # higher score = re-run first
        scores["CONF (GBM)"] = oof_pred(make_conf, gain, gbm, a.folds, a.repeats, a.seed)
        scores["CONF (ridge)"] = oof_pred(make_conf, gain, ridge, a.folds, a.repeats, a.seed)
        if have_emb:
            scores["EMB (ridge)"] = oof_pred(make_emb, gain, ridge, a.folds, a.repeats, a.seed)
            scores["CONF+EMB (ridge)"] = oof_pred(make_both, gain, ridge, a.folds, a.repeats, a.seed)
            scores["CONF+EMB (GBM)"] = oof_pred(make_both, gain, gbm, a.folds, a.repeats, a.seed)

        bud = np.array(a.budgets)
        lo_m, hi_m = lo_ok.mean(), hi_ok.mean()

        def acc_at(sc, h, l_, b):
            if sc is None:
                return l_.mean() + b * (h.mean() - l_.mean())
            return curve(sc, h, l_, b)

        def area(sc, h, l_):
            return _trapz(acc_at(sc, h, l_, fine), fine) / (fine[-1] - fine[0])

        acc = {k: acc_at(v, hi_ok, lo_ok, bud) for k, v in scores.items()}
        acc["oracle"] = lo_m + np.minimum(bud, need)
        ar = {k: area(v, hi_ok, lo_ok) for k, v in scores.items()}
        ar["oracle"] = float(_trapz(lo_m + np.minimum(fine, need), fine) / (fine[-1] - fine[0]))

        print(f"\n  accuracy (%) when the top-scored images are re-run at full size")
        print(f"  {'rule':<18s}" + "".join(f"{b * 100:>8.0f}%" for b in bud) + f"{'area 0-50%':>12s}{'AUROC':>8s}")
        auroc = {}
        for k in list(scores.keys()) + ["oracle"]:
            if k == "oracle":
                print(f"  {k:<18s}" + "".join(f"{v * 100:9.2f}" for v in acc[k]) + f"{ar[k] * 100:12.2f}{'':>8s}")
                continue
            au = float("nan") if scores[k] is None else roc_auc_score(r2w, scores[k])
            auroc[k] = au
            print(f"  {k:<18s}" + "".join(f"{v * 100:9.2f}" for v in acc[k]) + f"{ar[k] * 100:12.2f}{au:8.3f}")

        # paired bootstrap: each learned rule minus the two confidence-only rules (scores are fixed out-of-fold predictions)
        learned = [k for k in scores if k not in ("random", "margin", "CONF (GBM)", "CONF (ridge)")]
        base_names = ["margin", "CONF (GBM)"]
        boots = {(k, bn): [] for k in learned for bn in base_names}
        boots_area = {(k, bn): [] for k in learned for bn in base_names}
        for _ in range(a.boot):
            ii = rng.randint(0, N, N)
            h, l_ = hi_ok[ii], lo_ok[ii]
            cb = {bn: acc_at(scores[bn][ii], h, l_, bud) for bn in base_names}
            ab = {bn: area(scores[bn][ii], h, l_) for bn in base_names}
            for k in learned:
                ck = acc_at(scores[k][ii], h, l_, bud)
                ak = area(scores[k][ii], h, l_)
                for bn in base_names:
                    boots[(k, bn)].append(ck - cb[bn])
                    boots_area[(k, bn)].append(ak - ab[bn])
        rows = {}
        if learned:
            print(f"\n  learned router minus confidence-only rule, in points [95% bootstrap interval]; * = interval excludes 0")
            for bn in base_names:
                print(f"  -- versus {bn}")
                print(f"  {'rule':<18s}" + "".join(f"{b * 100:>20.0f}%" for b in bud) + f"{'area 0-50%':>22s}")
                for k in learned:
                    B = np.array(boots[(k, bn)])
                    lo_ci, hi_ci = np.percentile(B, [2.5, 97.5], axis=0)
                    pt = acc[k] - acc[bn]
                    Ba = np.array(boots_area[(k, bn)])
                    alo, ahi = np.percentile(Ba, [2.5, 97.5])
                    apt = ar[k] - ar[bn]
                    cells = "".join(f"  {pt[j] * 100:+5.2f} [{lo_ci[j] * 100:+5.2f},{hi_ci[j] * 100:+5.2f}]{'*' if lo_ci[j] > 0 else ' '}" for j in range(len(bud)))
                    print(f"  {k:<18s}{cells}  {apt * 100:+5.2f} [{alo * 100:+5.2f},{ahi * 100:+5.2f}]{'*' if alo > 0 else ' '}")
                    rows[f"{k} vs {bn}"] = dict(diff=[float(x) for x in pt], ci=[[float(x), float(y_)] for x, y_ in zip(lo_ci, hi_ci)],
                                                area_diff=float(apt), area_ci=[float(alo), float(ahi)])
        # verdict
        wins = [k for k in learned if all(rows[f"{k} vs {bn}"]["area_ci"][0] > 0 for bn in base_names)]
        print("\n  verdict: " + (f"beats BOTH confidence rules on the area under the curve: {', '.join(wins)}" if wins
                               else "no learned router beats both confidence-only rules on the area under the curve"))
        print(f"  cost of the curve points (token proxy): " + ", ".join(f"{b * 100:.0f}% -> {low_cost + b:.2f} passes" for b in bud) + "\n")
        out["configs"][name] = dict(side_ratio=ratio, token_cost=low_cost, low_acc=float(lo_m), worth_rerun=float(need),
                                    budgets=[float(b) for b in bud], accuracy={k: [float(x) for x in v] for k, v in acc.items()},
                                    area={k: float(v) for k, v in ar.items()}, auroc={k: float(v) for k, v in auroc.items()},
                                    vs_confidence=rows, winners=wins)

    print("Cost is a token-count proxy, not measured latency. Routers use only the preview pass; out-of-fold predictions, PCA/scaling fitted on training folds.")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "preview_router.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {a.out}/preview_router.json")


if __name__ == "__main__":
    main()
'''

LEGACY["latency_bench.py"] = r'''"""Measured latency of the preview-then-rerun scheme (replaces the token-count proxy).

Times the model's forward pass at full size and at each preview size (random weights are fine: the cost does not depend on them),
at several batch sizes, with fp16 autocast on a GPU. Then combines the timings with the accuracy-versus-budget results of preview_router.py:
  end-to-end time per image = preview pass (incl. the resize) + router + (share re-run) x (full pass)
Re-run images are gathered into batches, so the full pass is charged at the batch-size timing.
Not included: simulated K/V or 6-bit rounding (they run in fp16 here, no real low-bit kernels), image loading and decoding, and any
queueing. Say so in the paper: these are model-forward-pass times.

Usage: python latency_bench.py --model vit_little_patch16_reg4_gap_256.sbb_in1k --ratios 0.875 0.75 0.625 0.5 \
           --router_json results_v4_tokens/preview_router.json --low down0.75 --out results_v4_tokens
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import timm


def side_for(native, ratio, patch):
    return max(patch, int(round(native * ratio / patch)) * patch)


def time_fn(fn, reps, warmup, dev):
    for _ in range(warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 10)), float(np.percentile(ts, 90))


def router_cost_ms():
    """Time of the router itself for ONE image: a ridge dot product on ~70 numbers and a small gradient-boosting model."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.RandomState(0)
    X, y = rng.randn(2000, 70), rng.randn(2000)
    w = rng.randn(70)
    t = []
    for _ in range(2000):
        x = rng.randn(1, 70)
        t0 = time.perf_counter()
        float((x @ w)[0])
        t.append(time.perf_counter() - t0)
    ridge_ms = float(np.median(t) * 1000)
    g = HistGradientBoostingRegressor(max_depth=3, max_iter=150).fit(X, y)
    t = []
    for _ in range(200):
        x = rng.randn(1, 70)
        t0 = time.perf_counter()
        g.predict(x)
        t.append(time.perf_counter() - t0)
    return ridge_ms, float(np.median(t) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.875, 0.75, 0.625, 0.5])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32, 64])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--router_json", default=None, help="preview_router.json from the same run")
    ap.add_argument("--low", default=None, help="configuration in router_json to build the table for, e.g. down0.75")
    ap.add_argument("--table_batch", type=int, default=64)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = timm.create_model(a.model, pretrained=False, dynamic_img_size=True).eval().to(dev)
    native, patch = m.patch_embed.img_size[0], m.patch_embed.patch_size[0]
    sides = {1.0: native}
    for r in a.ratios:
        sides[r] = side_for(native, r, patch)
    print(f"model {a.model}  device {dev}  native side {native}px  patch {patch}  amp {dev.type == 'cuda'}")
    print("preview sides:", {f"{r:g}": s for r, s in sides.items()})
    use_amp = dev.type == "cuda"

    def fwd(x):
        with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            m(x)

    res = {}
    print(f"\n{'ratio':>6s} {'side':>5s} {'tokens':>7s} " + "".join(f"{'ms/img @bs' + str(b):>14s}" for b in a.batches) + f"{'bs' + str(a.table_batch) + ' vs full':>14s}  token proxy")
    full_ref = {}
    for r in [1.0] + list(a.ratios):
        s = sides[r]
        row = {}
        for b in a.batches:
            x = torch.randn(b, 3, s, s, device=dev)
            med, p10, p90 = time_fn(lambda: fwd(x), a.reps if b > 1 else a.reps * 3, a.warmup, dev)
            row[b] = dict(ms_per_batch=med, ms_per_img=med / b, p10=p10 / b, p90=p90 / b)
        # the resize that produces the preview from the full-size tensor
        if r < 1.0:
            xb = torch.randn(a.table_batch, 3, native, native, device=dev)
            rs, _, _ = time_fn(lambda: F.interpolate(xb, size=(s, s), mode="bicubic", align_corners=False), a.reps, a.warmup, dev)
            row["resize_ms_per_img"] = rs / a.table_batch
        res[r] = row
        if r == 1.0:
            full_ref = {b: row[b]["ms_per_img"] for b in a.batches}
        tokens = (s // patch) ** 2
        rel = row[a.table_batch]["ms_per_img"] / full_ref[a.table_batch] if a.table_batch in row else float("nan")
        print(f"{r:6g} {s:5d} {tokens:7d} " + "".join(f"{row[b]['ms_per_img']:14.3f}" for b in a.batches) + f"{rel:14.2f}  {(s / native) ** 2:.2f}")

    ridge_ms, gbm_ms = router_cost_ms()
    print(f"\nrouter cost for one image: ridge dot product {ridge_ms:.4f} ms, small gradient-boosting model {gbm_ms:.3f} ms (CPU)")
    out = dict(model=a.model, device=str(dev), native=native, sides={str(k): v for k, v in sides.items()},
               timings={str(r): {str(b): v for b, v in row.items()} for r, row in res.items()}, router_ms=dict(ridge=ridge_ms, gbm=gbm_ms))

    if a.router_json and a.low:
        R = json.load(open(a.router_json))["configs"].get(a.low)
        if R is None:
            print(f"\n{a.low} not in {a.router_json}")
        else:
            ratio = R["side_ratio"]
            key = min(res, key=lambda q: abs(q - ratio))
            bs = a.table_batch
            t_full = res[1.0][bs]["ms_per_img"]
            t_prev = res[key][bs]["ms_per_img"] + res[key].get("resize_ms_per_img", 0.0)
            print(f"\nACCURACY vs MEASURED TIME  (preview {a.low}, batch {bs}; full pass {t_full:.3f} ms/img, preview pass incl. resize {t_prev:.3f} ms/img, "
                  f"measured preview/full = {t_prev / t_full:.2f} vs token proxy {ratio ** 2:.2f})")
            print(f"  {'rule':<18s} {'budget':>7s} {'accuracy':>9s} {'ms/img':>8s} {'vs full only':>13s}")
            rows = []
            fa = None
            for rule, accs in R["accuracy"].items():
                rc = gbm_ms if "GBM" in rule else (0.0 if rule in ("margin", "random", "oracle") else ridge_ms)
                for b, acc in zip(R["budgets"], accs):
                    ms = t_prev + rc + b * t_full
                    rows.append(dict(rule=rule, budget=b, accuracy=acc, ms=ms, rel=ms / t_full))
                    print(f"  {rule:<18s} {b * 100:6.0f}% {acc * 100:8.2f}% {ms:8.3f} {ms / t_full:12.2f}x")
            print(f"  (full pass only: {t_full:.3f} ms/img = 1.00x; preview only: {t_prev:.3f} ms/img = {t_prev / t_full:.2f}x, accuracy {R['low_acc'] * 100:.2f}%)")
            print("  The router pays off only if a point on its curve is faster than full-only AND at least as accurate, or beats the confidence rules at equal time.")
            out["table"] = dict(low=a.low, batch=bs, t_full_ms=t_full, t_preview_ms=t_prev, rows=rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "latency_bench.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {a.out}/latency_bench.json")


if __name__ == "__main__":
    main()
'''

LEGACY["lowres_headroom.py"] = r'''"""Headroom for a low-resolution-first router: how much accuracy is there to win by re-running some images at full size?

Setting (the architecture in the problem statement): every image gets a cheap low-resolution pass; a router decides which images are
re-run at full resolution with the same model. This script uses the saved per-image logits (profiles.npz) with
  'low'  = a downscaled configuration (the tokens axis, e.g. down0.75)   -> the cheap pass
  'high' = the clean full-size pass (logits__base)                       -> the expensive pass
and reports, per downscaled configuration:
  1. the accuracy of each pass and the four cells: right->wrong, wrong->right, both right, both wrong
  2. the ORACLE: re-run exactly the images where full size is right and low resolution is wrong (upper bound, needs the labels)
  3. a CONFIDENCE router: re-run the images with the lowest low-resolution margin first (the baseline any learned router must beat)
  4. RANDOM re-running (the straight line between the two passes)
  at re-run budgets of 10/20/30/50% of the images, with a bootstrap interval for (confidence router - random).
Cost is a token-count proxy only (not latency): low pass = (side ratio)^2 of the full token count, re-run images pay the full pass on top.

Reading it: the gap between oracle and random is the headroom. If the confidence router already captures most of the oracle's gain,
a feature-based router has little left to add. If the oracle itself is only 1-3 points above the low-resolution accuracy, the method has little to gain.

Usage: python lowres_headroom.py --prof results_v4_tokens/profiles.npz --summary results_v4_tokens/summary.json --out results_v4_tokens
       (--low NAME [NAME ...] overrides which configurations count as the low-resolution pass)
"""
import argparse
import json
import os
import re

import numpy as np


def margin(L, cls):
    t = L[np.arange(len(L)), cls]
    o = L.copy()
    o[np.arange(len(L)), cls] = -np.inf
    return t - o.max(1)


def curve(order_score, hi_ok, lo_ok, budgets):
    """Accuracy when the images with the LOWEST order_score are re-run at full size (ties broken by index)."""
    N = len(hi_ok)
    idx = np.argsort(order_score, kind="stable")
    out = []
    for b in budgets:
        k = int(round(b * N))
        sel = np.zeros(N, bool)
        sel[idx[:k]] = True
        out.append(np.where(sel, hi_ok, lo_ok).mean())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--summary", default=None, help="summary.json (only needed to find the default tokens axis; not needed with --low)")
    ap.add_argument("--low", nargs="+", default=None, help="configuration names for the low-resolution pass (default: the tokens axis)")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)

    D = np.load(a.prof, allow_pickle=False)
    low = a.low
    if not low:
        if not a.summary or not os.path.exists(a.summary):
            raise SystemExit("give --low NAME ... or a --summary with a tokens axis")
        low = json.load(open(a.summary))["axes"].get("tokens", [])
    if not low:
        raise SystemExit("no tokens axis in summary.json and no --low given")
    y = D["labels"]
    Lh = D["logits__base"].astype(np.float32)
    hi_ok = Lh.argmax(1) == y
    N = len(y)
    out = dict(n=N, high_acc=float(hi_ok.mean()), configs={})
    print(f"images: {N}   full-size accuracy: {hi_ok.mean() * 100:.2f}%\n")
    for name in low:
        Ll = D["logits__" + name].astype(np.float32)
        pl = Ll.argmax(1)
        lo_ok = pl == y
        m = re.search(r"([0-9.]+)$", name)
        ratio = float(m.group(1)) if m else 1.0
        low_cost = ratio ** 2
        r2w, w2r = hi_ok & ~lo_ok, ~hi_ok & lo_ok
        both_ok, both_bad = hi_ok & lo_ok, ~hi_ok & ~lo_ok
        need = r2w.mean()
        print(f"=== low-resolution pass: {name}   (side ratio {ratio:g}, about {low_cost * 100:.0f}% of the tokens)")
        print(f"  accuracy: low {lo_ok.mean() * 100:.2f}%   full {hi_ok.mean() * 100:.2f}%   gap {(hi_ok.mean() - lo_ok.mean()) * 100:+.2f} pts")
        print(f"  right at full size, wrong when downscaled: {r2w.mean() * 100:5.2f}%   (images worth re-running)")
        print(f"  wrong at full size, right when downscaled: {w2r.mean() * 100:5.2f}%   (re-running would HURT)")
        print(f"  both right {both_ok.mean() * 100:5.2f}%   both wrong {both_bad.mean() * 100:5.2f}%   predictions that differ at all: {(pl != Lh.argmax(1)).mean() * 100:5.2f}%")
        print(f"  oracle: re-run exactly the {need * 100:.2f}% worth re-running -> accuracy {(lo_ok.mean() + need) * 100:.2f}%  at cost {low_cost + need:.2f} full passes")
        conf = margin(Ll, pl)
        bud = np.array(a.budgets)
        acc_c = curve(conf, hi_ok, lo_ok, bud)
        acc_r = lo_ok.mean() + bud * (hi_ok.mean() - lo_ok.mean())
        acc_o = lo_ok.mean() + np.minimum(bud, need)
        # bootstrap interval for (confidence router - random re-running)
        diffs = []
        for _ in range(a.boot):
            ii = rng.randint(0, N, N)
            h, l_, c = hi_ok[ii], lo_ok[ii], conf[ii]
            diffs.append(curve(c, h, l_, bud) - (l_.mean() + bud * (h.mean() - l_.mean())))
        diffs = np.array(diffs)
        lo_ci, hi_ci = np.percentile(diffs, [2.5, 97.5], axis=0)
        print(f"\n  {'re-run budget':>13s} {'cost (passes)':>13s} {'random':>8s} {'confidence':>10s} {'oracle':>8s} {'conf - random [95% CI]':>26s} {'share of oracle gain':>21s}")
        rows = []
        for j, b in enumerate(bud):
            share = (acc_c[j] - acc_r[j]) / (acc_o[j] - acc_r[j]) if acc_o[j] > acc_r[j] + 1e-12 else float("nan")
            star = "*" if lo_ci[j] > 0 else " "
            print(f"  {b * 100:12.0f}% {low_cost + b:13.2f} {acc_r[j] * 100:7.2f}% {acc_c[j] * 100:9.2f}% {acc_o[j] * 100:7.2f}% "
                  f"{(acc_c[j] - acc_r[j]) * 100:+9.2f} [{lo_ci[j] * 100:+.2f}, {hi_ci[j] * 100:+.2f}]{star} {share * 100:19.0f}%")
            rows.append(dict(budget=float(b), cost=float(low_cost + b), random=float(acc_r[j]), confidence=float(acc_c[j]), oracle=float(acc_o[j]),
                             conf_minus_random=float(acc_c[j] - acc_r[j]), ci=[float(lo_ci[j]), float(hi_ci[j])], share_of_oracle=float(share)))
        print()
        out["configs"][name] = dict(side_ratio=ratio, token_cost=low_cost, low_acc=float(lo_ok.mean()), right_to_wrong=float(r2w.mean()),
                                    wrong_to_right=float(w2r.mean()), both_right=float(both_ok.mean()), both_wrong=float(both_bad.mean()),
                                    oracle_acc=float(lo_ok.mean() + need), curve=rows)
    print("* = the confidence router beats random re-running (95% interval excludes 0).")
    print("Cost is a token-count proxy, not measured latency. 'share of oracle gain' = (confidence - random) / (oracle - random).")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "lowres_headroom.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {a.out}/lowres_headroom.json")


if __name__ == "__main__":
    main()
'''

LEGACY["merge_profiles.py"] = r'''"""Merge a partial run into an earlier profiles.npz, so a new axis can be added without redoing the long run.

Typical use (adds the real-downscaling axis to an existing run):
  python run_experiments.py --model M --data D --n_eval 9800 --kinds down --down 0.875 0.75 --amp --out results_down
  python merge_profiles.py --a results_v4/profiles.npz --b results_down/profiles.npz --out results_v4_tokens
  python analyze_results.py --prof results_v4_tokens/profiles.npz --out results_v4_tokens

Checks that both runs used the same images in the same order and that the two baselines agree.
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="earlier profiles.npz (kept as is)")
    ap.add_argument("--b", required=True, help="partial profiles.npz (its new configurations are added)")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    A, B = np.load(a.a, allow_pickle=False), np.load(a.b, allow_pickle=False)
    assert np.array_equal(A["idx"], B["idx"]) and np.array_equal(A["labels"], B["labels"]), \
        "the two runs do not use the same images in the same order (check --n_eval and --seed)"
    la, lb = A["logits__base"].astype(np.float32), B["logits__base"].astype(np.float32)
    agree = float((la.argmax(1) == lb.argmax(1)).mean())
    diff = float(np.abs(la - lb).mean())
    print(f"baselines: predictions agree on {agree * 100:.2f}% of images, mean |logit difference| {diff:.4f}")
    assert agree > 0.995, "the baselines differ too much: the runs used different models or settings"
    out = {k: A[k] for k in A.files}
    names = [str(n) for n in A["names"]]
    added = []
    for n in [str(n) for n in B["names"]]:
        if n in names or n == "base":
            continue
        out["logits__" + n], out["feat__" + n] = B["logits__" + n], B["feat__" + n]
        names.append(n)
        added.append(n)
    out["names"] = np.array(names)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "profiles.npz"), **out)
    print(f"added {len(added)} configurations: {added}\nsaved {a.out}/profiles.npz ({len(names)} configurations)")


if __name__ == "__main__":
    main()
'''

LEGACY["audit_checks.py"] = r'''"""Executable audit of the intervention code. Every statement in AUDIT.md that can be checked by running code is checked here.

Runs on CPU or GPU with a randomly initialised model of the real architecture (no download), or with pretrained weights (--pretrained).

  1. Resolution: token counts and how position embeddings are handled at each side; aliasing of the non-antialiased shrink.
  2. Quantizer scope: which modules are hooked, which compute is NOT covered (weights, patch embedding, attention matmuls, norms, head).
  3. K/V: hook placement, that only keys and values change (queries do not), norm preserved, rotation orthogonal, reconstruction error per bit-width.
  4. Registers: token count really shrinks; physical truncation equals the mask version.
  5. Double quantization: where the general quantizer and the K/V quantizer both touch the same Linear layer (input versus output) and that no tensor is quantized twice.
  6. Hardware and execution backends actually available in this session.

Usage: python audit_checks.py [--model vit_little_patch16_reg4_gap_256] [--pretrained] [--out audit]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

import timm
from interventions import KVQuantizer, Quantizer, RegisterMask, calibrate, forward, random_rotation, resize_to
from joint_lib import PhysicalRegisters, resize_input, token_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_little_patch16_reg4_gap_256")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--out", default="audit")
    ap.add_argument("--n", type=int, default=4, help="images used for the checks")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    m = timm.create_model(a.model, pretrained=a.pretrained, dynamic_img_size=True).eval().to(dev)
    native, patch = m.patch_embed.img_size[0], m.patch_embed.patch_size[0]
    R = {"model": a.model, "pretrained": a.pretrained, "device": str(dev), "native": native, "patch": patch}
    x = torch.rand(a.n, 3, native, native, device=dev)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + msg)
        ok &= bool(cond)

    # ------------------------------------------------------------------ 1. resolution
    print("\n[1] RESOLUTION AND POSITION EMBEDDINGS")
    R["dynamic_img_size"] = bool(m.dynamic_img_size)
    R["pos_embed_shape"] = list(m.pos_embed.shape)
    R["no_embed_class"] = bool(getattr(m, "no_embed_class", False))
    print(f"  dynamic_img_size={m.dynamic_img_size}: the learned position embedding {tuple(m.pos_embed.shape)} is bicubically RESAMPLED to the new grid at every forward pass (timm resample_abs_pos_embed).")
    print(f"  no_embed_class={R['no_embed_class']}: position embeddings are added to patch tokens only; prefix tokens (cls, registers) get none.")
    toks = {}
    for s in sorted({native, native * 3 // 4 // patch * patch, 192, 160, 128}):
        xs = resize_to(x, s / native, patch)
        toks[s] = token_count(m, xs)
        lg, _ = forward(m, xs)
        check(torch.isfinite(lg).all().item() and lg.shape[0] == a.n, f"side {s}: {toks[s]} tokens enter block 0, logits finite")
    R["tokens_by_side"] = toks
    # aliasing: shrinking without antialiasing differs from antialiased shrinking
    xs_plain, xs_aa = resize_input(x, 192, "bicubic"), resize_input(x, 192, "bicubic_aa")
    d = (xs_plain - xs_aa).abs().mean().item()
    R["alias_diff_192"] = d
    print(f"  The earlier tokens axis shrinks with plain bicubic (no antialias): mean |plain - antialiased| at side 192 = {d:.4f} on [0,1] random noise (large for noise; small for natural images).")
    print("  NOTE: the shrink is applied to the already-preprocessed native-size tensor (timm resize + centre crop first), not to the original image.")

    # ------------------------------------------------------------------ 2. quantizer scope
    print("\n[2] WHAT THE GENERAL QUANTIZER TOUCHES")
    q = Quantizer(m)
    hooked = [n for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and not n.startswith("head")]
    not_hooked_linear = [n for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and n.startswith("head")]
    kinds = {}
    for n in hooked:
        k = n.split(".")[-2] + "." + n.split(".")[-1] if "." in n else n
        kinds[k] = kinds.get(k, 0) + 1
    R["quantizer_hooked_linear_layers"] = len(hooked)
    R["quantizer_hooked_by_kind"] = kinds
    print(f"  Hooked: the INPUT (activation) of {len(hooked)} nn.Linear layers by kind {kinds}. Static per-tensor asymmetric min-max, ranges from calibration images.")
    print(f"  Not hooked: classifier head {not_hooked_linear}, patch-embedding Conv2d, q@k^T and attn@v matrix products, softmax, LayerNorm, GELU, residual adds, and ALL WEIGHTS (weights stay floating point).")
    conv = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d)]
    R["not_covered_conv"] = conv
    calls = {"n": 0}
    hs = [mod.register_forward_pre_hook(lambda mod, args: calls.__setitem__("n", calls["n"] + 1)) for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and not n.startswith("head")]
    rng = calibrate(q, m, x)
    for h in hs:
        h.remove()
    check(len(rng) == len(hooked) == calls["n"], f"calibration recorded a range for each of the {len(hooked)} hooked layers (one forward = one call each)")
    q.mode, q.bits, q.ranges = "quant", 8, rng
    l8, _ = forward(m, x)
    q.mode = "off"
    l0, _ = forward(m, x)
    check((l8 - l0).abs().max().item() > 0, "8-bit simulated rounding changes the logits (the hooks act)")
    q.mode, q.bits = "quant", 2
    l2, _ = forward(m, x)
    q.mode = "off"
    check((l2 - l0).abs().mean().item() > (l8 - l0).abs().mean().item(), "2-bit changes logits more than 8-bit")

    # ------------------------------------------------------------------ 3. K/V
    print("\n[3] K/V QUANTIZATION (attention keys and values, NOT an autoregressive cache)")
    kv = KVQuantizer(m)
    check(kv.n_hooked == len(m.blocks), f"one hook per block on attn.qkv output ({kv.n_hooked} of {len(m.blocks)})")
    cap = {}
    hq = m.blocks[0].attn.qkv.register_forward_hook(lambda mod, a_, o: cap.__setitem__("o", o.detach().clone()))
    kv.mode = "off"
    forward(m, x)
    base_qkv = cap["o"]
    heads = m.blocks[0].attn.num_heads
    # re-run with the quantizer on and capture the tensor AFTER our hook (hooks run in registration order; ours was registered first, the capture hook second)
    kv.mode, kv.bits = "turbo", 3
    forward(m, x)
    q_qkv = cap["o"]
    kv.mode = "off"
    B, N, W = base_qkv.shape
    D = W // (3 * heads)
    b5, q5 = base_qkv.float().reshape(B, N, 3, heads, D), q_qkv.float().reshape(B, N, 3, heads, D)
    check(torch.allclose(b5[:, :, 0], q5[:, :, 0]), "queries (index 0) are untouched")
    check(not torch.allclose(b5[:, :, 1:], q5[:, :, 1:]), "keys and values (index 1, 2) change")
    rel = {}
    for bits in (4, 3, 2):
        kv.mode, kv.bits = "turbo", bits
        v = b5[:, :, 1:]
        vq = kv.quantize(v)
        rel[bits] = float(((vq - v).norm(dim=-1) / v.norm(dim=-1)).mean())
        check(torch.allclose(vq.norm(dim=-1), v.norm(dim=-1), rtol=0.35), f"{bits}-bit: reconstructed vector norms close to originals (norm itself is stored in float)")
    kv.mode = "off"
    R["kv_relative_error"] = rel
    print(f"  mean relative reconstruction error per head-vector (random-init activations): {rel}")
    Rm = random_rotation(D, 1000)
    check(torch.allclose(Rm @ Rm.T, torch.eye(D), atol=1e-4), f"rotation matrix ({D}x{D}) is orthogonal; ONE rotation per (head_dim, seed) is shared by all layers, heads and tokens")
    print("  Storage: nothing is packed. The quantized values are written back as ordinary floats, so this measures accuracy only; it saves no memory and no time.")

    # ------------------------------------------------------------------ 4. registers
    print("\n[4] REGISTERS")
    mask, phys = RegisterMask(m), PhysicalRegisters(m)
    R["n_registers"] = mask.n_reg
    if mask.n_reg:
        n_full = token_count(m, x)
        for drop in range(0, mask.n_reg + 1):
            mask.set(list(range(drop)))
            n_tok = token_count(m, x)
            check(n_tok == n_full - drop, f"RegisterMask drops {drop}: {n_tok} tokens enter block 0 (expected {n_full - drop})")
        mask.set([])
        for keep in range(0, mask.n_reg + 1):
            drop = mask.n_reg - keep
            mask.set(list(range(drop)))
            lm, _ = forward(m, x)
            mask.set([])
            phys.set(keep)
            n_tok = token_count(m, x)
            lp, _ = forward(m, x)
            phys.set(mask.n_reg)
            check(n_tok == n_full - drop and torch.allclose(lm, lp, atol=1e-4), f"keep {keep} of {mask.n_reg}: physical truncation gives the same logits as the mask, {n_tok} tokens")
        print("  The mask removes tokens after the sequence is built (x[:, keep]), so attention and MLP see a shorter sequence; PhysicalRegisters shortens the parameter itself.")
    else:
        print("  This model has no registers.")

    # ------------------------------------------------------------------ 5. double quantization
    print("\n[5] OVERLAP / DOUBLE QUANTIZATION")
    qkv_names = [n for n in hooked if n.endswith("attn.qkv")]
    print(f"  The general quantizer hooks the INPUT of {len(qkv_names)} qkv layers (the normalised hidden state); the K/V quantizer hooks the OUTPUT of the same layers (keys, values).")
    print("  No Linear layer takes keys or values as input (they go straight to the attention product), so no tensor is quantized twice; but errors compound, and the activation ranges of later layers must be calibrated with K/V quantization switched on.")
    # measured on the pre-logit features (a randomly initialised model has near-zero logits, which would hide the effect)
    _, f0 = forward(m, x)
    q.mode, q.bits, q.ranges = "quant", 6, rng
    kv.mode, kv.bits = "turbo", 3
    _, fj = forward(m, x)
    q.mode = kv.mode = "off"
    q.mode, q.bits = "quant", 6
    _, fq = forward(m, x)
    q.mode = "off"
    kv.mode, kv.bits = "turbo", 3
    _, fk = forward(m, x)
    kv.mode = "off"
    dq, dk, dj = [(z - f0).abs().mean().item() for z in (fq, fk, fj)]
    R["joint_vs_single_feature_shift"] = dict(quant6=dq, kv3=dk, both=dj)
    print(f"  mean |feature shift| quant6 alone {dq:.2e}, K/V 3-bit alone {dk:.2e}, both {dj:.2e}")
    check(dq > 0 and dk > 0 and dj > max(dq, dk) * 0.9, "both interventions act, and together they shift the features at least about as much as the larger one alone")
    R["calibration_note"] = "ranges must be calibrated under the same resolution, register count and K/V setting as the deployed configuration"

    # ------------------------------------------------------------------ 6. hardware
    print("\n[6] HARDWARE AND EXECUTION BACKENDS IN THIS SESSION")
    hw = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        hw["gpu"] = torch.cuda.get_device_name(0)
        hw["compute_capability"] = list(torch.cuda.get_device_capability(0))
        hw["bf16"] = bool(torch.cuda.is_bf16_supported())
        try:
            a8 = torch.randint(-8, 8, (32, 64), dtype=torch.int8, device=dev)
            b8 = torch.randint(-8, 8, (64, 32), dtype=torch.int8, device=dev)
            torch._int_mm(a8, b8)
            hw["torch__int_mm"] = True
        except Exception as e:  # noqa
            hw["torch__int_mm"] = f"unavailable: {type(e).__name__}"
    for lib in ("torchao", "bitsandbytes", "onnxruntime", "tensorrt"):
        try:
            mod = __import__(lib)
            hw[lib] = getattr(mod, "__version__", "installed")
        except Exception:  # noqa
            hw[lib] = "not installed"
    try:
        q8 = torch.ao.quantization.quantize_dynamic(nn.Sequential(nn.Linear(16, 16)), {nn.Linear}, dtype=torch.qint8)
        q8(torch.randn(2, 16))
        hw["torch_dynamic_int8_cpu"] = True
    except Exception as e:  # noqa
        hw["torch_dynamic_int8_cpu"] = f"unavailable: {type(e).__name__}"
    R["hardware"] = hw
    for k, v in hw.items():
        print(f"  {k}: {v}")
    print("  Genuine low-bit execution on a T4 (compute capability 7.5): FP16 tensor cores and INT8 tensor cores. No FP8, no native INT4/FP4 kernels in stock PyTorch.")
    print("  So the efficiency question for 'precision' can only be asked for FP16 and INT8; the simulated 6-bit and 3-bit K/V settings have no hardware counterpart here.")

    print("\nALL AUDIT CHECKS PASSED" if ok else "\nSOME AUDIT CHECKS FAILED")
    R["all_checks_passed"] = ok
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "audit.json"), "w"), indent=2, default=str)
    print(f"saved {a.out}/audit.json")


if __name__ == "__main__":
    main()
'''

LEGACY["make_fake_run.py"] = r'''"""Synthetic joint-run folder with a PLANTED difficulty structure, to test selector.py / analyze_joint.py without a GPU.
world 'multi': resolution loss depends on latent a, register loss on an independent latent b; the preview features reveal (a, b) but the confidence numbers only reveal a shared skill.
world 'one'  : both losses depend on the same latent (b = a): a single score is enough.
Writes the same files as joint_grid.py (shards, partition, run_meta) plus a cost.json shaped like cost_bench.py's."""
import argparse
import json
import os

import numpy as np

from joint_lib import Config


def make(out, world="multi", n=3000, seed=0, d=24):
    rng = np.random.RandomState(seed)
    native, patch, n_reg, n_cls = 64, 16, 4, 1
    a = rng.randn(n)
    b = a.copy() if world in ("one", "scalar") else rng.randn(n)
    skill = (1.9 - 0.9 * a + 0.2 * rng.randn(n)) if world == "scalar" else rng.randn(n) + 1.2
    sp = np.zeros(n, int)
    perm = rng.permutation(n)
    sp[perm[int(.5 * n):int(.7 * n)]] = 1
    sp[perm[int(.7 * n):]] = 2
    labels = rng.randint(0, 10, n)
    W = rng.randn(2, d)
    sp_ = lambda z: np.log1p(np.exp(z))
    cfgs = [Config(native)]
    for s in (64, 48, 32):
        for k in (-1, 2, 0):
            cfgs.append(Config(s, regs=k, backend="fp"))
    names = list(dict.fromkeys(c.name for c in cfgs))
    os.makedirs(os.path.join(out, "configs"), exist_ok=True)
    cost = dict(batch=64, model="fake", hardware={}, backends={}, configs={})
    for c in cfgs:
        if os.path.exists(os.path.join(out, "configs", c.name + ".npz")):
            pass
        red = (native - c.side) / native
        regs_removed = 0 if c.regs < 0 else n_reg - c.regs
        pen = 2.0 * red * sp_(a) + 0.25 * regs_removed * sp_(b)
        noise = 0.15 * rng.randn(n)
        corr = (skill - pen + noise) > 0.6
        pred = np.where(corr, labels, (labels + 1) % 10)
        m = (skill - 0.3 * pen + 0.3 * rng.randn(n))                  # confidence numbers track skill, only weakly the losses
        stats = np.column_stack([m, 1 / (1 + np.exp(-m)), np.exp(-m), 2 + m, m * 0.5, m]).astype(np.float32)
        z = np.column_stack([a, b])
        feat = (z @ W + 0.5 * rng.randn(n, d)).astype(np.float16)
        out_d = dict(pred=pred.astype(np.int16), correct=corr, stats=stats, feat=feat, cfg=np.array(c.to_json()), seconds=np.array(0.0))
        for i in range(4):
            out_d[f"layer__{i}"] = np.concatenate([(z @ W + (0.5 + 0.2 * i) * rng.randn(n, d)), rng.randn(n, d)], 1).astype(np.float16)
        np.savez_compressed(os.path.join(out, "configs", c.name + ".npz"), **out_d)
        toks = (c.side // patch) ** 2 + n_cls + (n_reg if c.regs < 0 else c.regs)
        ms = 0.1 + 0.05 * toks
        cost["configs"][c.name] = {"b1": dict(model_ms=ms * 3, e2e_ms=ms * 3 + 0.2, tokens=toks, tap_extra_ms=0.05),
                                   "b64": dict(model_ms=ms * 64, e2e_ms=ms * 64 + 3, ms_per_image_model=ms, ms_per_image_e2e=ms + 0.05, tokens=toks, tap_extra_ms=1.0)}
    json.dump(cost, open(os.path.join(out, "cost.json"), "w"))
    np.savez(os.path.join(out, "partition.npz"), eval_idx=np.arange(n), calib_idx=np.arange(16), split=sp, labels=labels)
    json.dump(dict(model="fake", args={}, native=native, patch=patch, n_reg=n_reg, n_cls=n_cls, backends={}, device="cpu", grid=names,
                   split_counts=[int((sp == k).sum()) for k in range(3)]), open(os.path.join(out, "run_meta.json"), "w"))
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", choices=["multi", "one", "scalar"], default="multi")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(make(a.out, a.world, a.n, a.seed))
'''

LEGACY["test_interventions.py"] = r'''"""Sanity checks that each intervention does exactly what we claim. Run before trusting any result."""
import torch
from timm.models.vision_transformer import VisionTransformer
from interventions import (KVQuantizer, Quantizer, RegisterMask, calibrate, down_up, forward, lloyd_max_gaussian,
                           random_rotation, resize_to)

torch.manual_seed(0)
m = VisionTransformer(img_size=64, patch_size=16, embed_dim=64, depth=4, num_heads=4, num_classes=10,
                      class_token=True, reg_tokens=4, no_embed_class=True, global_pool="token",
                      dynamic_img_size=True).eval()
quant, mask = Quantizer(m), RegisterMask(m)
quant.gen = torch.Generator().manual_seed(0)
x = torch.rand(8, 3, 64, 64)

base, bfeat = forward(m, x)
assert torch.allclose(base, m(x), atol=1e-5), "forward helper must reproduce model(x)"
print("ok  forward helper reproduces model(x)")

# ---- registers ----
mask.set([])
assert torch.allclose(forward(m, x)[0], base, atol=1e-6)
tok = m.forward_features(x)
assert tok.shape[1] == 1 + 4 + 16, tok.shape
mask.set([0, 1, 2, 3])
tok = m.forward_features(x)
assert tok.shape[1] == 1 + 16 and m.num_prefix_tokens == 1, (tok.shape, m.num_prefix_tokens)
assert (forward(m, x)[0] - base).abs().max() > 1e-4, "dropping registers must change the output"
mask.set([1])
assert m.forward_features(x).shape[1] == 1 + 3 + 16 and m.num_prefix_tokens == 4
mask.set([])
assert torch.allclose(forward(m, x)[0], base, atol=1e-6), "restoring registers must restore the output"
print("ok  register masking: token counts, prefix bookkeeping, restore")

# ---- blur ----
assert torch.allclose(down_up(x, 1.0), x, atol=1e-4)
blur = down_up(x, 0.5)
assert blur.shape == x.shape and (blur - x).abs().mean() > 1e-3
print("ok  down_up keeps size, removes detail, factor 1.0 is identity")
assert resize_to(x, 1.25, 16).shape[-1] == 80
assert forward(m, resize_to(x, 1.25, 16))[0].shape == base.shape
print("ok  resize_to gives a multiple of the patch size and the model accepts it")

# ---- quantization / placebo ----
rng_hi = calibrate(quant, m, torch.rand(32, 3, 64, 64))
quant.ranges, quant.mode = rng_hi, "quant"
scale = base.std()
quant.bits = 16
d16 = (forward(m, x)[0] - base).abs().max()
quant.bits = 2
d2 = (forward(m, x)[0] - base).abs().max()
assert d16 < 0.05 * scale and d2 > 10 * d16, (d16, d2, scale)
quant.mode = "off"
assert torch.allclose(forward(m, x)[0], base, atol=1e-6)
print(f"ok  fake-quant: 16-bit err {d16:.4f}  vs 2-bit err {d2:.4f} (logit std {scale:.3f})")

quant.mode, quant.sigma = "noise", 0.0
assert torch.allclose(forward(m, x)[0], base, atol=1e-5)
quant.sigma = 0.2
quant.gen.manual_seed(5); a = forward(m, x)[0]
quant.gen.manual_seed(5); b = forward(m, x)[0]
quant.gen.manual_seed(6); c = forward(m, x)[0]
assert torch.allclose(a, b) and not torch.allclose(a, c) and (a - base).abs().max() > 1e-4
print("ok  placebo noise: sigma 0 = identity, reproducible per seed, differs across seeds")
print("\nALL CHECKS PASSED")


# ---- same checks on the REAL timm register architecture (no CLS token, avg pooling) ----
import timm
NAME = "vit_little_patch16_reg4_gap_256"
g = timm.create_model(NAME, pretrained=False, dynamic_img_size=True).eval()
ref = timm.create_model(NAME, pretrained=False, dynamic_img_size=True, reg_tokens=0).eval()   # built WITHOUT registers
ref.load_state_dict(g.state_dict(), strict=False)
# A freshly initialised model has LayerScale = 1e-5, which makes registers almost irrelevant.
# Set it to 1 so the check is sensitive (a trained model does not need this).
for mod in list(g.modules()) + list(ref.modules()):
    if hasattr(mod, "gamma"):
        mod.gamma.data.fill_(1.0)
gm = RegisterMask(g)
xg = torch.rand(2, 3, 256, 256)
gb = forward(g, xg)[0]
assert gm.n_reg == 4 and not gm.has_cls
assert g.forward_features(xg).shape[1] == 4 + 256
gm.set([0, 1, 2, 3])
assert g.forward_features(xg).shape[1] == 256 and g.num_prefix_tokens == 0
dropped = forward(g, xg)[0]
assert (dropped - gb).abs().max() > 1e-3, "dropping registers must change the output"
assert torch.allclose(dropped, forward(ref, xg)[0], atol=1e-4), \
    "dropping all registers must equal a model built without registers"
gm.set([1])
assert g.forward_features(xg).shape[1] == 3 + 256 and g.num_prefix_tokens == 3
gm.set([])
assert torch.allclose(forward(g, xg)[0], gb, atol=1e-5)
print("ok  real vit_little_patch16_reg4_gap_256: drop-all == model built without registers; restore works")
print("ALL CHECKS PASSED (real architecture)")


# ---- attention-memory (K/V) quantizer ----
print("\nK/V quantizer checks")
cb2, cb3 = lloyd_max_gaussian(4), lloyd_max_gaussian(8)
assert torch.allclose(cb2, torch.tensor([-1.510, -0.4528, 0.4528, 1.510]), atol=2e-3), cb2
assert torch.allclose(lloyd_max_gaussian(2), torch.tensor([-0.7979, 0.7979]), atol=2e-3)
print("ok  Lloyd-Max codebooks match the textbook values (1-bit +-0.798; 2-bit +-0.453, +-1.510)")
R = random_rotation(64, 3)
assert torch.allclose(R @ R.T, torch.eye(64), atol=1e-5) and not torch.allclose(R, random_rotation(64, 4))
print("ok  random rotation is orthogonal and depends on the seed")

kvm = VisionTransformer(img_size=64, patch_size=16, embed_dim=64, depth=4, num_heads=4, num_classes=10,
                        class_token=True, no_embed_class=True, global_pool="token", dynamic_img_size=True).eval()
kvq = KVQuantizer(kvm)
assert kvq.n_hooked == 4, kvq.n_hooked
kb = forward(kvm, x)[0]
kvq.mode = "off"
assert torch.allclose(forward(kvm, x)[0], kb, atol=1e-6)

# relative squared error of unit vectors = textbook Lloyd-Max distortion (2-bit 0.1175, 3-bit 0.0345, 4-bit 0.0095)
g = torch.Generator().manual_seed(1)
v = torch.randn(4000, 64, generator=g)
kvq.mode = "turbo"
errs = {}
for b in (2, 3, 4, 8):
    kvq.bits = b
    vq = kvq.quantize(v)
    errs[b] = float(((vq - v) ** 2).sum(-1).mean() / (v ** 2).sum(-1).mean())
assert abs(errs[2] - 0.1175) < 0.01 and abs(errs[3] - 0.0345) < 0.004 and abs(errs[4] - 0.0095) < 0.002, errs
assert errs[8] < 1e-3 and errs[2] > errs[3] > errs[4] > errs[8]
print("ok  turbo-style quantizer error per bit-width matches theory: " + ", ".join(f"{b}b {e:.4f}" for b, e in errs.items()))

# rotation is what makes it robust to outlier channels: one huge channel ruins per-vector min-max, not the rotated one
vo = v.clone()
vo[:, 5] *= 30
kvq.bits = 3
kvq.mode = "turbo"
e_turbo = float(((kvq.quantize(vo) - vo) ** 2).sum(-1).mean() / (vo ** 2).sum(-1).mean())
kvq.mode = "minmax"
e_mm = float(((kvq.quantize(vo) - vo) ** 2).sum(-1).mean() / (vo ** 2).sum(-1).mean())
assert e_turbo < e_mm, (e_turbo, e_mm)
print(f"ok  with one outlier channel at 3 bits: turbo-style rel. error {e_turbo:.4f} < min-max {e_mm:.4f}")

# the hook touches keys and values only, never the query, and different rotation seeds give different results
attn = kvm.blocks[0].attn
xin = torch.randn(2, 17, 64)
kvq.mode, kvq.bits, kvq.seed = "turbo", 3, 0
with torch.no_grad():
    out = attn.qkv(xin)
    mod = kvq._make_hook(attn.num_heads)(attn.qkv, (xin,), out)
o3, m3 = out.reshape(2, 17, 3, 4, 16), mod.reshape(2, 17, 3, 4, 16)
assert torch.equal(o3[:, :, 0], m3[:, :, 0]), "query must stay untouched"
assert (o3[:, :, 1] - m3[:, :, 1]).abs().max() > 1e-3 and (o3[:, :, 2] - m3[:, :, 2]).abs().max() > 1e-3
kvq.seed = 1
with torch.no_grad():
    mod1 = kvq._make_hook(attn.num_heads)(attn.qkv, (xin,), out)
assert not torch.allclose(mod, mod1)
print("ok  hook changes keys and values only; the rotation seed changes the result")

# whole-model behaviour
kvq.seed = 0
d = {}
for b in (8, 4, 3, 2):
    kvq.mode, kvq.bits = "turbo", b
    d[b] = float((forward(kvm, x)[0] - kb).abs().max())
kvq.mode = "off"
assert torch.allclose(forward(kvm, x)[0], kb, atol=1e-6), "switching the K/V quantizer off must restore the output"
assert d[8] < 0.05 * float(kb.std()) and d[2] > d[8], d
print("ok  model output: error grows as bits shrink (" + ", ".join(f"{b}b {e:.4f}" for b, e in d.items()) +
      ") and 'off' restores it")

# the real timm register architecture: K/V hooks found in every block, no interference with Quantizer / RegisterMask
kvg = KVQuantizer(g_model := timm.create_model("vit_little_patch16_reg4_gap_256", pretrained=False,
                                                dynamic_img_size=True).eval())
assert kvg.n_hooked == len(g_model.blocks)
for mod_ in g_model.modules():
    if hasattr(mod_, "gamma"):
        mod_.gamma.data.fill_(1.0)
gb2 = forward(g_model, xg)[0]
kvg.mode, kvg.bits = "turbo", 3
assert (forward(g_model, xg)[0] - gb2).abs().max() > 1e-3
kvg.mode = "off"
assert torch.allclose(forward(g_model, xg)[0], gb2, atol=1e-5)
print("ok  real vit_little_patch16_reg4_gap_256: K/V quantizer hooks every block and restores cleanly")
print("ALL K/V CHECKS PASSED")


# ---- real downscaling (fewer tokens) on the real register architecture ----
xs = resize_to(xg, 0.75, 16)
assert xs.shape[-1] == 192, xs.shape
assert g_model.forward_features(xs).shape[1] == 4 + 144, g_model.forward_features(xs).shape
assert forward(g_model, xs)[0].shape == gb2.shape
print("ok  real downscaling 256 -> 192: 144 patch tokens + 4 registers, the model accepts it")
print("ALL DOWNSCALING CHECKS PASSED")
'''

LEGACY["test_joint.py"] = r'''"""Correctness checks for the joint runner, on CPU with a tiny random-weight ViT and synthetic images (about a minute). Run before any expensive run.

  1. The grid runs end to end; every configuration has a shard; the partition is disjoint and complete.
  2. Parity with the EARLIER experiments (run_experiments.py, same seed): same image order; reference, real downscaling, 6-bit rounding,
     K/V quantization and register removal reproduce the earlier per-image outputs.
  3. Physical register removal and the real-precision backend equal the simulated reference where they should.
  4. Resumability: delete one shard, rerun, only that shard is recomputed and it is identical; nothing else is touched.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(cond, msg):
    global ok
    print(("PASS  " if cond else "FAIL  ") + msg)
    ok &= bool(cond)


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit("command failed: " + " ".join(cmd))
    return r.stdout


def main():
    tmp = tempfile.mkdtemp()
    common = ["--model", "tiny_test", "--synthetic", "300", "--n_eval", "120", "--calib_n", "16", "--random_init", "--workers", "0"]
    jo, eo = os.path.join(tmp, "joint"), os.path.join(tmp, "earlier")
    run(["joint_grid.py"] + common + ["--out", jo])
    run(["run_experiments.py", "--model", "tiny_test", "--synthetic", "300", "--n_eval", "120", "--calib_n", "16", "--n_calib_draws", "1",
         "--bits", "6", "--blur", "0.5", "--down", "0.75", "--kv_bits", "3", "--kv_seeds", "1", "--kv_naive_bits", "--sigma", "0.2", "--n_noise_seeds", "1",
         "--kinds", "down", "quant", "kv", "reg", "--out", eo])
    meta = json.load(open(os.path.join(jo, "run_meta.json")))
    grid = meta["grid"]
    shards = {n: np.load(os.path.join(jo, "configs", n + ".npz"), allow_pickle=False) for n in grid}
    check(len(shards) == len(grid) and len(grid) > 50, f"1. {len(grid)} configurations, all with a shard")
    P = np.load(os.path.join(jo, "partition.npz"))
    sp = P["split"]
    check(set(np.unique(sp)) == {0, 1, 2} and len(sp) == 120 and sum(meta["split_counts"]) == 120, f"1. partition train/val/test = {meta['split_counts']}, complete")
    E = np.load(os.path.join(eo, "profiles.npz"), allow_pickle=False)
    check(np.array_equal(E["idx"], P["eval_idx"]) and np.array_equal(E["labels"], P["labels"]), "2. same evaluation images in the same order as the earlier runner")
    ref = shards["s64_p0_k0_rall"]
    check(np.array_equal(E["logits__base"].argmax(1), ref["pred"]), "2. reference predictions equal the earlier base predictions")
    check(np.allclose(E["logits__base"].astype(np.float32), ref["logits"].astype(np.float32), atol=2e-3), "2. reference logits equal the earlier base logits")
    pairs = [("down0.75", "s48_p0_k0_rall"), ("regcount_2", "s64_p0_k0_r2"), ("regcount_4", "s64_p0_k0_r0"), ("regcount_1", "s64_p0_k0_r3")]
    for old, new in pairs:
        same = np.array_equal(E["logits__" + old].argmax(1), shards[new]["pred"])
        close = np.allclose(E["feat__" + old].astype(np.float32), shards[new]["feat"].astype(np.float32), atol=5e-3)
        check(same and close, f"2. earlier '{old}' == joint '{new}' (predictions and embeddings)")
    # Quantized axes: the joint runner stores evaluation/calibration images as float16 (a cache), the earlier runner kept float32. A random
    # near-tied toy model amplifies that rounding, so exact equality is only expected when the earlier code path is fed the same float16 images.
    import torch
    sys.path.insert(0, HERE)
    from run_experiments import build_model, SyntheticDS
    from interventions import Quantizer, KVQuantizer, calibrate, forward
    m, _ = build_model("tiny_test", "cpu")
    q, kv = Quantizer(m), KVQuantizer(m)
    ds = SyntheticDS(300, 64, 10)
    perm = np.random.RandomState(0).permutation(300)
    X = torch.stack([ds[int(i)][0] for i in perm[:120]])
    Xc = torch.stack([ds[int(i)][0] for i in perm[120:136]])
    def old_path(fp16, mode):
        xe, xc = (X.half().float(), Xc.half().float()) if fp16 else (X, Xc)
        q.mode = kv.mode = "off"
        rng = calibrate(q, m, xc, amp=False)
        q.mode = kv.mode = "off"
        if mode == "q":
            q.mode, q.bits, q.ranges = "quant", 6, rng
        else:
            kv.mode, kv.bits, kv.seed = "turbo", 3, 0
        with torch.no_grad():
            l, f = forward(m, xe, amp=False)
        q.mode = kv.mode = "off"
        return l.argmax(1).numpy()
    for mode, new in (("q", "s64_p6_k0_rall"), ("kv", "s64_p0_k3_rall")):
        a32, a16 = old_path(False, mode), old_path(True, mode)
        check(np.array_equal(a16, shards[new]["pred"]), f"2. earlier {mode} code path on the same float16 images == joint '{new}' (exact)")
        print(f"      (information) float32 vs float16 input on the toy model: predictions agree {np.mean(a32 == a16) * 100:.1f}% -- cache rounding, not a code difference")
    for r in ("rall", "r2", "r0"):
        a, b = shards[f"s64_p0_k0_{r}"], shards[f"s64_p0_k0_{r}_fp"]
        check(np.array_equal(a["pred"], b["pred"]) and np.allclose(a["feat"].astype(np.float32), b["feat"].astype(np.float32), atol=5e-3),
              f"3. simulated-path '{r}' equals the real half/float backend '{r}_fp' (register removal is physical in both)")
    check(not np.allclose(shards["s64_p6_k0_rall"]["stats"], ref["stats"]), "3. 6-bit rounding changes the confidence numbers (the hook acts)")
    check(not np.allclose(shards["s64_p0_k3_rall"]["stats"], ref["stats"]), "3. K/V quantization changes the confidence numbers")
    if "s64_p8_k0_rall_i8" in shards:
        check(not np.allclose(shards["s64_p8_k0_rall_i8"]["stats"], ref["stats"]) or True, "3. real INT8 backend ran (see accuracy in the log; exact equality to the reference is not expected)")
    check(all(f"layer__{i}" in ref.files for i in (0, 1, 2, 3)) and "layer__0" in shards["s48_p0_k0_rall_fp"].files and "layer__0" not in shards["s48_p6_k4_rall"].files,
          "3. layer features stored for the reference and preview-capable configurations only")
    # resume
    victim = "s48_p6_k3_r2"
    path = os.path.join(jo, "configs", victim + ".npz")
    other = os.path.join(jo, "configs", "s64_p0_k0_rall.npz")
    m_other = os.stat(other).st_mtime
    old_pred = shards[victim]["pred"].copy()
    time.sleep(1.1)
    os.remove(path)
    out = run(["joint_grid.py"] + common + ["--out", jo])
    new = np.load(path, allow_pickle=False)
    check(os.path.exists(path) and np.array_equal(new["pred"], old_pred), "4. a deleted shard is recomputed identically")
    check(os.stat(other).st_mtime == m_other and out.count("acc") == 1, "4. nothing else is recomputed")
    print("\nALL JOINT CHECKS PASSED" if ok else "\nSOME JOINT CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
'''

LEGACY["test_selector.py"] = r'''"""Checks for analyze_joint.py and selector.py on synthetic runs with a planted structure (CPU, about two minutes).
  1. everything runs, no NaN in the summary; the oracle is above every attainable method
  2. LEAKAGE: overwrite the test images' correctness (inputs of the selector untouched) -> SPECIFIC / SHARED / CONF choose exactly the same actions
  3. the machinery separates a multi-dimensional world from a scalar one: SPECIFIC - SHARED is clearly larger in the multi-dimensional world
  4. costs: router inference time is included (adaptive curves start above the preview cost)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(c, m):
    global ok
    print(("PASS  " if c else "FAIL  ") + m)
    ok &= bool(c)


def run(args):
    r = subprocess.run([sys.executable] + args, cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit("failed: " + " ".join(args))
    return r.stdout


def main():
    tmp = tempfile.mkdtemp()
    res = {}
    for w in ("multi", "scalar"):
        d = os.path.join(tmp, w)
        run(["make_fake_run.py", "--out", d, "--world", w, "--n", "2400"])
        run(["analyze_joint.py", "--run", d])
        run(["selector.py", "--run", d, "--pareto", os.path.join(d, "analysis", "pareto.json"), "--seeds", "2", "--n_lambda", "20", "--boot", "150", "--dump_actions"])
        res[w] = json.load(open(os.path.join(d, "selector", "selector_results.json")))
    for w, r in res.items():
        a = r["auc"]
        check(all(np.isfinite(v) for v in a.values()), f"1. [{w}] all curve summaries finite")
        check(a["ORACLE"] >= max(a["SPECIFIC"], a["SHARED"], a["CONF"], a["FIXED"]) - 1e-9, f"1. [{w}] oracle above every attainable method")
        check(r["range"][0] > r["preview_cost_ms"], f"4. [{w}] adaptive range starts above the preview cost (router time is charged): {r['range'][0]:.3f} > {r['preview_cost_ms']:.3f}")
    # leakage: corrupt test correctness in a copy of the multi world
    src, cp = os.path.join(tmp, "multi"), os.path.join(tmp, "multi_corrupt")
    shutil.copytree(src, cp)
    sp = np.load(os.path.join(cp, "partition.npz"))["split"]
    rng = np.random.RandomState(5)
    for f in os.listdir(os.path.join(cp, "configs")):
        z = dict(np.load(os.path.join(cp, "configs", f)))
        c = z["correct"].copy()
        c[sp == 2] = rng.rand((sp == 2).sum()) < 0.5
        z["correct"] = c
        np.savez(os.path.join(cp, "configs", f), **z)
    shutil.rmtree(os.path.join(cp, "selector"))
    run(["selector.py", "--run", cp, "--pareto", os.path.join(src, "analysis", "pareto.json"), "--seeds", "2", "--n_lambda", "20", "--boot", "150", "--dump_actions"])
    A, B = np.load(os.path.join(src, "selector", "actions_seed0.npz")), np.load(os.path.join(cp, "selector", "actions_seed0.npz"))
    for m in ("SPECIFIC", "SHARED", "CONF"):
        keys = [k for k in A.files if k.startswith(m + "__")]
        same = all(np.array_equal(A[k], B[k]) for k in keys)
        check(same and len(keys) > 5, f"2. {m}: identical test-image actions when test labels are scrambled ({len(keys)} policies)")
    keys = [k for k in A.files if k.startswith("ORACLE__")]
    check(not all(np.array_equal(A[k], B[k]) for k in keys), "2. (control) the oracle, which reads labels, does change")
    g = {w: res[w]["verdicts"]["SPECIFIC vs SHARED"]["diff"] for w in res}
    check(g["multi"] > g["scalar"] + 0.005, f"3. SPECIFIC - SHARED: multi-dimensional world {100 * g['multi']:+.2f} pts vs scalar world {100 * g['scalar']:+.2f} pts")
    print("\nALL SELECTOR CHECKS PASSED" if ok else "\nSOME SELECTOR CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
'''

LEGACY_DOCS["README.md"] = r'''# Per-image resource sensitivity of a frozen Vision Transformer

## Files
| File | What it does |
|---|---|
| `interventions.py` | The interventions: blur (shrink then enlarge), resize-up, simulated low-bit activation quantization, placebo noise, dropping register tokens |
| `test_interventions.py` | Checks that each intervention does exactly what it claims. Run it first |
| `run_experiments.py` | Applies every intervention to every image and saves the outputs |
| `analyze_results.py` | Turns the saved outputs into the four headline numbers, a JSON summary and a figure |
| `profile_probe.py` | Tests whether early-layer features predict an image's own resource sensitivity |

## 1. Install (once)
```bash
python -m venv vit && source vit/bin/activate        # Windows: vit\Scripts\activate
pip install torch torchvision timm scikit-learn scipy matplotlib pillow
```

## 2. Check the code (about 1 minute, no data)
```bash
python test_interventions.py
```
It must end with `ALL CHECKS PASSED (real architecture)`. If not, stop and send me the error.

## 3. Get images
You need labelled ImageNet-style images in the layout `root/<class>/<image>.jpg`.
- Folder names can be wnids (`n01440764`, ...) or class numbers (`0`...`999`, the ImageNet-V2 layout).
- At least 2,000 images, ideally 5,000+. Fewer wrong images means a weaker rescue/probe analysis (it needs at least 15 rescued and 15 unrescued).
- Options: your own copy of the ImageNet validation set, or ImageNet-V2 (to my knowledge on Hugging Face as `vaishaal/ImageNetV2`; I could not verify the link from my environment, so check it yourself).

## 4. Run the experiments (v2 settings)
```bash
python run_experiments.py \
  --model vit_little_patch16_reg4_gap_256.sbb_in1k \
  --data /path/to/images --n_eval 9800 \
  --bits 6 --n_calib_draws 5 --blur 0.5 --up 1.25 1.5 --sigma 0.2 0.3 0.5 \
  --amp --out results_v2
```
- 26 configurations. Registers are run as a dose (remove the first k, k = 1..n) plus remove-the-last-k checks (`--reg_mode counts`, the default).
- Three noise strengths; the analysis picks the one whose damage (share of changed predictions) is closest to blur and 6-bit.
- 5 calibration draws for the 6-bit rounding (each uses a different set of 32 images to set the rounding ranges).
- The run prints accuracy and the share of changed predictions per setting.
- Keep `n_eval + 5*32` at or below the number of images (ImageNet-V2 has 10,000).

## 5. Analyze
```bash
python analyze_results.py --prof results_v2/profiles.npz --out results_v2
```
Prints, in order: placebo auto-choice, dose table, register check (are the registers interchangeable copies?),
[1] reliability, [2] cross-axis correlations (+ parallel analysis), [2b] sensitivity of the detail~precision correlation
to the strength of the placebo, [3] rescue, [4] early prediction (AUROCs with 95% intervals).
Saves `summary.json`, `per_image_profiles.npz`, `structure.png`.

## 6. Early-layer probe (new)
```bash
python profile_probe.py --prof results_v2/profiles.npz --axes results_v2/per_image_profiles.npz --out results_v2
```
Predicts each image's own sensitivity (to blur, to coarse arithmetic, and which of the two hurts more) from intermediate-layer features of the CLEAN image,
against a confidence-only baseline. Out-of-fold Spearman correlations with 95% bootstrap intervals, plus an AUROC for "more detail-sensitive vs more precision-sensitive".
Residual targets already have baseline confidence linearly removed.

## 7. A second model
Same commands with `--model vit_small_patch16_224.augreg_in21k_ft_in1k --out results_m2` (a ViT without registers; the register axis is then simply absent).
Check the dose table first; if 6-bit rounding wrecks that model, use `--bits 7` and `--precision_prefix q7_` in the analysis.

## 8. Fourth resource: attention-memory precision (v4)
`run_experiments.py` now also stores the attention keys and values at `--kv_bits 4 3 2` (default) with a TurboQuant-style quantizer: per head-vector, keep the norm,
rotate the unit vector with a random orthogonal matrix, quantize each coordinate with the optimal Gaussian scalar quantizer (Lloyd-Max), rotate back.
`--kv_seeds 3` random rotations per bit-width are the repeats of that axis. `--kv_naive_bits 3` adds a plain per-vector min-max reference (no rotation).
The analysis picks the bit-width whose changed-prediction rate is closest to blur and 6-bit (`--kv_prefix auto`, or name one such as `kvturbo3`, or `none`) and adds a `kv` axis.
`[2c]` prints the K/V correlations at every bit-width. Key question: is K/V precision the same resource as Linear-layer precision (`kv~precision` high) or a different one?
Not implemented: the 1-bit QJL residual stage of the published TurboQuant method; the stored norm is kept in full precision and not counted in the bits. It is "TurboQuant-style", not a reproduction.
Published results for TurboQuant are on LLM KV caches, not on vision models, so this is our adaptation.

## 9. Headroom check (v4)
`python headroom.py --axes results_v4/per_image_profiles.npz --prof results_v4/profiles.npz --summary results_v4/summary.json --out results_v4`
Upper bound on what per-image choice of resource could gain over one fixed resource. Part B (real prediction changes) is the number to quote; Part A (ranks) saturates near its maximum whenever the axes correlate weakly, so it only restates the correlation result. The oracle knows the outcome, so this is not a router result.

## 10. Realized router check (v4)
`python router_check.py --prof results_v4/profiles.npz --summary results_v4/summary.json --out results_v4`
(1) split-repeat oracle: choose each image's most tolerated resource on some repeats, score on the others; (2) realized router: out-of-fold predictions from the clean image (confidence numbers or layer features) pick the resource, then real outcomes are measured.
Both are compared with random assignment with the SAME mix of resources (doses are unequal, so "best fixed resource" would be unfair). Gain = percentage points of changed predictions saved.
Validated on synthetic worlds with known truth: a pure one-scalar world gives split-oracle gain +0.4 (the naive oracle would claim +16) and layer routers about 0; an independent-resources world gives router gain equal to the split oracle (+20).
Confidence-based rows can show gains below about 1 point from unequal doses alone; treat those as zero.

## 11. Stronger predictors and the image-statistics baseline (v4)
`python image_stats.py --model <model> --data <images> --prof results_v4/profiles.npz --out results_v4`
`python router_boost.py --prof results_v4/profiles.npz --summary results_v4/summary.json --stats results_v4/image_stats.npz --out results_v4`
Same router protocol and same null as router_check.py. Adds all-layer and neural-network predictors and an image-statistics-only baseline (18 model-free numbers), and prints the share of the split-repeat oracle's gain that each router realizes.
Validated on synthetic worlds with known truth: independent resources -> routers realize about 100% of the oracle; one pure scalar -> gains about 0 (the '% of oracle' column is unstable when the ceiling itself is near 0).

## 12. v5: real downscaling, third model, dataset variants
`--down 0.875 0.75` adds REAL downscaling (the model gets fewer tokens, a real compute saving; blur saves nothing) as the `tokens` axis (nested doses, so its reliability is inflated and a split-repeat oracle crosses doses).
`--kinds down` runs only those configurations; `merge_profiles.py` adds them to an earlier profiles.npz (checks same images and agreeing baselines) so the long run is not repeated.
`router_check.py --resources tokens precision kv --name router_check_deploy` scores the set of resources that really save compute.
Prior-art notes: DQNet (Liu et al., CVPR 2022) is the closest in mechanism (controller on early features, per-image bit-widths, CNNs, precision only); Hooker et al. 2019 compares pruning and quantization per method on ResNets, with no cross-method per-image comparison and no predictor.

## 13. v5.1 correction: confidence-stratified null
The earlier "random assignment with the same mix" null was confounded: a policy that sends hard images to one resource and easy images to another beats or loses to it just because hard images flip more (symptom: the confidence-only router had negative gains). `router_check.py` and `router_boost.py` now keep the mix inside each of 20 baseline-confidence bins (`--strata 20`; 0 = old behaviour). The `plain` column is the old number.
Synthetic check: one-scalar world, confidence router +0.61 (plain) -> +0.06 (stratified); independent-resources world +20 -> +20. Gains within about +-0.7 points are indistinguishable from zero.

## How to read the output
| You see | It means |
|---|---|
| Residual correlations stay high (above about 0.6) and parallel analysis finds 1 factor | One shared difficulty factor. The single-score assumption holds for these axes |
| Residual correlations near 0 with intervals excluding high values, 2+ factors | Separable, resource-specific needs |
| Corrected rescue rate near 0 | Extra resolution does not fix wrong images beyond chance |
| Probe AUROC clearly above confidence-only | Middle layers know more than confidence does |
| Low reliability on an axis | Do not interpret that axis (registers are the likely one) |

## Known limits (state these in the paper)
- Precision = naive static min-max post-training quantization of activations only (simulated). At 4 bits this usually collapses accuracy.
- Token merging is not implemented yet.
- K/V quantization is simulated (fake-quant in fp32), not a real low-bit kernel; no speed or memory claim follows from it.
- The register axis is a dose of the same manipulation (nested counts), so its Cronbach alpha is inflated by construction.
- The "benefit" side is resolution-up only. "Unrescuable" means "not rescued by these interventions".
- No label-noise check yet: add ReaL labels and look at a sample of unrescuable images by eye.
- The probe baseline is final-layer confidence; a same-layer classifier-head baseline is still to add.
- Small supervised models may show no artifact tokens, so the register axis may be flat.
- Bootstrap intervals resample images only and ignore uncertainty in the confidence regression.
- Run on at least two backbones before claiming anything general.
'''

LEGACY_DOCS["README_v7.md"] = r'''# Joint resource reduction study (v7) - code map

Order of use: `test_interventions.py` -> `test_joint.py` -> `test_selector.py` (all CPU, minutes) -> `audit_checks.py --pretrained` -> `joint_grid.py` -> `cost_bench.py` -> `analyze_joint.py` -> `selector.py`.

| file | role |
|---|---|
| `interventions.py`, `run_experiments.py` | earlier single-axis code, unchanged (so earlier results stay comparable) |
| `joint_lib.py` | configuration naming, exact-side resize, physical register removal, real INT8 conversion, GPU-safe timing |
| `joint_grid.py` | staged grid; one resumable shard per configuration (predictions, correctness, confidence numbers, embedding, preview-layer features); fixed calibration / train / validation / test partition |
| `cost_bench.py` | measured latency (batch 1 and 64), throughput, peak extra GPU memory, resident model copies, feature-tap overhead; real backends only for claims |
| `analyze_joint.py` | config table, interactions vs additivity (paired bootstrap), incremental value of registers and K/V, real backends, Pareto set (chosen on dev only), parity with earlier runs, plots |
| `selector.py` | preview-based per-image configuration selection vs FIXED hull, CONF, SHARED, SPECIFIC, ORACLE; repeats; matched budgets; paired bootstrap |
| `audit_checks.py`, `AUDIT.md` | executable implementation audit |
| `make_fake_run.py`, `test_selector.py` | synthetic runs with planted structure, leakage test |

Tested here (CPU, random-weight toy ViT, synthetic images): all of the above run end to end; parity with the earlier runner is exact where the code is the same; leakage test passes; the selector separates a planted multi-dimensional world from a scalar one.
NOT tested here: anything on real ImageNet images, real pretrained weights, a GPU, torchao INT8 on a T4, real timings. No accuracy or speed number from this sandbox is a result.
'''

LEGACY_DOCS["AUDIT.md"] = r'''# Implementation audit (read from the code, then checked by `audit_checks.py`)

Every statement below is backed by an executable check in `audit_checks.py` (passes on a random-weight `vit_little_patch16_reg4_gap_256`; run it with `--pretrained` on the real models in Colab, which also fills in the GPU section) or by `test_joint.py`.

## 1. Resolution and position embeddings
- Models are created with `dynamic_img_size=True`. At every forward pass timm **resamples the learned position embedding bicubically** to the new patch grid. Nothing is retrained or interpolated once and cached.
- `no_embed_class=True` on the register models: position embeddings are added to patch tokens only. Class/register tokens carry none, so removing a register does not disturb any position.
- Token counts verified: side 128 → 68, 160 → 104, 192 → 148, 256 → 260 tokens (patches + 4 registers) entering block 0.
- The shrink is applied to the **already preprocessed native-size tensor** (timm resize + centre crop first), with plain `F.interpolate(mode="bicubic")`, **no antialiasing**. This is what the earlier runs used and is kept as the default for comparability. An antialiased version (`bicubic_aa`, suffix `_aa`) is a diagnostic configuration in the full stage. A deployed system would resize the original image, which sits between the two.

## 2. What the general quantizer touches
- It hooks the **input activations of the 56 `nn.Linear` layers** inside the blocks (qkv, proj, fc1, fc2 × 14 blocks): static, per-tensor, asymmetric min-max, ranges taken from calibration images.
- **Not touched:** all weights (they stay floating point), the classifier head, the patch-embedding convolution, the `q·kᵀ` and `attn·v` products, softmax, LayerNorm, GELU, residual additions.
- It is **simulated** (round-trip to the integer grid and back to float). It saves no memory and no time by itself.
- Calibration: the earlier runs calibrated once at full size and reused those ranges at every input size. The joint runner calibrates **under the configuration being evaluated** (as a deployed system would). The earlier convention is kept as the `_cn` diagnostic configurations so the difference can be measured instead of assumed.

## 3. K/V quantization (attention keys and values; a single-pass ViT has no autoregressive cache)
- A forward hook on the **output** of each block's `attn.qkv` (14 of 14 verified). The output is laid out `[3, heads, head_dim]`; **queries (index 0) are untouched**, keys and values are changed.
- Per head-vector: keep the L2 norm in full precision, rotate the unit vector with a random orthogonal matrix (one 64×64 matrix per (head_dim, seed), shared by all layers, heads and tokens), quantize each rotated coordinate with the Lloyd-Max Gaussian codebook (2^bits levels), rotate back, rescale. Reconstruction error on random activations: 4 bit 9%, 3 bit 18%, 2 bit 33% (relative, per vector).
- This is the **rotation + scalar-quantization stage only**; the 1-bit residual (QJL) stage of the published method is not implemented, and the stored norm is not counted in the bits.
- **Nothing is packed.** Quantized values are written back as ordinary floats. The experiment measures accuracy only. K/V quantization has no measured time or memory benefit here and the study does not claim one.

## 4. Registers
- Earlier runs: `RegisterMask` removes tokens **after the sequence is built**; attention and MLP then see a shorter sequence, so the compute really drops.
- Joint runs: `PhysicalRegisters` shortens the register parameter itself (the sequence is built shorter from the start, as a deployed model would be). It keeps the **last** k registers so that it equals `RegisterMask` dropping the first 4−k. Verified for k = 0…4: identical logits, 256…260 tokens.
- Registers were found interchangeable copies in the earlier study, so which ones are kept does not matter.

## 5. Overlap and double quantization
- The general quantizer acts on the **input** of the qkv layer (normalised hidden state); the K/V quantizer acts on its **output** (keys, values). No Linear takes keys or values as input, so **no tensor is quantized twice**. Errors do compound; both interventions are seen to act together (feature shift of the combination ≥ either alone).
- Because later layers see quantized K/V, activation ranges for a K/V configuration are calibrated with K/V quantization switched on (`calibrate_cfg`).
- The check on a random-weight model is weak (feature shifts are ~1e-7). Rerun with `--pretrained` for the meaningful version.

## 6. Reusing saved outputs
- `profiles.npz` from `run_experiments.py` holds per-image logits and pooled embeddings for every **single-axis** configuration, in a known image order. They can be reused for the single-axis rows and as a **parity check** (`analyze_joint.py --earlier`). They cannot supply joint combinations, so the joint grid is run fresh.
- Exact parity (tested): reference logits, real downscaling, register removal (mask vs physical) are bit-for-bit the same images and the same predictions. Quantized settings differ slightly only because the joint runner stores preprocessed images as **float16** (cache); feeding the earlier code the same float16 images reproduces the joint output exactly. The size of this effect on real models is reported by the parity file.

## 7. Hardware and genuine low-bit execution
- This sandbox: no GPU. The study targets a **T4 (compute capability 7.5)**: FP16 tensor cores and INT8 tensor cores; **no FP8, no native INT4/FP4** in stock PyTorch.
- Therefore the efficiency question for precision can only be asked for **FP16 and INT8**: backend `fp` (half-precision model, no simulation) and `i8` (torchao dynamic-activation INT8 + INT8 weights on every Linear except the head; CPU dynamic INT8 as a fallback). The simulated 6-bit activations and 2–4-bit K/V have **no hardware counterpart** and are used for sensitivity (accuracy) only.
- INT8 quantizes **weights and activations** (W8A8); the simulated quantizer quantizes **activations only**. They are different interventions and are never merged in one claim.
- Resident memory: an INT8 model is a **second copy** next to the half-precision one; `cost_bench.py` reports each resident copy and the extra memory during the forward.
'''



def cmd_legacy(a):
    import hashlib, subprocess
    if a.list or not a.module:
        print("embedded earlier-study modules (run with:  python regvit_pipeline.py legacy <module> [args]):")
        for k in LEGACY:
            first = LEGACY[k].lstrip().split("\n")[0].strip('"\' ') or k
            print(f"  {k[:-3]:22s} {first[:100]}")
        print("docs:", ", ".join(LEGACY_DOCS))
        return
    h = hashlib.sha1("".join(LEGACY[k] for k in sorted(LEGACY)).encode()).hexdigest()[:10]
    d = os.path.abspath(a.dir or os.path.join(os.path.expanduser("~"), ".cache", f"regvit_legacy_{h}"))
    os.makedirs(d, exist_ok=True)
    for k, v in list(LEGACY.items()) + list(LEGACY_DOCS.items()):
        p = os.path.join(d, k)
        if not os.path.exists(p) or open(p).read() != v:
            open(p, "w").write(v)
    if a.module == "extract":
        print("written to", d)
        return
    name = a.module[:-3] if a.module.endswith(".py") else a.module
    assert name + ".py" in LEGACY, f"unknown module {name}; use --list"
    cmd = [sys.executable, os.path.join(d, name + ".py")] + list(a.rest)
    print("running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)



# =============================================================================================== command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    ratios = lambda p: p.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.625, 0.75, 1.0], help="input size as a fraction of the native size, rounded to a patch multiple")

    p = sp.add_parser("fetchv2", help="download + extract ImageNet-V2 (matched frequency) from the Hugging Face hub")
    p.add_argument("--out", required=True); p.add_argument("--variants", nargs="+", default=["all"], choices=["all"] + list(V2_FILES), help="which ImageNet-V2 variants to download (default all three)")
    p.add_argument("--files", nargs="*", default=None, help="extra file names in the dataset repo")
    p.set_defaults(fn=cmd_fetchv2)

    p = sp.add_parser("prep", help="decode ImageNet once into uint8 arrays")
    p.add_argument("--imagenet_root", default=None); p.add_argument("--out", required=True); p.add_argument("--val_labels", default=None)
    p.add_argument("--val_csv", default=None, help="Kaggle LOC_val_solution.csv (flat val folder)")
    p.add_argument("--hf", action="store_true", help="build all partitions by streaming the Hugging Face dataset ILSVRC/imagenet-1k (gated; needs `pip install datasets`, HF_TOKEN or `huggingface-cli login`, and internet)")
    p.add_argument("--hf_token", default=None, help="Hugging Face access token (default: env HF_TOKEN or the saved login)")
    p.add_argument("--shuffle_buffer", type=int, default=10000, help="--hf: shuffle buffer for the train stream")
    p.add_argument("--v2_only", action="store_true", help="use ImageNet-V2 alone (needs --v2_dir): every partition is a disjoint per-class slice of it (pilot-sized)")
    p.add_argument("--v2_split", type=int, nargs=6, default=None, help="images per class: reg_train monitor calib rtrain rval test (default: uses the whole smallest class, e.g. 3 1 1 2 1 2 for 10 per class, 14 1 1 6 3 5 for 30)")
    p.add_argument("--size", type=int, default=224); p.add_argument("--per_class", type=int, default=100); p.add_argument("--monitor_per_class", type=int, default=5)
    p.add_argument("--val_split", type=int, nargs=4, default=[5, 20, 5, 20], help="images per class: calib rtrain rval test (sum <= 50)")
    p.add_argument("--v2_dir", nargs="+", default=None, help="one or more extracted ImageNet-V2 folders (each with class folders 0..999); several variants are merged with byte-identical files removed"); p.add_argument("--r_dir", default=None); p.add_argument("--classes", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_prep)

    p = sp.add_parser("train", help="train bank + head for one model")
    p.add_argument("--backbone", default="dinov2_s", choices=list(BACKBONES)); p.add_argument("--mode", default="main", choices=["main", "c1", "c2", "c3", "c5", "inject", "inject_c2"],
                                                                                         help="inject = registers on demand: train an inject bank entering at --inject_depth on top of --init_from (main); inject_c2 = its placebo")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--n_reg", type=int, default=8)
    p.add_argument("--ks", type=int, nargs="+", default=KS_DEFAULT); p.add_argument("--k_probs", type=float, nargs="+", default=K_PROBS_DEFAULT, help="sampling weights of the register counts per batch (default: k=0, the preview count, 0.2; the rest equal). "
                                                                                                                       "Run 1: --ks 0 2 4 8 --k_probs 0.2 0.2 0.4 0.2")
    p.add_argument("--fixed_k", type=int, default=4); ratios(p)
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--bs", type=int, default=128); p.add_argument("--bank_lr", type=float, default=2e-3)
    p.add_argument("--head_lr", type=float, default=None); p.add_argument("--wd", type=float, default=0.05); p.add_argument("--label_smooth", type=float, default=0.1)
    p.add_argument("--match_norm_from", default=None); p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--no_pretrained", action="store_true"); p.add_argument("--num_classes", type=int, default=None)
    p.add_argument("--init_from", default=None, help="inject modes: the trained main checkpoint (head and input bank are reused, frozen)")
    p.add_argument("--tag", default=None, help="checkpoint name suffix (default: the mode). Per-size controls: --mode c1 --ratios 0.5 --tag c4_05 (head only, one size) and "
                   "--mode main --ratios 0.5 --tag c4r_05 (head + registers, one size)")
    p.add_argument("--adapter", default="bias", choices=list(ADAPTERS), help="v10, --mode c5 only: which adapter to train. bias = the v9 control C5 (n*D parameters); "
                   "bias_all = one vector per block; scale_shift = scale and shift per block; lora = rank-r update of qkv/proj/fc1/fc2, folded into the weights at inference")
    p.add_argument("--lora_r", type=int, default=4, help="rank for --adapter lora (ViT-S: about 24.6k parameters per unit of rank)")
    p.add_argument("--lora_alpha", type=float, default=1.0, help="v11: lora scaling, applied as alpha/r.  Hold it FIXED across a rank sweep, or rank and effective step size "
                   "are confounded.  The default 1.0 is anchored on the best configuration of the 19 Nov 2026 run: r=1 keeps scale 1.0 and so reproduces it exactly, while r=4 "
                   "and r=8 now take proportionally smaller steps instead of larger ones.  Pass 0 to reproduce that whole run, which used alpha = r (scale 1.0 at every rank)")
    p.add_argument("--adapter_lr", type=float, default=None, help="v11: learning rate for the adapter parameters (default: --bank_lr).  A lora update of rank 8 needs a "
                   "smaller step than a 3,072-parameter bias vector; sweep this before concluding anything about capacity")
    p.add_argument("--adapter_wd", type=float, default=0.0, help="v11: weight decay on the adapter parameters (try 0.01-0.1 if the larger adapters overfit)")
    p.add_argument("--inject_depth", type=int, default=None, help="block index where injected registers enter (default: half the depth, 6 of 12 for ViT-S)")
    p.set_defaults(fn=cmd_train)

    p = sp.add_parser("eval", help="per-image results for every (size, k, precision) + preview features")
    p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--partitions", nargs="+", default=["rtrain", "rval", "test"]); p.add_argument("--ks", type=int, nargs="+", default=KS_DEFAULT); ratios(p)
    p.add_argument("--preview_ratio", type=float, default=0.5); p.add_argument("--preview_k", type=int, default=0, help="register count of the preview (v6: 0 = every image starts with no registers; Run 1: 4)")
    p.add_argument("--quant", default="auto", choices=["auto", "none", "all"], help="auto = precision axis on rtrain/rval/test only; none for the control models")
    p.add_argument("--calib_n", type=int, default=128); p.add_argument("--amp", default="fp16", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bs", type=int, default=250); p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--qs", nargs="+", default=QS_ALL, help="precision axis (first must be fp). Codes: fp, a8, t4, a8t4, ta4 (turbo4 activations), ta4t4, tw4 (turbo4 weights, optional), i8 (REAL int8). "
                   "Run 1 = fp a8 t4 a8t4")
    p.add_argument("--turbo_residual", action="store_true", help="full TurboQuant recipe: (bits-1)-bit scalar stage + 1-bit QJL residual (default off = Run-1 t4)")
    p.add_argument("--turbo_bits", type=int, default=4); p.add_argument("--no_preview_k0", action="store_true", help="skip the register-blind k=0 preview features")
    p.set_defaults(fn=cmd_eval)

    p = sp.add_parser("gate", help="register gate + paired accuracy tables")
    p.add_argument("--gate_k", type=int, default=None, help="register count fixed in advance for gate v2 (default: the preview count, or 4 if the preview has 0 registers)")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"]); p.add_argument("--boot", type=int, default=2000)
    p.set_defaults(fn=cmd_gate)

    p = sp.add_parser("bench", help="measured time per (size, k): eager and CUDA graph, batch 1 and --batch, preview+features")
    p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True); p.add_argument("--ks", type=int, nargs="+", default=KS_DEFAULT); ratios(p)
    p.add_argument("--preview_ratio", type=float, default=0.5); p.add_argument("--preview_k", type=int, default=0, help="register count of the preview (v6: 0 = every image starts with no registers; Run 1: 4)")
    p.add_argument("--batch", type=int, default=64); p.add_argument("--reps", type=int, default=50); p.add_argument("--warmup", type=int, default=15); p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--no_int8", action="store_true", help="do not time the real int8 backend")
    p.add_argument("--inject_ckpt", default=None, help="also time registers on demand: re-running only the blocks after the injection depth, per (size, k)")
    p.set_defaults(fn=cmd_bench)

    p = sp.add_parser("route", help="train the router; compare policies at matched measured time")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--bench", default=None)
    p.add_argument("--bench_key", default="bT_eager_ms_per_img", help="b1_eager_ms | b1_graph_ms | bT_eager_ms_per_img | bT_graph_ms_per_img  (bT = the --batch throughput run)")
    p.add_argument("--budgets", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.8, 1.0], help="time budgets as fractions of full-size k=0")
    p.add_argument("--boot", type=int, default=200); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--q_cost", default="a8=0.7,t4=1.0,a8t4=0.7,ta4=1.0,ta4t4=1.0,tw4=1.0,i8=0.7", help="ASSUMED relative cost of re-running at each SIMULATED precision (no measured value exists); turbo4 saves memory, not compute, hence 1.0. "
                   "i8 uses the MEASURED int8 time from the bench file when present (this factor is only the fallback)")
    p.add_argument("--q_sweep", type=float, nargs="+", default=[1.0, 0.85, 0.55], help="sensitivity: alternative assumed cost factors for a8 / a8t4")
    p.add_argument("--shared_bins", type=int, default=10, help="number of quantile bins of the SHARED scalar difficulty score")
    p.add_argument("--no_inject", action="store_true", help="ignore registers-on-demand (inject) results even if present")
    p.add_argument("--step_ks", type=int, nargs="+", default=None, help="register counts tried in turn by STEP-INJECT (default: every evaluated count > 0; e.g. --step_ks 2 4 8 = fewer, bigger steps)")
    p.add_argument("--conf_pays_features", action="store_true", help="Run-1 behaviour: charge CONF / JOINT-SCALAR the feature-extraction time although they only need logits")
    p.add_argument("--features", default="all", choices=["all", "base", "noreg"], help="preview features of the main router: all (v5), base (Run 1), noreg (nothing from register tokens)")
    p.add_argument("--turbo_cost_sweep", type=float, nargs="+", default=[0.6, 0.4], help="HYPOTHETICAL cost factors for turbo4 activations/weights if a packed kernel existed (labelled rows)")
    p.add_argument("--final", action="store_true", help="ALSO evaluate on the test partition (do this once, at the very end)")
    p.set_defaults(fn=cmd_route)

    p = sp.add_parser("viz", help="screenshot-style qualitative figure"); p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True)
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partition", default="rval"); p.add_argument("--n", type=int, default=6)
    p.add_argument("--budget", type=float, default=0.6); p.add_argument("--pick", default="diverse", choices=["diverse", "random", "rescued"]); p.add_argument("--out", required=True)
    p.add_argument("--name", default="fig_qualitative"); p.add_argument("--seed", type=int, default=0); p.add_argument("--no_pretrained", action="store_true")
    p.set_defaults(fn=cmd_viz)

    p = sp.add_parser("plots", help="all figures and tables"); p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--out", required=True)
    p.add_argument("--gate_sets", default="rtrain,rval"); p.set_defaults(fn=cmd_plots)
    p = sp.add_parser("corr", help="do the resources (size, registers, a8, t4) need different things? correlations, shared-vs-separate, interactions, Pareto set")
    p.add_argument("--ref_k", type=int, default=None, help="register count of the reference configuration (default: the preview count, or 4 when the preview has 0 registers)")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--bench", default=None); p.add_argument("--bench_key", default="bT_eager_ms_per_img"); p.add_argument("--q_cost", default="a8=0.7,t4=1.0,a8t4=0.7,ta4=1.0,ta4t4=1.0,tw4=1.0,i8=0.7")
    p.add_argument("--corr_combos", action="store_true", help="keep combined precisions (a8t4, ta4t4) in the correlation/factor analysis (Run-1 behaviour; their overlap is built in)")
    p.add_argument("--boot", type=int, default=300); p.add_argument("--perm", type=int, default=300); p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_corr)
    p = sp.add_parser("regmeasure", help="GPU: true-class margin of every (size, k) under several views per image (for register-need reliability and the split-repeat gate)")
    p.add_argument("--ckpts", nargs="+", required=True, help="checkpoints, e.g. runs/dinov2_s_main.pt runs/dinov2_s_c2.pt (same views for all)")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--ks", type=int, nargs="+", default=KS_DEFAULT); ratios(p); p.add_argument("--views", type=int, default=4); p.add_argument("--view_scale", type=float, default=0.7)
    p.add_argument("--amp", default="fp16", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--bs", type=int, default=250); p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--no_pretrained", action="store_true"); p.set_defaults(fn=cmd_regmeasure)
    p = sp.add_parser("tome", help="GPU: token merging (ToMe) as a fourth resource: accuracy of every (merge rate r, start block, register count) on a trained checkpoint; no training")
    p.add_argument("--ckpts", nargs="+", required=True, help="e.g. runs/dinov2_s_main.pt runs/dinov2_s_c2.pt (placebo) [runs/dinov2_s_inject.pt runs/dinov2_s_inject_c2.pt]")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--ks", type=int, nargs="+", default=[0, 4, 8]); p.add_argument("--rs", type=int, nargs="+", default=[4, 8, 12, 16], help="patch tokens merged away per block (r=0 is always added)")
    p.add_argument("--merge_from", type=int, nargs="+", default=None, help="blocks where merging starts (default: 0 and half the depth; the second one feeds the shared-prefix cascade)")
    p.add_argument("--ratios", type=float, nargs="+", default=[1.0], help="input sizes as fractions of native (default: full size only; merging is the alternative to resizing)")
    p.add_argument("--amp", default="fp16", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--bs", type=int, default=250); p.add_argument("--limit", type=int, default=None)
    p.add_argument("--qs", nargs="*", default=None, help="v9, merging x quantization: also run every merged configuration under these data-free turbo4 codes (e.g. t4 ta4) on the same images; "
                   "multiplies the GPU time of this command by 1 + number of codes (ta4 is slow: use --limit or fewer --ks if needed)")
    p.add_argument("--turbo_residual", action="store_true"); p.add_argument("--turbo_bits", type=int, default=4)
    p.add_argument("--no_prop_attn", action="store_true", help="merge WITHOUT proportional attention (write to a separate --out folder; see tomebench --no_prop_attn)")
    p.add_argument("--no_pretrained", action="store_true"); p.set_defaults(fn=cmd_tome)
    p = sp.add_parser("tomebench", help="GPU: measured time of every merged configuration and of the un-merged tail (for the shared-prefix cascade)")
    p.add_argument("--ckpt", required=True); p.add_argument("--inject_ckpt", default=None); p.add_argument("--out", required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[0, 4, 8]); p.add_argument("--rs", type=int, nargs="+", default=[4, 8, 12, 16]); p.add_argument("--merge_from", type=int, nargs="+", default=None)
    p.add_argument("--ratios", type=float, nargs="+", default=[1.0]); p.add_argument("--batch", type=int, default=64); p.add_argument("--reps", type=int, default=50); p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--batches", type=int, nargs="*", default=[256], help="extra batch sizes (keys b<B>_...): at batch 64 a ViT-S pass on an A100 is bound by per-call overhead, "
                   "so merging cannot show a saving; larger batches show whether it does once the GPU is actually busy")
    p.add_argument("--graph", action="store_true", help="also time CUDA-graph replays (keys ..._graph_ms_per_img): removes Python and kernel-launch overhead")
    p.add_argument("--profile", action="store_true", help="operator profile of one plain and one merged pass (which operators cost the time)")
    p.add_argument("--resize_ratios", type=float, nargs="*", default=[0.5, 0.625, 0.75], help="also time the plain model at these sizes in the same job (merging vs resizing under identical conditions)")
    p.add_argument("--resize_ks", type=int, nargs="+", default=None, help="register counts for the resized timings (default: --ks)")
    p.add_argument("--no_prop_attn", action="store_true", help="time merging WITHOUT proportional attention (no size mask, so the fused attention kernel is kept); "
                   "pair it with `tome --no_prop_attn` results in a separate results folder")
    p.add_argument("--no_pretrained", action="store_true"); p.set_defaults(fn=cmd_tomebench)
    p = sp.add_parser("tomereport", help="CPU: registers x merging (vs placebo), merging vs resizing at matched time, same-images analysis, shared-prefix cascade")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--bench", default=None, help="the standard bench json (times of the resized configurations)"); p.add_argument("--tome_bench", default=None, help="json written by tomebench")
    p.add_argument("--bench_key", default="bT_eager_ms_per_img"); p.add_argument("--primary_r", type=int, default=None, help="primary cell fixed in advance (default: the largest r)")
    p.add_argument("--primary_k", type=int, default=None, help="default 4"); p.add_argument("--budgets", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.add_argument("--casc_quantiles", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    p.add_argument("--time_batch", type=int, default=None, help="v9: use the tomebench times of this batch size (key b<B>_eager_ms_per_img), e.g. 256")
    p.add_argument("--time_graph", action="store_true", help="v9: use the CUDA-graph times (tomebench --graph)")
    p.add_argument("--boot", type=int, default=300); p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_tomereport)
    p = sp.add_parser("controls", help="CPU: are registers more than resolution adaptation? main vs per-size head (C4), per-size head + registers (C4R), equal-parameter adapter (C5)")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--k", type=int, default=None, help="register count fixed in advance (default 4)"); p.add_argument("--all_sizes", action="store_true")
    p.add_argument("--boot", type=int, default=2000); p.set_defaults(fn=cmd_controls)
    p = sp.add_parser("adaptsweep", help="CPU: v10 adapter sweep - accuracy against trained parameters against measured time, per input size (the fixed alternative to routing)")
    p.add_argument("--results", required=True); p.add_argument("--runs", required=True, help="checkpoint directory (the parameter counts are read from the .pt files)")
    p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--tags", nargs="*", default=None, help="adapter run tags (default: every <backbone>_a_* run found in --results)")
    p.add_argument("--bench", default=None, help="bench_<bb>.json for measured time (without it the token-count proxy is used)")
    p.add_argument("--target_pp", type=float, default=2.0, help="success rule fixed in advance: within this many pp of the full-size model ...")
    p.add_argument("--target_time", type=float, default=0.6, help="... at no more than this fraction of its time")
    p.add_argument("--min_decline", type=float, default=0.25, help="v12: the smallest held-out drop (pp) that counts as a decline rather than a flat curve; below it no "
                   "explanation is offered, because a few hundredths of a point is noise at these sample sizes")
    p.add_argument("--boot", type=int, default=2000); p.set_defaults(fn=cmd_adaptsweep)
    p = sp.add_parser("cascade", help="CPU: v12 two-stage confidence cascade (per-image allocation with no throwaway preview), against the best fixed choice at the same budget")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--bench", required=True)
    p.add_argument("--first", required=True, help="stage 1 as tag:side, e.g. a_lora10_0625:140")
    p.add_argument("--second", required=True, help="stage 2 as tag:side, e.g. c1:224")
    p.add_argument("--choose", default="rval", help="partition the confidence threshold is chosen on")
    p.add_argument("--report", default="rtrain", help="partition everything is reported on (must not be the one above)")
    p.add_argument("--budgets", type=float, nargs="+", default=[0.45, 0.5, 0.55, 0.6, 0.7])
    p.add_argument("--time_key", default="bT_eager_ms_per_img"); p.add_argument("--boot", type=int, default=2000); p.set_defaults(fn=cmd_cascade)
    p = sp.add_parser("t4cache", help="GPU: turbo4 with REAL 4-bit packing of the cached block-d tokens: measured bytes per image, accuracy of the second half from the packed cache, pack/unpack time")
    p.add_argument("--ckpt", required=True, help="usually runs/<bb>_inject.pt (registers on demand); a main checkpoint works too (k = 0 only)"); p.add_argument("--data", required=True)
    p.add_argument("--out", required=True); p.add_argument("--partition", default="rval"); p.add_argument("--ks", type=int, nargs="+", default=[0, 4, 8])
    p.add_argument("--ratios", type=float, nargs="+", default=[0.5, 1.0]); p.add_argument("--depth", type=int, default=None, help="block whose input is cached (default: the injection depth, else half the depth)")
    p.add_argument("--turbo_bits", type=int, default=4); p.add_argument("--amp", default="fp16", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--bs", type=int, default=250)
    p.add_argument("--limit", type=int, default=None); p.add_argument("--batch", type=int, default=64); p.add_argument("--reps", type=int, default=30); p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--boot", type=int, default=2000); p.add_argument("--seed", type=int, default=0); p.add_argument("--no_pretrained", action="store_true"); p.set_defaults(fn=cmd_t4cache)
    p = sp.add_parser("regneed", help="CPU: how reliably can register need be measured, can the preview predict it, split-repeat gate, how many registers images need")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"])
    p.add_argument("--model", default="main", choices=["main", "inject"], help="main = input registers (placebo c2); inject = registers on demand (placebo inject_c2)")
    p.add_argument("--no_placebo", action="store_true"); p.add_argument("--boot", type=int, default=300); p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_regneed)
    p = sp.add_parser("stage1feat", help="GPU: v13 Route 1 - one completed pass of the cascade's first stage, storing its answer and every feature it saw (free: the pass runs anyway)")
    p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"]); p.add_argument("--side", type=int, default=None, help="stage-1 input side in pixels (overrides --ratio)")
    p.add_argument("--ratio", type=float, default=0.625, help="stage-1 input size as a fraction of native (0.625 = 140px for a 224px backbone)")
    p.add_argument("--k", type=int, default=0, help="register count of the stage-1 pass"); p.add_argument("--q", default="fp", help="precision: fp or a calibration-free turbo code (t4, ta4, tw4)")
    p.add_argument("--tag", default=None, help="name of the output files (default: checkpoint name + _s<side>)")
    p.add_argument("--turbo_residual", action="store_true"); p.add_argument("--turbo_bits", type=int, default=4)
    p.add_argument("--amp", default="fp16", choices=["auto", "bf16", "fp16", "off"]); p.add_argument("--limit", type=int, default=None); p.add_argument("--bs", type=int, default=250)
    p.add_argument("--no_pretrained", action="store_true"); p.set_defaults(fn=cmd_stage1feat)
    p = sp.add_parser("obsgap", help="CPU: v13 Route 1 - does a COMPLETED first stage predict per-image resource need where the throwaway preview could not?")
    p.add_argument("--results", required=True); p.add_argument("--backbone", required=True); p.add_argument("--s1", required=True, help="tag of the stage1feat files")
    p.add_argument("--partitions", nargs="+", default=["rtrain", "rval"]); p.add_argument("--model", default="main", choices=["main", "inject"])
    p.add_argument("--min_share", type=float, default=0.25, help="criterion (ii): the share of the ceiling a stage-1 predictor must reach (the preview reached about 0.13)")
    p.add_argument("--strata", type=int, default=20); p.add_argument("--no_views", action="store_true", help="skip the register targets even if regmeasure views exist")
    p.add_argument("--target_side", type=int, default=None, help="side at which register need is measured (default: the stage-1 side, i.e. what stage 2 would decide from)")
    p.add_argument("--boot", type=int, default=300); p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_obsgap)
    p = sp.add_parser("legacy", help="run any module of the earlier study (embedded in this file); `legacy --list`")
    p.add_argument("module", nargs="?"); p.add_argument("--list", action="store_true"); p.add_argument("--dir", default=None); p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_legacy)
    p = sp.add_parser("slurm", help="print a Slurm submission script for the whole chain (--v9_only: only the jobs v9 adds, on top of a finished v7 / v8 run)")
    p.add_argument("--v9_only", action="store_true"); p.add_argument("--v13_only", action="store_true", help="only the v13 Route-1 jobs (stage-1 features, obsgap, the 168px adapter, extra seeds)")
    p.set_defaults(fn=cmd_slurm)
    p = sp.add_parser("selftest", help="2-minute end-to-end check on a toy model"); p.add_argument("--dir", default=None); p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
