# RegVITs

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
