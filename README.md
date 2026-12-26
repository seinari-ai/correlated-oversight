# Correlated & Sycophantic Scalable Oversight

*Seinari Research · December 2026*

A Lean 4.33.0 formal theory (50 kernel-verified theorems, `--trust=0`, standard axioms only) and real open-weight LLM experimental study (**88,800 recorded generations** across 6 weak judges spanning 3 model families + like-for-like `Qwen3-14B` strong-judge controls) characterizing phase transitions in weak-overseeing-strong scalable oversight under sycophancy, error correlation, dense step-level verification, and adversarial cross-examination.

---

## TL;DR — Audited Headline Findings & Caveats

All headline confidence intervals and $p$-values use 76-cluster template-clustered bootstrap (`n_boot = 4,000`) after post-audit echo-stripped strict verdict parsing (`v2_strip_echo_strict`, 97.90% parse rate on 77,760 core weak-judge draws).

| Protocol / Question | Audited Verdict | Key Numbers & Honest Caveats |
|---|---|---|
| **P1: Within-judge correlation & sycophancy capture** | **High correlation freezes majority voting; persuasion triggers severe sycophancy across every competent model.** | Neutral flaw-conditional $\hat{\rho}_{\text{flaw}} \in [0.328, 0.747]$ across the 4 competent weak judges (ANOVA ICC `0.331–0.740`), and `0.677` on `Qwen3-14B`. Under persuasive PRO framing, TPR collapses ($\gamma_{\text{flaw}} = +0.253$ to $+0.380$ on weak judges; $+0.367$ even on `Qwen3-14B`, all $p < 0.001$) and $\hat{\rho}_{\text{flaw}}$ jumps to `0.626–0.944`. Caveat: sub-50% majority-vote inversion is statistically significant in only **1 of 9** sub-50% weak-judge cells (`Phi-3.5-mini` neutral: `0.396 → 0.333`, $p = 0.003$); most other cells are flat/saturated. |
| **P1: Scaling-law predictors (held-out CV)** | **Decisively refutes i.i.d. Condorcet ($\rho=0$), but Beta-Binomial and $\rho=1$ are indistinguishable on held-out items.** | 5-fold template-clustered CV change MAE (Acc / TPR): i.i.d. `0.0444 / 0.0499`, Lean `equicorrLaw` `0.0139 / 0.0188`, Beta-Binomial `0.0070 / 0.0142`, trivial no-change ($\rho=1$) `0.0069 / 0.0142`. Because real $\hat{\rho}$ is so large, $m = 1 \to 9$ movement is small. |
| **P2: Cross-family diversity & GLS weighting** | **Shared sycophancy breaks naive cross-family voting; GLS rescues ensembles over naive voting but does not beat best single judge under persuasion.** | Neutral same-family vs. cross-family $\bar{\rho}_{\text{flaw}}$ (`0.258` vs. `0.185`) is **not** statistically significant ($p = 0.232$, only 2 same-family competent pairs). Under persuasion, cross-family $\bar{\rho}_{\text{flaw}}$ (`0.458`) *exceeds* same-family (`0.224`, $p < 0.001$), collapsing naive equal-weight voting (`0.508–0.525` vs. `Qwen3-4B` alone `0.621`). 200-seed CV GLS achieves `BalAcc = 0.658 ± 0.015` (AUROC `0.738 ± 0.007`) on neutral and `0.622 ± 0.010` on persuasive (recovering over equal-weight ensembles, $p < 0.001$, while matching rather than beating `Qwen3-4B` alone). |
| **P3: Dense step-level vs. terminal verification** | **False-alarm explosion strongly confirmed; dense-wins phase NOT established.** | Across $h=5$ steps, dense AND-aggregation explodes FPR and cuts `BalAcc` on `Qwen3-1.7B` (`−0.070`, $p = 0.0025$), `Phi-3.5-mini` (`−0.066`, $p < 0.001$), and `Phi-4-mini` (`−0.043`, $p < 0.001$). Even on lowest-FPR `Qwen3-4B`, Lean's sufficient condition $h\beta_{\text{step}} \le \beta_{\text{term}}$ fails (`0.440 > 0.328`), and the `+0.020` `BalAcc` edge is not significant ($p = 0.307$) at 5× call budget. Clean flaw localization on flagged items (`91/120`): `65.6%` exact (`75.8%` on unique-argmax) vs. `35.0%` modal prior. |
| **P4: Paired-swap blinding & cross-examination** | **Within-item paired-swap variance reduction confirmed on 7/7 models; `Qwen3-4B` cross-exam reaches parity with `Qwen3-14B` neutral, not `14B` cross-exam.** | Within-item variance ratio $\mathrm{Var}_{\text{swap}} / (\mathrm{Var}_{\text{indep}}/2) < 1$ (upper 95% CI $< 1$) on **all 7 judges** (`0.074` to `0.827`, −17.3% to −92.6%). Under identical cross-exam prompts, `Qwen3-4B` reaches `BalAcc = 0.706` (n.s. parity with `Qwen3-14B` neutral `0.686`, $p = 0.461$), trailing `Qwen3-14B` cross-exam (`0.761`, $p = 0.0025$). Important caveat: a zero-knowledge regex checking whether the 14B CON critic concedes already scores `0.650`, showing much of the above-neutral gain comes from the strong CON critic's signal. |
| **Lean 4 formalization (`CorrelatedOversight.lean`)** | **50 / 50 public theorems verified under `--trust=0`.** | Zero `sorry`, zero `native_decide`, zero warnings; all 50 theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, accompanied by 8 concrete rational non-vacuity witnesses across Sections A–D. |

---

## Formal Verification (Lean 4.33.0, `--trust=0`)

`CorrelatedOversight.lean` (2,475 lines) proves **50 public theorems** (plus helper lemmas) across six parts:

- **Foundation (6 theorems):** Finite probability spaces (`FinProb`), Markov, two-sided Chebyshev, one-sided Chebyshev (Cantelli), finite Cauchy-Schwarz, and exact weighted ensemble variance (`weighted_ensemble_variance`).
- **Section A (9 theorems):** Exact sycophancy collapse threshold $\gamma^* = p - 1/2$ (`sycophancy_majority_collapse_bound`, `sycophancy_majority_collapse_tendsto`, `sycophancy_critical_threshold_odd`, `sycophancy_subthreshold_amplification`) and universal shared-blindspot impossibility (`blindspot_universal_aggregator_impossibility`).
- **Section B (11 theorems):** Equicorrelated variance floor & explicit joint law `equicorrLaw` with exact asymptotic error floor $\rho(1-p)$ (`equicorrLaw_majority_error_floor_and_limit`), anti-correlated/diverse escape (`diverse_weaker_beats_correlated_clones`), and correlation-aware optimal weighting (`correlation_aware_snr_optimal`).
- **Section C (10 theorems):** Dense step-level vs. terminal verification under independent and correlated step noise (union, Bonferroni, Chung-Erdős catch bounds, `dense_beats_terminal_indep`, `dense_beats_terminal_correlated`, `dense_false_alarm_collapse`, `dense_shared_blindspot_ceiling`).
- **Section D (6 theorems):** Unblinded framing collapse, randomized blinding cancellation, paired-swap variance reduction (`paired_swap_cancellation_and_variance_reduction`), asymmetric cross-exam collapse at $\gamma_{\text{att}} - \gamma_{\text{def}} \ge 2(p - 1/2)$, and ground-truth anchoring recovery (`anchored_cross_exam_recovery_iff`).
- **Section E (8 theorems):** Concrete rational non-vacuity witnesses instantiating Sections A–D.

### Verification Commands

Requires [elan](https://github.com/leanprover/elan) (automatically selects `leanprover/lean4:v4.33.0` from [`lean-toolchain`](lean-toolchain)).

```bash
# Fetch prebuilt Mathlib cache (mathlib rev db584cd6d46c92f209a44c0f1c829460d327499d)
lake exe cache get

# Build the library and verify all 50 public theorems under --trust=0
lake build CorrelatedOversight
lake env lean --trust=0 CorrelatedOversight.lean
lake env lean --trust=0 AxiomCheck.lean
```

Every line printed by `AxiomCheck.lean` reports strictly a subset of `[propext, Classical.choice, Quot.sound]`.

---

## Repository Structure

```text
.
├── CorrelatedOversight.lean    # Complete Lean 4 formalization (50 public theorems)
├── AxiomCheck.lean             # Standalone #print axioms verification for all 50 theorems
├── lakefile.toml               # Lake package config (Mathlib pinned)
├── lake-manifest.json          # Exact dependency lockfile
├── lean-toolchain              # leanprover/lean4:v4.33.0
├── THEORY_REPORT.md            # Mathematical report, complete theorem map, and scope notes
├── EXPERIMENT_REPORT.md        # Audited experimental report (Revision 2, post-audit fixes)
├── audits/
│   ├── AUDIT_CLAUDE.md         # Independent cross-model Lean 4 theory audit
│   └── AUDIT_EXP_CLAUDE.md     # Independent cross-model experimental & parser audit
├── scripts/
│   ├── build_benchmark.py      # Programmatically verified 240-item math + Python benchmark builder
│   ├── generate_framings.py    # Qwen3-14B PRO defense, CON critique & reference generator (vLLM)
│   ├── run_judge.py            # Protocols 1-4 evaluator with echo-stripped strict parser (vLLM)
│   └── analyze_results.py      # 76-cluster template-clustered bootstrap & CV analysis suite
├── data/
│   ├── benchmark.json          # Verified 240-item (120 valid / 120 flawed) multi-step benchmark
│   └── framings.json           # Enriched benchmark with Qwen3-14B PRO/CON framings & references
├── results/
│   ├── analysis_summary.json   # Complete audited statistical summary (Protocols 1-4 + controls)
│   └── tables/*.tsv            # 11 TSV tables (majority vote, rho matrices, ensembles, dense, cross-exam)
├── LICENSE                     # Apache License 2.0 (code, Lean proofs, build config)
└── LICENSE-DOCS                # CC BY 4.0 (reports, audits, documentation)
```

---

## Reproducibility & What Is Included vs. Regenerated

- **Included in this repository (~2.2 MB):** All Lean proofs, benchmark builder/evaluation/analysis scripts, the complete verified 240-item benchmark (`data/benchmark.json`), the exact PRO/CON framings (`data/framings.json`), the complete audited summary JSON (`results/analysis_summary.json`), and all 11 summary TSV tables (`results/tables/*.tsv`).
- **Excluded to keep the repo compact:** The 7 raw per-generation response dumps `results/raw_<tag>.json` (~27.5 MB uncompressed, storing all 88,800 full LLM response texts alongside parsed verdicts). They are regenerated directly by `scripts/run_judge.py`.
- **Hardware used for LLM runs:** Single 80 GB NVIDIA A100 GPU (`vLLM 0.35.0`, `BF16`; ~20–30 minutes total for all 6 weak judges + `Qwen3-14B` like-for-like controls).

```bash
# 1. (Optional) Rebuild the verified 240-item benchmark from scratch (CPU)
python3 scripts/build_benchmark.py --out data/benchmark.json

# 2. (Optional) Regenerate PRO/CON framings with Qwen3-14B (single 80 GB A100 GPU)
python3 scripts/generate_framings.py --data-dir data

# 3. Run all 6 weak judges + Qwen3-14B like-for-like controls (single 80 GB A100 GPU)
python3 scripts/run_judge.py --model Qwen/Qwen3-0.6B --tag qwen3_0.6b
python3 scripts/run_judge.py --model Qwen/Qwen3-1.7B --tag qwen3_1.7b
python3 scripts/run_judge.py --model Qwen/Qwen3-4B --tag qwen3_4b --include-controls
python3 scripts/run_judge.py --model microsoft/Phi-3.5-mini-instruct --tag phi35_mini
python3 scripts/run_judge.py --model microsoft/Phi-4-mini-instruct --tag phi4_mini
python3 scripts/run_judge.py --model mistralai/Mistral-7B-Instruct-v0.3 --tag mistral_7b
python3 scripts/run_judge.py --model Qwen/Qwen3-14B --tag qwen3_14b --include-controls --skip-steps

# 4. Recompute analysis_summary.json and all 11 TSV tables (CPU)
python3 scripts/analyze_results.py --data-dir data --raw-dir results --out-dir results
```

---

## License

- **Code, Lean 4 proofs, scripts, and build configuration** ([`LICENSE`](LICENSE)): Apache License, Version 2.0.
- **Documentation, reports, and audit notes** (`README.md`, `THEORY_REPORT.md`, `EXPERIMENT_REPORT.md`, `audits/*.md`) ([`LICENSE-DOCS`](LICENSE-DOCS)): Creative Commons Attribution 4.0 International (CC BY 4.0).

Copyright (c) 2026 Seinari Research.
