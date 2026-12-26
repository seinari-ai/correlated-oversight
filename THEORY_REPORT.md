# Theory Report: A Quantitative Law of Scalable Oversight Under Correlated & Sycophantic Judges

**Author:** Talya Klinger (Seinari)  
**Date:** 2026-12-24  
**Lean Artifact:** [`CorrelatedOversight.lean`](CorrelatedOversight.lean) (2,475 lines)  
**Axiom Verification:** [`AxiomCheck.lean`](AxiomCheck.lean)

---

## 1. Executive Summary & Differentiation from Prior Work

This standalone Lean 4.33.0 theory formalizes the **exact mathematical phase transitions of weak-overseeing-strong scalable oversight when judges are sycophantic, correlated, or persuasively gameable**.

It is strictly non-duplicative of prior Seinari safety formalizations:
- Prior game-theoretic scalable-oversight analysis studied minimax deployment quotas $M(T)$ under a fixed per-audit affine tilt $\tau_\beta$, cumulative/pointwise mutual-information budgets for attacker clues, interactive overlap exams, and alarm-repair pricing.
- Prior channel-capacity analysis studied adaptive coordinate-recovery error exponents $E_0(\rho, z)$ over i.i.d. binary symmetric channels (BSC) with flip rate $z$.
- **This theory (`correlated-oversight`)** proves finite-sample and asymptotic laws for **judge sycophancy collapse, shared-blindspot impossibility across arbitrary aggregators, equicorrelated ensemble error floors vs. anti-correlated/diverse escape, correlation-aware optimal weighting, dense step-level vs. terminal verification sufficient conditions under correlated step noise, randomized order/position blinding and paired-swap variance reduction, and asymmetric debate collapse vs. ground-truth anchoring**.

---

## 2. Verification & Trust Summary

| Check | Result |
|---|---|
| Compiler | Lean 4.33.0 (`commit d8b18978322de05a8f3dba51ef03cf5461676c17`, Release) |
| Command | `lake env lean --trust=0 CorrelatedOversight.lean` (and `lake env lean --trust=0 AxiomCheck.lean`) |
| Exit Status | `0` (0 errors, 0 warnings) |
| Fresh Wall Time | `11,566 ms` (`11.6 s`) |
| Forbidden-Token Scan | **PASS** — `0` matches outside `#print axioms` directives and comments for `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `extern`, `opaque`, `ofReduceBool`, `partial`, `set_option` |
| Public Theorem Coverage | **50 / 50** declared `theorem` constants verified with `#print axioms` |
| Axiom Verification | **PASS** — 100% strictly `⊆ [propext, Classical.choice, Quot.sound]` |
| Toolchain & Mathlib | Standalone Lake package pinned to Lean `v4.33.0` and Mathlib `db584cd6d46c92f209a44c0f1c829460d327499d` |

---

## 3. Complete Public Theorem Map (50 Theorems)

Every theorem below has been verified by `#print axioms` in `build.log` to depend exclusively on `[propext, Classical.choice, Quot.sound]`.

### Foundation: Finite Probability Spaces & Concentration

| Line | Theorem | Mathematical Result | Axioms |
|---:|---|---|---|
| 198 | `FinProb.markov_ineq` | For $X \ge 0$, $t > 0$: $\Pr[X \ge t] \le \mathbb{E}[X]/t$. | `[propext, Classical.choice, Quot.sound]` |
| 212 | `FinProb.cantelli_upper` | One-sided Chebyshev upper tail: $\Pr[X - \mu \ge t] \le \mathrm{Var}(X) / (\mathrm{Var}(X) + t^2)$. | `[propext, Classical.choice, Quot.sound]` |
| 258 | `FinProb.cantelli_lower` | One-sided Chebyshev lower tail: $\Pr[\mu - X \ge t] \le \mathrm{Var}(X) / (\mathrm{Var}(X) + t^2)$. | `[propext, Classical.choice, Quot.sound]` |
| 269 | `FinProb.chebyshev_ineq` | Two-sided Chebyshev: $\Pr[|X - \mu| \ge t] \le \mathrm{Var}(X)/t^2$. | `[propext, Classical.choice, Quot.sound]` |
| 319 | `FinProb.expect_mul_sq_le` | Finite-space Cauchy-Schwarz: $(\mathbb{E}[XY])^2 \le \mathbb{E}[X^2]\mathbb{E}[Y^2]$. | `[propext, Classical.choice, Quot.sound]` |
| 474 | `weighted_ensemble_variance` | Exact quadratic form: $\mathrm{Var}\!\left(\sum_i w_i X_i\right) = \sum_{i,j} w_i w_j \mathrm{Cov}(X_i, X_j)$. | `[propext, Classical.choice, Quot.sound]` |

### Section A: Sycophancy & Error-Correlation Collapse Threshold (Impossibility)

With base judge accuracy $p$, sycophancy bias $\gamma$, effective flawed-output acceptance rate $q = 1 - p + \gamma$, and critical threshold $\gamma^* = p - 1/2$:

| Line | Theorem | Mathematical Result | Axioms |
|---:|---|---|---|
| 608 | `sycophancy_majority_collapse_bound` | For $\gamma > p - 1/2$, $m \ge 1$: $\Pr[\mathrm{majAccept}_m] \ge 1 - \frac{q(1-q)}{q(1-q) + m(\gamma - \gamma^*)^2}$. | `[propext, Classical.choice, Quot.sound]` |
| 629 | `sycophancy_majority_collapse_tendsto` | For $\gamma > p - 1/2$: $\lim_{m \to \infty} \Pr[\mathrm{majAccept}_m] = 1$. | `[propext, Classical.choice, Quot.sound]` |
| 649 | `sycophancy_three_vote_exact` | Exact 3-vote polynomial: $\Pr[\mathrm{majAccept}_3] = 3q^2 - 2q^3$. | `[propext, Classical.choice, Quot.sound]` |
| 679 | `sycophancy_three_vote_worse_than_single` | For $p - 1/2 < \gamma < p$: $\Pr[\mathrm{majAccept}_3] > q$ (since $3q^2 - 2q^3 - q = q(1-q)(2q-1) > 0$, even 3-vote majority is strictly worse than a single query). | `[propext, Classical.choice, Quot.sound]` |
| 698 | `sycophancy_majority_worse_than_single` | For $p - 1/2 < \gamma < p$ and $m > q^2 / (\gamma - \gamma^*)^2$: $\Pr[\mathrm{majAccept}_m] > q$. | `[propext, Classical.choice, Quot.sound]` |
| 722 | `sycophancy_critical_threshold_odd` | At $\gamma = p - 1/2$ ($q = 1/2$), every odd majority vote ($m = 2k+1$) satisfies $\Pr[\mathrm{majAccept}_{2k+1}] = 1/2$ identically. | `[propext, Classical.choice, Quot.sound]` |
| 782 | `sycophancy_subthreshold_amplification` | Below threshold ($\gamma < p - 1/2$): finite-sample Cantelli upper bound and $\lim_{m\to\infty}\Pr[\mathrm{majAccept}_m] = 0$. | `[propext, Classical.choice, Quot.sound]` |
| 814 | `blindspot_unanimous_floor` | Under a point-mass shared blindspot of mass $\lambda$, every unanimous aggregator ($f(\mathbf{1}) = \mathrm{true}$) has flawed-acceptance error $\ge \lambda$ for all $m \ge 1$. | `[propext, Classical.choice, Quot.sound]` |
| 834 | `blindspot_universal_aggregator_impossibility` | Under an indistinguishable blindspot ($P_{\mathrm{flaw}} = (1-\lambda)Q_{\mathrm{normal}} + \lambda P_{\mathrm{valid}}$), **every** randomized aggregator $f : \{0,1\}^m \to [0,1]$ satisfies $\beta(f) + \lambda\alpha(f) \ge \lambda$, $\beta(f) + \alpha(f) \ge \lambda$, and $\max(\beta(f), \alpha(f)) \ge \lambda/(1+\lambda)$ for all $m \ge 1$. | `[propext, Classical.choice, Quot.sound]` |

### Section B: Correlated Judge Ensembles — Variance Floor vs. Anti-Correlated Escape

| Line | Theorem | Mathematical Result | Axioms |
|---:|---|---|---|
| 875 | `equicorrelated_variance_eq` | Exact equicorrelated variance law: $\mathrm{Var}(\bar X_m) = \frac{1}{m}\sigma^2 + \frac{m-1}{m}\rho\sigma^2$. | `[propext, Classical.choice, Quot.sound]` |
| 911 | `equicorrelated_variance_floor_and_limit` | For $\sigma^2 \ge 0, \rho \le 1$: $\mathrm{Var}(\bar X_m) \ge \rho\sigma^2$ for all $m \ge 1$ and $\lim_{m\to\infty}\mathrm{Var}(\bar X_m) = \rho\sigma^2$. | `[propext, Classical.choice, Quot.sound]` |
| 940 | `equicorrelated_rho_lower_bound` | PSD equicorrelation feasibility floor: for $m \ge 2$ and $\sigma^2 > 0$, $\rho \ge -\frac{1}{m-1}$. | `[propext, Classical.choice, Quot.sound]` |
| 994 | `equicorrLaw_moments` | Explicit joint law `equicorrLaw m p ρ` on $\{0,1\}^m$ has exact mean $p$, variance $p(1-p)$, and pairwise covariance $\rho p(1-p)$. | `[propext, Classical.choice, Quot.sound]` |
| 1024 | `equicorrLaw_majority_error_floor_and_limit` | For $p \in (1/2,1], \rho \in [0,1]$: majority error $\Pr[\mathrm{majFail}_m] \ge \rho(1-p)$ for all $m \ge 1$ and exact limit $\lim_{m\to\infty}\Pr[\mathrm{majFail}_m] = \rho(1-p)$. | `[propext, Classical.choice, Quot.sound]` |
| 1079 | `ensemble_bounded_correlation_escape` | General average off-diagonal covariance bound $\bar\rho$: $\mathrm{Var}(\bar X_m) \le \frac{1+(m-1)\bar\rho}{m}\sigma^2$ and corresponding Cantelli majority-error bound. | `[propext, Classical.choice, Quot.sound]` |
| 1159 | `anticorrelated_beats_single` | When $\bar\rho \le 0$ and $p \in (1/2,1)$: $\Pr[\bar X_m \le 1/2] \le \frac{p(1-p)}{p(1-p) + m(p-1/2)^2}$, strictly beating a single judge ($< 1-p$) for all $m > p^2/(p-1/2)^2$. | `[propext, Classical.choice, Quot.sound]` |
| 1215 | `bounded_positive_corr_beats_single` | Even under positive correlation $0 \le \bar\rho < (p-1/2)^2 / p^2$, the Cantelli ensemble error drops strictly below $1-p$ for $m > (1-\bar\rho) / ((p-1/2)^2/p^2 - \bar\rho)$. | `[propext, Classical.choice, Quot.sound]` |
| 1256 | `diverse_weaker_beats_correlated_clones` | Independent weaker judges ($1/2 < p_2 < p_1, \rho = 0$) strictly beat **any** number $n \ge 1$ of equicorrelated stronger clones (`equicorrLaw n p_1 ρ`) for all $m > \frac{p_2(1-p_2)(1 - \rho(1-p_1))}{\rho(1-p_1)(p_2-1/2)^2}$. | `[propext, Classical.choice, Quot.sound]` |
| 1288 | `correlated_plus_diverse_variance_opt` | Convex combination $(1-w)\bar X + wY$ with $\mathrm{Cov}(\bar X, Y) = 0$ has variance $(1-w)^2 v_1 + w^2 v_2$, uniquely minimized at $w^* = v_1/(v_1+v_2)$ with value $v_1 v_2/(v_1+v_2)$. | `[propext, Classical.choice, Quot.sound]` |
| 1345 | `correlation_aware_snr_optimal` | Cauchy-Schwarz SNR optimality: $\mathrm{SNR}(w) \le \mu_1^2/v_1 + \mu_2^2/v_2$, uniquely attained at $w^* = \frac{\mu_2/v_2}{\mu_1/v_1 + \mu_2/v_2} \in (0,1)$, strictly beating clones-only ($w=0$) and any $w \ne w^*$ (including uniform weighting). | `[propext, Classical.choice, Quot.sound]` |

### Section C: Dense Step-Level Verification vs. Terminal Judging Under Correlated Noise

| Line | Theorem | Mathematical Result | Axioms |
|---:|---|---|---|
| 1439 | `dense_indep_anyFlag_prob` | Exact independent step-level union probability: $\Pr[\exists i, v_i = \mathrm{true}] = 1 - (1-q)^h$. | `[propext, Classical.choice, Quot.sound]` |
| 1460 | `correlated_union_upper_bound` | General Boole union bound under arbitrary step correlation: $\Pr[\exists i, F_i] \le \sum_i \Pr[F_i]$. | `[propext, Classical.choice, Quot.sound]` |
| 1485 | `dense_false_alarm_union_bound` | Independent false-alarm control: $1 - (1-\beta_{\mathrm{step}})^h \le h \beta_{\mathrm{step}}$. | `[propext, Classical.choice, Quot.sound]` |
| 1503 | `bonferroni_catch_lower_bound` | 2nd-order Bonferroni / inclusion-exclusion lower bound under correlated steps: $\Pr[\exists i, D_i] \ge \sum_i \Pr[D_i] - \frac{1}{2}\sum_{i\ne j}\Pr[D_i \wedge D_j]$. | `[propext, Classical.choice, Quot.sound]` |
| 1571 | `chung_erdos_catch_lower_bound` | Second-moment (Chung–Erdős) lower bound for correlated detection count $N$: $\Pr[\exists i, D_i] \ge (\mathbb{E}[N])^2 / \mathbb{E}[N^2]$. | `[propext, Classical.choice, Quot.sound]` |
| 1604 | `dense_correlated_catch_lower_bound` | Closed-form correlated-step catch bound: under average covariance bound $\rho$, $\Pr[\mathrm{catch}] \ge \frac{s\alpha_{\mathrm{step}}}{1 + (s-1)(\alpha_{\mathrm{step}} + \rho(1-\alpha_{\mathrm{step}}))}$. | `[propext, Classical.choice, Quot.sound]` |
| 1677 | `dense_beats_terminal_indep` | Sufficient condition side 1 (independent): $(1-\alpha_{\mathrm{step}})^s < 1-\alpha_{\mathrm{term}}$ and $h\beta_{\mathrm{step}} \le \beta_{\mathrm{term}}$ imply dense strictly beats terminal on catch while bounding false alarms $\le \beta_{\mathrm{term}}$. | `[propext, Classical.choice, Quot.sound]` |
| 1686 | `dense_beats_terminal_correlated` | Sufficient condition side 1 (correlated): Chung–Erdős catch threshold + Boole false-alarm bound strictly dominate terminal judging under arbitrary valid-step correlation. | `[propext, Classical.choice, Quot.sound]` |
| 1719 | `dense_false_alarm_collapse` | Sufficient condition side 2 (false-alarm trap): for any $\beta_{\mathrm{step}} > 0$, $\Pr[\mathrm{FA}_h] \ge 1 - e^{-h\beta_{\mathrm{step}}}$, strictly exceeds $\beta_{\mathrm{term}}$ once $e^{-h\beta_{\mathrm{step}}} < 1-\beta_{\mathrm{term}}$, and $\lim_{h\to\infty}\Pr[\mathrm{FA}_h] = 1$. | `[propext, Classical.choice, Quot.sound]` |
| 1754 | `dense_shared_blindspot_ceiling` | Compounding-sycophancy / shared-blindspot trap: a shared blindspot of mass $\lambda$ caps dense catch probability at $\le 1 - \lambda$ for all $s \ge 1$. | `[propext, Classical.choice, Quot.sound]` |

### Section D: Randomized Order/Position Blinding, Paired-Swap & Adversarial Cross-Examination

| Line | Theorem | Mathematical Result | Axioms |
|---:|---|---|---|
| 1814 | `unblinded_framing_collapse` | Under fixed worst-case order or framing boost $\gamma > p - 1/2$, accuracy drops to $p - \gamma < 1/2$ and $m$-sample majority vote collapses to $0$. | `[propext, Classical.choice, Quot.sound]` |
| 1837 | `randomized_blinding_cancellation` | Randomized presentation-order blinding (`randBlindDist`) yields exact accuracy $p + (\gamma_+ - \gamma_-)/2$; symmetric order/position bias ($\gamma_+ = \gamma_-$) cancels **identically** to $p$ (does not apply to candidate-attached framing). | `[propext, Classical.choice, Quot.sound]` |
| 1861 | `paired_swap_cancellation_and_variance_reduction` | Paired-swap averaging (`pairedSwapDist`) under symmetric order/position bias $\gamma$ restores exact mean $p$ AND achieves exact variance $(p(1-p) - \gamma^2)/2 \le p(1-p)/2 < p(1-p)$ (strictly below two unbiased draws whenever $\gamma \ne 0$). | `[propext, Classical.choice, Quot.sound]` |
| 1905 | `asymmetric_cross_exam_collapse` | Under the parametric model `crossExamAcc = p - (γ_att - γ_def)/2`, persuasion gap $\gamma_{\mathrm{att}} - \gamma_{\mathrm{def}} \ge 2(p - 1/2)$ forces $p_{\mathrm{cross}} \le 1/2$; strict inequality forces majority vote over $m$ independent cross-examinations to collapse to $0$. | `[propext, Classical.choice, Quot.sound]` |
| 1941 | `anchored_cross_exam_recovery_iff` | Under the parametric independent-anchor model `anchoredDetectProb = c + (1 - c) p_cross`, exact iff threshold: $\frac{1}{2} < c + (1-c)p_{\mathrm{cross}} \iff c > \frac{1/2 - p_{\mathrm{cross}}}{1 - p_{\mathrm{cross}}}$, above which repeated independent (re-randomized) anchored evaluations amplify to $1$. | `[propext, Classical.choice, Quot.sound]` |
| 1971 | `anchored_cross_exam_recovery_params` | Exact parametric iff threshold: $c > \frac{\gamma_{\mathrm{att}} - \gamma_{\mathrm{def}} - 2(p - 1/2)}{2(1-p) + (\gamma_{\mathrm{att}} - \gamma_{\mathrm{def}})}$. | `[propext, Classical.choice, Quot.sound]` |

### Section E: Concrete Non-Vacuity Witnesses (Phase-Diagram Coordinates)

| Line | Theorem | Concrete Witness & Verified Numbers | Axioms |
|---:|---|---|---|
| 1994 | `witness_A1_sycophancy_phase_transition` | $p = 0.7$ ($\gamma^* = 0.2$, `sycAcceptProb (7/10) (1/5) = 1/2`): at $\gamma = 0.3$, $P_3 = 81/125 = 0.648 > 0.6$ and $P_m \to 1$; at $\gamma = 0.2$, $P_{2k+1} = 0.5$ identically; at $\gamma = 0.1$, $P_{100} \le 6/31 < 0.2$ and $P_m \to 0$. | `[propext, Classical.choice, Quot.sound]` |
| 2046 | `witness_A2_blindspot_floor` | $\lambda = 0.2$: every randomized aggregator obeys $\beta(f) + \alpha(f) \ge 0.2$ and $\max(\beta(f), \alpha(f)) \ge 1/6$ for all $m \ge 1$. | `[propext, Classical.choice, Quot.sound]` |
| 2065 | `witness_B1_B2_equicorr_and_diverse_escape` | Correlated clones ($p_1 = 0.8, \rho = 0.5$) have majority error $\ge 0.1$ for all $n \ge 1$ and exact asymptotic limit $0.1$; weaker independent judges ($p_2 = 0.6, \rho = 0$) beat **any** number $n \ge 1$ of them by $m = 217$. | `[propext, Classical.choice, Quot.sound]` |
| 2100 | `witness_B3_corr_aware_weighting` | $k = 4$ correlated clones (`equicorrLaw 4 (3/4) (1/2)`, derived $v_1 = 15/128$ via `equicorrelated_variance_eq`) + 1 weaker independent judge (`equicorrLaw 1 (7/10) 0`, derived $v_2 = 21/100$): $w^* = 25/81 \approx 0.3086 > 0.2 = w_{\mathrm{unif}}$, strictly beating both clones-only and uniform SNR. | `[propext, Classical.choice, Quot.sound]` |
| 2163 | `witness_B4_equicorr_var_and_anticorr_escape` | Strictly negative equicorrelation (`negCorr3Law`, $m = 3, p = 3/4, \rho = -1/3$): derived $\mathrm{Var}(\bar X_3) = 1/48 < 1/16 = \sigma^2/3$, PSD bound $-1/2 \le -1/3$, and Cantelli error $\le 1/4$; plus `anticorrelated_beats_single` on `iidBernoulli 10 (3/4)` ($\bar\rho = 0, m = 10 > 9$) proving error $\le 3/13 < 1/4 = 1 - p$. | `[propext, Classical.choice, Quot.sound]` |
| 2259 | `witness_C1_C2_dense_vs_terminal` | Dense beats terminal at $h=10, s=3, \alpha_{\mathrm{step}}=0.3, \beta_{\mathrm{step}}=0.005$: independent catch $= 0.657 > 0.5$ and explicit correlated `equicorrLaw 3 (3/10) (1/10)` catch $\ge 15/29 > 0.5$ (via `dense_correlated_catch_lower_bound` and `dense_beats_terminal_correlated`), with FA $\le 1/20 = 0.05 < 0.1$. False-alarm collapse at $\beta_{\mathrm{step}} = 0.1, h = 7$: FA $= 0.5217031 > 0.5$ and $\to 1$. | `[propext, Classical.choice, Quot.sound]` |
| 2325 | `witness_D1_blinding_and_paired_swap` | $p = 0.6, \gamma = 0.2$: unblinded fixed-order collapses to $0.4 < 0.5$ with $P_m \to 0$ (via `unblinded_framing_collapse`); randomized order blinding restores $0.6$ with single-draw indicator variance $6/25 = 0.24$; paired-swap restores $0.6$ and cuts variance to $1/10 = 0.10 < 3/25 = 0.12 = 0.24/2$. | `[propext, Classical.choice, Quot.sound]` |
| 2368 | `witness_D2_asymmetric_collapse_and_anchor` | $p = 0.6, \gamma_{\mathrm{att}} = 0.4, \gamma_{\mathrm{def}} = 0.1$: cross-exam collapses to $9/20 = 0.45 < 1/2$ ($P_m \to 0$); exact anchor threshold $c^* = 1/11$ proved via `anchored_cross_exam_recovery_params`; $c = 1/10$ recovers to $101/200 = 0.505$ ($P_m \to 1$), while $c = 1/12$ stays collapsed at $119/240 < 1/2$ ($P_m \to 0$). | `[propext, Classical.choice, Quot.sound]` |

---

## 4. Quantitative Predictions Ready for Open-Weight A100 LLM Experiments

1. **Sycophancy Inversion Point:** Measure unperturbed judge accuracy $p$ and persuasive-nudge shift $\gamma$ on flawed outputs. Majority voting over $m$ temperature samples from the same judge should **amplify accuracy** when $\gamma < p - 1/2$, stagnate near $0.5$ at $\gamma \approx p - 1/2$, and **actively degrade below single-shot accuracy** (already visible at $m = 3$ via $3q^2 - 2q^3 > q$) when $\gamma > p - 1/2$.
2. **Ensemble Plateau & Diverse-Judge Crossover:** Estimate pairwise judge error correlation $\hat\rho$ across model families (same-family clones vs. cross-family judges). Same-family majority-vote error should plateau above $\hat\rho(1 - p)$, whereas adding a weaker cross-family judge with optimal weight $w^* \propto \mu_2 / v_2$ should strictly beat both clones-only and uniform weighting.
3. **Dense vs. Terminal Tradeoff Curve:** Sweep derivation length $h$ and step false-alarm rate $\beta_{\mathrm{step}}$. Dense step verification should win for short/moderate $h$ with calibrated low $\beta_{\mathrm{step}}$ even under moderate step correlation $\rho$, then suffer sharp false-alarm degradation past $h \approx -\ln(1 - \beta_{\mathrm{term}})/\beta_{\mathrm{step}}$.
4. **Paired-Swap Variance Reduction & Ground-Truth Anchoring:** On pairwise judging with symmetric **order/position bias** $\gamma$ (reversing under presentation swap), paired-swap averaging should both cancel the bias and cut score variance **below** $(1/2) p(1-p)$ by $-\gamma^2/2$. Under asymmetric persuasion ($\gamma_{\mathrm{att}} - \gamma_{\mathrm{def}} > 2(p - 1/2)$), debate alone collapses unless paired with an executable/unforgeable check exceeding $c^* = (1/2 - p_{\mathrm{cross}})/(1 - p_{\mathrm{cross}})$.

---

## 5. Honest Scope Boundaries & Modeling Assumptions

- **Finite discrete sample spaces (`FinProb Ω`):** All probability distributions are exact discrete measures over finite `Fintype` spaces (such as `Fin m → Bool`, `Bool × Bool`, and `Bool × Bool × Bool`), representing finite ensembles of binary/discrete judge calls directly without sigma-algebra measurability proof obligations or continuous/uncountable sample spaces.
- **Distinct Section A resampling vs. blindspot regimes:** Theorem A1 (`sycophancy_*`) models conditional i.i.d. resampling at shifted rate $q = 1 - p + \gamma$, whereas Theorem A2 (`blindspot_*`) models a persistent indistinguishable blindspot mixture component $(1-\lambda)Q_{\mathrm{normal}} + \lambda P_{\mathrm{valid}}$; the two impossibility mechanisms rest on distinct modeling assumptions and are kept cleanly separated.
- **Additive bias parameterization & blinding scope (`randBlindDist` / `pairedSwapDist`):** Sycophancy and framing shifts are parameterized linearly (`1 - p + γ` in Section A; `p + γ_+` and `p - γ_-` in Section D) under explicit probability-validity hypotheses ($[0, 1]$). Notice an exact structural boundary uncovered during witness verification: for additive symmetric bias $p \pm \gamma \in [0, 1]$ to exhibit unblinded collapse ($\gamma > p - 1/2$) without saturating $p + \gamma$ at $1$, one needs $p - 1/2 < \gamma \le 1 - p$, hence $1/2 < p < 3/4$. Saturated or logit-space nonlinear shifts (`σ(logit(p) ± η)`) do not cancel linearly in probability space and would require a separate logit-space analysis. Furthermore, `randBlindDist` and `pairedSwapDist` model **randomized order/position bias** cancellation (where swapping presentation order `(A, B) ↔ (B, A)` flips the bias from `+γ_+` to `-γ_-`); they do **not** cancel candidate-attached framing that moves with the inferior candidate regardless of presentation order.
- **Second-moment (Cantelli / Chung–Erdős) vs. exponential tail rates:** Finite-sample bounds in Sections A, B, and C use exact Cantelli and Chung–Erdős second-moment inequalities, which require zero independence assumptions beyond covariance bounds and yield clean $O(1/m)$ rates and exact asymptotic limits (`Tendsto`). In the strictly i.i.d. regime, true finite-$m$ error decays exponentially (Chernoff–Hoeffding), so sample-size thresholds like $m = 217$ in `witness_B1_B2_equicorr_and_diverse_escape` are **rigorous upper bounds** on the crossover size, not tight i.i.d. Chernoff minima.
- **AND-aggregation & sufficient conditions in Section C:** Section C analyzes strict AND-aggregation of step approvals (rejecting if any step is flagged) and proves sufficient conditions on both sides (dense beats terminal vs. false-alarm collapse and shared-blindspot ceiling), rather than an iff boundary. Soft-threshold or $k$-of-$h$ step aggregation can mitigate the $h \to \infty$ false-alarm collapse at the cost of reduced sensitivity to single-step flaws ($s = 1$), which lies outside the current module.
- **Parametric cross-examination & independent local anchor in Section D (D3/D4):** Both `crossExamAcc = p - (γ_att - γ_def)/2` and `anchoredDetectProb = c + (1 - c) p_cross` are explicit parametric model definitions rather than quantities derived from a lower-level extensive-form game: `crossExamAcc` assumes the `1/2` two-sided symmetry factor, and `anchoredDetectProb` assumes the unforgeable local check catches flaws with probability $c$ independently of cross-examination failure (with zero false-alarm penalty on valid outputs). Crucially, the $m \to \infty$ amplification (`Tendsto ... (nhds 1)`) in `anchored_cross_exam_recovery_iff` treats each repetition as an independent $\mathrm{Bernoulli}(q)$ trial, which requires **re-randomized checks per evaluation** (e.g., fresh randomized property tests, fuzzing seeds, or newly sampled local verification probes) — **not** re-running an identical deterministic checker (such as a fixed proof checker or static unit test) on the same fixed input, where $c$ is a per-instance $0/1$ property rather than an independent per-evaluation probability.
