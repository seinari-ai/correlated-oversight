# AUDIT_CLAUDE — Independent cross-model audit of `CorrelatedOversight.lean` (Flagship #2)

Auditor: Independent cross-model Lean 4 audit (Claude), 2026-12-24.
Scope: `CorrelatedOversight.lean` (pre-revision 2,196-line snapshot; subsequently updated to 2,475 lines / 50 theorems addressing P1 notes), `THEORY_REPORT.md`, build log.

## VERDICT: **PASS WITH MINOR NOTES**

No P0 (soundness, vacuity, or wrong-statement) finding. The kernel check is clean. Every theorem I probed is non-vacuous, and the model assumptions are what the docs say they are. The P1 items are overclaims in prose and docstrings, mostly in Section E and the module header. None of them changes a proved statement.

---

## 0. Isolation / integrity

| Item | Result |
|---|---|
| md5 before = after | `fb594d40d5d74bed702b96e01f67eb01  CorrelatedOversight.lean`<br>`3daf569e2c5a0c52aaba07ef305aaa9e  THEORY_REPORT.md`<br>All artifacts identical after the audit (`diff` clean). |
| Mathlib checkout | Untouched during audit. |
| Scratch | All probes ran on temporary copies (`CO_copy.lean`, `CO_copy2.lean`, `CO_nv.lean`, `sanity.py`, `local_consts.tsv`). Nothing was appended to the artifact. |

## 1. Fresh `--trust=0` rebuild — PASS

`lake env lean --trust=0 CorrelatedOversight.lean`

- Lean 4.33.0, commit `d8b18978…`, matches `build.log`.
- Exit 0, wall time 9.9 s (`build.log` says 9.812 s).
- 0 `error:` and 0 `warning:` lines in the output.
- Output is exactly 49 `#print axioms` blocks, each `[propext, Classical.choice, Quot.sound]`.
- The `#print axioms` list in the file covers exactly the 49 `theorem` declarations (set-equal).

## 2. Whole-environment kernel / trust-boundary check — PASS

I appended an `open Lean Elab Command in run_cmd` probe to a copy of the file. It used `env.constants.foldStage2` to enumerate every constant declared by this module, then `Lean.collectAxioms` on each.

| Check | Result |
|---|---|
| Module-local constants (stage 2) | **233**: 43 def, 187 theorem, 1 inductive, 1 ctor, 1 rec. The theorem count includes auto-generated `congr_simp`, `injEq`, `eq_N`, `_simp_N_` and `_proof_N` lemmas. |
| Source decl → env constant | All 86 source `theorem`/`lemma` names (49 theorems + 37 lemmas) are present. Everything else is Lean-generated. |
| `axiomInfo` decls (custom axioms) | **none** |
| `opaqueInfo` decls | **none** |
| `unsafe` decls | **none**; consequently no `._unsafe_rec` helpers |
| `partial` decls | **none** |
| `@[implemented_by]` | **none** |
| `@[extern]` | **none** |
| Constants using `sorryAx` | **none** |
| Union of axioms over all 233 constants | `{Quot.sound, Classical.choice, propext}` ⊆ allowed |
| Axioms outside the allowed set | **none** |
| `Lean.ofReduceBool` / `Lean.trustCompiler` / `ofReduceNat` | **absent** |
| `set_option` / macro / syntax / elab / notation / attribute | None. A grep for `set_option\|macro\|syntax\|elab\|notation\|attribute\|@\[` finds nothing. The only `instance`s are 3 explicit `DecidablePred` instances (L361, L362, L1421). |

The imported environment contains the usual primitive axioms (`sorryAx`, `ofReduceBool`, `trustCompiler`, `lc*`). None is reachable from any module-local constant.

## 3. Mathematical soundness, fidelity and non-vacuity

### 3.0 Method

I read all 2196 lines. I also ran three independent checks:

- **Exact-rational / Monte-Carlo sanity** (`sanity.py`):
  - `equicorrLaw` for m=2..5 and (p,ρ) ∈ {(4/5,1/2), (3/5,1/3), (7/10,1)}: total mass 1, marginal p, pairwise cov = ρp(1−p), majFail ≥ ρ(1−p).
  - The exact limit of the majority error approaches 0.1 as m grows for p=.8, ρ=.5.
  - 3-vote polynomial; the A1a lower bound and the A1d threshold on 200 random (q, m).
  - Odd-m critical symmetry for k < 8.
  - Bonferroni and Chung–Erdős on 300 random joint laws on {0,1}^s.
  - The closed-form dense catch bound on 300 random symmetrised laws with ρ estimated from the actual covariance.
  - The paired-swap variance formula.
  - All Section E rational numbers.
- **Non-vacuity probes in Lean** (`CO_nv.lean`, `--trust=0`, exit 0). These instantiate the theorems that Section E does not instantiate, with real probability spaces:
  - `equicorrelated_variance_eq` and `equicorrelated_rho_lower_bound` on `equicorrLaw 3 (3/4) (1/2)`.
  - `anticorrelated_beats_single` (and so `ensemble_bounded_correlation_escape`) on `iidBernoulli 5 (3/4)`, ρ̄=0.
  - A strictly negative-covariance joint law (P(1,1)=1/2, P(1,0)=P(0,1)=1/4): marginals 3/4, cov = −1/16, i.e. ρ̄ = −1/3. This shows the anti-correlated hypothesis is satisfiable by a non-independent law.
  - `dense_correlated_catch_lower_bound` and `dense_beats_terminal_correlated` on iid step laws.
  - `correlated_plus_diverse_variance_opt` on two iid coordinates.
  - `blindspot_unanimous_floor`, `unblinded_framing_collapse`, `sycophancy_majority_worse_than_single` (p=.7, γ=.3, m=37), `sycophancy_three_vote_worse_than_single` and `anchored_cross_exam_recovery_params`.
  - All instantiate cleanly. Hypotheses are satisfiable in non-degenerate spaces.
- **Hand re-derivation** of every threshold and constant (below).

### 3.1 Foundation — PASS

- `FinProb` is a pmf with nonneg and sum-one fields. `expect`, `prob`, `cov`, `var` are the standard definitions.
- `markov_ineq`, `chebyshev_ineq`, `cantelli_upper` and `cantelli_lower` are correct as stated.
  - Cantelli uses the optimal shift u = Var/t, and (v+u²)/(t+u)² = v/(v+t²) is correct.
  - Cantelli lower follows by negation.
- `expect_mul_sq_le` is Cauchy–Schwarz via √pmf weights. Correct.
- `weighted_ensemble_variance` is the exact quadratic form Σᵢⱼ wᵢwⱼ Cov(Xᵢ,Xⱼ), for real weights and any `m`.
- `iidBernoulli` has pmf ∏ᵢ(q or 1−q), with sum-one proved via `Fintype.prod_sum`. It is a genuine product law.
- `majTrue` is strict (> m/2) and `majFail` is its negation (`majFail_iff_not_majTrue`), so an even-m tie counts as failure of strict majority. The same definition is used in every section, and my Python checks exercised even m (up to 60) against the A1a/A1d bounds. The exact 1/2 symmetry theorem (A1e) is odd-m only.

### 3.2 Section A — PASS (model caveats noted)

Hand re-derivation:

- **A1a/A1b:** q = 1−p+γ. q > 1/2 ⟺ γ > p−1/2 = γ*. The bound 1 − q(1−q)/(q(1−q)+m(q−1/2)²) comes from Cantelli on the sample mean, with q−1/2 = γ−γ*. The limit is 1 by squeeze. Valid for all m ≥ 1, including even m.
- **A1c:** 3q²−2q³ is exact (checked by enumeration), and 3q²−2q³−q = q(1−q)(2q−1) > 0 for 1/2 < q < 1.
- **A1d:** need q(1−q)/(q(1−q)+md²) < 1−q ⟺ q² < md². The stated threshold m > q²/d² is exactly that.
- **A1e:** the bit-flip involution plus odd-m parity gives P = 1/2 exactly, for all k.
- **A1f:** the sub-threshold Cantelli bound and limit 0. Correct.
- **A2a:** `mix λ Q (dirac all-true)`. Any f with f(1…1)=true has acceptance ≥ λ. Correct.
- **A2b:** α := P_flaw[f] = (1−λ)Q[f] + λP_valid[f], R := P_valid[1−f]. Then α + λR = (1−λ)Q[f] + λ ≥ λ. This is the sharp identity, with equality iff Q[f]=0 or λ=1. Also α+R ≥ α+λR ≥ λ, and max·(1+λ) ≥ α+λR ≥ λ. The proof is arbitrary-`f ∈ [0,1]`, arbitrary `Q_normal` and `P_valid`.

Non-degeneracy:

- A1 reduces to "iid Bernoulli(q)". That is the model, not a degenerate encoding. It is satisfiable for any q ∈ (1/2, 1], and the Section E witness uses q = 3/5.
- A2b is universal over all `P_valid`, `Q_normal`, `f`, so it cannot be vacuous. The impossibility is a modelling consequence of the stated indistinguishability assumption (P_flaw = (1−λ)Q + λP_valid). It is not an independent discovery. This should be described as "conditional on indistinguishable blindspot", and the docstring does say so.

### 3.3 Section B — PASS

- `equicorrelated_variance_eq` is (1/m)σ² + ((m−1)/m)ρσ², exact, with hypotheses var=σ², cov=ρσ² for all i≠j.
- `equicorrelated_variance_floor_and_limit`: the difference to ρσ² is (1−ρ)σ²/m ≥ 0, with the correct limit. Stated on the closed-form expression, not on `P.var` (see N3).
- `equicorrelated_rho_lower_bound`: ρ ≥ −1/(m−1) follows from Var ≥ 0. Correct.
- **`equicorrLaw m p ρ`** = mix(ρ; iid(p), shared) where shared is "all true w.p. p, all false w.p. 1−p". Verified by Lean (`equicorrLaw_moments`) and independently by exact enumeration:
  - It is a probability law (sum 1 by construction of `mix`).
  - Marginal is p.
  - Var = p(1−p).
  - Pairwise cov = ρp(1−p), so pairwise correlation is exactly ρ.
  - It is exchangeable.
  - Its domain is ρ ∈ [0,1] only.
- `equicorrLaw_majority_error_floor_and_limit`: P(majFail) = (1−ρ)·iid_fail + ρ(1−p) exactly (shared part fails w.p. 1−p for every m ≥ 1). So the floor is ρ(1−p) for every m, the limit is ρ(1−p), and the asymptotic claim is exact.
- `ensemble_bounded_correlation_escape`: the Cantelli bound is monotone in the variance bound, so replacing Var by its upper bound is valid.
- `anticorrelated_beats_single`: need p(1−p) < (1−p)(p(1−p)+md²) ⟺ p² < md². Matches the threshold m > p²/(p−1/2)².
- `bounded_positive_corr_beats_single`: need c·p² < d², c = (1+(m−1)ρ̄)/m. Equivalent to m > (1−ρ̄)/(d²/p²−ρ̄). Correct. The statement is about the bound expression (N3).
- `diverse_weaker_beats_correlated_clones`: threshold m > P(1−f)/(f·d²) with P = p₂(1−p₂), f = ρ(1−p₁). Matches the proof, which chains Cantelli(weak iid) < f ≤ floor(clones, any n ≥ 1). For the witness: (0.24·0.9)/(0.1·0.01) = 216, so m = 217 is correct. Exact Binomial P(fail, m=217, p=.6) ≈ 1.4e-3 ≪ 0.1.
- `correlated_plus_diverse_variance_opt`: Var = (1−w)²v₁+w²v₂ with Cov = 0. Completing the square gives min v₁v₂/(v₁+v₂) at w* = v₁/(v₁+v₂), strictly unique. Correct.
- `correlation_aware_snr_optimal`: Lagrange identity (Σμ²/v)(Σwv) − (Σwμ)² = (…)²/(v₁v₂) is correct. w* = (μ₂/v₂)/(μ₁/v₁+μ₂/v₂) ∈ (0,1), SNR(w*) = μ₁²/v₁+μ₂²/v₂, and strict uniqueness holds. Witness B3 recomputed numerically: v₁ = 15/128 (the variance of the mean of 4 equicorr clones with p=3/4, ρ=1/2), w* = 25/81 = 0.30864, SNR(0)=0.533, SNR(1/5)=0.691, SNR(w*)=0.724.

### 3.4 Section C — PASS (not an "exact phase boundary"; see P1-2)

- `dense_indep_anyFlag_prob`: 1−(1−q)^h exactly. Verified via the complement v = all-false.
- `correlated_union_upper_bound`: Boole's inequality, any joint law. Correct.
- `dense_false_alarm_union_bound` follows (marginals q).
- `bonferroni_catch_lower_bound`: Σ_{i≠j} is over ordered pairs, so ½Σ_{i≠j} = Σ_{i<j}. The pointwise check n − n(n−1)/2 ≤ 1[n>0] is correct. Randomised check passed.
- `chung_erdos_catch_lower_bound`: (E N)²/E N² ≤ P(N>0) via Cauchy–Schwarz with the indicator. Needs E N² > 0, which is stated.
- `dense_correlated_catch_lower_bound`: with equal marginals α and Σ_{i≠j}Cov ≤ s(s−1)ρα(1−α):
  - E N² ≤ sα(1+(s−1)(α+ρ(1−α))). I re-derived this by hand: sα(1−α)(1+(s−1)ρ) + s²α² = sα[1+(s−1)α+(s−1)ρ(1−α)].
  - The closed form is sα/(1+(s−1)(α+ρ(1−α))). It matches the task statement exactly.
  - Numerically validated on random exchangeable laws.
  - The extra hypothesis `0 < 1+(s−1)(α+ρ(1−α))` is never binding in the feasible regime (ρ ≥ −1/(s−1) gives ≥ sα > 0).
- `dense_false_alarm_collapse`: (1−β)^h ≤ e^{−hβ} gives FA ≥ 1−e^{−hβ}, the strict corollary vs β_term, and the limit 1. Correct.
- `dense_shared_blindspot_ceiling`: mix(λ; Q, dirac all-false) gives catch ≤ (1−λ)·1 + λ·0 = 1−λ. Correct.
- `dense_beats_terminal_{indep,correlated}`: catch via the closed forms, FA via Boole with per-step marginal ≤ β_step. The valid-step law is arbitrary, so FA ≤ hβ_step ≤ β_term holds under any correlation. Correct. The terminal judge is represented only by the two numbers (α_term, β_term). That is a modelling choice, not a defect.

### 3.5 Section D — PASS (modelled by construction; see P1-4/P1-5)

- `randBlindDist`: fair order bit; P(pickA | (A,B)) = p+γ₊, P(pickA | (B,A)) = p−γ₋. P(pick superior) = p+(γ₊−γ₋)/2. Verified. It is a probability law (the nonnegativity/sum proofs need the stated `[0,1]` hypotheses).
- `pairedSwapDist` is a product of Bern(p+γ) and Bern(p−γ). Mean p. Var = [(p+γ)(1−p−γ)+(p−γ)(1−p+γ)]/4 = (p(1−p)−γ²)/2. Numerically verified (0.1 at p=.6, γ=.2). The comparison baseline `p(1−p)/2` (two independent unbiased draws) is the correct equal-cost baseline, so the strict reduction by γ²/2 is a real statement.
- `unblinded_framing_collapse`: accuracy p−γ < 1/2 iff γ > p−1/2, with majority → 0. This is the iid-collapse again, in the "bias consistently favours the inferior candidate" regime.
- `asymmetric_cross_exam_collapse`: `crossExamAcc = p − (γ_att−γ_def)/2`. ≤ 1/2 ⟺ γ_att−γ_def ≥ 2(p−1/2). Correct given the definition.
- `anchored_cross_exam_recovery_iff`: 1/2 < c+(1−c)p ⟺ c > (1/2−p)/(1−p), for p < 1 (division by 1−p > 0). Exact iff.
- `anchored_cross_exam_recovery_params`: with p_cross = p − Δ/2, c* = (Δ−2(p−1/2))/(2(1−p)+Δ). Hand-checked, and Lean proves it by `div_eq_div_iff`.
- Witness numbers: p=.6, γ_att=.4, γ_def=.1 gives 9/20; c*=1/11; c=1/10 gives 101/200; c=1/12 gives 119/240. All reproduced.

### 3.6 Section E — hypotheses non-vacuous; the witnesses themselves have gaps (P1-1)

All 7 witnesses compile and use non-degenerate spaces. See P1-1 for statements that are weaker than their docstrings and the report. Directly named in witness proofs: 15 of 42 non-witness theorems. The probes in 3.0 show the remaining hypotheses are satisfiable.

## 4. THEORY_REPORT.md accuracy — PASS (details in N1, N2)

Programmatic checks:

- All 49 report rows parse to 49 distinct theorem names, and the set equals the 49 `theorem` declarations in the file.
- Every listed line number equals the actual `theorem` keyword line (49/49).
- `build.log`'s index (49 lines) agrees with the file, and so does its `#print axioms` list.
- All 49 axiom lists are `[propext, Classical.choice, Quot.sound]`, confirmed in my fresh run.
- Report values:

| Claim | Check |
|---|---|
| Lean 4.33.0 `d8b18978…` | matches |
| 2,196 lines | matches |
| 49/49 | matches |
| exit 0, 0 errors, 0 warnings | matches |
| 9.8 s | I measured 9.9 s |
| All numeric witness values | matched by exact rational arithmetic (81/125, 6/31, 1/6, 0.1, m=217, 25/81, 0.657, 0.5217031, 15/29, 0.1, 9/20, 1/11, 101/200, 119/240) |

- Section 5 scope disclosures are accurate:
  - additive bias and the 1/2 < p < 3/4 boundary (p−1/2 < 1−p);
  - finite spaces;
  - Cantelli/Chung–Erdős rates versus exponential;
  - AND aggregation;
  - the independent anchor with zero false-alarm penalty.

---

## 5. Findings

### P0 — none.

### P1 — polish recommended (prose and docstrings, not proofs)

**P1-1. Section E witness statements are weaker than their docstrings and the report.** The module header says Section E is "witnesses instantiating every main theorem". Only 15 of 42 non-witness theorems are named in witness proofs. Specifics:
- `witness_D1`: the Lean statement only contains `3/5 − 1/5 = 2/5` for the unblinded case. It states no `< 1/2`, no majority → 0, and does not call `unblinded_framing_collapse`. The "0.24" baseline variance is not stated, and `p(1−p)` is never proved to be the variance of `randBlindDist`'s single-draw indicator. The report row says "unblinded collapses to 0.4 < 0.5 … cuts variance from 0.24 to 0.10 < 0.12". Only 0.10 < 0.12 is in Lean.
- `witness_C1_C2`: the correlated-step claim `15/29 > 1/2` is a bare real-arithmetic inequality, not an instance of `dense_correlated_catch_lower_bound` with a probability space. The docstring and report say FA ≤ 1/20; Lean proves FA ≤ 1/10 (= β_term, via `hdb.2`).
- `witness_D2`: for c=1/12 only the value 119/240 is stated. "Remains collapsed" and the threshold c*=1/11 appear only in prose.
- `witness_A1`: the critical-threshold conjunct is stated at the literal q=1/2, not as `sycAcceptProb (7/10) (1/5)`. The link to γ=1/5 is prose-only.
- `witness_B3`: v₁ = 15/128 and v₂ = 21/100 are hard-coded literals. They are not derived in Lean from `equicorrLaw`.
- Suggested fix: either weaken the "every main theorem" wording, or add the missing conjuncts. My `CO_nv.lean` probes show the missing instantiations are cheap.

**P1-2. Section C "exact two-sided phase boundary" (module header, line ~24) is an overclaim.** The file proves sufficient conditions on each side:
- side 1: dense wins if the catch and FA inequalities hold;
- side 2: independent FA ≥ 1−e^{−hβ} → 1.

It proves no iff and no theorem that the terminal judge wins in any regime. The report body correctly avoids "exact" for C; the header should be reworded.

**P1-3. D3/D4 are parametric by definition, and the repeated-evaluation reading needs a caveat.**
- `crossExamAcc = p − (γ_att−γ_def)/2` and `anchoredDetectProb = c+(1−c)p_cross` are definitions. The factor 1/2 and the independence of the local check are assumptions, not derived from a probability space. The report discloses the anchor-independence assumption but not the 1/2 factor.
- "Repeated independent anchored evaluations amplify to 1" treats each repetition as an independent Bernoulli(q). For a deterministic ground-truth checker, the example the report uses ("formal proof checker, deterministic test"), repeated runs are not independent. c would be a per-instance 0/1 property rather than a per-evaluation probability. The amplification therefore needs the check to be re-randomised per evaluation (e.g. randomised tests).
- Recommend one sentence in §5.

**P1-4. Blinding cancellation holds by construction of the model.** `randBlindDist` assigns +γ₊ to one order and −γ₋ to the other. Cancellation is the algebra ½(p+γ)+½(p−γ), and it applies to order/position-type bias only. It does not cancel candidate-attached framing, which stays on the inferior candidate under either order. `unblinded_framing_collapse` (p−γ) models the worst-case fixed order, i.e. the adversary-controlled favoured position. The pair is consistent, but "blinding" in the docs should say "randomized order/position".

### N — minor notes

- **N1.** The report's "Forbidden-Token Scan: 0 matches for … `axiom` …" is true only after excluding the 49 `#print axioms` lines and the header comment (`grep -c axiom` on the file is non-zero). Suggest wording "outside the `#print axioms` block". My own structural check (§2) supersedes the grep.
- **N2.** The report's line numbers point at the `theorem` keyword line, not the docstring start (consistent with `build.log`). `sycophancy_three_vote_worse_than_single`, `dense_beats_terminal_correlated` and `anchored_cross_exam_recovery_params` have no docstring of their own. The report's "= q + q(1−q)(2q−1)" identity for three-vote is not in the Lean statement (Lean states `q < P`).
- **N3.** `equicorrelated_variance_floor_and_limit` and `bounded_positive_corr_beats_single` are stated on closed-form expressions, not on `P.var` or `P.prob`. The link is by composition with `equicorrelated_variance_eq` and `ensemble_bounded_correlation_escape`.
- **N4.** B-section "beats a single judge (1−p)" compares to the constant 1−p. That is the single-judge failure probability only for Bernoulli(p) judges. The ensemble lemmas hold for general real-valued X_i with mean p.
- **N5.** `equicorrLaw` covers ρ ∈ [0,1] only. There is no explicit joint law for ρ < 0 in the file. The anti-correlated escape theorems use abstract covariance hypotheses, and the strictly-negative case is not witnessed in Section E. My probe confirms it is satisfiable.
- **N6.** The paired-swap docstring (item 1) states the mean for general (γ₊, γ₋). The theorem is the symmetric case γ₊ = γ₋ = γ only. The report row correctly says "under symmetric bias".
- **N7.** `diverse_weaker_beats_correlated_clones` uses `p2 < p1` only to derive `p2 ≤ 1` (the theorem holds without the ordering). `_hα1` and `_hσ` are unused (underscored). Benign.
- **N8.** In `dense_correlated_catch_lower_bound`, ρ is an arbitrary real (not constrained to [0,1] or to the feasible range). This is fine because the bound requires the stated positivity hypothesis. Documentation could note that ρ is a covariance bound, not necessarily a correlation.
- **N9.** A1 and A2 rest on distinct assumptions: A1 assumes conditional iid resampling, and A2 assumes a persistent indistinguishable component. This is a real modelling choice, correctly separated in the file, and worth stating in one sentence in the report.

## 6. Reproduction

```
lake env lean --trust=0 CorrelatedOversight.lean   # exit 0, 49 axiom lines (50 after post-audit revision)
lake env lean --trust=0 AxiomCheck.lean            # standalone axiom audit
```
