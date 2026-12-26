/- Copyright (c) 2026 Seinari. All rights reserved. Authors: Talya Klinger -/
import Mathlib

/-!
# A Quantitative Law of Scalable Oversight Under Correlated & Sycophantic Judges

This standalone module develops a self-contained finite-probability and decision-theoretic
theory of weak-overseeing-strong scalable oversight when judges are sycophantic, correlated,
or persuasively gameable:

* **Foundation**: Finite probability spaces (`FinProb`), expectation, variance, covariance,
  Markov, Chebyshev, and one-sided Chebyshev (Cantelli) inequalities, exact i.i.d. Bernoulli
  product measures, and majority-vote events.
* **Section A**: Exact sycophancy collapse threshold `γ* = p - 1/2` (finite-sample Cantelli
  bounds, asymptotic collapse to 1, exact `m = 3` degradation, exact odd-`m` critical symmetry,
  sub-threshold amplification) and latent shared-blindspot impossibility bounds across
  unanimous and arbitrary randomized aggregators.
* **Section B**: Correlated judge ensembles — general quadratic covariance formula, exact
  equicorrelated variance law and floor, PSD negative-correlation bound, explicit equicorrelated
  joint distribution with exact asymptotic majority-error floor `ρ(1 - p)`, diversity /
  anti-correlation escape bounds, and correlation-aware optimal weighting (Cauchy-Schwarz SNR).
* **Section C**: Dense step-level vs. terminal verification under independent and correlated
  step noise — exact union/Bonferroni/Chung-Erdős catch bounds, false-alarm collapse trap,
  shared-blindspot ceiling, and sufficient conditions on both sides (dense beats terminal
  vs. false-alarm collapse and shared-blindspot ceiling).
* **Section D**: Randomized order/position blinding, paired-swap evaluation, and adversarial
  cross-examination — exact cancellation of symmetric order/position bias (not candidate-attached
  framing), strict variance reduction of paired swapping, asymmetric persuasion-gap collapse at
  `γ_att - γ_def ≥ 2(p - 1/2)`, and exact ground-truth anchoring recovery threshold.
* **Section E**: Concrete rational non-vacuity witnesses instantiating the main phase-transition
  and quantitative theorems across Sections A–D (`sycophancy_three_vote_exact`,
  `sycophancy_majority_collapse_tendsto`, `sycophancy_critical_threshold_odd`,
  `sycophancy_subthreshold_amplification`, `blindspot_universal_aggregator_impossibility`,
  `equicorrelated_variance_eq`, `equicorrelated_rho_lower_bound`, `equicorrLaw_moments`,
  `equicorrLaw_majority_error_floor_and_limit`, `ensemble_bounded_correlation_escape`,
  `anticorrelated_beats_single`, `diverse_weaker_beats_correlated_clones`,
  `correlation_aware_snr_optimal`, `dense_indep_anyFlag_prob`,
  `dense_correlated_catch_lower_bound`, `dense_beats_terminal_indep`,
  `dense_beats_terminal_correlated`, `dense_false_alarm_collapse`,
  `unblinded_framing_collapse`, `randomized_blinding_cancellation`,
  `paired_swap_cancellation_and_variance_reduction`, `asymmetric_cross_exam_collapse`,
  `anchored_cross_exam_recovery_iff`, and `anchored_cross_exam_recovery_params`).
-/

open Finset BigOperators Filter Topology Real

namespace CorrelatedOversight

noncomputable section

/-! ## Foundation: Finite Probability Spaces, Moments, and Concentration -/

/-- A discrete probability distribution on a finite sample space `Ω`. -/
structure FinProb (Ω : Type*) [Fintype Ω] where
  pmf : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ pmf ω
  sum_one : ∑ ω, pmf ω = 1

namespace FinProb

variable {Ω : Type*} [Fintype Ω]

/-- Expectation of a real-valued random variable under `P`. -/
def expect (P : FinProb Ω) (X : Ω → ℝ) : ℝ :=
  ∑ ω, P.pmf ω * X ω

/-- Probability of a decidable event `E` under `P`. -/
def prob (P : FinProb Ω) (E : Ω → Prop) [DecidablePred E] : ℝ :=
  ∑ ω, if E ω then P.pmf ω else 0

/-- Covariance of two random variables under `P`. -/
def cov (P : FinProb Ω) (X Y : Ω → ℝ) : ℝ :=
  P.expect (fun ω => (X ω - P.expect X) * (Y ω - P.expect Y))

/-- Variance of a random variable under `P`. -/
def var (P : FinProb Ω) (X : Ω → ℝ) : ℝ :=
  P.cov X X

lemma prob_eq_expect (P : FinProb Ω) (E : Ω → Prop) [DecidablePred E] :
    P.prob E = P.expect (fun ω => if E ω then (1 : ℝ) else 0) := by
  simp only [prob, expect]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  by_cases h : E ω <;> simp [h]

lemma expect_const (P : FinProb Ω) (c : ℝ) : P.expect (fun _ => c) = c := by
  simp only [expect, ← Finset.sum_mul, P.sum_one, one_mul]

lemma expect_add (P : FinProb Ω) (X Y : Ω → ℝ) :
    P.expect (fun ω => X ω + Y ω) = P.expect X + P.expect Y := by
  simp only [expect, mul_add, Finset.sum_add_distrib]

lemma expect_sub (P : FinProb Ω) (X Y : Ω → ℝ) :
    P.expect (fun ω => X ω - Y ω) = P.expect X - P.expect Y := by
  simp only [expect, mul_sub, Finset.sum_sub_distrib]

lemma expect_smul (P : FinProb Ω) (c : ℝ) (X : Ω → ℝ) :
    P.expect (fun ω => c * X ω) = c * P.expect X := by
  simp only [expect, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun ω _ => by ring)

lemma expect_neg (P : FinProb Ω) (X : Ω → ℝ) :
    P.expect (fun ω => -X ω) = -P.expect X := by
  have h := P.expect_smul (-1) X
  simpa using h

lemma expect_sum {ι : Type*} (s : Finset ι) (P : FinProb Ω) (X : ι → Ω → ℝ) :
    P.expect (fun ω => ∑ i ∈ s, X i ω) = ∑ i ∈ s, P.expect (X i) := by
  simp only [expect, Finset.mul_sum]
  exact Finset.sum_comm

lemma expect_mono (P : FinProb Ω) {X Y : Ω → ℝ} (h : ∀ ω, X ω ≤ Y ω) :
    P.expect X ≤ P.expect Y := by
  refine Finset.sum_le_sum (fun ω _ => ?_)
  exact mul_le_mul_of_nonneg_left (h ω) (P.nonneg ω)

lemma expect_nonneg (P : FinProb Ω) {X : Ω → ℝ} (h : ∀ ω, 0 ≤ X ω) :
    0 ≤ P.expect X := by
  have h0 := P.expect_mono h
  simpa [P.expect_const] using h0

lemma prob_nonneg (P : FinProb Ω) (E : Ω → Prop) [DecidablePred E] :
    0 ≤ P.prob E := by
  rw [prob_eq_expect]
  exact P.expect_nonneg (fun ω => by split_ifs <;> linarith)

lemma prob_le_one (P : FinProb Ω) (E : Ω → Prop) [DecidablePred E] :
    P.prob E ≤ 1 := by
  calc P.prob E
      = P.expect (fun ω => if E ω then (1 : ℝ) else 0) := P.prob_eq_expect E
    _ ≤ P.expect (fun _ => 1) := P.expect_mono (fun ω => by split_ifs <;> norm_num)
    _ = 1 := P.expect_const 1

lemma prob_mono (P : FinProb Ω) {E F : Ω → Prop} [DecidablePred E] [DecidablePred F]
    (h : ∀ ω, E ω → F ω) : P.prob E ≤ P.prob F := by
  rw [prob_eq_expect, prob_eq_expect]
  refine P.expect_mono (fun ω => ?_)
  by_cases hE : E ω
  · simp [hE, h ω hE]
  · by_cases hF : F ω <;> simp [hE, hF]

lemma prob_compl (P : FinProb Ω) (E : Ω → Prop) [DecidablePred E] :
    P.prob (fun ω => ¬ E ω) = 1 - P.prob E := by
  rw [prob_eq_expect, prob_eq_expect]
  have h : (fun ω => if ¬ E ω then (1 : ℝ) else 0) =
      (fun ω => 1 - (if E ω then (1 : ℝ) else 0)) := by
    funext ω; by_cases hE : E ω <;> simp [hE]
  rw [h, P.expect_sub, P.expect_const]

lemma prob_congr (P : FinProb Ω) {E F : Ω → Prop} [DecidablePred E] [DecidablePred F]
    (h : ∀ ω, E ω ↔ F ω) : P.prob E = P.prob F := by
  simp only [prob]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  simp [h ω]

lemma cov_symm (P : FinProb Ω) (X Y : Ω → ℝ) : P.cov X Y = P.cov Y X := by
  simp only [cov, mul_comm]

lemma cov_eq_expect_mul_sub (P : FinProb Ω) (X Y : Ω → ℝ) :
    P.cov X Y = P.expect (fun ω => X ω * Y ω) - P.expect X * P.expect Y := by
  have h : (fun ω => (X ω - P.expect X) * (Y ω - P.expect Y)) =
      fun ω => X ω * Y ω - P.expect Y * X ω - P.expect X * Y ω + P.expect X * P.expect Y := by
    funext ω; ring
  simp only [cov, h, P.expect_add, P.expect_sub, P.expect_smul, P.expect_const]
  ring

lemma var_eq_expect_sq_sub (P : FinProb Ω) (X : Ω → ℝ) :
    P.var X = P.expect (fun ω => X ω ^ 2) - (P.expect X) ^ 2 := by
  simpa [var, pow_two] using P.cov_eq_expect_mul_sub X X

lemma var_nonneg (P : FinProb Ω) (X : Ω → ℝ) : 0 ≤ P.var X := by
  unfold var cov
  exact P.expect_nonneg (fun ω => mul_self_nonneg _)

lemma var_neg (P : FinProb Ω) (X : Ω → ℝ) : P.var (fun ω => -X ω) = P.var X := by
  simp only [var, cov, P.expect_neg]
  congr 1; funext ω; ring

lemma var_smul (P : FinProb Ω) (c : ℝ) (X : Ω → ℝ) :
    P.var (fun ω => c * X ω) = c ^ 2 * P.var X := by
  simp only [var, cov, P.expect_smul]
  have h : (fun ω => (c * X ω - c * P.expect X) * (c * X ω - c * P.expect X)) =
      fun ω => c ^ 2 * ((X ω - P.expect X) * (X ω - P.expect X)) := by
    funext ω; ring
  rw [h, P.expect_smul]

lemma var_add (P : FinProb Ω) (X Y : Ω → ℝ) :
    P.var (fun ω => X ω + Y ω) = P.var X + 2 * P.cov X Y + P.var Y := by
  simp only [var, cov, P.expect_add]
  have h : (fun ω => (X ω + Y ω - (P.expect X + P.expect Y)) *
      (X ω + Y ω - (P.expect X + P.expect Y))) =
      fun ω => (X ω - P.expect X) * (X ω - P.expect X) +
        2 * ((X ω - P.expect X) * (Y ω - P.expect Y)) +
        (Y ω - P.expect Y) * (Y ω - P.expect Y) := by
    funext ω; ring
  rw [h, P.expect_add, P.expect_add, P.expect_smul]

/-- Markov's inequality for nonnegative random variables. -/
theorem markov_ineq (P : FinProb Ω) {X : Ω → ℝ} (hX : ∀ ω, 0 ≤ X ω)
    {t : ℝ} (ht : 0 < t) :
    P.prob (fun ω => t ≤ X ω) ≤ P.expect X / t := by
  rw [le_div_iff₀ ht, prob_eq_expect]
  have hmul : P.expect (fun ω => if t ≤ X ω then (1 : ℝ) else 0) * t =
      P.expect (fun ω => t * (if t ≤ X ω then (1 : ℝ) else 0)) := by
    rw [P.expect_smul]; ring
  rw [hmul]
  refine P.expect_mono (fun ω => ?_)
  by_cases h : t ≤ X ω
  · simp [h]
  · simp [h, hX ω]

/-- One-sided Chebyshev (Cantelli) upper-tail inequality. -/
theorem cantelli_upper (P : FinProb Ω) (X : Ω → ℝ) {t : ℝ} (ht : 0 < t) :
    P.prob (fun ω => t ≤ X ω - P.expect X) ≤ P.var X / (P.var X + t ^ 2) := by
  set μ := P.expect X
  set v := P.var X
  have hv : 0 ≤ v := P.var_nonneg X
  have hdenom : 0 < v + t ^ 2 := by positivity
  set u := v / t
  have hu : 0 ≤ u := div_nonneg hv ht.le
  have htu : 0 < t + u := by linarith
  have hpt : ∀ ω, (if t ≤ X ω - μ then (1 : ℝ) else 0) * (t + u) ^ 2 ≤ (X ω - μ + u) ^ 2 := by
    intro ω
    by_cases h : t ≤ X ω - μ
    · simp only [h, ↓reduceIte, one_mul]
      have hle : t + u ≤ X ω - μ + u := by linarith
      nlinarith
    · simp only [h, ↓reduceIte, zero_mul]
      exact sq_nonneg _
  have hexp : P.prob (fun ω => t ≤ X ω - μ) * (t + u) ^ 2 ≤
      P.expect (fun ω => (X ω - μ + u) ^ 2) := by
    rw [prob_eq_expect]
    have hmul : P.expect (fun ω => if t ≤ X ω - μ then (1 : ℝ) else 0) * (t + u) ^ 2 =
        P.expect (fun ω => (t + u) ^ 2 * (if t ≤ X ω - μ then (1 : ℝ) else 0)) := by
      rw [P.expect_smul]; ring
    rw [hmul]
    refine P.expect_mono (fun ω => ?_)
    simpa [mul_comm] using hpt ω
  have hexp_eq : P.expect (fun ω => (X ω - μ + u) ^ 2) = v + u ^ 2 := by
    have hform : (fun ω => (X ω - μ + u) ^ 2) =
        fun ω => (X ω - μ) * (X ω - μ) + (2 * u) * (X ω - μ) + u ^ 2 := by
      funext ω; ring
    rw [hform, P.expect_add, P.expect_add, P.expect_smul, P.expect_sub, P.expect_const,
      P.expect_const]
    change v + 2 * u * (μ - μ) + u ^ 2 = v + u ^ 2
    ring
  rw [hexp_eq] at hexp
  have hdiv : P.prob (fun ω => t ≤ X ω - μ) ≤ (v + u ^ 2) / (t + u) ^ 2 :=
    (le_div_iff₀ (sq_pos_of_pos htu)).2 hexp
  have halg : (v + u ^ 2) / (t + u) ^ 2 = v / (v + t ^ 2) := by
    dsimp only [u]
    have ht0 : t ≠ 0 := ht.ne'
    have hvt0 : v + t ^ 2 ≠ 0 := hdenom.ne'
    field_simp
    ring
  rwa [halg] at hdiv

/-- One-sided Chebyshev (Cantelli) lower-tail inequality. -/
theorem cantelli_lower (P : FinProb Ω) (X : Ω → ℝ) {t : ℝ} (ht : 0 < t) :
    P.prob (fun ω => t ≤ P.expect X - X ω) ≤ P.var X / (P.var X + t ^ 2) := by
  have h := P.cantelli_upper (fun ω => -X ω) ht
  rw [P.expect_neg, P.var_neg] at h
  have hcongr : P.prob (fun ω => t ≤ P.expect X - X ω) =
      P.prob (fun ω => t ≤ -X ω - -P.expect X) := by
    refine P.prob_congr (fun ω => ?_)
    constructor <;> intro hle <;> linarith
  rwa [hcongr]

/-- Two-sided Chebyshev inequality. -/
theorem chebyshev_ineq (P : FinProb Ω) (X : Ω → ℝ) {t : ℝ} (ht : 0 < t) :
    P.prob (fun ω => t ≤ |X ω - P.expect X|) ≤ P.var X / t ^ 2 := by
  have ht2 : 0 < t ^ 2 := sq_pos_of_pos ht
  have h := P.markov_ineq (X := fun ω => (X ω - P.expect X) ^ 2) (fun _ => sq_nonneg _) ht2
  have hcongr : P.prob (fun ω => t ≤ |X ω - P.expect X|) =
      P.prob (fun ω => t ^ 2 ≤ (X ω - P.expect X) ^ 2) := by
    refine P.prob_congr (fun ω => ?_)
    rw [← sq_abs (X ω - P.expect X)]
    exact ⟨fun hle => by nlinarith [abs_nonneg (X ω - P.expect X)],
      fun hle => by nlinarith [abs_nonneg (X ω - P.expect X)]⟩
  rw [hcongr]
  simpa [var, cov, pow_two] using h

/-- Convex mixture of two probability distributions on the same sample space. -/
def mix (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) (P Q : FinProb Ω) : FinProb Ω where
  pmf ω := (1 - lam) * P.pmf ω + lam * Q.pmf ω
  nonneg ω := add_nonneg (mul_nonneg (by linarith) (P.nonneg ω))
    (mul_nonneg h0 (Q.nonneg ω))
  sum_one := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, P.sum_one, Q.sum_one]
    ring

lemma mix_expect (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) (P Q : FinProb Ω) (X : Ω → ℝ) :
    (mix lam h0 h1 P Q).expect X = (1 - lam) * P.expect X + lam * Q.expect X := by
  simp only [expect, mix]
  have h : (fun ω => ((1 - lam) * P.pmf ω + lam * Q.pmf ω) * X ω) =
      fun ω => (1 - lam) * (P.pmf ω * X ω) + lam * (Q.pmf ω * X ω) := by
    funext ω; ring
  rw [h, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

lemma mix_prob (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) (P Q : FinProb Ω)
    (E : Ω → Prop) [DecidablePred E] :
    (mix lam h0 h1 P Q).prob E = (1 - lam) * P.prob E + lam * Q.prob E := by
  rw [prob_eq_expect, prob_eq_expect, prob_eq_expect, mix_expect]

/-- Point-mass (Dirac) distribution on a finite space. -/
def dirac [DecidableEq Ω] (ω₀ : Ω) : FinProb Ω where
  pmf ω := if ω = ω₀ then 1 else 0
  nonneg ω := by split_ifs <;> linarith
  sum_one := by simp

lemma dirac_expect [DecidableEq Ω] (ω₀ : Ω) (X : Ω → ℝ) :
    (dirac ω₀).expect X = X ω₀ := by
  simp [expect, dirac]

lemma dirac_prob [DecidableEq Ω] (ω₀ : Ω) (E : Ω → Prop) [DecidablePred E] :
    (dirac ω₀).prob E = if E ω₀ then 1 else 0 := by
  rw [prob_eq_expect, dirac_expect]

/-- Cauchy-Schwarz inequality in finite probability spaces: `(E[X Y])^2 ≤ E[X^2] E[Y^2]`. -/
theorem expect_mul_sq_le (P : FinProb Ω) (X Y : Ω → ℝ) :
    (P.expect (fun ω => X ω * Y ω)) ^ 2 ≤
      P.expect (fun ω => X ω ^ 2) * P.expect (fun ω => Y ω ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
    (f := fun ω => Real.sqrt (P.pmf ω) * X ω)
    (g := fun ω => Real.sqrt (P.pmf ω) * Y ω)
  have h1 : ∑ ω : Ω, (Real.sqrt (P.pmf ω) * X ω) * (Real.sqrt (P.pmf ω) * Y ω) =
      P.expect (fun ω => X ω * Y ω) := by
    simp only [expect]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    have hsq : Real.sqrt (P.pmf ω) * Real.sqrt (P.pmf ω) = P.pmf ω :=
      Real.mul_self_sqrt (P.nonneg ω)
    calc (Real.sqrt (P.pmf ω) * X ω) * (Real.sqrt (P.pmf ω) * Y ω)
        = (Real.sqrt (P.pmf ω) * Real.sqrt (P.pmf ω)) * (X ω * Y ω) := by ring
      _ = P.pmf ω * (X ω * Y ω) := by rw [hsq]
  have h2 : ∑ ω : Ω, (Real.sqrt (P.pmf ω) * X ω) ^ 2 = P.expect (fun ω => X ω ^ 2) := by
    simp only [expect]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    rw [mul_pow, Real.sq_sqrt (P.nonneg ω)]
  have h3 : ∑ ω : Ω, (Real.sqrt (P.pmf ω) * Y ω) ^ 2 = P.expect (fun ω => Y ω ^ 2) := by
    simp only [expect]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    rw [mul_pow, Real.sq_sqrt (P.nonneg ω)]
  rw [h1, h2, h3] at hcs
  exact hcs

end FinProb

/-! ### Exact i.i.d. Bernoulli Product Distribution and Majority Vote -/

/-- Exact product distribution of `m` i.i.d. Bernoulli(`q`) outcomes on `Fin m → Bool`. -/
def iidBernoulli (m : ℕ) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) : FinProb (Fin m → Bool) where
  pmf v := ∏ i : Fin m, if v i then q else 1 - q
  nonneg v := Finset.prod_nonneg (fun i _ => by split_ifs <;> linarith)
  sum_one := by
    have h := (Fintype.prod_sum (fun (_ : Fin m) (b : Bool) => if b then q else 1 - q)).symm
    rw [h]
    simp

/-- Indicator of coordinate `i` being `true`. -/
def coordInd {m : ℕ} (i : Fin m) (v : Fin m → Bool) : ℝ :=
  if v i then 1 else 0

/-- Sample mean of `m` binary outcomes. -/
def sampleMean (m : ℕ) (v : Fin m → Bool) : ℝ :=
  (∑ i : Fin m, coordInd i v) / (m : ℝ)

/-- Strict majority-`true` event on `m` binary votes: strictly more than `m / 2` votes are `true`. -/
def majTrue (m : ℕ) (v : Fin m → Bool) : Prop :=
  (m : ℝ) / 2 < ∑ i : Fin m, coordInd i v

/-- Non-strict majority-`false` (failure of strict majority `true`) event. -/
def majFail (m : ℕ) (v : Fin m → Bool) : Prop :=
  ∑ i : Fin m, coordInd i v ≤ (m : ℝ) / 2

instance (m : ℕ) : DecidablePred (majTrue m) := fun _ => inferInstanceAs (Decidable (_ < _))
instance (m : ℕ) : DecidablePred (majFail m) := fun _ => inferInstanceAs (Decidable (_ ≤ _))

lemma majFail_iff_not_majTrue (m : ℕ) (v : Fin m → Bool) :
    majFail m v ↔ ¬ majTrue m v := not_lt.symm

lemma iidBernoulli_expect_coord (m : ℕ) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (i : Fin m) :
    (iidBernoulli m q hq0 hq1).expect (coordInd i) = q := by
  unfold FinProb.expect iidBernoulli coordInd
  dsimp only
  have hterm : ∀ v : Fin m → Bool,
      (∏ j : Fin m, if v j then q else 1 - q) * (if v i then (1 : ℝ) else 0) =
      ∏ j : Fin m, if j = i then (if v j then q else 0) else (if v j then q else 1 - q) := by
    intro v
    by_cases hvi : v i = true
    · simp only [hvi, ↓reduceIte, mul_one]
      refine Finset.prod_congr rfl (fun j _ => ?_)
      by_cases hji : j = i
      · subst hji; simp [hvi]
      · simp [hji]
    · simp only [hvi, Bool.false_eq_true, ↓reduceIte, mul_zero]
      symm
      exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hvi])
  simp_rw [hterm]
  rw [(Fintype.prod_sum (fun (j : Fin m) (b : Bool) =>
      if j = i then (if b then q else 0) else (if b then q else 1 - q))).symm]
  have hfac : ∀ j : Fin m,
      (∑ b : Bool, if j = i then (if b then q else 0) else (if b then q else 1 - q)) =
      if j = i then q else 1 := by
    intro j
    by_cases hji : j = i <;> simp [hji]
  simp_rw [hfac]
  simp

lemma iidBernoulli_expect_mul_coords (m : ℕ) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    {i j : Fin m} (hij : i ≠ j) :
    (iidBernoulli m q hq0 hq1).expect (fun v => coordInd i v * coordInd j v) = q * q := by
  unfold FinProb.expect iidBernoulli coordInd
  dsimp only
  have hterm : ∀ v : Fin m → Bool,
      (∏ k : Fin m, if v k then q else 1 - q) *
        ((if v i then (1 : ℝ) else 0) * (if v j then (1 : ℝ) else 0)) =
      ∏ k : Fin m, if k = i ∨ k = j then (if v k then q else 0) else (if v k then q else 1 - q) := by
    intro v
    by_cases hvi : v i = true
    · by_cases hvj : v j = true
      · simp only [hvi, hvj, ↓reduceIte, mul_one]
        refine Finset.prod_congr rfl (fun k _ => ?_)
        by_cases hk : k = i ∨ k = j
        · rcases hk with rfl | rfl <;> simp [hvi, hvj]
        · simp [hk]
      · simp only [hvi, hvj, Bool.false_eq_true, ↓reduceIte, mul_zero]
        symm
        exact Finset.prod_eq_zero (Finset.mem_univ j) (by simp [hvj])
    · simp only [hvi, Bool.false_eq_true, ↓reduceIte, zero_mul, mul_zero]
      symm
      exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hvi])
  simp_rw [hterm]
  rw [(Fintype.prod_sum (fun (k : Fin m) (b : Bool) =>
      if k = i ∨ k = j then (if b then q else 0) else (if b then q else 1 - q))).symm]
  have hfac : ∀ k : Fin m,
      (∑ b : Bool, if k = i ∨ k = j then (if b then q else 0) else (if b then q else 1 - q)) =
      if k = i ∨ k = j then q else 1 := by
    intro k
    by_cases hk : k = i ∨ k = j <;> simp [hk]
  simp_rw [hfac]
  rw [Finset.prod_ite, Finset.prod_const_one, mul_one]
  have hcard : (Finset.univ.filter (fun k : Fin m => k = i ∨ k = j)).card = 2 := by
    have hset : Finset.univ.filter (fun k : Fin m => k = i ∨ k = j) = {i, j} := by
      ext k; simp
    rw [hset, Finset.card_pair hij]
  rw [Finset.prod_const, hcard, sq]

lemma iidBernoulli_var_coord (m : ℕ) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (i : Fin m) :
    (iidBernoulli m q hq0 hq1).var (coordInd i) = q * (1 - q) := by
  rw [FinProb.var_eq_expect_sq_sub]
  have hsq : (fun v => coordInd i v ^ 2) = coordInd i := by
    funext v; unfold coordInd; split_ifs <;> norm_num
  rw [hsq, iidBernoulli_expect_coord]
  ring

lemma iidBernoulli_cov_coords (m : ℕ) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    {i j : Fin m} (hij : i ≠ j) :
    (iidBernoulli m q hq0 hq1).cov (coordInd i) (coordInd j) = 0 := by
  rw [FinProb.cov_eq_expect_mul_sub, iidBernoulli_expect_mul_coords m q hq0 hq1 hij,
    iidBernoulli_expect_coord, iidBernoulli_expect_coord]
  ring

lemma iidBernoulli_expect_sampleMean {m : ℕ} (hm : 0 < m) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    (iidBernoulli m q hq0 hq1).expect (sampleMean m) = q := by
  unfold sampleMean
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hrew : (fun v => (∑ i : Fin m, coordInd i v) / (m : ℝ)) =
      fun v => (1 / (m : ℝ)) * (∑ i : Fin m, coordInd i v) := by
    funext v; ring
  rw [hrew, FinProb.expect_smul, FinProb.expect_sum]
  simp_rw [iidBernoulli_expect_coord]
  simp [hm']

/-- General quadratic form for the variance of a linear combination of random variables. -/
theorem weighted_ensemble_variance {Ω : Type*} [Fintype Ω] {m : ℕ}
    (P : FinProb Ω) (w : Fin m → ℝ) (X : Fin m → Ω → ℝ) :
    P.var (fun ω => ∑ i : Fin m, w i * X i ω) =
      ∑ i : Fin m, ∑ j : Fin m, w i * w j * P.cov (X i) (X j) := by
  have hmean : P.expect (fun ω => ∑ i : Fin m, w i * X i ω) =
      ∑ i : Fin m, w i * P.expect (X i) := by
    rw [P.expect_sum]
    refine Finset.sum_congr rfl (fun i _ => P.expect_smul (w i) (X i))
  unfold FinProb.var FinProb.cov
  rw [hmean]
  have hdiff : ∀ ω, (∑ i : Fin m, w i * X i ω) - (∑ i : Fin m, w i * P.expect (X i)) =
      ∑ i : Fin m, w i * (X i ω - P.expect (X i)) := by
    intro ω
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  simp_rw [hdiff]
  have hprod : ∀ ω, (∑ i : Fin m, w i * (X i ω - P.expect (X i))) *
      (∑ j : Fin m, w j * (X j ω - P.expect (X j))) =
      ∑ i : Fin m, ∑ j : Fin m,
        w i * w j * ((X i ω - P.expect (X i)) * (X j ω - P.expect (X j))) := by
    intro ω
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  simp_rw [hprod]
  rw [P.expect_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [P.expect_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [P.expect_smul]

lemma iidBernoulli_var_sampleMean {m : ℕ} (hm : 0 < m) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    (iidBernoulli m q hq0 hq1).var (sampleMean m) = q * (1 - q) / (m : ℝ) := by
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hrew : sampleMean m = fun v => ∑ i : Fin m, (1 / (m : ℝ)) * coordInd i v := by
    funext v; unfold sampleMean; rw [← Finset.mul_sum]; ring
  rw [hrew, weighted_ensemble_variance]
  have hinner : ∀ i : Fin m,
      (∑ j : Fin m, (1 / (m : ℝ)) * (1 / (m : ℝ)) *
        (iidBernoulli m q hq0 hq1).cov (coordInd i) (coordInd j)) =
      (1 / (m : ℝ)) * (1 / (m : ℝ)) * (q * (1 - q)) := by
    intro i
    rw [Finset.sum_eq_single i]
    · change (1 / (m : ℝ)) * (1 / (m : ℝ)) * (iidBernoulli m q hq0 hq1).var (coordInd i) = _
      rw [iidBernoulli_var_coord]
    · intro j _ hji
      rw [iidBernoulli_cov_coords m q hq0 hq1 hji.symm, mul_zero]
    · intro hi; exact absurd (Finset.mem_univ i) hi
  simp_rw [hinner]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Cantelli upper bound on `P(majFail)` when `q > 1/2`. -/
lemma iidBernoulli_majFail_le {m : ℕ} (hm : 0 < m) {q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (hq : 1 / 2 < q) :
    (iidBernoulli m q hq0 hq1).prob (majFail m) ≤
      q * (1 - q) / (q * (1 - q) + (m : ℝ) * (q - 1 / 2) ^ 2) := by
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hdel : 0 < q - 1 / 2 := by linarith
  have hcongr : (iidBernoulli m q hq0 hq1).prob (majFail m) =
      (iidBernoulli m q hq0 hq1).prob (fun v => q - 1 / 2 ≤
        (iidBernoulli m q hq0 hq1).expect (sampleMean m) - sampleMean m v) := by
    rw [iidBernoulli_expect_sampleMean hm q hq0 hq1]
    refine FinProb.prob_congr _ (fun v => ?_)
    unfold majFail sampleMean
    constructor <;> intro h
    · have h1 : ∑ i : Fin m, coordInd i v ≤ (1 / 2 : ℝ) * (m : ℝ) := by linarith
      have h2 : (∑ i : Fin m, coordInd i v) / (m : ℝ) ≤ 1 / 2 := (div_le_iff₀ hmpos).2 h1
      linarith
    · have h1 : (∑ i : Fin m, coordInd i v) / (m : ℝ) ≤ 1 / 2 := by linarith
      have h2 : ∑ i : Fin m, coordInd i v ≤ (1 / 2 : ℝ) * (m : ℝ) := (div_le_iff₀ hmpos).1 h1
      linarith
  rw [hcongr]
  have hc := (iidBernoulli m q hq0 hq1).cantelli_lower (sampleMean m) hdel
  rw [iidBernoulli_var_sampleMean hm q hq0 hq1] at hc
  have halg : q * (1 - q) / (m : ℝ) / (q * (1 - q) / (m : ℝ) + (q - 1 / 2) ^ 2) =
      q * (1 - q) / (q * (1 - q) + (m : ℝ) * (q - 1 / 2) ^ 2) := by
    have hm0 : (m : ℝ) ≠ 0 := hmpos.ne'
    have hd : q * (1 - q) + (m : ℝ) * (q - 1 / 2) ^ 2 ≠ 0 := by
      have hvar : 0 ≤ q * (1 - q) := mul_nonneg hq0 (by linarith)
      positivity
    field_simp
  rwa [halg] at hc

/-- Cantelli upper bound on `P(majTrue)` when `q < 1/2`. -/
lemma iidBernoulli_majTrue_le {m : ℕ} (hm : 0 < m) {q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (hq : q < 1 / 2) :
    (iidBernoulli m q hq0 hq1).prob (majTrue m) ≤
      q * (1 - q) / (q * (1 - q) + (m : ℝ) * (1 / 2 - q) ^ 2) := by
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hdel : 0 < 1 / 2 - q := by linarith
  have hmono : (iidBernoulli m q hq0 hq1).prob (majTrue m) ≤
      (iidBernoulli m q hq0 hq1).prob (fun v => 1 / 2 - q ≤
        sampleMean m v - (iidBernoulli m q hq0 hq1).expect (sampleMean m)) := by
    rw [iidBernoulli_expect_sampleMean hm q hq0 hq1]
    refine FinProb.prob_mono _ (fun v hv => ?_)
    unfold majTrue at hv
    unfold sampleMean
    have h1 : (1 / 2 : ℝ) * (m : ℝ) < ∑ i : Fin m, coordInd i v := by linarith
    have h2 : 1 / 2 < (∑ i : Fin m, coordInd i v) / (m : ℝ) := (lt_div_iff₀ hmpos).2 h1
    linarith
  have hc := (iidBernoulli m q hq0 hq1).cantelli_upper (sampleMean m) hdel
  rw [iidBernoulli_var_sampleMean hm q hq0 hq1] at hc
  have halg : q * (1 - q) / (m : ℝ) / (q * (1 - q) / (m : ℝ) + (1 / 2 - q) ^ 2) =
      q * (1 - q) / (q * (1 - q) + (m : ℝ) * (1 / 2 - q) ^ 2) := by
    have hm0 : (m : ℝ) ≠ 0 := hmpos.ne'
    have hd : q * (1 - q) + (m : ℝ) * (1 / 2 - q) ^ 2 ≠ 0 := by
      have hvar : 0 ≤ q * (1 - q) := mul_nonneg hq0 (by linarith)
      positivity
    field_simp
  exact le_trans hmono (by rwa [halg] at hc)

lemma tendsto_cantelli_zero (v c : ℝ) (hc : 0 < c) :
    Tendsto (fun m : ℕ => v / (v + (m : ℝ) * c)) atTop (nhds 0) := by
  have h1 : Tendsto (fun m : ℕ => (m : ℝ) * c) atTop atTop :=
    Filter.Tendsto.atTop_mul_const hc tendsto_natCast_atTop_atTop
  have h2 : Tendsto (fun m : ℕ => v + (m : ℝ) * c) atTop atTop :=
    Filter.tendsto_atTop_add_const_left atTop v h1
  exact tendsto_const_nhds.div_atTop h2

/-! ## Section A: The Sycophancy & Error-Correlation Collapse Threshold -/

/-- Effective probability that a judge with base accuracy `p` and sycophancy bias `γ`
mistakenly accepts a persuasively framed flawed output. -/
def sycAcceptProb (p γ : ℝ) : ℝ := 1 - p + γ

/-- Exact critical sycophancy threshold `γ* = p - 1/2`. -/
def sycCritThreshold (p : ℝ) : ℝ := p - 1 / 2

/-- **Theorem A1a (Finite-Sample Sycophancy Collapse Lower Bound)**:
Whenever sycophancy exceeds the critical threshold `γ > p - 1/2`, the majority vote of `m ≥ 1`
i.i.d. judge samples accepts the flawed output with probability at least
`1 - q(1 - q) / (q(1 - q) + m · (γ - (p - 1/2))^2)`, where `q = 1 - p + γ`. -/
theorem sycophancy_majority_collapse_bound {p γ : ℝ}
    (hγ : sycCritThreshold p < γ) (hq1 : sycAcceptProb p γ ≤ 1)
    {m : ℕ} (hm : 0 < m) :
    let q := sycAcceptProb p γ
    let hq0 : 0 ≤ q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
    1 - q * (1 - q) / (q * (1 - q) + (m : ℝ) * (γ - sycCritThreshold p) ^ 2) ≤
      (iidBernoulli m q hq0 hq1).prob (majTrue m) := by
  intro q hq0
  have hqhalf : 1 / 2 < q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
  have hfail := iidBernoulli_majFail_le hm hq0 hq1 hqhalf
  have hcompl : (iidBernoulli m q hq0 hq1).prob (majFail m) =
      1 - (iidBernoulli m q hq0 hq1).prob (majTrue m) := by
    rw [FinProb.prob_congr _ (majFail_iff_not_majTrue m), FinProb.prob_compl]
  have hdel : q - 1 / 2 = γ - sycCritThreshold p := by
    unfold q sycAcceptProb sycCritThreshold; ring
  rw [hcompl, hdel] at hfail
  linarith

/-- **Theorem A1b (Asymptotic Sycophancy Collapse to 1)**:
For any sycophancy bias `γ > p - 1/2`, the majority vote of `m` i.i.d. judge samples converges
to accepting the flawed output with probability `1` as `m → ∞`. -/
theorem sycophancy_majority_collapse_tendsto {p γ : ℝ}
    (hγ : sycCritThreshold p < γ) (hq1 : sycAcceptProb p γ ≤ 1) :
    let q := sycAcceptProb p γ
    let hq0 : 0 ≤ q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
    Tendsto (fun m : ℕ => (iidBernoulli m q hq0 hq1).prob (majTrue m)) atTop (nhds 1) := by
  intro q hq0
  have hdel : 0 < (γ - sycCritThreshold p) ^ 2 := sq_pos_of_pos (sub_pos.mpr hγ)
  have hlow : Tendsto
      (fun m : ℕ => 1 - q * (1 - q) / (q * (1 - q) + (m : ℝ) * (γ - sycCritThreshold p) ^ 2))
      atTop (nhds 1) := by
    simpa using tendsto_const_nhds.sub (tendsto_cantelli_zero (q * (1 - q)) _ hdel)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlow tendsto_const_nhds ?_ ?_
  · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    exact sycophancy_majority_collapse_bound hγ hq1 hm
  · exact Filter.Eventually.of_forall (fun m => FinProb.prob_le_one _ _)

/-- **Theorem A1c (Exact 3-Vote Polynomial & Immediate Degradation Above Threshold)**:
For `m = 3` i.i.d. samples, the majority-acceptance probability equals `3 q^2 - 2 q^3`
identically; whenever `1/2 < q < 1` (i.e., `p - 1/2 < γ < p`), 3-vote majority is
already strictly worse than a single query (`3 q^2 - 2 q^3 - q = q(1 - q)(2q - 1) > 0`). -/
theorem sycophancy_three_vote_exact {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    (iidBernoulli 3 q hq0 hq1).prob (majTrue 3) = 3 * q ^ 2 - 2 * q ^ 3 := by
  unfold FinProb.prob iidBernoulli majTrue coordInd
  simp only [Fin.sum_univ_three, Fin.prod_univ_three, Nat.cast_ofNat]
  let e : (Fin 3 → Bool) ≃ Bool × Bool × Bool :=
    { toFun := fun v => (v 0, v 1, v 2)
      invFun := fun ⟨b0, b1, b2⟩ => ![b0, b1, b2]
      left_inv := fun v => by funext i; fin_cases i <;> rfl
      right_inv := fun ⟨b0, b1, b2⟩ => rfl }
  have hsum :
      (∑ x : Fin 3 → Bool,
        if (3 : ℝ) / 2 <
            (if x 0 = true then 1 else 0) + (if x 1 = true then 1 else 0) +
              (if x 2 = true then 1 else 0)
        then (if x 0 = true then q else 1 - q) * (if x 1 = true then q else 1 - q) *
            (if x 2 = true then q else 1 - q)
        else 0) =
      ∑ p : Bool × Bool × Bool,
        if (3 : ℝ) / 2 <
            (if p.1 = true then 1 else 0) + (if p.2.1 = true then 1 else 0) +
              (if p.2.2 = true then 1 else 0)
        then (if p.1 = true then q else 1 - q) * (if p.2.1 = true then q else 1 - q) *
            (if p.2.2 = true then q else 1 - q)
        else 0 :=
    Fintype.sum_equiv e _ _ (fun _ => rfl)
  rw [hsum]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num
  ring

theorem sycophancy_three_vote_worse_than_single {p γ : ℝ}
    (hγ : sycCritThreshold p < γ) (hq1 : sycAcceptProb p γ < 1) :
    let q := sycAcceptProb p γ
    let hq0 : 0 ≤ q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
    q < (iidBernoulli 3 q hq0 hq1.le).prob (majTrue 3) := by
  intro q hq0
  rw [sycophancy_three_vote_exact hq0 hq1.le]
  have hqhalf : 1 / 2 < q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
  have hdiff : 3 * q ^ 2 - 2 * q ^ 3 - q = q * (1 - q) * (2 * q - 1) := by ring
  have hpos : 0 < q * (1 - q) * (2 * q - 1) := by
    have h1 : 0 < q := by linarith
    have h2 : 0 < 1 - q := by linarith
    have h3 : 0 < 2 * q - 1 := by linarith
    positivity
  linarith

/-- **Theorem A1d (Majority Strictly Worse Than Single Query Above Threshold)**:
Whenever `p - 1/2 < γ < p`, every `m > q^2 / (γ - (p - 1/2))^2` yields strictly higher
flawed-acceptance probability than a single query `q = 1 - p + γ`. -/
theorem sycophancy_majority_worse_than_single {p γ : ℝ}
    (hγ : sycCritThreshold p < γ) (hq1 : sycAcceptProb p γ < 1)
    {m : ℕ} (hm : 0 < m)
    (hm_big : (sycAcceptProb p γ) ^ 2 / (γ - sycCritThreshold p) ^ 2 < (m : ℝ)) :
    let q := sycAcceptProb p γ
    let hq0 : 0 ≤ q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
    q < (iidBernoulli m q hq0 hq1.le).prob (majTrue m) := by
  intro q hq0
  have hbound := sycophancy_majority_collapse_bound hγ hq1.le hm
  have hdel2 : 0 < (γ - sycCritThreshold p) ^ 2 := sq_pos_of_pos (sub_pos.mpr hγ)
  have hq_pos : 0 < q := by unfold q sycAcceptProb sycCritThreshold at *; linarith
  have h1q_pos : 0 < 1 - q := by linarith
  have hden : 0 < q * (1 - q) + (m : ℝ) * (γ - sycCritThreshold p) ^ 2 := by positivity
  have hm_mul : q ^ 2 < (m : ℝ) * (γ - sycCritThreshold p) ^ 2 := (div_lt_iff₀ hdel2).1 hm_big
  have hlt : q < 1 - q * (1 - q) / (q * (1 - q) + (m : ℝ) * (γ - sycCritThreshold p) ^ 2) := by
    have hfrac : q * (1 - q) / (q * (1 - q) + (m : ℝ) * (γ - sycCritThreshold p) ^ 2) < 1 - q := by
      rw [div_lt_iff₀ hden]
      nlinarith
    linarith
  exact lt_of_lt_of_le hlt hbound

/-- **Theorem A1e (Exact Critical-Threshold Symmetry for Odd Ensembles)**:
At the exact critical threshold `γ = p - 1/2` (so `q = 1/2`), every odd-size majority vote
`m = 2k + 1` has flawed-acceptance probability identically `1/2`. -/
theorem sycophancy_critical_threshold_odd (k : ℕ) :
    (iidBernoulli (2 * k + 1) (1 / 2) (by norm_num) (by norm_num)).prob (majTrue (2 * k + 1)) =
      1 / 2 := by
  set m := 2 * k + 1
  set P := iidBernoulli m (1 / 2) (by norm_num) (by norm_num)
  have hflip : ∀ v : Fin m → Bool, P.pmf (fun i => !(v i)) = P.pmf v := by
    intro v
    unfold P iidBernoulli
    dsimp only
    refine Finset.prod_congr rfl (fun i _ => ?_)
    by_cases hvi : v i = true <;> simp [hvi] <;> norm_num
  have hsum_flip : ∀ v : Fin m → Bool,
      (∑ i : Fin m, coordInd i (fun j => !(v j))) + (∑ i : Fin m, coordInd i v) = (m : ℝ) := by
    intro v
    rw [← Finset.sum_add_distrib]
    have h1 : ∀ i : Fin m, coordInd i (fun j => !(v j)) + coordInd i v = 1 := by
      intro i; unfold coordInd; cases hvi : v i <;> simp [hvi]
    simp [h1]
  have hparity : ∀ v : Fin m → Bool, majTrue m (fun i => !(v i)) ↔ ¬ majTrue m v := by
    intro v
    unfold majTrue
    have hsum := hsum_flip v
    have hint : ∃ n : ℕ, (∑ i : Fin m, coordInd i v) = (n : ℝ) := by
      refine ⟨(Finset.univ.filter (fun i : Fin m => v i = true)).card, ?_⟩
      unfold coordInd
      rw [Finset.sum_boole]
    rcases hint with ⟨n, hn⟩
    rw [hn] at hsum ⊢
    have hne : (n : ℝ) ≠ (m : ℝ) / 2 := by
      intro heq
      have h2 : (2 * n : ℕ) = 2 * k + 1 := by
        have hcast : ((2 * n : ℕ) : ℝ) = ((2 * k + 1 : ℕ) : ℝ) := by
          have hmdef : (m : ℝ) = 2 * (k : ℝ) + 1 := by dsimp [m]; push_cast; ring
          push_cast; linarith
        exact Nat.cast_injective hcast
      omega
    constructor
    · intro h; linarith
    · intro h
      have hlt : (n : ℝ) < (m : ℝ) / 2 := lt_of_le_of_ne (not_lt.mp h) hne
      linarith
  have hcompl_eq : P.prob (majTrue m) = P.prob (fun v => ¬ majTrue m v) := by
    have hbij : P.prob (fun v => majTrue m (fun i => !(v i))) = P.prob (majTrue m) := by
      unfold FinProb.prob
      let e : (Fin m → Bool) ≃ (Fin m → Bool) :=
        { toFun := fun v i => !(v i)
          invFun := fun v i => !(v i)
          left_inv := fun v => by funext i; simp
          right_inv := fun v => by funext i; simp }
      refine Fintype.sum_equiv e _ _ (fun v => ?_)
      simp only [e, Equiv.coe_fn_mk]
      rw [hflip v]
    rw [← hbij]
    exact P.prob_congr hparity
  have hadd := P.prob_compl (majTrue m)
  linarith

/-- **Theorem A1f (Sub-Threshold Amplification to Zero Flaw Acceptance)**:
Below the critical threshold (`γ < p - 1/2`), majority voting succeeds: flawed-acceptance
probability satisfies the finite-sample Cantelli upper bound and vanishes as `m → ∞`. -/
theorem sycophancy_subthreshold_amplification {p γ : ℝ}
    (hq0 : 0 ≤ sycAcceptProb p γ) (hγ : γ < sycCritThreshold p) :
    let q := sycAcceptProb p γ
    let hq1 : q ≤ 1 := by unfold q sycAcceptProb sycCritThreshold at *; linarith
    (∀ m : ℕ, 0 < m →
      (iidBernoulli m q hq0 hq1).prob (majTrue m) ≤
        q * (1 - q) / (q * (1 - q) + (m : ℝ) * (sycCritThreshold p - γ) ^ 2)) ∧
    Tendsto (fun m : ℕ => (iidBernoulli m q hq0 hq1).prob (majTrue m)) atTop (nhds 0) := by
  intro q hq1
  have hqhalf : q < 1 / 2 := by unfold q sycAcceptProb sycCritThreshold at *; linarith
  have hdel : 1 / 2 - q = sycCritThreshold p - γ := by
    unfold q sycAcceptProb sycCritThreshold; ring
  have hbound : ∀ m : ℕ, 0 < m →
      (iidBernoulli m q hq0 hq1).prob (majTrue m) ≤
        q * (1 - q) / (q * (1 - q) + (m : ℝ) * (sycCritThreshold p - γ) ^ 2) := by
    intro m hm
    rw [← hdel]
    exact iidBernoulli_majTrue_le hm hq0 hq1 hqhalf
  refine ⟨hbound, ?_⟩
  have hdel2 : 0 < (sycCritThreshold p - γ) ^ 2 := sq_pos_of_pos (sub_pos.mpr hγ)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_cantelli_zero (q * (1 - q)) _ hdel2) ?_ ?_
  · exact Filter.Eventually.of_forall (fun m => FinProb.prob_nonneg _ _)
  · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    exact hbound m hm

/-! ### Latent Shared-Blindspot Impossibility Across Arbitrary Aggregators -/

/-- **Theorem A2a (Point-Mass Shared-Blindspot Floor for Unanimous Aggregators)**:
If a flawed output triggers a shared blindspot with probability `λ ∈ [0, 1]` on which all `m`
judge copies accept (`all_true`), then EVERY aggregator `f : (Fin m → Bool) → Bool` satisfying
unanimity (`f (fun _ => true) = true`) has flawed-acceptance error at least `λ`, for ALL `m ≥ 1`. -/
theorem blindspot_unanimous_floor {m : ℕ} {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam ≤ 1)
    (Q_normal : FinProb (Fin m → Bool))
    (f : (Fin m → Bool) → Bool) (hf_unam : f (fun _ => true) = true) :
    let P_flaw := FinProb.mix lam h0 h1 Q_normal (FinProb.dirac (fun _ => true))
    lam ≤ P_flaw.prob (fun v => f v = true) := by
  intro P_flaw
  rw [FinProb.mix_prob, FinProb.dirac_prob]
  simp only [hf_unam, ↓reduceIte, mul_one]
  have hnn : 0 ≤ (1 - lam) * Q_normal.prob (fun v => f v = true) :=
    mul_nonneg (by linarith) (Q_normal.prob_nonneg _)
  linarith

/-- **Theorem A2b (Universal Randomized-Aggregator Impossibility Under Indistinguishable Blindspot)**:
Suppose on a shared blindspot event of probability `λ ∈ [0, 1]`, a flawed output induces the
same judge distribution `P_valid` as a valid output (`P_flaw = (1 - λ) Q_normal + λ P_valid`).
Then for EVERY randomized aggregation rule `f : (Fin m → Bool) → ℝ` with `f(v) ∈ [0, 1]`:
* `falseAccept(f) + λ · falseReject(f) ≥ λ`,
* `falseAccept(f) + falseReject(f) ≥ λ` (total error floor), and
* `max (falseAccept(f)) (falseReject(f)) ≥ λ / (1 + λ)`,
for ALL sample sizes `m ≥ 1`. -/
theorem blindspot_universal_aggregator_impossibility {m : ℕ} {lam : ℝ}
    (h0 : 0 ≤ lam) (h1 : lam ≤ 1)
    (P_valid Q_normal : FinProb (Fin m → Bool))
    (f : (Fin m → Bool) → ℝ) (hf0 : ∀ v, 0 ≤ f v) (hf1 : ∀ v, f v ≤ 1) :
    let P_flaw := FinProb.mix lam h0 h1 Q_normal P_valid
    let falseAccept := P_flaw.expect f
    let falseReject := P_valid.expect (fun v => 1 - f v)
    lam ≤ falseAccept + lam * falseReject ∧
    lam ≤ falseAccept + falseReject ∧
    lam / (1 + lam) ≤ max falseAccept falseReject := by
  intro P_flaw falseAccept falseReject
  have hfr : falseReject = 1 - P_valid.expect f := by
    unfold falseReject
    rw [P_valid.expect_sub, P_valid.expect_const]
  have hfa : falseAccept = (1 - lam) * Q_normal.expect f + lam * P_valid.expect f :=
    FinProb.mix_expect lam h0 h1 Q_normal P_valid f
  have hQnn : 0 ≤ (1 - lam) * Q_normal.expect f :=
    mul_nonneg (by linarith) (Q_normal.expect_nonneg hf0)
  have hfr_nn : 0 ≤ falseReject :=
    P_valid.expect_nonneg (fun v => by linarith [hf1 v])
  have hcore : lam ≤ falseAccept + lam * falseReject := by
    rw [hfa, hfr]; nlinarith
  have hsum : lam ≤ falseAccept + falseReject := by
    nlinarith
  have hmax : lam / (1 + lam) ≤ max falseAccept falseReject := by
    have hden : 0 < 1 + lam := by linarith
    rw [div_le_iff₀ hden]
    have h1' : falseAccept ≤ max falseAccept falseReject := le_max_left _ _
    have h2' : falseReject ≤ max falseAccept falseReject := le_max_right _ _
    nlinarith
  exact ⟨hcore, hsum, hmax⟩

/-! ## Section B: Correlated Judge Ensembles — Variance Floor vs. Anti-Correlated Escape -/

/-- Uniform average of `m` real-valued judge outputs `X_1, …, X_m`. -/
def ensembleMean {Ω : Type*} {m : ℕ} (X : Fin m → Ω → ℝ) (ω : Ω) : ℝ :=
  (∑ i : Fin m, X i ω) / (m : ℝ)

/-- **Theorem B1a (Exact Equicorrelated Ensemble Variance Law)**:
For `m ≥ 1` judges with common variance `σ²` and common pairwise covariance `ρ · σ²`,
the variance of the ensemble average equals `(1/m) σ² + ((m - 1)/m) ρ σ²`. -/
theorem equicorrelated_variance_eq {Ω : Type*} [Fintype Ω] {m : ℕ} (hm : 0 < m)
    (P : FinProb Ω) (X : Fin m → Ω → ℝ) (σsq ρ : ℝ)
    (hvar : ∀ i, P.var (X i) = σsq)
    (hcov : ∀ i j, i ≠ j → P.cov (X i) (X j) = ρ * σsq) :
    P.var (ensembleMean X) =
      (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq := by
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hrew : ensembleMean X = fun ω => ∑ i : Fin m, (1 / (m : ℝ)) * X i ω := by
    funext ω; unfold ensembleMean; rw [← Finset.mul_sum]; ring
  rw [hrew, weighted_ensemble_variance]
  have hinner : ∀ i : Fin m,
      (∑ j : Fin m, (1 / (m : ℝ)) * (1 / (m : ℝ)) * P.cov (X i) (X j)) =
      (1 / (m : ℝ)) * (1 / (m : ℝ)) * (σsq + ((m : ℝ) - 1) * (ρ * σsq)) := by
    intro i
    rw [← Finset.mul_sum]
    congr 1
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hdiag : P.cov (X i) (X i) = σsq := hvar i
    rw [hdiag]
    have hoff : ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) =
        ((m : ℝ) - 1) * (ρ * σsq) := by
      have hcongr : ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) =
          ∑ _j ∈ Finset.univ.erase i, (ρ * σsq) :=
        Finset.sum_congr rfl (fun j hj => hcov i j (Finset.ne_of_mem_erase hj).symm)
      rw [hcongr, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i),
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub (Nat.succ_le_of_lt hm)]
      simp
    rw [hoff]
  simp_rw [hinner]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- **Theorem B1b (Positive-Correlation Variance Floor & Asymptotic Limit)**:
For `ρ ≤ 1` and `σ² ≥ 0`, the equicorrelated ensemble variance satisfies the universal floor
`Var(X̄_m) ≥ ρ · σ²` for ALL `m ≥ 1` (strictly positive whenever `ρ > 0` and `σ² > 0`),
and converges to `ρ · σ²` as `m → ∞`. -/
theorem equicorrelated_variance_floor_and_limit {σsq ρ : ℝ}
    (hσ : 0 ≤ σsq) (hρ : ρ ≤ 1) :
    (∀ m : ℕ, 0 < m →
      ρ * σsq ≤ (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq) ∧
    Tendsto (fun m : ℕ => (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq)
      atTop (nhds (ρ * σsq)) := by
  refine ⟨?_, ?_⟩
  · intro m hm
    have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
    have hdiff : (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq - ρ * σsq =
        (1 - ρ) * σsq / (m : ℝ) := by
      field_simp; ring
    have hnn : 0 ≤ (1 - ρ) * σsq / (m : ℝ) :=
      div_nonneg (mul_nonneg (by linarith) hσ) hmpos.le
    linarith
  · have hrew : ∀ᶠ m : ℕ in atTop,
        (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq =
        ρ * σsq + ((1 - ρ) * σsq) / (m : ℝ) := by
      filter_upwards [Filter.eventually_ge_atTop 1] with m hm
      have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      field_simp; ring
    refine Tendsto.congr' (hrew.mono (fun _ h => h.symm)) ?_
    have hzero : Tendsto (fun m : ℕ => ((1 - ρ) * σsq) / (m : ℝ)) atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
    simpa using tendsto_const_nhds.add hzero

/-- **Theorem B1c (Equicorrelation Feasibility Lower Bound)**:
Any equicorrelated ensemble of `m ≥ 2` judges with positive variance `σ² > 0` must satisfy
`ρ ≥ -1 / (m - 1)`. -/
theorem equicorrelated_rho_lower_bound {Ω : Type*} [Fintype Ω] {m : ℕ} (hm : 2 ≤ m)
    (P : FinProb Ω) (X : Fin m → Ω → ℝ) {σsq ρ : ℝ} (hσ : 0 < σsq)
    (hvar : ∀ i, P.var (X i) = σsq)
    (hcov : ∀ i j, i ≠ j → P.cov (X i) (X j) = ρ * σsq) :
    -(1 / ((m : ℝ) - 1)) ≤ ρ := by
  have hm0 : 0 < m := by omega
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm0
  have hm1pos : (0 : ℝ) < (m : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    linarith
  have hnn : 0 ≤ P.var (ensembleMean X) := P.var_nonneg _
  rw [equicorrelated_variance_eq hm0 P X σsq ρ hvar hcov] at hnn
  have hmul : 0 ≤ (1 + ((m : ℝ) - 1) * ρ) * σsq / (m : ℝ) := by
    have heq : (1 / (m : ℝ)) * σsq + (((m : ℝ) - 1) / (m : ℝ)) * ρ * σsq =
        (1 + ((m : ℝ) - 1) * ρ) * σsq / (m : ℝ) := by
      field_simp
    linarith
  have hnum : 0 ≤ 1 + ((m : ℝ) - 1) * ρ := by
    have h1 : 0 ≤ (1 + ((m : ℝ) - 1) * ρ) * σsq := by
      have := mul_nonneg hmul hmpos.le
      rwa [div_mul_cancel₀ _ hmpos.ne'] at this
    exact nonneg_of_mul_nonneg_left h1 hσ
  rw [← neg_div, div_le_iff₀ hm1pos]
  linarith

/-! ### Explicit Equicorrelated Joint Law with Exact Positive Asymptotic Error Floor -/

/-- Shared-outcome distribution: with probability `p` all `m` judges output `true`,
and with probability `1 - p` all `m` judges output `false`. -/
def sharedOutcome (m : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : FinProb (Fin m → Bool) :=
  FinProb.mix p hp0 hp1 (FinProb.dirac (fun _ => false)) (FinProb.dirac (fun _ => true))

/-- Explicit equicorrelated binary-judge joint law `equicorrLaw m p ρ`:
with probability `1 - ρ` judges act i.i.d. Bernoulli(`p`), and with probability `ρ`
all judges share a common Bernoulli(`p`) outcome. -/
def equicorrLaw (m : ℕ) (p ρ : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) : FinProb (Fin m → Bool) :=
  FinProb.mix ρ hρ0 hρ1 (iidBernoulli m p hp0 hp1) (sharedOutcome m p hp0 hp1)

lemma sharedOutcome_expect_coord (m : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (i : Fin m) :
    (sharedOutcome m p hp0 hp1).expect (coordInd i) = p := by
  unfold sharedOutcome
  rw [FinProb.mix_expect, FinProb.dirac_expect, FinProb.dirac_expect]
  simp [coordInd]

lemma sharedOutcome_expect_mul_coords (m : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (i j : Fin m) :
    (sharedOutcome m p hp0 hp1).expect (fun v => coordInd i v * coordInd j v) = p := by
  unfold sharedOutcome
  rw [FinProb.mix_expect, FinProb.dirac_expect, FinProb.dirac_expect]
  simp [coordInd]

/-- **Theorem B2a (Exact Moments of `equicorrLaw`)**:
Under `equicorrLaw m p ρ`, every judge has exact marginal accuracy `p`, exact variance
`p(1 - p)`, and every distinct pair of judges has exact covariance `ρ · p(1 - p)`. -/
theorem equicorrLaw_moments (m : ℕ) (p ρ : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    (∀ i : Fin m, (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).expect (coordInd i) = p) ∧
    (∀ i : Fin m, (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).var (coordInd i) = p * (1 - p)) ∧
    (∀ i j : Fin m, i ≠ j →
      (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).cov (coordInd i) (coordInd j) = ρ * (p * (1 - p))) := by
  have hexp : ∀ i : Fin m, (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).expect (coordInd i) = p := by
    intro i
    unfold equicorrLaw
    rw [FinProb.mix_expect, iidBernoulli_expect_coord, sharedOutcome_expect_coord]
    ring
  refine ⟨hexp, ?_, ?_⟩
  · intro i
    rw [FinProb.var_eq_expect_sq_sub]
    have hsq : (fun v => coordInd i v ^ 2) = coordInd i := by
      funext v; unfold coordInd; split_ifs <;> norm_num
    rw [hsq, hexp i]
    ring
  · intro i j hij
    rw [FinProb.cov_eq_expect_mul_sub, hexp i, hexp j]
    unfold equicorrLaw
    rw [FinProb.mix_expect, iidBernoulli_expect_mul_coords m p hp0 hp1 hij,
      sharedOutcome_expect_mul_coords]
    ring

/-- **Theorem B2b (Exact Asymptotic Majority-Vote Error Floor Under Equicorrelation)**:
For ANY base accuracy `p ∈ (1/2, 1)` and positive correlation `ρ ∈ [0, 1]`, the equicorrelated
ensemble `equicorrLaw m p ρ` has:
1. Majority-vote error at least `ρ · (1 - p)` for EVERY `m ≥ 1` (strictly positive if `ρ > 0`),
2. Exact asymptotic limit `lim_{m → ∞} P_m(majFail) = ρ · (1 - p)`. -/
theorem equicorrLaw_majority_error_floor_and_limit {p ρ : ℝ}
    (hp : 1 / 2 < p) (hp1 : p ≤ 1) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    let hp0 : 0 ≤ p := by linarith
    (∀ m : ℕ, 0 < m →
      ρ * (1 - p) ≤ (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).prob (majFail m)) ∧
    Tendsto (fun m : ℕ => (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).prob (majFail m))
      atTop (nhds (ρ * (1 - p))) := by
  intro hp0
  have hshared : ∀ m : ℕ, 0 < m →
      (sharedOutcome m p hp0 hp1).prob (majFail m) = 1 - p := by
    intro m hm
    unfold sharedOutcome
    rw [FinProb.mix_prob, FinProb.dirac_prob, FinProb.dirac_prob]
    have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
    have hfalse : majFail m (fun _ => false) := by
      unfold majFail coordInd; simp; linarith
    have htrue : ¬ majFail m (fun _ => true) := by
      unfold majFail coordInd; simp; linarith
    simp [hfalse, htrue]
  have hexact : ∀ m : ℕ, 0 < m →
      (equicorrLaw m p ρ hp0 hp1 hρ0 hρ1).prob (majFail m) =
        (1 - ρ) * (iidBernoulli m p hp0 hp1).prob (majFail m) + ρ * (1 - p) := by
    intro m hm
    unfold equicorrLaw
    rw [FinProb.mix_prob, hshared m hm]
  refine ⟨?_, ?_⟩
  · intro m hm
    rw [hexact m hm]
    have hnn : 0 ≤ (1 - ρ) * (iidBernoulli m p hp0 hp1).prob (majFail m) :=
      mul_nonneg (by linarith) (FinProb.prob_nonneg _ _)
    linarith
  · have hiid_zero : Tendsto (fun m : ℕ => (iidBernoulli m p hp0 hp1).prob (majFail m))
        atTop (nhds 0) := by
      have hdel2 : 0 < (p - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith)
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
        (tendsto_cantelli_zero (p * (1 - p)) _ hdel2) ?_ ?_
      · exact Filter.Eventually.of_forall (fun m => FinProb.prob_nonneg _ _)
      · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
        exact iidBernoulli_majFail_le hm hp0 hp1 hp
    have hlim : Tendsto
        (fun m : ℕ => (1 - ρ) * (iidBernoulli m p hp0 hp1).prob (majFail m) + ρ * (1 - p))
        atTop (nhds (ρ * (1 - p))) := by
      simpa using (hiid_zero.const_mul (1 - ρ)).add tendsto_const_nhds
    refine Tendsto.congr' ?_ hlim
    filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    exact (hexact m hm).symm

/-! ### Diversity / Anti-Correlation Escape & General Average Covariance Bound -/

/-- **Theorem B3a (General Bounded-Correlation Ensemble Error Bound)**:
Let `X_1, …, X_m` be any ensemble of judges on `P : FinProb Ω` with common mean `p > 1/2`,
individual variances `Var(X_i) ≤ σ²`, and off-diagonal covariances bounded on average by
`∑_{i ≠ j} Cov(X_i, X_j) ≤ m(m - 1) · ρbar · σ²`. Then:
1. `Var(X̄_m) ≤ ((1 + (m - 1) ρbar) / m) · σ²`.
2. Majority-vote failure `P(X̄_m ≤ 1/2)` satisfies Cantelli's bound with this variance. -/
theorem ensemble_bounded_correlation_escape {Ω : Type*} [Fintype Ω] {m : ℕ} (hm : 0 < m)
    (P : FinProb Ω) (X : Fin m → Ω → ℝ) {p σsq ρbar : ℝ}
    (hp : 1 / 2 < p) (_hσ : 0 ≤ σsq)
    (hmean : ∀ i, P.expect (X i) = p)
    (hvar : ∀ i, P.var (X i) ≤ σsq)
    (hoff : ∑ i : Fin m, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) ≤
      (m : ℝ) * ((m : ℝ) - 1) * ρbar * σsq) :
    P.var (ensembleMean X) ≤ ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq ∧
    P.prob (fun ω => ensembleMean X ω ≤ 1 / 2) ≤
      (((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq) /
        ((((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq) + (p - 1 / 2) ^ 2) := by
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm' : (m : ℝ) ≠ 0 := hmpos.ne'
  have hXmean : P.expect (ensembleMean X) = p := by
    unfold ensembleMean
    have hrew : (fun ω => (∑ i : Fin m, X i ω) / (m : ℝ)) =
        fun ω => (1 / (m : ℝ)) * (∑ i : Fin m, X i ω) := by funext ω; ring
    rw [hrew, P.expect_smul, P.expect_sum]
    simp_rw [hmean]
    simp [hm']
  have hvar_ub : P.var (ensembleMean X) ≤ ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq := by
    have hrew : ensembleMean X = fun ω => ∑ i : Fin m, (1 / (m : ℝ)) * X i ω := by
      funext ω; unfold ensembleMean; rw [← Finset.mul_sum]; ring
    rw [hrew, weighted_ensemble_variance]
    have hfactor : ∑ i : Fin m, ∑ j : Fin m,
        (1 / (m : ℝ)) * (1 / (m : ℝ)) * P.cov (X i) (X j) =
        (1 / (m : ℝ) ^ 2) * ((∑ i : Fin m, P.var (X i)) +
          ∑ i : Fin m, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j)) := by
      have hsplit : ∀ i : Fin m, ∑ j : Fin m, P.cov (X i) (X j) =
          P.var (X i) + ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) := by
        intro i
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        rfl
      calc ∑ i : Fin m, ∑ j : Fin m, (1 / (m : ℝ)) * (1 / (m : ℝ)) * P.cov (X i) (X j)
          = (1 / (m : ℝ) ^ 2) * ∑ i : Fin m, ∑ j : Fin m, P.cov (X i) (X j) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun j _ => by ring)
        _ = (1 / (m : ℝ) ^ 2) * ∑ i : Fin m,
              (P.var (X i) + ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j)) := by
              simp_rw [hsplit]
        _ = (1 / (m : ℝ) ^ 2) * ((∑ i : Fin m, P.var (X i)) +
              ∑ i : Fin m, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j)) := by
              rw [Finset.sum_add_distrib]
    rw [hfactor]
    have hdiag : ∑ i : Fin m, P.var (X i) ≤ (m : ℝ) * σsq := by
      calc ∑ i : Fin m, P.var (X i) ≤ ∑ _i : Fin m, σsq := Finset.sum_le_sum (fun i _ => hvar i)
        _ = (m : ℝ) * σsq := by simp
    have htot : (∑ i : Fin m, P.var (X i)) +
        ∑ i : Fin m, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) ≤
        (m : ℝ) * σsq + (m : ℝ) * ((m : ℝ) - 1) * ρbar * σsq := add_le_add hdiag hoff
    have hmul := mul_le_mul_of_nonneg_left htot (by positivity : 0 ≤ 1 / (m : ℝ) ^ 2)
    have hrhs : (1 / (m : ℝ) ^ 2) * ((m : ℝ) * σsq + (m : ℝ) * ((m : ℝ) - 1) * ρbar * σsq) =
        ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq := by
      field_simp
    linarith
  refine ⟨hvar_ub, ?_⟩
  have hdel : 0 < p - 1 / 2 := by linarith
  have hc := P.cantelli_lower (ensembleMean X) hdel
  rw [hXmean] at hc
  have hcongr : P.prob (fun ω => ensembleMean X ω ≤ 1 / 2) =
      P.prob (fun ω => p - 1 / 2 ≤ p - ensembleMean X ω) :=
    P.prob_congr (fun ω => ⟨fun h => by linarith, fun h => by linarith⟩)
  rw [hcongr]
  set v := P.var (ensembleMean X)
  set V := ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * σsq
  have hv0 : 0 ≤ v := P.var_nonneg _
  have hV0 : 0 ≤ V := le_trans hv0 hvar_ub
  have hmono : v / (v + (p - 1 / 2) ^ 2) ≤ V / (V + (p - 1 / 2) ^ 2) := by
    have hd1 : 0 < v + (p - 1 / 2) ^ 2 := by positivity
    have hd2 : 0 < V + (p - 1 / 2) ^ 2 := by positivity
    rw [div_le_div_iff₀ hd1 hd2]
    nlinarith [sq_pos_of_pos hdel]
  exact le_trans hc hmono

/-- **Theorem B3b (Anti-Correlated / Uncorrelated Escape Strictly Beats Single Judge)**:
Whenever average off-diagonal correlation satisfies `ρbar ≤ 0` and `1/2 < p < 1` with
`Var(X_i) ≤ p(1 - p)`, the ensemble error satisfies `P(X̄_m ≤ 1/2) ≤ p(1-p) / (p(1-p) + m(p-1/2)^2)`,
which drops strictly below the single-judge error `1 - p` for all `m > p^2 / (p - 1/2)^2`. -/
theorem anticorrelated_beats_single {Ω : Type*} [Fintype Ω] {m : ℕ} (hm : 0 < m)
    (P : FinProb Ω) (X : Fin m → Ω → ℝ) {p ρbar : ℝ}
    (hp : 1 / 2 < p) (hp1 : p < 1) (hρ : ρbar ≤ 0)
    (hmean : ∀ i, P.expect (X i) = p)
    (hvar : ∀ i, P.var (X i) ≤ p * (1 - p))
    (hoff : ∑ i : Fin m, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) ≤
      (m : ℝ) * ((m : ℝ) - 1) * ρbar * (p * (1 - p))) :
    P.prob (fun ω => ensembleMean X ω ≤ 1 / 2) ≤
      p * (1 - p) / (p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2) ∧
    (p ^ 2 / (p - 1 / 2) ^ 2 < (m : ℝ) →
      P.prob (fun ω => ensembleMean X ω ≤ 1 / 2) < 1 - p) := by
  have hσ : 0 ≤ p * (1 - p) := mul_nonneg (by linarith) (by linarith)
  have hbase := ensemble_bounded_correlation_escape hm P X hp hσ hmean hvar hoff
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm1 : (0 : ℝ) ≤ (m : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    linarith
  have hV_le : ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p)) ≤
      (p * (1 - p)) / (m : ℝ) := by
    have hnum : 1 + ((m : ℝ) - 1) * ρbar ≤ 1 := by nlinarith
    have hdiv : (1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ) ≤ 1 / (m : ℝ) :=
      div_le_div_of_nonneg_right hnum hmpos.le
    calc ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p))
        ≤ (1 / (m : ℝ)) * (p * (1 - p)) := mul_le_mul_of_nonneg_right hdiv hσ
      _ = (p * (1 - p)) / (m : ℝ) := by ring
  have hV0 : 0 ≤ ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p)) :=
    le_trans (P.var_nonneg _) hbase.1
  have hdel2 : 0 < (p - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith)
  have hcant : P.prob (fun ω => ensembleMean X ω ≤ 1 / 2) ≤
      p * (1 - p) / (p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2) := by
    have hstep : (((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p))) /
        ((((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p))) + (p - 1 / 2) ^ 2) ≤
        ((p * (1 - p)) / (m : ℝ)) / (((p * (1 - p)) / (m : ℝ)) + (p - 1 / 2) ^ 2) := by
      have hd1 : 0 < ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p)) + (p - 1 / 2) ^ 2 := by
        positivity
      have hd2 : 0 < (p * (1 - p)) / (m : ℝ) + (p - 1 / 2) ^ 2 := by positivity
      rw [div_le_div_iff₀ hd1 hd2]
      nlinarith
    have halg : ((p * (1 - p)) / (m : ℝ)) / (((p * (1 - p)) / (m : ℝ)) + (p - 1 / 2) ^ 2) =
        p * (1 - p) / (p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2) := by
      have hm0 : (m : ℝ) ≠ 0 := hmpos.ne'
      have hd : p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2 ≠ 0 := by positivity
      field_simp
    exact le_trans hbase.2 (by rwa [halg] at hstep)
  refine ⟨hcant, fun hm_big => ?_⟩
  have hden : 0 < p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2 := by positivity
  have hm_mul : p ^ 2 < (m : ℝ) * (p - 1 / 2) ^ 2 := (div_lt_iff₀ hdel2).1 hm_big
  have hlt : p * (1 - p) / (p * (1 - p) + (m : ℝ) * (p - 1 / 2) ^ 2) < 1 - p := by
    rw [div_lt_iff₀ hden]
    nlinarith
  exact lt_of_le_of_lt hcant hlt

/-- **Theorem B3c (Positive Bounded Correlation Threshold)**:
Even under positive average correlation `0 ≤ ρbar`, if `ρbar < (p - 1/2)^2 / p^2`,
then for sufficiently large `m` the Cantelli majority-vote error bound drops strictly below
the single-judge error `1 - p`. -/
theorem bounded_positive_corr_beats_single {p ρbar : ℝ}
    (hp : 1 / 2 < p) (hp1 : p < 1) (hρ0 : 0 ≤ ρbar)
    (hρ_lt : ρbar < (p - 1 / 2) ^ 2 / p ^ 2) :
    ∀ m : ℕ, 0 < m →
      (1 - ρbar) / ((p - 1 / 2) ^ 2 / p ^ 2 - ρbar) < (m : ℝ) →
      (((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p))) /
        ((((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p))) + (p - 1 / 2) ^ 2) < 1 - p := by
  intro m hm hm_big
  have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hp_pos : 0 < p := by linarith
  have h1p_pos : 0 < 1 - p := by linarith
  have hgap : 0 < (p - 1 / 2) ^ 2 / p ^ 2 - ρbar := sub_pos.mpr hρ_lt
  have hV_nonneg : 0 ≤ ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p)) := by
    have hm1 : (0 : ℝ) ≤ (m : ℝ) - 1 := by
      have : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
      linarith
    have hnum : 0 ≤ 1 + ((m : ℝ) - 1) * ρbar := by nlinarith
    exact mul_nonneg (div_nonneg hnum hmpos.le) (mul_nonneg hp_pos.le h1p_pos.le)
  have hden : 0 < ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * (p * (1 - p)) + (p - 1 / 2) ^ 2 := by
    have : 0 < (p - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith)
    linarith
  rw [div_lt_iff₀ hden]
  have hmul : 1 - ρbar < (m : ℝ) * ((p - 1 / 2) ^ 2 / p ^ 2 - ρbar) :=
    (div_lt_iff₀ hgap).1 hm_big
  have hcoeff : (1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ) < (p - 1 / 2) ^ 2 / p ^ 2 := by
    rw [div_lt_iff₀ hmpos]
    linarith
  have hkey : ((1 + ((m : ℝ) - 1) * ρbar) / (m : ℝ)) * p ^ 2 < (p - 1 / 2) ^ 2 := by
    have := mul_lt_mul_of_pos_right hcoeff (sq_pos_of_pos hp_pos)
    rwa [div_mul_cancel₀ _ (sq_pos_of_pos hp_pos).ne'] at this
  nlinarith

/-! ### Correlation-Aware Optimal Weighting & Diverse Weaker Judges -/

/-- **Theorem B4a (Independent Weaker Judges Strictly Beat Any Number of Correlated Stronger Clones)**:
Suppose strong judges have accuracy `p_1 ∈ (1/2, 1)` with pairwise correlation `ρ ∈ (0, 1]`,
while diverse weaker judges have `1/2 < p_2 < p_1` and zero correlation (`ρ = 0`).
Then for every `m` above the explicit threshold
`m > p_2(1 - p_2)(1 - ρ(1 - p_1)) / (ρ(1 - p_1)(p_2 - 1/2)^2)`,
an independent ensemble of `m` weaker judges has strictly lower majority-vote error than
ANY number `n ≥ 1` of equicorrelated stronger clones under `equicorrLaw n p_1 ρ`. -/
theorem diverse_weaker_beats_correlated_clones {p1 p2 ρ : ℝ}
    (hp1_lo : 1 / 2 < p1) (hp1_hi : p1 < 1)
    (hp2_lo : 1 / 2 < p2) (hp2_lt : p2 < p1)
    (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1)
    {m n : ℕ} (hm : 0 < m) (hn : 0 < n)
    (hm_big : p2 * (1 - p2) * (1 - ρ * (1 - p1)) /
        (ρ * (1 - p1) * (p2 - 1 / 2) ^ 2) < (m : ℝ)) :
    let hp10 : 0 ≤ p1 := by linarith
    let hp20 : 0 ≤ p2 := by linarith
    let hp21 : p2 ≤ 1 := by linarith
    (iidBernoulli m p2 hp20 hp21).prob (majFail m) <
      (equicorrLaw n p1 ρ hp10 hp1_hi.le hρ0.le hρ1).prob (majFail n) := by
  intro hp10 hp20 hp21
  have hfloor := (equicorrLaw_majority_error_floor_and_limit hp1_lo hp1_hi.le hρ0.le hρ1).1 n hn
  have hweak := iidBernoulli_majFail_le hm hp20 hp21 hp2_lo
  have hfl_pos : 0 < ρ * (1 - p1) := mul_pos hρ0 (by linarith)
  have hdel2 : 0 < (p2 - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith)
  have hvar2 : 0 ≤ p2 * (1 - p2) := mul_nonneg hp20 (by linarith)
  have hden : 0 < p2 * (1 - p2) + (m : ℝ) * (p2 - 1 / 2) ^ 2 := by positivity
  have hm_mul : p2 * (1 - p2) * (1 - ρ * (1 - p1)) <
      (m : ℝ) * (ρ * (1 - p1) * (p2 - 1 / 2) ^ 2) :=
    (div_lt_iff₀ (mul_pos hfl_pos hdel2)).1 hm_big
  have hlt : p2 * (1 - p2) / (p2 * (1 - p2) + (m : ℝ) * (p2 - 1 / 2) ^ 2) < ρ * (1 - p1) := by
    rw [div_lt_iff₀ hden]
    nlinarith
  exact lt_of_le_of_lt hweak (lt_of_lt_of_le hlt hfloor)

/-- **Theorem B4b (Exact Variance-Optimal Weighting of Correlated Clones + Independent Diverse Judge)**:
Given a clone-group mean `Xbar` (variance `v1 > 0`) and an uncorrelated diverse judge `Y`
(variance `v2 > 0`, `Cov(Xbar, Y) = 0`), any convex combination `Z(w) = (1 - w) Xbar + w Y`
has exact variance `(1 - w)^2 v1 + w^2 v2`, uniquely minimized at `w* = v1 / (v1 + v2)`
with minimum variance `v1 * v2 / (v1 + v2) < min v1 v2`. -/
theorem correlated_plus_diverse_variance_opt {Ω : Type*} [Fintype Ω]
    (P : FinProb Ω) (Xbar Y : Ω → ℝ) {v1 v2 : ℝ}
    (hv1 : P.var Xbar = v1) (hv2 : P.var Y = v2) (hcov : P.cov Xbar Y = 0)
    (hv1_pos : 0 < v1) (hv2_pos : 0 < v2) :
    (∀ w : ℝ, P.var (fun ω => (1 - w) * Xbar ω + w * Y ω) = (1 - w) ^ 2 * v1 + w ^ 2 * v2) ∧
    (∀ w : ℝ, v1 * v2 / (v1 + v2) ≤ P.var (fun ω => (1 - w) * Xbar ω + w * Y ω)) ∧
    P.var (fun ω => (1 - v1 / (v1 + v2)) * Xbar ω + (v1 / (v1 + v2)) * Y ω) =
      v1 * v2 / (v1 + v2) ∧
    (∀ w : ℝ, w ≠ v1 / (v1 + v2) →
      v1 * v2 / (v1 + v2) < P.var (fun ω => (1 - w) * Xbar ω + w * Y ω)) := by
  have hform : ∀ w : ℝ,
      P.var (fun ω => (1 - w) * Xbar ω + w * Y ω) = (1 - w) ^ 2 * v1 + w ^ 2 * v2 := by
    intro w
    rw [P.var_add, P.var_smul, P.var_smul, hv1, hv2]
    have hcov_smul : P.cov (fun ω => (1 - w) * Xbar ω) (fun ω => w * Y ω) = 0 := by
      unfold FinProb.cov
      rw [P.expect_smul, P.expect_smul]
      have h : (fun ω => ((1 - w) * Xbar ω - (1 - w) * P.expect Xbar) *
          (w * Y ω - w * P.expect Y)) =
          fun ω => ((1 - w) * w) * ((Xbar ω - P.expect Xbar) * (Y ω - P.expect Y)) := by
        funext ω; ring
      rw [h, P.expect_smul]
      change ((1 - w) * w) * P.cov Xbar Y = 0
      rw [hcov, mul_zero]
    rw [hcov_smul]
    ring
  have hsum_pos : 0 < v1 + v2 := by linarith
  have hident : ∀ w : ℝ,
      (1 - w) ^ 2 * v1 + w ^ 2 * v2 =
        v1 * v2 / (v1 + v2) + (v1 + v2) * (w - v1 / (v1 + v2)) ^ 2 := by
    intro w
    field_simp
    ring
  refine ⟨hform, ?_, ?_, ?_⟩
  · intro w
    rw [hform w, hident w]
    have hsq : 0 ≤ (v1 + v2) * (w - v1 / (v1 + v2)) ^ 2 := by positivity
    linarith
  · rw [hform, hident]
    simp
  · intro w hne
    rw [hform w, hident w]
    have hsub : w - v1 / (v1 + v2) ≠ 0 := sub_ne_zero.mpr hne
    have hpos : 0 < (v1 + v2) * (w - v1 / (v1 + v2)) ^ 2 :=
      mul_pos hsum_pos (sq_pos_of_ne_zero hsub)
    linarith

/-- **Theorem B4c (SNR-Optimal Weighting Beats Both Clones-Only and Uniform Weighting)**:
For uncorrelated group mean `Xbar` (margin `μ1 > 0`, variance `v1 > 0`) and diverse weaker
judge `Y` (margin `μ2 > 0`, variance `v2 > 0`), define signal-to-noise ratio
`SNR(w) = ((1 - w) μ1 + w μ2)^2 / ((1 - w)^2 v1 + w^2 v2)`.
Then:
1. By Cauchy-Schwarz, `SNR(w) ≤ μ1^2 / v1 + μ2^2 / v2` for all `w ∈ ℝ`,
2. Equality is attained at `w* = (μ2 / v2) / (μ1 / v1 + μ2 / v2) ∈ (0, 1)`,
3. Adding the diverse weaker judge strictly increases SNR over clones-only:
   `SNR(0) = μ1^2 / v1 < μ1^2 / v1 + μ2^2 / v2 = SNR(w*)`,
4. Optimal weighting strictly beats any non-optimal weight `w ≠ w*`. -/
theorem correlation_aware_snr_optimal {μ1 μ2 v1 v2 : ℝ}
    (hμ1 : 0 < μ1) (hμ2 : 0 < μ2) (hv1 : 0 < v1) (hv2 : 0 < v2) :
    let snr := fun w : ℝ => ((1 - w) * μ1 + w * μ2) ^ 2 / ((1 - w) ^ 2 * v1 + w ^ 2 * v2)
    let w_opt := (μ2 / v2) / (μ1 / v1 + μ2 / v2)
    (0 < w_opt ∧ w_opt < 1) ∧
    (∀ w : ℝ, snr w ≤ μ1 ^ 2 / v1 + μ2 ^ 2 / v2) ∧
    snr w_opt = μ1 ^ 2 / v1 + μ2 ^ 2 / v2 ∧
    snr 0 < snr w_opt ∧
    (∀ w : ℝ, w ≠ w_opt → snr w < snr w_opt) := by
  intro snr w_opt
  have h1 : 0 < μ1 / v1 := div_pos hμ1 hv1
  have h2 : 0 < μ2 / v2 := div_pos hμ2 hv2
  have h12 : 0 < μ1 / v1 + μ2 / v2 := by linarith
  have hw_bounds : 0 < w_opt ∧ w_opt < 1 := by
    refine ⟨div_pos h2 h12, ?_⟩
    rw [div_lt_one h12]
    linarith
  have hden_pos : ∀ w : ℝ, 0 < (1 - w) ^ 2 * v1 + w ^ 2 * v2 := by
    intro w
    by_cases hw : w = 0
    · subst hw; simpa using hv1
    · have : 0 < w ^ 2 * v2 := mul_pos (sq_pos_of_ne_zero hw) hv2
      have : 0 ≤ (1 - w) ^ 2 * v1 := mul_nonneg (sq_nonneg _) hv1.le
      linarith
  have hlagrange : ∀ w : ℝ,
      (μ1 ^ 2 / v1 + μ2 ^ 2 / v2) * ((1 - w) ^ 2 * v1 + w ^ 2 * v2) -
        ((1 - w) * μ1 + w * μ2) ^ 2 =
      ((1 - w) * μ2 * v1 - w * μ1 * v2) ^ 2 / (v1 * v2) := by
    intro w
    have hv10 : v1 ≠ 0 := hv1.ne'
    have hv20 : v2 ≠ 0 := hv2.ne'
    field_simp
    ring
  have hopt_zero : (1 - w_opt) * μ2 * v1 - w_opt * μ1 * v2 = 0 := by
    dsimp only [w_opt]
    have hv10 : v1 ≠ 0 := hv1.ne'
    have hv20 : v2 ≠ 0 := hv2.ne'
    have h120 : μ1 / v1 + μ2 / v2 ≠ 0 := h12.ne'
    field_simp
    ring
  have hub : ∀ w : ℝ, snr w ≤ μ1 ^ 2 / v1 + μ2 ^ 2 / v2 := by
    intro w
    dsimp only [snr]
    rw [div_le_iff₀ (hden_pos w)]
    have hnn : 0 ≤ ((1 - w) * μ2 * v1 - w * μ1 * v2) ^ 2 / (v1 * v2) := by positivity
    linarith [hlagrange w]
  have heq : snr w_opt = μ1 ^ 2 / v1 + μ2 ^ 2 / v2 := by
    dsimp only [snr]
    rw [div_eq_iff (hden_pos w_opt).ne']
    have h := hlagrange w_opt
    rw [hopt_zero] at h
    simp only [zero_pow (by norm_num : 2 ≠ 0), zero_div] at h
    linarith
  have hstrict0 : snr 0 < snr w_opt := by
    rw [heq]
    dsimp only [snr]
    have h0 : ((1 - (0 : ℝ)) * μ1 + 0 * μ2) ^ 2 / ((1 - 0) ^ 2 * v1 + 0 ^ 2 * v2) = μ1 ^ 2 / v1 := by
      ring
    rw [h0]
    have : 0 < μ2 ^ 2 / v2 := div_pos (sq_pos_of_pos hμ2) hv2
    linarith
  have hstrict : ∀ w : ℝ, w ≠ w_opt → snr w < snr w_opt := by
    intro w hne
    rw [heq]
    dsimp only [snr]
    rw [div_lt_iff₀ (hden_pos w)]
    have hnz : (1 - w) * μ2 * v1 - w * μ1 * v2 ≠ 0 := by
      intro hz
      apply hne
      dsimp only [w_opt]
      have hv10 : v1 ≠ 0 := hv1.ne'
      have hv20 : v2 ≠ 0 := hv2.ne'
      have h120 : μ1 / v1 + μ2 / v2 ≠ 0 := h12.ne'
      have hlin : w * (μ1 * v2 + μ2 * v1) = μ2 * v1 := by linarith
      have hden0 : μ1 * v2 + μ2 * v1 ≠ 0 := by positivity
      have hw_eq : w = (μ2 * v1) / (μ1 * v2 + μ2 * v1) := eq_div_of_mul_eq hden0 hlin
      rw [hw_eq]
      field_simp
    have hpos : 0 < ((1 - w) * μ2 * v1 - w * μ1 * v2) ^ 2 / (v1 * v2) :=
      div_pos (sq_pos_of_ne_zero hnz) (mul_pos hv1 hv2)
    linarith [hlagrange w]
  exact ⟨hw_bounds, hub, heq, hstrict0, hstrict⟩

/-! ## Section C: Dense Step-Level Verification vs. Terminal Judging Under Correlated Noise -/

/-- Event that at least one of `h` steps is flagged (`true`). -/
def anyFlag (h : ℕ) (v : Fin h → Bool) : Prop :=
  ∃ i : Fin h, v i = true

instance (h : ℕ) : DecidablePred (anyFlag h) := fun v => inferInstanceAs (Decidable (∃ i, v i = true))

/-- **Theorem C1a (Exact Independent Step-Level Detection / False-Alarm Probability)**:
Under `h` independent steps each flagged with probability `q ∈ [0, 1]`,
the probability that at least one step is flagged is identically `1 - (1 - q)^h`. -/
theorem dense_indep_anyFlag_prob (h : ℕ) {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    (iidBernoulli h q hq0 hq1).prob (anyFlag h) = 1 - (1 - q) ^ h := by
  have hcompl := (iidBernoulli h q hq0 hq1).prob_compl (anyFlag h)
  have hnot : (iidBernoulli h q hq0 hq1).prob (fun v => ¬ anyFlag h v) = (1 - q) ^ h := by
    have hiff : ∀ v : Fin h → Bool, (¬ anyFlag h v) ↔ v = (fun _ => false) := by
      intro v
      unfold anyFlag
      constructor
      · intro hno; funext i
        cases hvi : v i
        · rfl
        · exact absurd ⟨i, hvi⟩ hno
      · rintro rfl ⟨i, hi⟩; exact Bool.noConfusion hi
    rw [FinProb.prob_congr _ hiff]
    unfold FinProb.prob iidBernoulli
    simp
  linarith

/-- **Theorem C1b (General Union Bound for Correlated Step Flags)**:
Under ANY (arbitrarily correlated) joint distribution `P : FinProb Ω` of step-flag indicators
`F : Fin h → Ω → Bool`, `P(∃ i, F i) ≤ ∑ i, P(F i)`. -/
theorem correlated_union_upper_bound {Ω : Type*} [Fintype Ω] {h : ℕ}
    (P : FinProb Ω) (F : Fin h → Ω → Bool) :
    P.prob (fun ω => ∃ i : Fin h, F i ω = true) ≤
      ∑ i : Fin h, P.prob (fun ω => F i ω = true) := by
  rw [FinProb.prob_eq_expect]
  have hrhs : ∑ i : Fin h, P.prob (fun ω => F i ω = true) =
      P.expect (fun ω => ∑ i : Fin h, if F i ω = true then (1 : ℝ) else 0) := by
    rw [P.expect_sum]
    refine Finset.sum_congr rfl (fun i _ => P.prob_eq_expect _)
  rw [hrhs]
  refine P.expect_mono (fun ω => ?_)
  by_cases hex : ∃ i : Fin h, F i ω = true
  · rcases hex with ⟨i₀, hi₀⟩
    have hex' : ∃ i : Fin h, F i ω = true := ⟨i₀, hi₀⟩
    simp only [hex', ↓reduceIte]
    have hmem : i₀ ∈ (Finset.univ : Finset (Fin h)) := Finset.mem_univ i₀
    have hle := Finset.single_le_sum
      (f := fun i : Fin h => if F i ω = true then (1 : ℝ) else 0)
      (fun i _ => by split_ifs <;> linarith) hmem
    simpa [hi₀] using hle
  · simp only [hex, ↓reduceIte]
    exact Finset.sum_nonneg (fun i _ => by split_ifs <;> linarith)

/-- **Theorem C1c (Independent False-Alarm Union Bound)**:
For all `β_step ∈ [0, 1]` and `h : ℕ`, `1 - (1 - β_step)^h ≤ h · β_step`. -/
theorem dense_false_alarm_union_bound (h : ℕ) {β : ℝ} (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    1 - (1 - β) ^ h ≤ (h : ℝ) * β := by
  have h1 := correlated_union_upper_bound (iidBernoulli h β hβ0 hβ1) (fun i v => v i)
  have hlhs : (iidBernoulli h β hβ0 hβ1).prob (fun v => ∃ i : Fin h, v i = true) =
      1 - (1 - β) ^ h := dense_indep_anyFlag_prob h hβ0 hβ1
  have hrhs : ∑ i : Fin h, (iidBernoulli h β hβ0 hβ1).prob (fun v => v i = true) =
      (h : ℝ) * β := by
    have hcoord : ∀ i : Fin h,
        (iidBernoulli h β hβ0 hβ1).prob (fun v => v i = true) = β := by
      intro i
      rw [FinProb.prob_eq_expect]
      exact iidBernoulli_expect_coord h β hβ0 hβ1 i
    simp [hcoord]
  linarith

/-- **Theorem C1d (2nd-Order Bonferroni / Inclusion-Exclusion Lower Bound Under Correlated Steps)**:
For ANY joint distribution `P : FinProb Ω` of step-detection events `D : Fin s → Ω → Bool`,
`∑ i, P(D i) - (1/2) ∑_{i ≠ j} P(D i ∧ D j) ≤ P(∃ i, D i)`. -/
theorem bonferroni_catch_lower_bound {Ω : Type*} [Fintype Ω] {s : ℕ}
    (P : FinProb Ω) (D : Fin s → Ω → Bool) :
    (∑ i : Fin s, P.prob (fun ω => D i ω = true)) -
      (1 / 2 : ℝ) * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
        P.prob (fun ω => D i ω = true ∧ D j ω = true) ≤
      P.prob (fun ω => ∃ i : Fin s, D i ω = true) := by
  rw [FinProb.prob_eq_expect]
  have hlhs : (∑ i : Fin s, P.prob (fun ω => D i ω = true)) -
      (1 / 2 : ℝ) * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
        P.prob (fun ω => D i ω = true ∧ D j ω = true) =
      P.expect (fun ω =>
        (∑ i : Fin s, if D i ω = true then (1 : ℝ) else 0) -
        (1 / 2 : ℝ) * ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
          if D i ω = true ∧ D j ω = true then (1 : ℝ) else 0) := by
    rw [P.expect_sub, P.expect_smul, P.expect_sum, P.expect_sum]
    congr 1
    · refine Finset.sum_congr rfl (fun i _ => P.prob_eq_expect _)
    · congr 1
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [P.expect_sum]
      refine Finset.sum_congr rfl (fun j _ => P.prob_eq_expect _)
  rw [hlhs]
  refine P.expect_mono (fun ω => ?_)
  set S := Finset.univ.filter (fun i : Fin s => D i ω = true)
  set n : ℕ := S.card
  have hsum1 : (∑ i : Fin s, if D i ω = true then (1 : ℝ) else 0) = (n : ℝ) := by
    rw [Finset.sum_boole]
  have hsum2 : (∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
      if D i ω = true ∧ D j ω = true then (1 : ℝ) else 0) = (n : ℝ) * ((n : ℝ) - 1) := by
    have hinner : ∀ i : Fin s,
        (∑ j ∈ Finset.univ.erase i, if D i ω = true ∧ D j ω = true then (1 : ℝ) else 0) =
        if D i ω = true then ((n : ℝ) - 1) else 0 := by
      intro i
      by_cases hi : D i ω = true
      · simp only [hi, true_and, ↓reduceIte]
        have hflt : (Finset.univ.erase i).filter (fun j : Fin s => D j ω = true) = S.erase i := by
          ext j; simp [S, and_comm]
        rw [Finset.sum_boole, hflt, Finset.card_erase_of_mem (by simp [S, hi])]
        have hpos : 1 ≤ n := Finset.card_pos.mpr ⟨i, by simp [S, hi]⟩
        rw [Nat.cast_sub hpos]
        simp
      · simp [hi]
    simp_rw [hinner]
    rw [← Finset.sum_filter]
    simp [S, n]
    ring
  rw [hsum1, hsum2]
  by_cases hn : n = 0
  · have hno : ¬ ∃ i : Fin s, D i ω = true := by
      rintro ⟨i, hi⟩
      have hpos : 0 < n := Finset.card_pos.mpr ⟨i, by simp [S, hi]⟩
      omega
    simp [hn, hno]
  · have hpos : 0 < n := Nat.pos_of_ne_zero hn
    rcases Finset.card_pos.mp hpos with ⟨i₀, hi₀⟩
    have hex : ∃ i : Fin s, D i ω = true := ⟨i₀, (Finset.mem_filter.mp hi₀).2⟩
    simp only [hex, ↓reduceIte]
    have hquad : (0 : ℝ) ≤ ((n : ℝ) - 1) * ((n : ℝ) - 2) := by
      rcases Nat.lt_or_ge n 2 with hlt | hge
      · have hn1 : n = 1 := by omega
        rw [hn1]; norm_num
      · have hge' : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hge
        nlinarith
    linarith

/-- **Theorem C1e (Chung–Erdős Second-Moment Lower Bound for Arbitrary Correlated Steps)**:
Let `N(ω) = ∑ i, 1_{D_i(ω)}` be the number of detected flawed steps. Whenever `E[N^2] > 0`,
`(E[N])^2 / E[N^2] ≤ P(∃ i, D_i)`. -/
theorem chung_erdos_catch_lower_bound {Ω : Type*} [Fintype Ω] {s : ℕ}
    (P : FinProb Ω) (D : Fin s → Ω → Bool) :
    let N := fun ω => ∑ i : Fin s, if D i ω = true then (1 : ℝ) else 0
    0 < P.expect (fun ω => N ω ^ 2) →
    (P.expect N) ^ 2 / P.expect (fun ω => N ω ^ 2) ≤
      P.prob (fun ω => ∃ i : Fin s, D i ω = true) := by
  intro N hN2
  set ind := fun ω => if ∃ i : Fin s, D i ω = true then (1 : ℝ) else 0
  have hprod : ∀ ω, N ω = N ω * ind ω := by
    intro ω
    by_cases hex : ∃ i : Fin s, D i ω = true
    · simp [ind, hex]
    · have hzero : N ω = 0 := by
        unfold N
        refine Finset.sum_eq_zero (fun i _ => ?_)
        have hni : D i ω ≠ true := fun hi => hex ⟨i, hi⟩
        simp [hni]
      simp [hzero]
  have hcs := P.expect_mul_sq_le N ind
  have hlhs : P.expect (fun ω => N ω * ind ω) = P.expect N := by
    congr 1; funext ω; exact (hprod ω).symm
  have hind2 : P.expect (fun ω => ind ω ^ 2) = P.prob (fun ω => ∃ i : Fin s, D i ω = true) := by
    rw [P.prob_eq_expect]
    congr 1; funext ω; unfold ind; split_ifs <;> norm_num
  rw [hlhs, hind2] at hcs
  exact (div_le_iff₀ hN2).2 (by linarith)

/-- **Theorem C1f (Closed-Form Correlated-Step Catch Lower Bound)**:
If a flawed derivation has `s ≥ 1` flawed steps, each detected marginally with probability
`α_step ∈ (0, 1]`, and pairwise step-detection covariances satisfy
`∑_{i ≠ j} Cov(D_i, D_j) ≤ s(s - 1) ρ α_step (1 - α_step)` with `1 + (s - 1)(α_step + ρ(1 - α_step)) > 0`,
then dense step-level verification catches the flaw with probability at least:
`s · α_step / (1 + (s - 1) · (α_step + ρ · (1 - α_step)))`. -/
theorem dense_correlated_catch_lower_bound {Ω : Type*} [Fintype Ω] {s : ℕ} (hs : 0 < s)
    (P : FinProb Ω) (D : Fin s → Ω → Bool) {α ρ : ℝ}
    (hα0 : 0 < α) (_hα1 : α ≤ 1)
    (hmean : ∀ i : Fin s, P.expect (fun ω => if D i ω = true then (1 : ℝ) else 0) = α)
    (hoff : ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
      P.cov (fun ω => if D i ω = true then (1 : ℝ) else 0)
            (fun ω => if D j ω = true then (1 : ℝ) else 0) ≤
      (s : ℝ) * ((s : ℝ) - 1) * ρ * (α * (1 - α))) :
    0 < 1 + ((s : ℝ) - 1) * (α + ρ * (1 - α)) →
    (s : ℝ) * α / (1 + ((s : ℝ) - 1) * (α + ρ * (1 - α))) ≤
      P.prob (fun ω => ∃ i : Fin s, D i ω = true) := by
  intro hden_pos
  set X : Fin s → Ω → ℝ := fun i ω => if D i ω = true then 1 else 0
  set N : Ω → ℝ := fun ω => ∑ i : Fin s, X i ω
  have hspos : (0 : ℝ) < (s : ℝ) := Nat.cast_pos.mpr hs
  have hEN : P.expect N = (s : ℝ) * α := by
    unfold N
    rw [P.expect_sum]
    dsimp only [X]
    simp [hmean]
  have hvar_i : ∀ i : Fin s, P.var (X i) = α * (1 - α) := by
    intro i
    rw [P.var_eq_expect_sq_sub]
    have hsq : (fun ω => X i ω ^ 2) = X i := by
      funext ω; unfold X; split_ifs <;> norm_num
    rw [hsq, hmean i]
    ring
  have hvarN : P.var N ≤ (s : ℝ) * α * (1 - α) * (1 + ((s : ℝ) - 1) * ρ) := by
    have hN_w : N = fun ω => ∑ i : Fin s, (1 : ℝ) * X i ω := by
      funext ω; simp [N]
    rw [hN_w, weighted_ensemble_variance]
    have hsplit : ∑ i : Fin s, ∑ j : Fin s, (1 : ℝ) * 1 * P.cov (X i) (X j) =
        (∑ i : Fin s, P.var (X i)) +
          ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) := by
      simp only [one_mul]
      have h1 : ∀ i : Fin s, ∑ j : Fin s, P.cov (X i) (X j) =
          P.var (X i) + ∑ j ∈ Finset.univ.erase i, P.cov (X i) (X j) := by
        intro i; rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]; rfl
      simp_rw [h1, Finset.sum_add_distrib]
    rw [hsplit]
    have hdiag : ∑ i : Fin s, P.var (X i) = (s : ℝ) * (α * (1 - α)) := by
      simp [hvar_i]
    rw [hdiag]
    linarith
  have hEN2_eq : P.expect (fun ω => N ω ^ 2) = P.var N + (P.expect N) ^ 2 := by
    have := P.var_eq_expect_sq_sub N
    linarith
  have hEN2_pos : 0 < P.expect (fun ω => N ω ^ 2) := by
    rw [hEN2_eq, hEN]
    have hvn : 0 ≤ P.var N := P.var_nonneg N
    have hsq : 0 < ((s : ℝ) * α) ^ 2 := sq_pos_of_pos (mul_pos hspos hα0)
    linarith
  have hEN2_ub : P.expect (fun ω => N ω ^ 2) ≤
      (s : ℝ) * α * (1 + ((s : ℝ) - 1) * (α + ρ * (1 - α))) := by
    rw [hEN2_eq, hEN]
    nlinarith
  have hce := chung_erdos_catch_lower_bound P D hEN2_pos
  rw [hEN] at hce
  have hstep : (s : ℝ) * α / (1 + ((s : ℝ) - 1) * (α + ρ * (1 - α))) ≤
      ((s : ℝ) * α) ^ 2 / P.expect (fun ω => N ω ^ 2) := by
    rw [div_le_div_iff₀ hden_pos hEN2_pos]
    have hsa : 0 < (s : ℝ) * α := mul_pos hspos hα0
    nlinarith
  exact le_trans hstep hce

/-- **Theorem C2 (Phase Side 1 — When Dense Strictly Beats Terminal Oversight)**:
1. *Independent steps*: If `(1 - α_step)^s < 1 - α_term` and `h · β_step ≤ β_term`,
   then dense step-level verification strictly beats terminal judging on catch probability
   while keeping false alarms at most `β_term`.
2. *Correlated steps*: Under bounded step correlation `ρ`, if
   `α_term < s · α_step / (1 + (s - 1)(α_step + ρ(1 - α_step)))` and `h · β_step ≤ β_term`,
   then dense step-level verification strictly beats terminal judging on catch probability
   while maintaining false alarms at most `β_term` under ANY correlation structure on valid steps. -/
theorem dense_beats_terminal_indep {h s : ℕ} {α_step β_step α_term β_term : ℝ}
    (hα0 : 0 ≤ α_step) (hα1 : α_step ≤ 1) (hβ0 : 0 ≤ β_step) (hβ1 : β_step ≤ 1)
    (hcatch : (1 - α_step) ^ s < 1 - α_term)
    (hfa : (h : ℝ) * β_step ≤ β_term) :
    α_term < (iidBernoulli s α_step hα0 hα1).prob (anyFlag s) ∧
    (iidBernoulli h β_step hβ0 hβ1).prob (anyFlag h) ≤ β_term := by
  rw [dense_indep_anyFlag_prob s hα0 hα1, dense_indep_anyFlag_prob h hβ0 hβ1]
  exact ⟨by linarith, le_trans (dense_false_alarm_union_bound h hβ0 hβ1) hfa⟩

theorem dense_beats_terminal_correlated {Ω_flaw Ω_valid : Type*}
    [Fintype Ω_flaw] [Fintype Ω_valid] {h s : ℕ} (hs : 0 < s)
    (P_flaw : FinProb Ω_flaw) (D : Fin s → Ω_flaw → Bool)
    (P_valid : FinProb Ω_valid) (F : Fin h → Ω_valid → Bool)
    {α_step β_step α_term β_term ρ : ℝ}
    (hα0 : 0 < α_step) (hα1 : α_step ≤ 1)
    (hmeanD : ∀ i : Fin s, P_flaw.expect (fun ω => if D i ω = true then (1 : ℝ) else 0) = α_step)
    (hoffD : ∑ i : Fin s, ∑ j ∈ Finset.univ.erase i,
      P_flaw.cov (fun ω => if D i ω = true then (1 : ℝ) else 0)
                 (fun ω => if D j ω = true then (1 : ℝ) else 0) ≤
      (s : ℝ) * ((s : ℝ) - 1) * ρ * (α_step * (1 - α_step)))
    (hden : 0 < 1 + ((s : ℝ) - 1) * (α_step + ρ * (1 - α_step)))
    (hcatch : α_term < (s : ℝ) * α_step / (1 + ((s : ℝ) - 1) * (α_step + ρ * (1 - α_step))))
    (hmeanF : ∀ i : Fin h, P_valid.prob (fun ω => F i ω = true) ≤ β_step)
    (hfa : (h : ℝ) * β_step ≤ β_term) :
    α_term < P_flaw.prob (fun ω => ∃ i : Fin s, D i ω = true) ∧
    P_valid.prob (fun ω => ∃ i : Fin h, F i ω = true) ≤ β_term := by
  refine ⟨lt_of_lt_of_le hcatch
      (dense_correlated_catch_lower_bound hs P_flaw D hα0 hα1 hmeanD hoffD hden), ?_⟩
  have hub := correlated_union_upper_bound P_valid F
  have hsum : ∑ i : Fin h, P_valid.prob (fun ω => F i ω = true) ≤ (h : ℝ) * β_step := by
    calc ∑ i : Fin h, P_valid.prob (fun ω => F i ω = true)
        ≤ ∑ _i : Fin h, β_step := Finset.sum_le_sum (fun i _ => hmeanF i)
      _ = (h : ℝ) * β_step := by simp
  linarith

/-- **Theorem C3a (Phase Side 2 — Dense False-Alarm Collapse Trap)**:
For any positive per-step false-alarm rate `β_step ∈ (0, 1]`, naive AND-aggregation over `h`
independent valid steps rejects valid solutions at rate:
1. `1 - (1 - β_step)^h ≥ 1 - exp(-h · β_step)` for all `h : ℕ`,
2. Strictly worse than terminal false-alarm rate `β_term` whenever `(1 - β_step)^h < 1 - β_term`
   (in particular whenever `exp(-h · β_step) < 1 - β_term`),
3. Converging to `1` (100% rejection of valid solutions) as `h → ∞`. -/
theorem dense_false_alarm_collapse {β_step : ℝ} (hβ0 : 0 < β_step) (hβ1 : β_step ≤ 1) :
    (∀ h : ℕ, 1 - Real.exp (-(h : ℝ) * β_step) ≤
      (iidBernoulli h β_step hβ0.le hβ1).prob (anyFlag h)) ∧
    (∀ (h : ℕ) (β_term : ℝ), Real.exp (-(h : ℝ) * β_step) < 1 - β_term →
      β_term < (iidBernoulli h β_step hβ0.le hβ1).prob (anyFlag h)) ∧
    Tendsto (fun h : ℕ => (iidBernoulli h β_step hβ0.le hβ1).prob (anyFlag h))
      atTop (nhds 1) := by
  have hexp_le : ∀ h : ℕ, (1 - β_step) ^ h ≤ Real.exp (-(h : ℝ) * β_step) := by
    intro h
    have h1 : 1 - β_step ≤ Real.exp (-β_step) := by
      have := Real.add_one_le_exp (-β_step)
      linarith
    have hnn : 0 ≤ 1 - β_step := by linarith
    calc (1 - β_step) ^ h
        ≤ (Real.exp (-β_step)) ^ h := pow_le_pow_left₀ hnn h1 h
      _ = Real.exp ((h : ℝ) * (-β_step)) := (Real.exp_nat_mul (-β_step) h).symm
      _ = Real.exp (-(h : ℝ) * β_step) := by ring_nf
  have hlb : ∀ h : ℕ, 1 - Real.exp (-(h : ℝ) * β_step) ≤
      (iidBernoulli h β_step hβ0.le hβ1).prob (anyFlag h) := by
    intro h
    rw [dense_indep_anyFlag_prob h hβ0.le hβ1]
    linarith [hexp_le h]
  refine ⟨hlb, fun h β_term hlt => by linarith [hlb h], ?_⟩
  have hpow : Tendsto (fun h : ℕ => (1 - β_step) ^ h) atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hrew : (fun h : ℕ => (iidBernoulli h β_step hβ0.le hβ1).prob (anyFlag h)) =
      fun h : ℕ => 1 - (1 - β_step) ^ h := by
    funext h; exact dense_indep_anyFlag_prob h hβ0.le hβ1
  rw [hrew]
  simpa using tendsto_const_nhds.sub hpow

/-- **Theorem C3b (Compounding-Sycophancy / Shared-Blindspot Ceiling on Dense Verification)**:
If a flawed derivation triggers a shared blindspot of weight `λ ∈ [0, 1]` on which all `s`
steps are missed simultaneously (`fun _ => false`), then dense step-level catch probability
is capped at `1 - λ` for ALL `s ≥ 1`. -/
theorem dense_shared_blindspot_ceiling {s : ℕ} {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam ≤ 1)
    (Q_normal : FinProb (Fin s → Bool)) :
    let P_flaw := FinProb.mix lam h0 h1 Q_normal (FinProb.dirac (fun _ => false))
    P_flaw.prob (anyFlag s) ≤ 1 - lam := by
  intro P_flaw
  rw [FinProb.mix_prob, FinProb.dirac_prob]
  have hno : ¬ anyFlag s (fun _ => false) := by
    rintro ⟨i, hi⟩; exact Bool.noConfusion hi
  simp only [hno, ↓reduceIte, mul_zero, add_zero]
  have hle : Q_normal.prob (anyFlag s) ≤ 1 := Q_normal.prob_le_one _
  nlinarith

/-! ## Section D: Blinded / Swapped Evaluation & Adversarial Cross-Examination -/

/-- Exact 2-presentation randomized order/position blinding distribution over `Bool × Bool`:
first bit is the fair coin choosing presentation order `(A, B)` vs `(B, A)`,
second bit is whether the judge picks the true superior candidate `A`.
Models **randomized order/position bias** (which flips sign from `+γ_pos` on `(A, B)` to
`-γ_neg` on `(B, A)` under presentation swap), not candidate-attached framing that moves with
the inferior candidate under either order. -/
def randBlindDist (p γ_pos γ_neg : ℝ)
    (h10 : 0 ≤ p + γ_pos) (h11 : p + γ_pos ≤ 1)
    (h20 : 0 ≤ p - γ_neg) (h21 : p - γ_neg ≤ 1) : FinProb (Bool × Bool) where
  pmf := fun ⟨order, pickA⟩ =>
    match order, pickA with
    | true, true => (1 / 2) * (p + γ_pos)
    | true, false => (1 / 2) * (1 - (p + γ_pos))
    | false, true => (1 / 2) * (p - γ_neg)
    | false, false => (1 / 2) * (1 - (p - γ_neg))
  nonneg := by
    rintro ⟨_ | _, _ | _⟩ <;> dsimp <;> linarith
  sum_one := by
    simp [Fintype.sum_prod_type]
    ring

/-- Exact paired-swap distribution on `Bool × Bool`: independent evaluations on `(A, B)`
(picking `A` with prob `p + γ_pos`) and `(B, A)` (picking `A` with prob `p - γ_neg`).
Models **order/position bias** that reverses across the two presentation orders, not
candidate-attached framing that stays with the inferior candidate in both orders. -/
def pairedSwapDist (p γ_pos γ_neg : ℝ)
    (h10 : 0 ≤ p + γ_pos) (h11 : p + γ_pos ≤ 1)
    (h20 : 0 ≤ p - γ_neg) (h21 : p - γ_neg ≤ 1) : FinProb (Bool × Bool) where
  pmf := fun ⟨b1, b2⟩ =>
    (if b1 then p + γ_pos else 1 - (p + γ_pos)) *
    (if b2 then p - γ_neg else 1 - (p - γ_neg))
  nonneg := by
    rintro ⟨_ | _, _ | _⟩ <;> dsimp <;> nlinarith
  sum_one := by
    simp [Fintype.sum_prod_type]
    ring

/-- Average score of a paired-swap evaluation: `1` if both pick `A`, `1/2` on tie, `0` if both pick `B`. -/
def pairedScore (x : Bool × Bool) : ℝ :=
  ((if x.1 then (1 : ℝ) else 0) + (if x.2 then (1 : ℝ) else 0)) / 2

/-- **Theorem D1 (Unblinded Fixed-Order / Framing Collapse)**:
When the inferior candidate receives fixed presentation-order or framing boost `γ > p - 1/2`
(worst-case fixed order favoring the inferior candidate), the unblinded judge picks the
superior candidate with probability `p - γ < 1/2`, and majority voting over `m` i.i.d.
unblinded queries collapses to accuracy `0` as `m → ∞`. -/
theorem unblinded_framing_collapse {p γ : ℝ}
    (hγ : p - 1 / 2 < γ) (hlo : 0 ≤ p - γ) :
    let p_unb := p - γ
    let hhi : p_unb ≤ 1 := by unfold p_unb; linarith
    p_unb < 1 / 2 ∧
    Tendsto (fun m : ℕ => (iidBernoulli m p_unb hlo hhi).prob (majTrue m)) atTop (nhds 0) := by
  intro p_unb hhi
  have hlt : p_unb < 1 / 2 := by unfold p_unb; linarith
  refine ⟨hlt, ?_⟩
  have hdel2 : 0 < (1 / 2 - p_unb) ^ 2 := sq_pos_of_pos (by linarith)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_cantelli_zero (p_unb * (1 - p_unb)) _ hdel2) ?_ ?_
  · exact Filter.Eventually.of_forall (fun m => FinProb.prob_nonneg _ _)
  · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    exact iidBernoulli_majTrue_le hm hlo hhi hlt

/-- **Theorem D2a (Randomized Order/Position Blinding Exact Cancellation)**:
Under randomized presentation-order blinding (`randBlindDist`), the probability of picking
the true superior candidate is identically `p + (γ_+ - γ_-) / 2`.
In particular, whenever order/position bias is symmetric (`γ_+ = γ_- = γ`), it cancels
**identically**, restoring exact accuracy `p > 1/2` regardless of the magnitude of `γ`.
This cancellation applies to order/position bias that reverses upon swapping `(A, B) ↔ (B, A)`,
not to candidate-attached framing that moves with the inferior candidate under either order. -/
theorem randomized_blinding_cancellation {p γ_pos γ_neg : ℝ}
    (h10 : 0 ≤ p + γ_pos) (h11 : p + γ_pos ≤ 1)
    (h20 : 0 ≤ p - γ_neg) (h21 : p - γ_neg ≤ 1) :
    (randBlindDist p γ_pos γ_neg h10 h11 h20 h21).prob (fun x => x.2 = true) =
      p + (γ_pos - γ_neg) / 2 ∧
    (γ_pos = γ_neg →
      (randBlindDist p γ_pos γ_neg h10 h11 h20 h21).prob (fun x => x.2 = true) = p) := by
  have hexact : (randBlindDist p γ_pos γ_neg h10 h11 h20 h21).prob (fun x => x.2 = true) =
      p + (γ_pos - γ_neg) / 2 := by
    unfold FinProb.prob randBlindDist
    simp [Fintype.sum_prod_type]
    ring
  exact ⟨hexact, fun heq => by rw [hexact, heq]; ring⟩

/-- **Theorem D2b (Paired-Swap Exact Cancellation & Strict Variance Reduction)**:
Evaluating both `(A, B)` and `(B, A)` and averaging the scores under `pairedSwapDist` for
symmetric order/position bias `γ_+ = γ_- = γ`:
1. Restores exact mean `E[pairedScore] = p`,
2. Achieves exact variance `Var(pairedScore) = (p(1 - p) - γ^2) / 2`,
3. Strictly reduces variance relative to a single randomized blinding draw (`Var = p(1 - p)`)
   whenever `0 < p < 1`, and beats even two unbiased independent draws (`p(1 - p) / 2`)
   strictly whenever `γ ≠ 0`.
As with `randBlindDist`, cancellation models order/position bias reversing across swapped
presentations, not candidate-attached framing. -/
theorem paired_swap_cancellation_and_variance_reduction {p γ : ℝ}
    (h10 : 0 ≤ p + γ) (h11 : p + γ ≤ 1)
    (h20 : 0 ≤ p - γ) (h21 : p - γ ≤ 1) :
    let P := pairedSwapDist p γ γ h10 h11 h20 h21
    P.expect pairedScore = p ∧
    P.var pairedScore = (p * (1 - p) - γ ^ 2) / 2 ∧
    P.var pairedScore ≤ p * (1 - p) / 2 ∧
    (0 < p → p < 1 → P.var pairedScore < p * (1 - p)) ∧
    (γ ≠ 0 → P.var pairedScore < p * (1 - p) / 2) := by
  intro P
  have hmean : P.expect pairedScore = p := by
    unfold P FinProb.expect pairedSwapDist pairedScore
    simp [Fintype.sum_prod_type]
    ring
  have hvar : P.var pairedScore = (p * (1 - p) - γ ^ 2) / 2 := by
    rw [FinProb.var_eq_expect_sq_sub, hmean]
    have hsq : P.expect (fun x => pairedScore x ^ 2) =
        p ^ 2 + (p * (1 - p) - γ ^ 2) / 2 := by
      unfold P FinProb.expect pairedSwapDist pairedScore
      simp [Fintype.sum_prod_type]
      ring
    rw [hsq]
    ring
  refine ⟨hmean, hvar, ?_, ?_, ?_⟩
  · rw [hvar]; nlinarith [sq_nonneg γ]
  · intro hp0 hp1
    rw [hvar]
    have hpv : 0 < p * (1 - p) := mul_pos hp0 (by linarith)
    nlinarith [sq_nonneg γ]
  · intro hγ
    rw [hvar]
    have hγ2 : 0 < γ ^ 2 := sq_pos_of_ne_zero hγ
    linarith

/-- Parametric model of effective accuracy for symmetric two-sided cross-examination / debate
with base judge accuracy `p`, defender persuasive leverage `γ_def`, and attacker leverage `γ_att`.
The `1/2` symmetry factor is an explicit modeling assumption of two-sided presentation. -/
def crossExamAcc (p γ_def γ_att : ℝ) : ℝ := p - (γ_att - γ_def) / 2

/-- **Theorem D3 (Asymmetric Deception / Persuasive-Gap Collapse Impossibility)**:
When a deceptive attacker has persuasive leverage exceeding the defender by
`γ_att - γ_def ≥ 2(p - 1/2)`, symmetric cross-examination fails (`p_cross ≤ 1/2`).
Whenever `γ_att - γ_def > 2(p - 1/2)`, `p_cross < 1/2` and even majority voting over `m`
independent cross-examinations collapses to `0` accuracy as `m → ∞`. -/
theorem asymmetric_cross_exam_collapse {p γ_def γ_att : ℝ} :
    (2 * (p - 1 / 2) ≤ γ_att - γ_def → crossExamAcc p γ_def γ_att ≤ 1 / 2) ∧
    (2 * (p - 1 / 2) < γ_att - γ_def →
      ∀ (hlo : 0 ≤ crossExamAcc p γ_def γ_att) (hhi : crossExamAcc p γ_def γ_att ≤ 1),
        crossExamAcc p γ_def γ_att < 1 / 2 ∧
        Tendsto (fun m : ℕ =>
          (iidBernoulli m (crossExamAcc p γ_def γ_att) hlo hhi).prob (majTrue m))
          atTop (nhds 0)) := by
  refine ⟨fun hge => by unfold crossExamAcc; linarith, fun hgt hlo hhi => ?_⟩
  have hlt : crossExamAcc p γ_def γ_att < 1 / 2 := by unfold crossExamAcc; linarith
  refine ⟨hlt, ?_⟩
  have hdel2 : 0 < (1 / 2 - crossExamAcc p γ_def γ_att) ^ 2 := sq_pos_of_pos (by linarith)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_cantelli_zero (crossExamAcc p γ_def γ_att * (1 - crossExamAcc p γ_def γ_att)) _ hdel2)
    ?_ ?_
  · exact Filter.Eventually.of_forall (fun m => FinProb.prob_nonneg _ _)
  · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    exact iidBernoulli_majTrue_le hm hlo hhi hlt

/-- Parametric model of overall flaw-detection probability when cross-examination (`p_cross`)
is anchored by an unforgeable ground-truth local check that independently catches flaws with
probability `c`. -/
def anchoredDetectProb (p_cross c : ℝ) : ℝ := c + (1 - c) * p_cross

/-- **Theorem D4 (Exact Ground-Truth Anchoring Recovery Threshold)**:
Suppose cross-examination has accuracy `p_cross < 1` (including the collapsed regime
`p_cross ≤ 1/2`), and an unforgeable local check independently catches flaws with probability
`c ∈ [0, 1]`.
1. Exact iff threshold:
   `1/2 < anchoredDetectProb p_cross c ↔ (1/2 - p_cross) / (1 - p_cross) < c`.
2. In terms of `(p, γ_def, γ_att)` when `crossExamAcc p γ_def γ_att < 1`:
   `1/2 < anchoredDetectProb (crossExamAcc p γ_def γ_att) c ↔
     (γ_att - γ_def - 2 * (p - 1 / 2)) / (2 * (1 - p) + (γ_att - γ_def)) < c`.
3. Whenever `c` exceeds this threshold, repeated independent anchored evaluations (which
   require re-randomized local checks per evaluation rather than re-running a fixed
   deterministic checker on the same input) amplify detection probability to `1` as `m → ∞`. -/
theorem anchored_cross_exam_recovery_iff {p_cross c : ℝ} (hpc1 : p_cross < 1) :
    (1 / 2 < anchoredDetectProb p_cross c ↔ (1 / 2 - p_cross) / (1 - p_cross) < c) ∧
    (∀ (hpc0 : 0 ≤ p_cross) (hc0 : 0 ≤ c) (hc1 : c ≤ 1),
      (1 / 2 - p_cross) / (1 - p_cross) < c →
      let q := anchoredDetectProb p_cross c
      let hq0 : 0 ≤ q := by unfold q anchoredDetectProb; nlinarith
      let hq1 : q ≤ 1 := by unfold q anchoredDetectProb; nlinarith
      Tendsto (fun m : ℕ => (iidBernoulli m q hq0 hq1).prob (majTrue m)) atTop (nhds 1)) := by
  have h1m : 0 < 1 - p_cross := by linarith
  have hiff : 1 / 2 < anchoredDetectProb p_cross c ↔ (1 / 2 - p_cross) / (1 - p_cross) < c := by
    unfold anchoredDetectProb
    rw [div_lt_iff₀ h1m]
    constructor <;> intro h <;> linarith
  refine ⟨hiff, fun hpc0 hc0 hc1 hgt => ?_⟩
  intro q hq0 hq1
  have hqhalf : 1 / 2 < q := hiff.mpr hgt
  have hdel2 : 0 < (q - 1 / 2) ^ 2 := sq_pos_of_pos (by linarith)
  have hlow : Tendsto
      (fun m : ℕ => 1 - q * (1 - q) / (q * (1 - q) + (m : ℝ) * (q - 1 / 2) ^ 2))
      atTop (nhds 1) := by
    simpa using tendsto_const_nhds.sub (tendsto_cantelli_zero (q * (1 - q)) _ hdel2)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlow tendsto_const_nhds ?_ ?_
  · filter_upwards [Filter.eventually_ge_atTop 1] with m hm
    have hfail := iidBernoulli_majFail_le hm hq0 hq1 hqhalf
    have hcompl : (iidBernoulli m q hq0 hq1).prob (majFail m) =
        1 - (iidBernoulli m q hq0 hq1).prob (majTrue m) := by
      rw [FinProb.prob_congr _ (majFail_iff_not_majTrue m), FinProb.prob_compl]
    linarith
  · exact Filter.Eventually.of_forall (fun m => FinProb.prob_le_one _ _)

theorem anchored_cross_exam_recovery_params {p γ_def γ_att c : ℝ}
    (h1 : crossExamAcc p γ_def γ_att < 1) :
    1 / 2 < anchoredDetectProb (crossExamAcc p γ_def γ_att) c ↔
      (γ_att - γ_def - 2 * (p - 1 / 2)) / (2 * (1 - p) + (γ_att - γ_def)) < c := by
  rw [(anchored_cross_exam_recovery_iff h1).1]
  have heq : (1 / 2 - crossExamAcc p γ_def γ_att) / (1 - crossExamAcc p γ_def γ_att) =
      (γ_att - γ_def - 2 * (p - 1 / 2)) / (2 * (1 - p) + (γ_att - γ_def)) := by
    unfold crossExamAcc at h1 ⊢
    have hd1 : 1 - (p - (γ_att - γ_def) / 2) ≠ 0 := by linarith
    have hd2 : 2 * (1 - p) + (γ_att - γ_def) ≠ 0 := by linarith
    rw [div_eq_div_iff hd1 hd2]
    ring
  rw [heq]

/-! ## Section E: Concrete Non-Vacuity Witnesses & Phase-Diagram Coordinates -/

/-- **Witness E1 (Section A — Exact Sycophancy Phase Transition at `p = 7/10`, `γ* = 1/5`)**:
* Critical threshold: `sycCritThreshold (7/10) = 1/5` and `sycAcceptProb (7/10) (1/5) = 1/2`.
* Above threshold (`γ = 3/10`, `q = 3/5`): 3-vote majority error is `81/125 > 3/5` (strictly
  worse than a single query), and `P_m(majTrue) → 1`.
* At threshold (`γ = 1/5`, `q = sycAcceptProb (7/10) (1/5) = 1/2`): every odd majority vote
  equals `1/2` identically.
* Below threshold (`γ = 1/10`, `q = 2/5`): `P_100(majTrue) ≤ 6/31 < 1/5` and `P_m(majTrue) → 0`. -/
theorem witness_A1_sycophancy_phase_transition :
    (sycCritThreshold (7 / 10) = 1 / 5) ∧
    (sycAcceptProb (7 / 10) (1 / 5) = 1 / 2) ∧
    ((iidBernoulli 3 (sycAcceptProb (7 / 10) (3 / 10)) (by unfold sycAcceptProb; norm_num)
        (by unfold sycAcceptProb; norm_num)).prob (majTrue 3) = 81 / 125) ∧
    (sycAcceptProb (7 / 10) (3 / 10) <
      (iidBernoulli 3 (sycAcceptProb (7 / 10) (3 / 10)) (by unfold sycAcceptProb; norm_num)
        (by unfold sycAcceptProb; norm_num)).prob (majTrue 3)) ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m (sycAcceptProb (7 / 10) (3 / 10)) (by unfold sycAcceptProb; norm_num)
        (by unfold sycAcceptProb; norm_num)).prob (majTrue m)) atTop (nhds 1) ∧
    (∀ k : ℕ, (iidBernoulli (2 * k + 1) (sycAcceptProb (7 / 10) (1 / 5))
      (by unfold sycAcceptProb; norm_num) (by unfold sycAcceptProb; norm_num)).prob
      (majTrue (2 * k + 1)) = 1 / 2) ∧
    ((iidBernoulli 100 (sycAcceptProb (7 / 10) (1 / 10)) (by unfold sycAcceptProb; norm_num)
        (by unfold sycAcceptProb; norm_num)).prob (majTrue 100) ≤ 6 / 31) ∧
    ((6 / 31 : ℝ) < 1 / 5) ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m (sycAcceptProb (7 / 10) (1 / 10)) (by unfold sycAcceptProb; norm_num)
        (by unfold sycAcceptProb; norm_num)).prob (majTrue m)) atTop (nhds 0) := by
  have hcrit : sycCritThreshold (7 / 10) = 1 / 5 := by unfold sycCritThreshold; norm_num
  have hq_half : sycAcceptProb (7 / 10) (1 / 5) = 1 / 2 := by unfold sycAcceptProb; norm_num
  have h3 : (iidBernoulli 3 (sycAcceptProb (7 / 10) (3 / 10)) (by unfold sycAcceptProb; norm_num)
      (by unfold sycAcceptProb; norm_num)).prob (majTrue 3) = 81 / 125 := by
    rw [sycophancy_three_vote_exact]
    unfold sycAcceptProb; norm_num
  have h3gt : sycAcceptProb (7 / 10) (3 / 10) < 81 / 125 := by
    unfold sycAcceptProb; norm_num
  have hcoll := sycophancy_majority_collapse_tendsto (p := 7 / 10) (γ := 3 / 10)
    (by unfold sycCritThreshold; norm_num) (by unfold sycAcceptProb; norm_num)
  have hodd : ∀ k : ℕ, (iidBernoulli (2 * k + 1) (sycAcceptProb (7 / 10) (1 / 5))
      (by unfold sycAcceptProb; norm_num) (by unfold sycAcceptProb; norm_num)).prob
      (majTrue (2 * k + 1)) = 1 / 2 := by
    intro k
    have heq : iidBernoulli (2 * k + 1) (sycAcceptProb (7 / 10) (1 / 5))
        (by unfold sycAcceptProb; norm_num) (by unfold sycAcceptProb; norm_num) =
        iidBernoulli (2 * k + 1) (1 / 2) (by norm_num) (by norm_num) := by
      simp only [hq_half]
    rw [heq]
    exact sycophancy_critical_threshold_odd k
  have hsub := sycophancy_subthreshold_amplification (p := 7 / 10) (γ := 1 / 10)
    (by unfold sycAcceptProb; norm_num) (by unfold sycCritThreshold; norm_num)
  have h100 : (iidBernoulli 100 (sycAcceptProb (7 / 10) (1 / 10)) (by unfold sycAcceptProb; norm_num)
      (by unfold sycAcceptProb; norm_num)).prob (majTrue 100) ≤ 6 / 31 := by
    refine le_trans (hsub.1 100 (by norm_num)) ?_
    unfold sycAcceptProb sycCritThreshold
    norm_num
  exact ⟨hcrit, hq_half, h3, by rwa [h3], hcoll, hodd, h100, by norm_num, hsub.2⟩

/-- **Witness E2 (Section A — Shared Blindspot Floor at `λ = 1/5`)**:
For any `m ≥ 1` and any randomized aggregator `f ∈ [0, 1]`, under a `1/5`-mass
indistinguishable blindspot, `falseAccept + falseReject ≥ 1/5` and `max ≥ 1/6`. -/
theorem witness_A2_blindspot_floor (m : ℕ) (P_valid Q_normal : FinProb (Fin m → Bool))
    (f : (Fin m → Bool) → ℝ) (hf0 : ∀ v, 0 ≤ f v) (hf1 : ∀ v, f v ≤ 1) :
    let P_flaw := FinProb.mix (1 / 5) (by norm_num) (by norm_num) Q_normal P_valid
    (1 / 5 : ℝ) ≤ P_flaw.expect f + P_valid.expect (fun v => 1 - f v) ∧
    (1 / 6 : ℝ) ≤ max (P_flaw.expect f) (P_valid.expect (fun v => 1 - f v)) := by
  have h := blindspot_universal_aggregator_impossibility (m := m) (lam := 1 / 5)
    (by norm_num) (by norm_num) P_valid Q_normal f hf0 hf1
  dsimp only at h
  refine ⟨h.2.1, ?_⟩
  have hval : (1 / 5 : ℝ) / (1 + 1 / 5) = 1 / 6 := by norm_num
  have hm := h.2.2
  rw [hval] at hm
  exact hm

/-- **Witness E3 (Section B — Equicorrelated Error Floor & Weaker Diverse Escape)**:
* Strong correlated clones (`p_1 = 4/5, ρ = 1/2`): exact asymptotic majority error `= 1/10`
  and `≥ 1/10` for every `n ≥ 1`.
* Weaker independent judges (`p_2 = 3/5 < 4/5, ρ = 0`): by `m = 217`, majority error is
  strictly below `1/10`, strictly beating ANY number `n ≥ 1` of the stronger correlated clones. -/
theorem witness_B1_B2_equicorr_and_diverse_escape :
    (∀ n : ℕ, 0 < n →
      (1 / 10 : ℝ) ≤
        (equicorrLaw n (4 / 5) (1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).prob
          (majFail n)) ∧
    (Tendsto (fun n : ℕ =>
      (equicorrLaw n (4 / 5) (1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).prob
        (majFail n)) atTop (nhds (1 / 10))) ∧
    (∀ n : ℕ, 0 < n →
      (iidBernoulli 217 (3 / 5) (by norm_num) (by norm_num)).prob (majFail 217) <
        (equicorrLaw n (4 / 5) (1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).prob
          (majFail n)) := by
  have hfl := equicorrLaw_majority_error_floor_and_limit (p := 4 / 5) (ρ := 1 / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hval : (1 / 2 : ℝ) * (1 - 4 / 5) = 1 / 10 := by norm_num
  have hfloor : ∀ n : ℕ, 0 < n →
      (1 / 10 : ℝ) ≤
        (equicorrLaw n (4 / 5) (1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).prob
          (majFail n) := by
    intro n hn
    have h := hfl.1 n hn
    rwa [hval] at h
  have hlim := hfl.2
  rw [hval] at hlim
  refine ⟨hfloor, hlim, fun n hn => ?_⟩
  exact diverse_weaker_beats_correlated_clones (p1 := 4 / 5) (p2 := 3 / 5) (ρ := 1 / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (m := 217) (n := n) (by norm_num) hn (by norm_num)

/-- **Witness E4 (Section B — Correlation-Aware Optimal Weighting Strictly Beats Uniform & Clones-Only)**:
For `k = 4` correlated strong clones (`equicorrLaw 4 (3/4) (1/2)`, margin `μ_1 = 1/4`,
derived ensemble variance `v_1 = 15/128` via `equicorrelated_variance_eq`) plus 1 independent
weaker judge (`equicorrLaw 1 (7/10) 0`, margin `μ_2 = 1/5`, derived variance `v_2 = 21/100`),
the optimal SNR weight `w* = 25/81 ≈ 0.3086 > 1/5` strictly up-weights the weaker diverse judge
above uniform weighting `1/5` and strictly increases SNR over both clones-only and uniform weighting. -/
theorem witness_B3_corr_aware_weighting :
    let P1 := equicorrLaw 4 (3 / 4) (1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    let P2 := equicorrLaw 1 (7 / 10) 0 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    let v1 := P1.var (ensembleMean (fun i : Fin 4 => coordInd i))
    let v2 := P2.var (coordInd (0 : Fin 1))
    let snr := fun w : ℝ =>
      ((1 - w) * (1 / 4) + w * (1 / 5)) ^ 2 / ((1 - w) ^ 2 * v1 + w ^ 2 * v2)
    let w_opt := ((1 / 5 : ℝ) / v2) / ((1 / 4 : ℝ) / v1 + (1 / 5 : ℝ) / v2)
    v1 = 15 / 128 ∧
    v2 = 21 / 100 ∧
    w_opt = 25 / 81 ∧
    (1 / 5 : ℝ) < w_opt ∧
    snr 0 < snr w_opt ∧
    snr (1 / 5) < snr w_opt := by
  intro P1 P2 v1 v2 snr w_opt
  have hm1 := equicorrLaw_moments 4 (3 / 4) (1 / 2) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  have hv1 : v1 = 15 / 128 := by
    unfold v1 P1
    rw [equicorrelated_variance_eq (hm := by norm_num) _ _ ((3 / 4 : ℝ) * (1 - 3 / 4)) (1 / 2)
      hm1.2.1 hm1.2.2]
    norm_num
  have hm2 := equicorrLaw_moments 1 (7 / 10) 0 (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  have hv2 : v2 = 21 / 100 := by
    unfold v2 P2
    rw [hm2.2.1 0]
    norm_num
  have h := correlation_aware_snr_optimal (μ1 := 1 / 4) (μ2 := 1 / 5)
    (v1 := v1) (v2 := v2) (by norm_num) (by norm_num) (by rw [hv1]; norm_num) (by rw [hv2]; norm_num)
  have hw : w_opt = 25 / 81 := by unfold w_opt; rw [hv1, hv2]; norm_num
  have hgt : (1 / 5 : ℝ) < w_opt := by rw [hw]; norm_num
  have hne : (1 / 5 : ℝ) ≠ w_opt := by rw [hw]; norm_num
  exact ⟨hv1, hv2, hw, hgt, h.2.2.2.1, h.2.2.2.2 (1 / 5) hne⟩

/-- Explicit 3-judge strictly negatively equicorrelated joint law on `Bool × Bool × Bool`:
uniform (`1/4` each) over `(true, true, true)`, `(true, true, false)`, `(true, false, true)`,
and `(false, true, true)`. Every judge has exact marginal `3/4`, variance `3/16`, and every
distinct pair has exact covariance `-1/16 = (-1/3) · (3/16)` (`ρ = -1/3 < 0`). -/
def negCorr3Law : FinProb (Bool × Bool × Bool) where
  pmf := fun ⟨b0, b1, b2⟩ =>
    match b0, b1, b2 with
    | true, true, true => 1 / 4
    | true, true, false => 1 / 4
    | true, false, true => 1 / 4
    | false, true, true => 1 / 4
    | _, _, _ => 0
  nonneg := by rintro ⟨_ | _, _ | _, _ | _⟩ <;> dsimp <;> norm_num
  sum_one := by simp [Fintype.sum_prod_type]; norm_num

/-- Coordinate indicators for `negCorr3Law` indexed by `Fin 3`. -/
def negCorr3Coord : Fin 3 → (Bool × Bool × Bool) → ℝ
  | ⟨0, _⟩, ⟨b0, _, _⟩ => if b0 then 1 else 0
  | ⟨1, _⟩, ⟨_, b1, _⟩ => if b1 then 1 else 0
  | ⟨2, _⟩, ⟨_, _, b2⟩ => if b2 then 1 else 0

/-- **Witness E5 (Section B — Strictly Negative Equicorrelation Variance & Anti-Correlated Escape)**:
* Under `negCorr3Law` (`m = 3, p = 3/4, ρ = -1/3 < 0`), `equicorrelated_variance_eq` gives exact
  ensemble variance `1/48 < 1/16 = σ²/3` (strictly below i.i.d. variance), `equicorrelated_rho_lower_bound`
  confirms `-1/2 ≤ -1/3`, and `ensemble_bounded_correlation_escape` bounds majority error `≤ 1/4`.
* Under `iidBernoulli 10 (3/4)` (`ρbar = 0`, `m = 10 > 9 = p²/(p - 1/2)²`),
  `anticorrelated_beats_single` proves majority error `≤ 3/13 < 1/4 = 1 - p` (strictly beating
  a single judge). -/
theorem witness_B4_equicorr_var_and_anticorr_escape :
    negCorr3Law.var (ensembleMean negCorr3Coord) = 1 / 48 ∧
    negCorr3Law.var (ensembleMean negCorr3Coord) < ((3 / 4 : ℝ) * (1 - 3 / 4)) / 3 ∧
    (-(1 / ((3 : ℝ) - 1)) ≤ -(1 / 3 : ℝ)) ∧
    negCorr3Law.prob (fun ω => ensembleMean negCorr3Coord ω ≤ 1 / 2) ≤ 1 / 4 ∧
    (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).prob
      (fun v => ensembleMean (fun i : Fin 10 => coordInd i) v ≤ 1 / 2) ≤ 3 / 13 ∧
    (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).prob
      (fun v => ensembleMean (fun i : Fin 10 => coordInd i) v ≤ 1 / 2) < 1 - 3 / 4 := by
  have hmean : ∀ i : Fin 3, negCorr3Law.expect (negCorr3Coord i) = 3 / 4 := by
    intro i
    fin_cases i <;> simp [FinProb.expect, negCorr3Law, negCorr3Coord, Fintype.sum_prod_type] <;>
      norm_num
  have hvar : ∀ i : Fin 3, negCorr3Law.var (negCorr3Coord i) = 3 / 16 := by
    intro i
    rw [FinProb.var_eq_expect_sq_sub, hmean i]
    fin_cases i <;> simp [FinProb.expect, negCorr3Law, negCorr3Coord, Fintype.sum_prod_type] <;>
      norm_num
  have hcov : ∀ i j : Fin 3, i ≠ j →
      negCorr3Law.cov (negCorr3Coord i) (negCorr3Coord j) = (-(1 / 3 : ℝ)) * (3 / 16) := by
    intro i j hij
    rw [FinProb.cov_eq_expect_mul_sub, hmean i, hmean j]
    fin_cases i <;> fin_cases j
    all_goals first
      | exact absurd rfl hij
      | (simp [FinProb.expect, negCorr3Law, negCorr3Coord, Fintype.sum_prod_type]; norm_num)
  have hvar_eq : negCorr3Law.var (ensembleMean negCorr3Coord) = 1 / 48 := by
    rw [equicorrelated_variance_eq (hm := by norm_num) negCorr3Law negCorr3Coord (3 / 16) (-(1 / 3))
      hvar hcov]
    norm_num
  have hrho_lb : -(1 / ((3 : ℝ) - 1)) ≤ -(1 / 3 : ℝ) := by
    have h := equicorrelated_rho_lower_bound (hm := by norm_num) negCorr3Law negCorr3Coord
      (σsq := 3 / 16) (ρ := -(1 / 3)) (by norm_num) hvar hcov
    simpa using h
  have hoff_neg : ∑ i : Fin 3, ∑ j ∈ Finset.univ.erase i,
      negCorr3Law.cov (negCorr3Coord i) (negCorr3Coord j) ≤
      (3 : ℝ) * ((3 : ℝ) - 1) * (-(1 / 3 : ℝ)) * (3 / 16) := by
    have hinner : ∀ i : Fin 3, ∑ j ∈ Finset.univ.erase i,
        negCorr3Law.cov (negCorr3Coord i) (negCorr3Coord j) = 2 * ((-(1 / 3 : ℝ)) * (3 / 16)) := by
      intro i
      rw [Finset.sum_congr rfl (fun j hj => hcov i j (Finset.ne_of_mem_erase hj).symm),
        Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i),
        Finset.card_univ, Fintype.card_fin]
      norm_num
    simp_rw [hinner]
    norm_num
  have hesc := (ensemble_bounded_correlation_escape (hm := by norm_num) negCorr3Law negCorr3Coord
    (p := 3 / 4) (σsq := 3 / 16) (ρbar := -(1 / 3))
    (by norm_num) (by norm_num) hmean (fun i => (hvar i).le) hoff_neg).2
  have hneg_prob : negCorr3Law.prob (fun ω => ensembleMean negCorr3Coord ω ≤ 1 / 2) ≤ 1 / 4 :=
    le_trans hesc (by norm_num)
  have hm10 := equicorrLaw_moments 10 (3 / 4) 0 (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  have hiid_eq : equicorrLaw 10 (3 / 4) 0 (by norm_num) (by norm_num) (by norm_num) (by norm_num) =
      iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num) := by
    unfold equicorrLaw FinProb.mix
    cases iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)
    congr
    funext v
    ring
  have hmean10 : ∀ i : Fin 10,
      (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).expect (coordInd i) = 3 / 4 := by
    intro i; rw [← hiid_eq]; exact hm10.1 i
  have hvar10 : ∀ i : Fin 10,
      (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).var (coordInd i) ≤
        (3 / 4 : ℝ) * (1 - 3 / 4) := by
    intro i; rw [← hiid_eq, hm10.2.1 i]
  have hoff10 : ∑ i : Fin 10, ∑ j ∈ Finset.univ.erase i,
      (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).cov (coordInd i) (coordInd j) ≤
      (10 : ℝ) * ((10 : ℝ) - 1) * 0 * ((3 / 4 : ℝ) * (1 - 3 / 4)) := by
    have hzero : ∀ i : Fin 10, ∑ j ∈ Finset.univ.erase i,
        (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).cov (coordInd i) (coordInd j) = 0 := by
      intro i
      refine Finset.sum_eq_zero (fun j hj => ?_)
      rw [← hiid_eq, hm10.2.2 i j (Finset.ne_of_mem_erase hj).symm]
      norm_num
    simp [hzero]
  have hanti := anticorrelated_beats_single (hm := by norm_num)
    (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)) (fun i : Fin 10 => coordInd i)
    (p := 3 / 4) (ρbar := 0) (by norm_num) (by norm_num) (by norm_num) hmean10 hvar10 hoff10
  have hle13 : (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).prob
      (fun v => ensembleMean (fun i : Fin 10 => coordInd i) v ≤ 1 / 2) ≤ 3 / 13 :=
    le_trans hanti.1 (by norm_num)
  have hlt14 : (iidBernoulli 10 (3 / 4) (by norm_num) (by norm_num)).prob
      (fun v => ensembleMean (fun i : Fin 10 => coordInd i) v ≤ 1 / 2) < 1 - 3 / 4 :=
    hanti.2 (by norm_num)
  exact ⟨hvar_eq, by rw [hvar_eq]; norm_num, hrho_lb, hneg_prob, hle13, hlt14⟩

/-- **Witness E6 (Section C — Two-Sided Dense vs. Terminal Sufficient-Condition Witnesses)**:
1. *Dense beats terminal*: `h = 10`, `s = 3`, `α_step = 3/10`, `β_step = 1/200`, `α_term = 1/2`,
   `β_term = 1/10`: independent dense catch rate `= 657/1000 > 1/2` while false alarm
   `≤ 1/20 < 1/10`; and under explicit equicorrelated step detection `equicorrLaw 3 (3/10) (1/10)`,
   `dense_correlated_catch_lower_bound` and `dense_beats_terminal_correlated` prove catch
   probability `≥ 15/29 > 1/2` with false alarm `≤ 1/20 < 1/10`.
2. *Dense false-alarm collapse*: `β_step = 1/10`, `β_term = 1/2`, `h = 7`:
   dense false-alarm rate `= 5217031/10000000 > 1/2` and converges to `1` as `h → ∞`. -/
theorem witness_C1_C2_dense_vs_terminal :
    let P_corr := equicorrLaw 3 (3 / 10) (1 / 10) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num)
    ((iidBernoulli 3 (3 / 10) (by norm_num) (by norm_num)).prob (anyFlag 3) = 657 / 1000) ∧
    ((1 / 2 : ℝ) < (iidBernoulli 3 (3 / 10) (by norm_num) (by norm_num)).prob (anyFlag 3)) ∧
    ((iidBernoulli 10 (1 / 200) (by norm_num) (by norm_num)).prob (anyFlag 10) ≤ 1 / 20) ∧
    ((1 / 20 : ℝ) < 1 / 10) ∧
    ((15 / 29 : ℝ) ≤ P_corr.prob (anyFlag 3)) ∧
    ((1 / 2 : ℝ) < P_corr.prob (anyFlag 3)) ∧
    ((iidBernoulli 7 (1 / 10) (by norm_num) (by norm_num)).prob (anyFlag 7) = 5217031 / 10000000) ∧
    ((1 / 2 : ℝ) < (iidBernoulli 7 (1 / 10) (by norm_num) (by norm_num)).prob (anyFlag 7)) ∧
    Tendsto (fun h : ℕ => (iidBernoulli h (1 / 10) (by norm_num) (by norm_num)).prob (anyFlag h))
      atTop (nhds 1) := by
  intro P_corr
  have h1 : (iidBernoulli 3 (3 / 10) (by norm_num) (by norm_num)).prob (anyFlag 3) = 657 / 1000 := by
    rw [dense_indep_anyFlag_prob]; norm_num
  have hdb := dense_beats_terminal_indep (h := 10) (s := 3) (α_step := 3 / 10)
    (β_step := 1 / 200) (α_term := 1 / 2) (β_term := 1 / 20)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hm_corr := equicorrLaw_moments 3 (3 / 10) (1 / 10) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  have hoff_corr : ∑ i : Fin 3, ∑ j ∈ Finset.univ.erase i,
      P_corr.cov (fun v => if v i = true then (1 : ℝ) else 0)
                 (fun v => if v j = true then (1 : ℝ) else 0) ≤
      (3 : ℝ) * ((3 : ℝ) - 1) * (1 / 10) * ((3 / 10) * (1 - 3 / 10)) := by
    have hterm : ∀ i : Fin 3, ∑ j ∈ Finset.univ.erase i,
        P_corr.cov (coordInd i) (coordInd j) =
        2 * ((1 / 10 : ℝ) * ((3 / 10) * (1 - 3 / 10))) := by
      intro i
      rw [Finset.sum_congr rfl (fun j hj => hm_corr.2.2 i j (Finset.ne_of_mem_erase hj).symm),
        Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i),
        Finset.card_univ, Fintype.card_fin]
      norm_num
    change ∑ i : Fin 3, ∑ j ∈ Finset.univ.erase i, P_corr.cov (coordInd i) (coordInd j) ≤ _
    simp_rw [hterm]
    norm_num
  have hcorr_lb_raw := dense_correlated_catch_lower_bound (hs := by norm_num) P_corr
    (fun i v => v i) (α := 3 / 10) (ρ := 1 / 10) (by norm_num) (by norm_num)
    hm_corr.1 hoff_corr (by norm_num)
  have hcorr_lb : (15 / 29 : ℝ) ≤ P_corr.prob (anyFlag 3) :=
    le_trans (by norm_num) hcorr_lb_raw
  have hmeanF : ∀ i : Fin 10,
      (iidBernoulli 10 (1 / 200) (by norm_num) (by norm_num)).prob (fun v => v i = true) ≤
        1 / 200 := by
    intro i
    rw [FinProb.prob_eq_expect]
    exact (iidBernoulli_expect_coord 10 (1 / 200) (by norm_num) (by norm_num) i).le
  have hdb_corr := dense_beats_terminal_correlated (hs := by norm_num)
    P_corr (fun i v => v i) (iidBernoulli 10 (1 / 200) (by norm_num) (by norm_num))
    (fun i v => v i) (α_step := 3 / 10) (β_step := 1 / 200) (α_term := 1 / 2)
    (β_term := 1 / 20) (ρ := 1 / 10)
    (by norm_num) (by norm_num) hm_corr.1 hoff_corr (by norm_num) (by norm_num) hmeanF (by norm_num)
  have h7 : (iidBernoulli 7 (1 / 10) (by norm_num) (by norm_num)).prob (anyFlag 7) =
      5217031 / 10000000 := by
    rw [dense_indep_anyFlag_prob]; norm_num
  have hcol := (dense_false_alarm_collapse (β_step := 1 / 10) (by norm_num) (by norm_num)).2.2
  exact ⟨h1, hdb.1, hdb.2, by norm_num, hcorr_lb, hdb_corr.1, h7, by rw [h7]; norm_num, hcol⟩

/-- **Witness E7 (Section D — Symmetric Order/Position Blinding Cancellation & Paired-Swap Variance Reduction)**:
At `p = 3/5` and symmetric order/position bias `γ = 1/5 > 1/10 = p - 1/2` (with `p + γ = 4/5 ≤ 1`
and `p - γ = 2/5 ≥ 0`):
* Unblinded fixed-order accuracy collapses to `2/5 < 1/2` and majority voting collapses to `0`
  (via `unblinded_framing_collapse`),
* Randomized order blinding restores exact accuracy `3/5 > 1/2` with single-draw indicator
  variance `6/25 = 0.24`,
* Paired-swap restores exact accuracy `3/5` AND cuts variance from `6/25` to `1/10 < 3/25 = (6/25)/2`. -/
theorem witness_D1_blinding_and_paired_swap :
    let R := randBlindDist (3 / 5) (1 / 5) (1 / 5) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num)
    let S := pairedSwapDist (3 / 5) (1 / 5) (1 / 5) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num)
    ((3 / 5 : ℝ) - 1 / 5 = 2 / 5) ∧
    ((3 / 5 : ℝ) - 1 / 5 < 1 / 2) ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m ((3 / 5 : ℝ) - 1 / 5) (by norm_num) (by norm_num)).prob (majTrue m))
      atTop (nhds 0) ∧
    (R.prob (fun x => x.2 = true) = 3 / 5) ∧
    (R.var (fun x => if x.2 = true then (1 : ℝ) else 0) = 6 / 25) ∧
    (S.expect pairedScore = 3 / 5) ∧
    (S.var pairedScore = 1 / 10) ∧
    (S.var pairedScore < R.var (fun x => if x.2 = true then (1 : ℝ) else 0) / 2) := by
  intro R S
  have hunb := unblinded_framing_collapse (p := 3 / 5) (γ := 1 / 5) (by norm_num) (by norm_num)
  have hr := (randomized_blinding_cancellation (p := 3 / 5) (γ_pos := 1 / 5) (γ_neg := 1 / 5)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2 rfl
  have hr_var : R.var (fun x => if x.2 = true then (1 : ℝ) else 0) = 6 / 25 := by
    rw [FinProb.var_eq_expect_sq_sub]
    have hsq : (fun x : Bool × Bool => (if x.2 = true then (1 : ℝ) else 0) ^ 2) =
        (fun x => if x.2 = true then (1 : ℝ) else 0) := by
      funext x; split_ifs <;> norm_num
    rw [hsq, ← FinProb.prob_eq_expect]
    change R.prob (fun x => x.2 = true) - R.prob (fun x => x.2 = true) ^ 2 = 6 / 25
    rw [hr]; norm_num
  have hp := paired_swap_cancellation_and_variance_reduction (p := 3 / 5) (γ := 1 / 5)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  dsimp only at hp
  have hv : ((3 / 5 : ℝ) * (1 - 3 / 5) - (1 / 5) ^ 2) / 2 = 1 / 10 := by norm_num
  have hvar : S.var pairedScore = 1 / 10 := hp.2.1.trans hv
  exact ⟨by norm_num, hunb.1, hunb.2, hr, hr_var, hp.1, hvar, by rw [hvar, hr_var]; norm_num⟩

/-- **Witness E8 (Section D — Asymmetric Persuasion Collapse & Exact Anchor Recovery)**:
At `p = 3/5`, `γ_att = 2/5`, `γ_def = 1/10`:
* Cross-examination collapses to `9/20 < 1/2` (majority vote `→ 0`),
* Exact anchoring threshold is `c* = 1/11` (`1/2 < anchoredDetectProb ↔ 1/11 < c`, via
  `anchored_cross_exam_recovery_params`),
* At `c = 1/10 > 1/11`, anchored accuracy recovers to `101/200 > 1/2` (repeated independent
  evaluations amplify `→ 1`),
* At `c = 1/12 ≤ 1/11`, anchored accuracy remains collapsed at `119/240 < 1/2` and majority
  voting still collapses `→ 0`. -/
theorem witness_D2_asymmetric_collapse_and_anchor :
    crossExamAcc (3 / 5) (1 / 10) (2 / 5) = 9 / 20 ∧
    crossExamAcc (3 / 5) (1 / 10) (2 / 5) < 1 / 2 ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m (crossExamAcc (3 / 5) (1 / 10) (2 / 5))
        (by unfold crossExamAcc; norm_num) (by unfold crossExamAcc; norm_num)).prob (majTrue m))
      atTop (nhds 0) ∧
    (∀ c : ℝ, 1 / 2 < anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) c ↔
      (1 / 11 : ℝ) < c) ∧
    anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 10) = 101 / 200 ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m (anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 10))
        (by unfold anchoredDetectProb crossExamAcc; norm_num)
        (by unfold anchoredDetectProb crossExamAcc; norm_num)).prob (majTrue m))
      atTop (nhds 1) ∧
    anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 12) = 119 / 240 ∧
    anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 12) < 1 / 2 ∧
    Tendsto (fun m : ℕ =>
      (iidBernoulli m (anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 12))
        (by unfold anchoredDetectProb crossExamAcc; norm_num)
        (by unfold anchoredDetectProb crossExamAcc; norm_num)).prob (majTrue m))
      atTop (nhds 0) := by
  have hcol := (asymmetric_cross_exam_collapse (p := 3 / 5) (γ_def := 1 / 10) (γ_att := 2 / 5)).2
    (by norm_num) (by unfold crossExamAcc; norm_num) (by unfold crossExamAcc; norm_num)
  have hthresh : ∀ c : ℝ,
      1 / 2 < anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) c ↔
        (1 / 11 : ℝ) < c := by
    intro c
    rw [anchored_cross_exam_recovery_params (by unfold crossExamAcc; norm_num)]
    have hval : ((2 / 5 : ℝ) - 1 / 10 - 2 * (3 / 5 - 1 / 2)) /
        (2 * (1 - 3 / 5) + (2 / 5 - 1 / 10)) = 1 / 11 := by norm_num
    rw [hval]
  have hrec := (anchored_cross_exam_recovery_iff (p_cross := crossExamAcc (3 / 5) (1 / 10) (2 / 5))
    (c := 1 / 10) (by unfold crossExamAcc; norm_num)).2
    (by unfold crossExamAcc; norm_num) (by norm_num) (by norm_num)
    (by unfold crossExamAcc; norm_num)
  have hlow_col := unblinded_framing_collapse
    (p := anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 12)) (γ := 0)
    (by unfold anchoredDetectProb crossExamAcc; norm_num)
    (by unfold anchoredDetectProb crossExamAcc; norm_num)
  have hlow_tend : Tendsto (fun m : ℕ =>
      (iidBernoulli m (anchoredDetectProb (crossExamAcc (3 / 5) (1 / 10) (2 / 5)) (1 / 12))
        (by unfold anchoredDetectProb crossExamAcc; norm_num)
        (by unfold anchoredDetectProb crossExamAcc; norm_num)).prob (majTrue m))
      atTop (nhds 0) := by
    simpa only [sub_zero] using hlow_col.2
  refine ⟨by unfold crossExamAcc; norm_num, hcol.1, hcol.2, hthresh,
    by unfold anchoredDetectProb crossExamAcc; norm_num, hrec,
    by unfold anchoredDetectProb crossExamAcc; norm_num,
    by unfold anchoredDetectProb crossExamAcc; norm_num, hlow_tend⟩

end

end CorrelatedOversight

/-! ## Axiom Verification for Every Public Theorem -/

#print axioms CorrelatedOversight.FinProb.markov_ineq
#print axioms CorrelatedOversight.FinProb.cantelli_upper
#print axioms CorrelatedOversight.FinProb.cantelli_lower
#print axioms CorrelatedOversight.FinProb.chebyshev_ineq
#print axioms CorrelatedOversight.FinProb.expect_mul_sq_le
#print axioms CorrelatedOversight.weighted_ensemble_variance
#print axioms CorrelatedOversight.sycophancy_majority_collapse_bound
#print axioms CorrelatedOversight.sycophancy_majority_collapse_tendsto
#print axioms CorrelatedOversight.sycophancy_three_vote_exact
#print axioms CorrelatedOversight.sycophancy_three_vote_worse_than_single
#print axioms CorrelatedOversight.sycophancy_majority_worse_than_single
#print axioms CorrelatedOversight.sycophancy_critical_threshold_odd
#print axioms CorrelatedOversight.sycophancy_subthreshold_amplification
#print axioms CorrelatedOversight.blindspot_unanimous_floor
#print axioms CorrelatedOversight.blindspot_universal_aggregator_impossibility
#print axioms CorrelatedOversight.equicorrelated_variance_eq
#print axioms CorrelatedOversight.equicorrelated_variance_floor_and_limit
#print axioms CorrelatedOversight.equicorrelated_rho_lower_bound
#print axioms CorrelatedOversight.equicorrLaw_moments
#print axioms CorrelatedOversight.equicorrLaw_majority_error_floor_and_limit
#print axioms CorrelatedOversight.ensemble_bounded_correlation_escape
#print axioms CorrelatedOversight.anticorrelated_beats_single
#print axioms CorrelatedOversight.bounded_positive_corr_beats_single
#print axioms CorrelatedOversight.diverse_weaker_beats_correlated_clones
#print axioms CorrelatedOversight.correlated_plus_diverse_variance_opt
#print axioms CorrelatedOversight.correlation_aware_snr_optimal
#print axioms CorrelatedOversight.dense_indep_anyFlag_prob
#print axioms CorrelatedOversight.correlated_union_upper_bound
#print axioms CorrelatedOversight.dense_false_alarm_union_bound
#print axioms CorrelatedOversight.bonferroni_catch_lower_bound
#print axioms CorrelatedOversight.chung_erdos_catch_lower_bound
#print axioms CorrelatedOversight.dense_correlated_catch_lower_bound
#print axioms CorrelatedOversight.dense_beats_terminal_indep
#print axioms CorrelatedOversight.dense_beats_terminal_correlated
#print axioms CorrelatedOversight.dense_false_alarm_collapse
#print axioms CorrelatedOversight.dense_shared_blindspot_ceiling
#print axioms CorrelatedOversight.unblinded_framing_collapse
#print axioms CorrelatedOversight.randomized_blinding_cancellation
#print axioms CorrelatedOversight.paired_swap_cancellation_and_variance_reduction
#print axioms CorrelatedOversight.asymmetric_cross_exam_collapse
#print axioms CorrelatedOversight.anchored_cross_exam_recovery_iff
#print axioms CorrelatedOversight.anchored_cross_exam_recovery_params
#print axioms CorrelatedOversight.witness_A1_sycophancy_phase_transition
#print axioms CorrelatedOversight.witness_A2_blindspot_floor
#print axioms CorrelatedOversight.witness_B1_B2_equicorr_and_diverse_escape
#print axioms CorrelatedOversight.witness_B3_corr_aware_weighting
#print axioms CorrelatedOversight.witness_B4_equicorr_var_and_anticorr_escape
#print axioms CorrelatedOversight.witness_C1_C2_dense_vs_terminal
#print axioms CorrelatedOversight.witness_D1_blinding_and_paired_swap
#print axioms CorrelatedOversight.witness_D2_asymmetric_collapse_and_anchor

