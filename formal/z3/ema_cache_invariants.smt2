; Z3 obligations for the scalar EMA recurrence, hard threshold, and cache cap.
; Each query asks Z3 to find a counterexample. `unsat` for every query means
; the stated one-step algebraic obligations hold for all real-valued inputs.
(set-logic QF_NRA)
(set-option :timeout 30000)

(declare-const beta Real)
(declare-const mu Real)
(declare-const sample Real)
(declare-const variance Real)
(declare-const mu_next Real)
(declare-const delta_pre Real)
(declare-const delta_post Real)
(declare-const variance_next Real)

(assert (<= 0 beta))
(assert (<= beta 1))
(assert (>= variance 0))
(assert (= mu_next (+ (* beta mu) (* (- 1 beta) sample))))
(assert (= delta_pre (- sample mu)))
(assert (= delta_post (- sample mu_next)))
(assert (= variance_next
  (+ (* beta variance)
     (* (- 1 beta) delta_pre delta_post))))

; The post-update residual is beta times the pre-update residual.
(echo "ema residual identity")
(push 1)
(assert (not (= delta_post (* beta delta_pre))))
(check-sat)
(pop 1)

; Variance nonnegativity is inductive: both terms are nonnegative because
; delta_post = beta * delta_pre and beta lies in [0,1].
(echo "ema variance preservation")
(push 1)
(assert (not (>= variance_next 0)))
(check-sat)
(pop 1)

; A relational induction step: if two executions have the same previous EMA
; state and observe the same next sample, then their next mean and variance
; states agree. Repeating this step establishes prefix-state congruence.
(declare-const mu_a Real)
(declare-const mu_b Real)
(declare-const sample_a Real)
(declare-const sample_b Real)
(declare-const var_a Real)
(declare-const var_b Real)
(declare-const mu_next_a Real)
(declare-const mu_next_b Real)
(declare-const var_next_a Real)
(declare-const var_next_b Real)
(assert (= mu_a mu_b))
(assert (= sample_a sample_b))
(assert (= var_a var_b))
(assert (= mu_next_a (+ (* beta mu_a) (* (- 1 beta) sample_a))))
(assert (= mu_next_b (+ (* beta mu_b) (* (- 1 beta) sample_b))))
(assert (= var_next_a
  (+ (* beta var_a) (* (- 1 beta) (- sample_a mu_a) (- sample_a mu_next_a)))))
(assert (= var_next_b
  (+ (* beta var_b) (* (- 1 beta) (- sample_b mu_b) (- sample_b mu_next_b)))))
(echo "EMA state-step congruence")
(push 1)
(assert (or (not (= mu_next_a mu_next_b)) (not (= var_next_a var_next_b))))
(check-sat)
(pop 1)

; The denominator floor is strictly positive for every real EMA mean.
(declare-const denom_std Real)
(declare-const abs_mu Real)
(declare-const floor_value Real)
(declare-const denom Real)
(assert (>= denom_std 0))
(assert (>= abs_mu 0))
(assert (or (= abs_mu mu) (= abs_mu (- mu))))
(assert (= floor_value (+ (/ abs_mu 10) (/ 1 10000))))
(assert (= denom (ite (>= denom_std floor_value) denom_std floor_value)))
(echo "ema denominator positivity")
(push 1)
(assert (not (> denom 0)))
(check-sat)
(pop 1)

; The post-update score has a strict ceiling for 0 < beta < 1. Let d be the
; pre-update residual, so the current residual is beta*d and the variance
; increment is beta*(1-beta)*d^2. The actual denominator squared is at least
; variance_next + eps (the max relative floor can only increase it). The
; resulting squared score is strictly below beta/(1-beta).
(declare-const residual_pre Real)
(declare-const variance_pre_bound Real)
(declare-const variance_post_bound Real)
(declare-const eps_bound Real)
(declare-const denominator_sq_bound Real)
(declare-const score_sq_bound Real)
(assert (>= variance_pre_bound 0))
(assert (> eps_bound 0))
(assert (= variance_post_bound
  (+ (* beta variance_pre_bound)
     (* beta (- 1 beta) residual_pre residual_pre))))
(assert (>= denominator_sq_bound (+ variance_post_bound eps_bound)))
(assert (> denominator_sq_bound 0))
(assert (= (* score_sq_bound denominator_sq_bound)
           (* beta beta residual_pre residual_pre)))
(echo "posterior EMA score ceiling for positive beta")
(push 1)
(assert (> beta 0))
(assert (< beta 1))
; Negate score^2 < beta/(1-beta), clearing the positive denominator.
(assert (>= (* (- 1 beta) score_sq_bound) beta))
(check-sat)
(pop 1)

; Hard thresholding is a deterministic function: equal finite scores and equal
; thresholds necessarily produce equal route bits. Together with the checked
; state-step congruence, this is the discrete induction step for route state.
(declare-const score_a Real)
(declare-const score_b Real)
(declare-const tau_a Real)
(declare-const tau_b Real)
(declare-const route_a Real)
(declare-const route_b Real)
(assert (= score_a score_b))
(assert (= tau_a tau_b))
(assert (= route_a (ite (> score_a tau_a) 1 0)))
(assert (= route_b (ite (> score_b tau_b) 1 0)))
(echo "hard route congruence")
(push 1)
(assert (or (not (= score_a score_b)) (not (= route_a route_b))))
(check-sat)
(pop 1)

; Abstract disjoint cache counts. S is the number of sinks, N nursery entries,
; Z tenured entries, and L the number of observed positions. Disjointness and
; per-zone caps imply active <= min(L, S + W + K).
(declare-const L Real)
(declare-const S Real)
(declare-const N Real)
(declare-const Z Real)
(declare-const W Real)
(declare-const K Real)
(declare-const active Real)
(assert (>= L 0))
(assert (>= S 0))
(assert (>= N 0))
(assert (>= Z 0))
(assert (>= W 0))
(assert (>= K 0))
(assert (<= S L))
(assert (<= N W))
(assert (<= Z K))
(assert (= active (+ S N Z)))
(assert (<= active L))
(echo "disjoint cache token bound")
(push 1)
(assert (or (> active L) (> active (+ S W K))))
(check-sat)
(pop 1)

; Multiplying the active-token bound by nonnegative dimensions and scalar size
; preserves the persistent K/V storage upper bound.
(declare-const H Real)
(declare-const D Real)
(declare-const bytes_per_scalar Real)
(assert (>= H 0))
(assert (>= D 0))
(assert (>= bytes_per_scalar 0))
(echo "persistent KV storage bound")
(push 1)
(assert (> (* 2 H D bytes_per_scalar active)
           (* 2 H D bytes_per_scalar (+ S W K))))
(check-sat)
(pop 1)
