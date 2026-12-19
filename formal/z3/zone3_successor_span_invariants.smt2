; Bounded Zone-3 admission with one following token per selected anchor.
; These obligations check the capacity and causality arithmetic used by the
; Stage 2B span=1 policy. They do not prove correspondence to Python code.

(set-logic QF_LIA)

; Obligation 1: reserve two Zone-3 slots per anchor, so selected anchors and
; their one-token successors cannot exceed k_max.
(push)
(declare-const k_max Int)
(declare-const selected_anchors Int)
(define-fun anchor_budget () Int (div k_max 2))
(assert (>= k_max 0))
(assert (>= selected_anchors 0))
(assert (<= selected_anchors anchor_budget))
(assert (> (* 2 selected_anchors) k_max))
(check-sat)
(pop)

; Obligation 2: with span=1 and nursery width >=1, an anchor that has
; graduated by query q has already arrived; its successor is also no later
; than q. Thus successor-span admission cannot expose a future token.
(push)
(declare-const query_position Int)
(declare-const anchor_position Int)
(declare-const nursery_width Int)
(declare-const successor_position Int)
(assert (>= query_position 0))
(assert (>= anchor_position 0))
(assert (>= nursery_width 1))
(assert (<= anchor_position (- query_position nursery_width)))
(assert (= successor_position (+ anchor_position 1)))
(assert (> successor_position query_position))
(check-sat)
(pop)
