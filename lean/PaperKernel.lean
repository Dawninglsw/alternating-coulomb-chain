import Std

open Lean.Grind

namespace AlternatingChain

variable {R : Type} [Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
  [Std.IsLinearOrder R] [OrderedRing R]

/-- Twice the difference between half the inverse-square tangent remainder
and the inverse-linear tangent remainder. -/
def twiceRemainder (t : R) : R :=
  ((t⁻¹)^2 - 1 + 2 * (t - 1)) - 2 * (t⁻¹ - 1 + (t - 1))

omit [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem endpointIdentity (t : R) : twiceRemainder t = (t⁻¹ - 1)^2 := by
  unfold twiceRemainder
  grind

theorem endpointNonnegative (t : R) : 0 ≤ twiceRemainder t := by
  rw [endpointIdentity]
  exact OrderedRing.sq_nonneg

theorem endpointStrict (t : R) (ht : 0 < t) (hne : t ≠ 1) :
    0 < twiceRemainder t := by
  have hc := Field.mul_inv_cancel (Preorder.ne_of_gt ht)
  have hd : t⁻¹ - 1 ≠ 0 := by intro h; apply hne; grind
  rw [endpointIdentity]
  exact OrderedRing.sq_pos hd

#print axioms endpointIdentity
#print axioms endpointNonnegative
#print axioms endpointStrict

/-- One adjacent-shell estimate for the Coulomb exponent, given the
convexity inequality for the two windows and the one-gap excess. -/
theorem coulombPair (k evenExcess oddExcess nearest : R) (hk : 0 < k)
    (heven : 0 ≤ evenExcess)
    (hwindow : (k+1)*oddExcess ≤ k*evenExcess + nearest) :
    (k+1)⁻¹*oddExcess - k⁻¹*evenExcess ≤ ((k+1)⁻¹)^2 * nearest := by
  have hnext : 0 < k+1 := by grind
  have hc := Field.mul_inv_cancel (Preorder.ne_of_gt hk)
  have hcnext := Field.mul_inv_cancel (Preorder.ne_of_gt hnext)
  have hinv := Field.IsOrdered.inv_pos_iff.mpr hk
  have hs : 0 ≤ ((k+1)⁻¹)^2 := OrderedRing.sq_nonneg
  have hwindow' : 0 ≤ k*evenExcess + nearest - (k+1)*oddExcess := by grind
  have hA := OrderedRing.mul_nonneg hs hwindow'
  have hcoef : 0 ≤ 2*k+1 := by grind
  have hB := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg
    (Preorder.le_of_lt hinv) hs) (OrderedRing.mul_nonneg hcoef heven)
  have hcert : ((k+1)⁻¹)^2 * nearest - ((k+1)⁻¹*oddExcess - k⁻¹*evenExcess) =
      ((k+1)⁻¹)^2 * (k*evenExcess + nearest - (k+1)*oddExcess) +
      (k⁻¹*((k+1)⁻¹)^2)*((2*k+1)*evenExcess) := by grind
  grind

#print axioms coulombPair

end AlternatingChain
