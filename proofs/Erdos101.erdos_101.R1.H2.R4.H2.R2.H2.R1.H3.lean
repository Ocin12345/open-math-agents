import OMAReductions.R_Erdos101_erdos_101_R1_H2_R4_H2_R2_H2_R1
import Mathlib.RingTheory.Polynomial.UniqueFactorization

open MvPolynomial

-- Nonassociated irreducible divisors force the cubic to have degree at least four.
theorem OMA.solution : OMA.R_Erdos101_erdos_101_R1_H2_R4_H2_R2_H2_R1.H3 := by
  intro F G C hF hG hdegF hdegG hC hdegC hFC hGC
  obtain ⟨Q, rfl⟩ := hFC
  have hprime : Prime G := UniqueFactorizationMonoid.irreducible_iff_prime.mp hG
  rcases hprime.dvd_mul.mp hGC with hGF | ⟨R, hQR⟩
  · exact hG.associated_of_dvd hF hGF
  · have hQ : Q ≠ 0 := right_ne_zero_of_mul hC
    have hR : R ≠ 0 := right_ne_zero_of_mul (hQR ▸ hQ)
    rw [totalDegree_mul_of_isDomain hF.ne_zero hQ, hQR,
      totalDegree_mul_of_isDomain hG.ne_zero hR] at hdegC
    omega
