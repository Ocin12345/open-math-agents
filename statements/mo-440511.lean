import Mathlib

/-!
# Quantifying the degree of continuity of a function via perturbations

Source: https://mathoverflow.net/questions/440511
Credit: @Ocin12345

Let $f: \mathbb R \to \mathbb R$ be a measurable function and define
$T_f(g)(x) := f(x + g(x)) - f(x)$.
The two main questions ask whether $f$ is absolutely continuous iff $T_f$ is
strong type $(1, 1)$, and whether $f$ is of bounded variation iff $T_f$ is
weak type $(\infty, 1)$.
-/

namespace OMA.S_mo_440511

open MeasureTheory

def perturbationOp (f g : ℝ → ℝ) (x : ℝ) : ℝ := f (x + g x) - f x

def IsAbsolutelyContinuous (f : ℝ → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧
    ∀ (n : ℕ) (a b : Fin n → ℝ),
      (∀ i, a i < b i) →
      Pairwise (fun i j => Disjoint (Set.Ioo (a i) (b i)) (Set.Ioo (a j) (b j))) →
      (∑ i, (b i - a i)) < δ →
      (∑ i, |f (b i) - f (a i)|) < ε

def IsStrongTypeOneOne (f : ℝ → ℝ) : Prop :=
  ∃ C : NNReal, ∀ g : ℝ → ℝ, Measurable g → Integrable g volume →
    (∫⁻ x, ENNReal.ofReal |perturbationOp f g x| ∂volume) ≤
      (C : ENNReal) * ∫⁻ x, ENNReal.ofReal |g x| ∂volume

def IsBoundedVariation (f : ℝ → ℝ) : Prop := BoundedVariationOn f Set.univ

def IsWeakTypeInftyOne (f : ℝ → ℝ) : Prop :=
  ∃ C : NNReal, ∀ g : ℝ → ℝ, Measurable g → MemLp g ⊤ volume →
    ∀ lam : ENNReal, 0 < lam →
      volume {x : ℝ | lam < ENNReal.ofReal |perturbationOp f g x|} ≤
        (C : ENNReal) * eLpNorm g ⊤ volume / lam

theorem main :
    (∀ f : ℝ → ℝ, Measurable f → (IsAbsolutelyContinuous f ↔ IsStrongTypeOneOne f)) ∧
    (∀ f : ℝ → ℝ, Measurable f → (IsBoundedVariation f ↔ IsWeakTypeInftyOne f)) := by
  sorry

end OMA.S_mo_440511
