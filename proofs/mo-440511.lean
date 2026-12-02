import OMAStatements.S_mo_440511
import Mathlib

/-!
# Counterexample to strong (1,1) characterization of absolute continuity

Source: https://mathoverflow.net/questions/440511
Credit: @Ocin12345

The bounded continuous increasing function `f x = Real.sqrt (max 0 (min 1 x))`
is absolutely continuous on `ℝ`, yet its perturbation operator fails to be of
strong type `(1, 1)` when tested on `g = Set.indicator (Set.Icc 0 ε) (fun _ => ε)`.
-/

open MeasureTheory OMA.S_mo_440511

private noncomputable def f (x : ℝ) : ℝ := Real.sqrt (max 0 (min 1 x))

private lemma f_measurable : Measurable f :=
  (Real.continuous_sqrt.comp (continuous_const.max (continuous_const.min continuous_id))).measurable

private lemma sum_monotone_disjoint {ι : Type*} [DecidableEq ι] (h : ℝ → ℝ) (hh : Monotone h)
    (n : ℕ) (s : Finset ι) (hs : s.card ≤ n) (lo hi : ℝ) (hlo : lo ≤ hi) (p q : ι → ℝ)
    (hpq : ∀ i ∈ s, lo ≤ p i ∧ p i ≤ q i ∧ q i ≤ hi)
    (hdisj : (s : Set ι).Pairwise fun i j => Disjoint (Set.Ioo (p i) (q i)) (Set.Ioo (p j) (q j))) :
    (∑ i ∈ s, (h (q i) - h (p i))) ≤ h hi - h lo := by
  induction n generalizing s hi with
  | zero =>
    have hse : s = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero hs)
    subst hse
    simp only [Finset.sum_empty, sub_nonneg]
    exact hh hlo
  | succ n ih =>
    let t := s.filter (fun i => p i < q i)
    have hsum : (∑ i ∈ s, (h (q i) - h (p i))) = ∑ i ∈ t, (h (q i) - h (p i)) := by
      refine (Finset.sum_subset (Finset.filter_subset _ s) ?_).symm
      intro i his hit
      have hpiq : p i = q i := by
        have h1 := (hpq i his).2.1
        have h2 : ¬ p i < q i := fun hlt => hit (Finset.mem_filter.mpr ⟨his, hlt⟩)
        linarith
      rw [hpiq, sub_self]
    rw [hsum]
    by_cases ht : t.Nonempty
    · obtain ⟨m, hm, hmax⟩ := Finset.exists_max_image t q ht
      have hms : m ∈ s := (Finset.mem_filter.mp hm).1
      have hpmqm : p m < q m := (Finset.mem_filter.mp hm).2
      have hsub : t.erase m ⊆ s := (Finset.erase_subset m t).trans (Finset.filter_subset _ s)
      have hcard : (t.erase m).card ≤ n := by
        have h1 : (t.erase m).card + 1 = t.card := Finset.card_erase_add_one hm
        have h2 : t.card ≤ s.card := Finset.card_filter_le _ _
        omega
      have hupper : ∀ j ∈ t.erase m, lo ≤ p j ∧ p j ≤ q j ∧ q j ≤ p m := by
        intro j hj
        have hjt : j ∈ t := Finset.mem_of_mem_erase hj
        have hjs : j ∈ s := (Finset.mem_filter.mp hjt).1
        have hpjqj : p j < q j := (Finset.mem_filter.mp hjt).2
        have hne : j ≠ m := Finset.ne_of_mem_erase hj
        have hqjm : q j ≤ q m := hmax j hjt
        refine ⟨(hpq j hjs).1, (hpq j hjs).2.1, ?_⟩
        by_contra! hgt
        let z := (max (p j) (p m) + q j) / 2
        have hmz : max (p j) (p m) < q j := max_lt hpjqj hgt
        have hzj : z ∈ Set.Ioo (p j) (q j) := by
          refine ⟨?_, ?_⟩
          · have : p j ≤ max (p j) (p m) := le_max_left _ _
            dsimp only [z]
            linarith
          · dsimp only [z]
            linarith
        have hzm : z ∈ Set.Ioo (p m) (q m) := by
          refine ⟨?_, ?_⟩
          · have : p m ≤ max (p j) (p m) := le_max_right _ _
            dsimp only [z]
            linarith
          · dsimp only [z]
            linarith
        exact Set.disjoint_left.mp (hdisj hjs hms hne) hzj hzm
      have hrec := ih (t.erase m) hcard (p m) (hpq m hms).1 hupper (hdisj.mono hsub)
      have hm_le : h (q m) - h (p m) ≤ h hi - h (p m) :=
        sub_le_sub_right (hh (hpq m hms).2.2) _
      rw [← Finset.add_sum_erase t _ hm]
      linarith
    · rw [Finset.not_nonempty_iff_eq_empty.mp ht, Finset.sum_empty]
      exact sub_nonneg.mpr (hh hlo)

private lemma max_zero_sub_le {x y : ℝ} (hxy : x ≤ y) :
    max 0 y - max 0 x ≤ y - x := by
  rcases le_total 0 x with hx | hx <;> rcases le_total 0 y with hy | hy
  · rw [max_eq_right hx, max_eq_right hy]
  · rw [max_eq_right hx, max_eq_left hy]; linarith
  · rw [max_eq_left hx, max_eq_right hy]; linarith
  · rw [max_eq_left hx, max_eq_left hy]; linarith

private lemma min_one_sub_le {x y : ℝ} (hxy : x ≤ y) :
    min 1 y - min 1 x ≤ y - x := by
  rcases le_total x 1 with hx | hx <;> rcases le_total y 1 with hy | hy
  · rw [min_eq_right hx, min_eq_right hy]
  · rw [min_eq_right hx, min_eq_left hy]; linarith
  · rw [min_eq_left hx, min_eq_right hy]; linarith
  · rw [min_eq_left hx, min_eq_left hy]; linarith

private lemma f_ac : IsAbsolutelyContinuous f := by
  intro ε hε
  let δ : ℝ := (ε / 2) ^ 2
  have hδpos : 0 < δ := by positivity
  have hsqrtδ : Real.sqrt δ = ε / 2 := Real.sqrt_sq (by positivity)
  refine ⟨δ, hδpos, fun n a b hab hdisj hsum => ?_⟩
  let u : Fin n → ℝ := fun i => max 0 (min 1 (a i))
  let v : Fin n → ℝ := fun i => max 0 (min 1 (b i))
  have huv : ∀ i, 0 ≤ u i ∧ u i ≤ v i ∧ v i - u i ≤ b i - a i := by
    intro i
    have hle : a i ≤ b i := le_of_lt (hab i)
    refine ⟨le_max_left _ _, max_le_max (le_refl 0) (min_le_min (le_refl 1) hle), ?_⟩
    exact le_trans (max_zero_sub_le (min_le_min (le_refl 1) hle)) (min_one_sub_le hle)
  have hdiff : ∀ i, |f (b i) - f (a i)| =
      (Real.sqrt (min (v i) δ) - Real.sqrt (min (u i) δ)) +
        (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) := by
    intro i
    have hle : f (a i) ≤ f (b i) := Real.sqrt_le_sqrt (huv i).2.1
    rw [abs_of_nonneg (sub_nonneg.mpr hle)]
    change Real.sqrt (v i) - Real.sqrt (u i) = _
    rcases le_or_gt (u i) δ with hu | hu <;> rcases le_or_gt (v i) δ with hv | hv
    · simp [min_eq_left hu, min_eq_left hv, max_eq_right hu, max_eq_right hv]
    · simp [min_eq_left hu, min_eq_right hv.le, max_eq_right hu, max_eq_left hv.le]
    · exact absurd ((huv i).2.1.trans hv) (not_le_of_gt hu)
    · simp [min_eq_right hu.le, min_eq_right hv.le, max_eq_left hu.le, max_eq_left hv.le]
  simp_rw [hdiff, Finset.sum_add_distrib]
  have hlow_sub : ∀ i, Set.Ioo (min (u i) δ) (min (v i) δ) ⊆ Set.Ioo (a i) (b i) := by
    intro i x hx
    have hx1 : min (u i) δ < x := hx.1
    have hx2 : x < min (v i) δ := hx.2
    have hxδ : x < δ := lt_of_lt_of_le hx2 (min_le_right _ _)
    have huδ : min (u i) δ < δ := lt_trans hx1 hxδ
    have hui : u i < x := by
      rw [min_lt_iff] at huδ
      rcases huδ with h | h
      · rwa [min_eq_left (le_of_lt h)] at hx1
      · exact absurd h (lt_irrefl δ)
    have hx0 : 0 < x := lt_of_le_of_lt (huv i).1 hui
    have hxv : x < v i := lt_of_lt_of_le hx2 (min_le_left _ _)
    have hminb : x < min 1 (b i) := by
      dsimp [v] at hxv
      rcases lt_max_iff.mp hxv with h | h
      · exact absurd h (not_lt.mpr (le_of_lt hx0))
      · exact h
    have hmina : min 1 (a i) < x := lt_of_le_of_lt (le_max_right _ _) hui
    have hx1b : x < 1 := lt_of_lt_of_le hminb (min_le_left _ _)
    have ha_lt : a i < x := by
      rcases le_or_gt 1 (a i) with ha1 | ha1
      · rw [min_eq_left ha1] at hmina
        linarith
      · rwa [min_eq_right (le_of_lt ha1)] at hmina
    have hb_gt : x < b i := lt_of_lt_of_le hminb (min_le_right _ _)
    exact ⟨ha_lt, hb_gt⟩
  have hlow_disj : ((Finset.univ : Finset (Fin n)) : Set (Fin n)).Pairwise fun i j =>
      Disjoint (Set.Ioo (min (u i) δ) (min (v i) δ)) (Set.Ioo (min (u j) δ) (min (v j) δ)) := by
    intro i _ j _ hij
    exact Disjoint.mono (hlow_sub i) (hlow_sub j) (hdisj hij)
  have hlow_sum : (∑ i : Fin n, (Real.sqrt (min (v i) δ) - Real.sqrt (min (u i) δ))) ≤
      Real.sqrt δ := by
    have hbd : (∑ i ∈ Finset.univ, (Real.sqrt (min (v i) δ) - Real.sqrt (min (u i) δ))) ≤
        Real.sqrt δ - Real.sqrt 0 := by
      refine sum_monotone_disjoint Real.sqrt (fun _ _ h => Real.sqrt_le_sqrt h)
        (Finset.univ : Finset (Fin n)).card Finset.univ le_rfl 0 δ (le_of_lt hδpos)
        (fun i => min (u i) δ) (fun i => min (v i) δ) ?_ hlow_disj
      intro i _
      exact ⟨le_min (huv i).1 (le_of_lt hδpos),
        min_le_min (huv i).2.1 (le_refl δ), min_le_right _ _⟩
    simpa [Real.sqrt_zero] using hbd
  have hhigh_term : ∀ i : Fin n,
      Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ) ≤ (b i - a i) / (2 * Real.sqrt δ) := by
    intro i
    have hsδ : 0 < Real.sqrt δ := Real.sqrt_pos.mpr hδpos
    have hsu : Real.sqrt δ ≤ Real.sqrt (max (u i) δ) := Real.sqrt_le_sqrt (le_max_right _ _)
    have hsv : Real.sqrt δ ≤ Real.sqrt (max (v i) δ) := Real.sqrt_le_sqrt (le_max_right _ _)
    have hdiff_nn : 0 ≤ Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ) :=
      sub_nonneg.mpr (Real.sqrt_le_sqrt (max_le_max (huv i).2.1 (le_refl δ)))
    have hprod : (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) * (2 * Real.sqrt δ) ≤
        max (v i) δ - max (u i) δ := by
      have h1 : (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) * (2 * Real.sqrt δ) ≤
          (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) *
            (Real.sqrt (max (v i) δ) + Real.sqrt (max (u i) δ)) :=
        mul_le_mul_of_nonneg_left (by linarith) hdiff_nn
      have h2 : (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) *
          (Real.sqrt (max (v i) δ) + Real.sqrt (max (u i) δ)) =
          max (v i) δ - max (u i) δ := by
        have hmu : 0 ≤ max (u i) δ := le_trans (le_of_lt hδpos) (le_max_right _ _)
        have hmv : 0 ≤ max (v i) δ := le_trans (le_of_lt hδpos) (le_max_right _ _)
        nlinarith [Real.mul_self_sqrt hmu, Real.mul_self_sqrt hmv]
      linarith
    have hmax_le : max (v i) δ - max (u i) δ ≤ v i - u i := by
      rcases le_total (u i) δ with hu | hu <;> rcases le_total (v i) δ with hv | hv
      · rw [max_eq_right hu, max_eq_right hv]; linarith [(huv i).2.1]
      · rw [max_eq_right hu, max_eq_left hv]; linarith
      · rw [max_eq_left hu, max_eq_right hv]; linarith [(huv i).2.1]
      · rw [max_eq_left hu, max_eq_left hv]
    have hle_ab : (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ)) * (2 * Real.sqrt δ) ≤
        b i - a i := le_trans hprod (le_trans hmax_le (huv i).2.2)
    exact (le_div_iff₀ (by positivity)).mpr hle_ab
  have hhigh_sum : (∑ i : Fin n, (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ))) <
      Real.sqrt δ / 2 := by
    have h1 : (∑ i : Fin n, (Real.sqrt (max (v i) δ) - Real.sqrt (max (u i) δ))) ≤
        (∑ i : Fin n, (b i - a i)) / (2 * Real.sqrt δ) := by
      rw [Finset.sum_div]
      exact Finset.sum_le_sum fun i _ => hhigh_term i
    have h2 : (∑ i : Fin n, (b i - a i)) / (2 * Real.sqrt δ) < δ / (2 * Real.sqrt δ) :=
      div_lt_div_of_pos_right hsum (by positivity)
    have h3 : δ / (2 * Real.sqrt δ) = Real.sqrt δ / 2 := by
      have hsq : Real.sqrt δ * Real.sqrt δ = δ := Real.mul_self_sqrt (le_of_lt hδpos)
      have hs0 : Real.sqrt δ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hδpos)
      field_simp [hs0]
      linarith
    linarith
  linarith

private lemma f_not_strong : ¬ IsStrongTypeOneOne f := by
  rintro ⟨C, hC⟩
  let ε : ℝ := min (1 / 2) (1 / (16 * ((C : ℝ) + 1) ^ 2))
  have hC1 : (0 : ℝ) < (C : ℝ) + 1 := by positivity
  have hε : 0 < ε := lt_min (by norm_num) (by positivity)
  have h2ε : 2 * ε ≤ 1 := by
    have : ε ≤ 1 / 2 := min_le_left _ _
    linarith
  have hε_bound : ε ≤ 1 / (16 * ((C : ℝ) + 1) ^ 2) := min_le_right _ _
  have hsqrt_bound : Real.sqrt ε ≤ 1 / (4 * ((C : ℝ) + 1)) := by
    have hsq : ε ≤ (1 / (4 * ((C : ℝ) + 1))) ^ 2 := by
      calc
        ε ≤ 1 / (16 * ((C : ℝ) + 1) ^ 2) := hε_bound
        _ = (1 / (4 * ((C : ℝ) + 1))) ^ 2 := by field_simp; ring
    exact (Real.sqrt_le_iff.mpr ⟨by positivity, hsq⟩)
  have hC_lt : (C : ℝ) * Real.sqrt ε < 1 / 3 := by
    have h1 : (C : ℝ) * Real.sqrt ε ≤ (C : ℝ) * (1 / (4 * ((C : ℝ) + 1))) :=
      mul_le_mul_of_nonneg_left hsqrt_bound C.coe_nonneg
    have h2 : (C : ℝ) * (1 / (4 * ((C : ℝ) + 1))) < 1 / 4 := by
      rw [mul_one_div, div_lt_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 4)]
      linarith
    linarith
  let g : ℝ → ℝ := Set.indicator (Set.Icc 0 ε) (fun _ => ε)
  have hg_meas : Measurable g := measurable_const.indicator measurableSet_Icc
  have hg_int : Integrable g volume :=
    (integrable_indicator_iff measurableSet_Icc).mpr
      (integrableOn_const (hs := by rw [Real.volume_Icc]; exact ENNReal.ofReal_ne_top))
  have hnorm_g : (∫⁻ x, ENNReal.ofReal |g x| ∂volume) = ENNReal.ofReal (ε ^ 2) := by
    have hfun : (fun x => ENNReal.ofReal |g x|) =
        Set.indicator (Set.Icc 0 ε) (fun _ => ENNReal.ofReal ε) := by
      ext x
      by_cases hx : x ∈ Set.Icc 0 ε
      · simp [g, hx, abs_of_pos hε]
      · simp [g, hx]
    rw [hfun, lintegral_indicator_const measurableSet_Icc, Real.volume_Icc, sub_zero,
      ← ENNReal.ofReal_mul (le_of_lt hε), sq]
  have hpoint : ∀ x ∈ Set.Icc 0 ε,
      ENNReal.ofReal (Real.sqrt ε / 3) ≤ ENNReal.ofReal |perturbationOp f g x| := by
    intro x hx
    refine ENNReal.ofReal_le_ofReal ?_
    have hx0 : 0 ≤ x := hx.1
    have hxε : x ≤ ε := hx.2
    have hgx : g x = ε := Set.indicator_of_mem hx _
    have hxp1 : x + ε ≤ 1 := by linarith
    have hfx : f x = Real.sqrt x := by
      dsimp [f]
      rw [min_eq_right (by linarith), max_eq_right hx0]
    have hfxε : f (x + g x) = Real.sqrt (x + ε) := by
      rw [hgx]
      dsimp [f]
      rw [min_eq_right hxp1, max_eq_right (by linarith)]
    have hdiff_nn : 0 ≤ Real.sqrt (x + ε) - Real.sqrt x :=
      sub_nonneg.mpr (Real.sqrt_le_sqrt (by linarith))
    have hle_lhs : perturbationOp f g x = Real.sqrt (x + ε) - Real.sqrt x := by
      dsimp [perturbationOp]
      rw [hfx, hfxε]
    rw [hle_lhs, abs_of_nonneg hdiff_nn]
    have hs1 : Real.sqrt (x + ε) ≤ 2 * Real.sqrt ε := by
      have h2 : x + ε ≤ (2 * Real.sqrt ε) ^ 2 := by
        calc
          x + ε ≤ 2 * ε := by linarith
          _ ≤ 4 * ε := by linarith
          _ = (2 * Real.sqrt ε) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt (le_of_lt hε)]
            norm_num
      exact (Real.sqrt_le_iff.mpr ⟨by positivity, h2⟩)
    have hs2 : Real.sqrt x ≤ Real.sqrt ε := Real.sqrt_le_sqrt hxε
    have hspos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
    have hmul : Real.sqrt ε / 3 * (3 * Real.sqrt ε) ≤
        (Real.sqrt (x + ε) - Real.sqrt x) * (3 * Real.sqrt ε) := by
      have h_id : (Real.sqrt (x + ε) - Real.sqrt x) * (Real.sqrt (x + ε) + Real.sqrt x) = ε := by
        nlinarith [Real.mul_self_sqrt hx0, Real.mul_self_sqrt (by linarith : 0 ≤ x + ε)]
      have h_cmp : (Real.sqrt (x + ε) - Real.sqrt x) * (Real.sqrt (x + ε) + Real.sqrt x) ≤
          (Real.sqrt (x + ε) - Real.sqrt x) * (3 * Real.sqrt ε) :=
        mul_le_mul_of_nonneg_left (by linarith) hdiff_nn
      have h_lhs : Real.sqrt ε / 3 * (3 * Real.sqrt ε) = ε := by
        have hs0 : Real.sqrt ε ≠ 0 := ne_of_gt hspos
        field_simp [hs0]
        exact Real.sq_sqrt (le_of_lt hε)
      linarith
    exact le_of_mul_le_mul_right hmul (by positivity)
  have hlower : ENNReal.ofReal (Real.sqrt ε / 3 * ε) ≤
      ∫⁻ x, ENNReal.ofReal |perturbationOp f g x| ∂volume := by
    have hmono : ∫⁻ x, Set.indicator (Set.Icc 0 ε) (fun _ => ENNReal.ofReal (Real.sqrt ε / 3)) x ∂volume ≤
        ∫⁻ x, ENNReal.ofReal |perturbationOp f g x| ∂volume := by
      refine lintegral_mono fun x => ?_
      by_cases hx : x ∈ Set.Icc 0 ε
      · simpa [hx] using hpoint x hx
      · simp [hx]
    have hval : ∫⁻ x, Set.indicator (Set.Icc 0 ε) (fun _ => ENNReal.ofReal (Real.sqrt ε / 3)) x ∂volume =
        ENNReal.ofReal (Real.sqrt ε / 3 * ε) := by
      rw [lintegral_indicator_const measurableSet_Icc, Real.volume_Icc, sub_zero,
        ← ENNReal.ofReal_mul (by positivity)]
    exact hval ▸ hmono
  have hmain := le_trans hlower (hC g hg_meas hg_int)
  rw [hnorm_g, ← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul C.coe_nonneg] at hmain
  have hreal : Real.sqrt ε / 3 * ε ≤ (C : ℝ) * ε ^ 2 :=
    (ENNReal.ofReal_le_ofReal_iff (by positivity)).mp hmain
  have hsq_eq : Real.sqrt ε * Real.sqrt ε = ε := Real.mul_self_sqrt (le_of_lt hε)
  have h1 : (1 / 3 : ℝ) * (Real.sqrt ε * ε) ≤ ((C : ℝ) * Real.sqrt ε) * (Real.sqrt ε * ε) := by
    calc
      (1 / 3 : ℝ) * (Real.sqrt ε * ε) = Real.sqrt ε / 3 * ε := by ring
      _ ≤ (C : ℝ) * ε ^ 2 := hreal
      _ = (C : ℝ) * ((Real.sqrt ε * Real.sqrt ε) * ε) := by rw [hsq_eq, sq]
      _ = ((C : ℝ) * Real.sqrt ε) * (Real.sqrt ε * ε) := by ring
  have h2 : (1 / 3 : ℝ) ≤ (C : ℝ) * Real.sqrt ε :=
    le_of_mul_le_mul_right h1 (mul_pos (Real.sqrt_pos.mpr hε) hε)
  linarith

theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_440511.main) := by
  intro h
  exact f_not_strong ((h.1 f f_measurable).mp f_ac)
