import OMAStatements.S_mo_448118

/-!
# Maximal cliques in powers of even cycles

At radius m - 1, the cycle on 2m vertices has one forbidden partner per vertex.
Choosing one vertex from each antipodal pair gives an exponential lower bound.
This refutes the proposed uniform bound in MathOverflow question 448118.
-/

namespace CycleNeighborhood

open SimpleGraph

/-- The last edge closes the path on the numbered vertices. -/
def rim (n : ℕ) : SimpleGraph (Fin n) where
  Adj u v := u ≠ v ∧ (u.val + 1 = v.val ∨ v.val + 1 = u.val ∨
    (u.val = 0 ∧ v.val + 1 = n) ∨ (v.val = 0 ∧ u.val + 1 = n))
  symm.symm := by intro u v h; exact ⟨h.1.symm, by tauto⟩
  loopless.irrefl := by simp

lemma rim_path {n : ℕ} : pathGraph n ≤ rim n := by
  intro u v h
  exact ⟨h.ne, by have := pathGraph_adj.mp h; tauto⟩

lemma rim_reach {n : ℕ} (u v : Fin n) : (rim n).Reachable u v :=
  ((pathGraph_preconnected n).mono rim_path) u v

lemma straight {n : ℕ} (u v : Fin n) (h : u.val ≤ v.val) :
    (rim n).dist u v ≤ v.val - u.val := by
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le h
  induction d generalizing v with
  | zero =>
    have : v = u := Fin.ext (by omega)
    simp [this]
  | succ d ih =>
    let w : Fin n := ⟨u.val + d, by omega⟩
    have hw : w.val = u.val + d := rfl
    have hwv := rim_path (pathGraph_adj.mpr (Or.inl (show w.val + 1 = v.val by omega)))
    have h1 := dist_eq_one_iff_adj.mpr hwv
    have h2 := (rim_reach u w).dist_triangle_left v
    have h3 := ih w (by omega) hw
    omega

/-- A circular distance function is a lower bound for the length of any walk. -/
def arc {n : ℕ} (x y : Fin n) : ℕ :=
  min ((x.val - y.val) + (y.val - x.val)) (n - ((x.val - y.val) + (y.val - x.val)))

lemma arc_step {n : ℕ} (x : Fin n) {u v : Fin n} (h : (rim n).Adj u v) :
    arc x v ≤ arc x u + 1 := by
  rcases h.2 with h | h | ⟨h, h'⟩ | ⟨h, h'⟩ <;>
    unfold arc <;> have := x.isLt <;> have := u.isLt <;> have := v.isLt <;> omega

lemma arc_walk {n : ℕ} (x : Fin n) {u v : Fin n} (w : (rim n).Walk u v) :
    arc x v ≤ arc x u + w.length := by
  induction w with
  | nil => simp
  | cons h w ih =>
    have := arc_step x h
    simp only [Walk.length_cons]
    omega

lemma arc_le_dist {n : ℕ} (u v : Fin n) : arc u v ≤ (rim n).dist u v := by
  obtain ⟨w, hw⟩ := (rim_reach u v).exists_walk_length_eq_dist
  simpa [hw, arc] using arc_walk u w

lemma wrap {n : ℕ} (hn : 2 ≤ n) (u v : Fin n) :
    (rim n).dist u v ≤ u.val + (n - v.val) := by
  let z : Fin n := ⟨0, by omega⟩
  let l : Fin n := ⟨n - 1, by omega⟩
  have hz : z.val = 0 := rfl
  have hl : l.val = n - 1 := rfl
  have e : (rim n).Adj z l := ⟨by intro h; have := congrArg Fin.val h; omega,
    Or.inr (Or.inr (Or.inl ⟨hz, by omega⟩))⟩
  have h1 := straight z u (by omega)
  have h2 := straight v l (by have := v.isLt; omega)
  rw [dist_comm] at h1 h2
  have h3 := dist_eq_one_iff_adj.mpr e
  have h4 := (rim_reach u z).dist_triangle_left l
  have h5 := (rim_reach u l).dist_triangle_left v
  omega

lemma near_iff {m : ℕ} (hm : 0 < m) (u v : Fin (2 * m)) :
    (rim (2 * m)).dist u v ≤ m - 1 ↔ u.val + m ≠ v.val ∧ v.val + m ≠ u.val := by
  have h := arc_le_dist u v
  unfold arc at h
  have hu := u.isLt
  have hv := v.isLt
  constructor
  · omega
  · intro hn
    by_cases huv : u.val ≤ v.val
    · have := straight u v huv
      have := wrap (by omega) u v
      omega
    · have h1 := straight v u (by omega)
      have h2 := wrap (by omega) v u
      rw [dist_comm] at h1 h2
      omega

/-- Consecutive vertex pairs enumerate all edges of a path. -/
lemma path_tree (n : ℕ) : (pathGraph (n + 1)).IsTree := by
  have conn := pathGraph_connected n
  let f : Fin n → (pathGraph (n + 1)).edgeSet := fun i =>
    ⟨s(i.castSucc, i.succ), pathGraph_adj.mpr (Or.inl rfl)⟩
  have onto : Function.Surjective f := by
    rintro ⟨e, he⟩
    induction e using Sym2.inductionOn with
    | _ u v =>
      change (pathGraph (n + 1)).Adj u v at he
      rcases pathGraph_adj.mp he with h | h
      · let i : Fin n := ⟨u.val, by have := v.isLt; omega⟩
        exact ⟨i, Subtype.ext (show s(i.castSucc, i.succ) = s(u, v) from
          congrArg₂ (fun a b : Fin (n + 1) => s(a, b)) rfl (Fin.ext h))⟩
      · let i : Fin n := ⟨v.val, by have := u.isLt; omega⟩
        refine ⟨i, Subtype.ext ?_⟩
        change s(i.castSucc, i.succ) = s(u, v)
        rw [Sym2.eq_swap]
        exact congrArg₂ (fun a b : Fin (n + 1) => s(a, b)) (Fin.ext h) rfl
  have upper := Nat.card_le_card_of_surjective f onto
  have lower := conn.card_vert_le_card_edgeSet_add_one
  simp only [Nat.card_fin] at upper lower
  exact isTree_iff_connected_and_card.mpr ⟨conn, by simp only [Nat.card_fin]; omega⟩

/-- A path decomposition with vertex zero in every bag. -/
def bags {n : ℕ} (t : Fin (n + 1)) : Finset (Fin (n + 1)) :=
  {0, t, ⟨min (t.val + 1) n, by omega⟩}

lemma bags_mem {n : ℕ} (v t : Fin (n + 1)) :
    v ∈ bags t ↔ v.val = 0 ∨ v.val = t.val ∨ v.val = min (t.val + 1) n := by
  simp only [bags, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero]

def widthTwo {n : ℕ} (G : SimpleGraph (Fin n)) : Prop :=
  ∃ (m : ℕ) (T : SimpleGraph (Fin m)) (bag : Fin m → Finset (Fin n)),
    T.IsTree ∧ (∀ t, (bag t).card ≤ 2 + 1) ∧ (∀ v, ∃ t, v ∈ bag t) ∧
    (∀ u v, G.Adj u v → ∃ t, u ∈ bag t ∧ v ∈ bag t) ∧
    (∀ v, (T.induce {t | v ∈ bag t}).Connected)

lemma rim_width (n : ℕ) : widthTwo (rim (n + 1)) := by
  refine ⟨n + 1, pathGraph _, bags, path_tree n, ?_, ?_, ?_, ?_⟩
  · intro t
    exact Finset.card_le_three
  · intro v
    exact ⟨v, (bags_mem v v).2 (by tauto)⟩
  · intro u v h
    rcases h.2 with h | h | h | h
    · exact ⟨u, (bags_mem _ _).2 (by tauto), (bags_mem _ _).2 (by have := v.isLt; omega)⟩
    · exact ⟨v, (bags_mem _ _).2 (by have := u.isLt; omega), (bags_mem _ _).2 (by tauto)⟩
    · exact ⟨v, (bags_mem _ _).2 (by tauto), (bags_mem _ _).2 (by tauto)⟩
    · exact ⟨u, (bags_mem _ _).2 (by tauto), (bags_mem _ _).2 (by tauto)⟩
  · intro v
    let vertex : {t : Fin (n + 1) | v ∈ bags t} := ⟨v, (bags_mem v v).2 (by tauto)⟩
    let : Nonempty {t : Fin (n + 1) | v ∈ bags t} := ⟨vertex⟩
    refine ⟨?_⟩
    intro i j
    by_cases h : v.val = 0
    · let lift : pathGraph (n + 1) →g (pathGraph (n + 1)).induce {t | v ∈ bags t} :=
        ⟨fun t => ⟨t, (bags_mem _ _).2 (Or.inl h)⟩, fun {a b} e => e⟩
      change (pathGraph (n + 1)).induce _ |>.Reachable (lift i.val) (lift j.val)
      exact (pathGraph_preconnected _ i.val j.val).map lift
    · have hi := (bags_mem v i.val).1 i.property
      have hj := (bags_mem v j.val).1 j.property
      by_cases eq : i = j
      · exact eq ▸ Reachable.rfl
      · apply Adj.reachable
        change (pathGraph (n + 1)).Adj i.val j.val
        apply pathGraph_adj.mpr
        have hne : i.val.val ≠ j.val.val := fun e => eq (Subtype.ext (Fin.ext e))
        have := i.val.isLt
        have := j.val.isLt
        omega

def powerGraph {n : ℕ} (G : SimpleGraph (Fin n)) (r : ℕ) : SimpleGraph (Fin n) where
  Adj u v := u ≠ v ∧ G.Reachable u v ∧ G.dist u v ≤ r
  symm.symm := by intro u v h; exact ⟨h.1.symm, h.2.1.symm, by simpa [dist_comm] using h.2.2⟩
  loopless.irrefl := by simp

def maxSets {n : ℕ} (G : SimpleGraph (Fin n)) : Set (Finset (Fin n)) :=
  {s | G.IsClique (s : Set (Fin n)) ∧ ∀ t : Finset (Fin n), s ⊆ t →
    G.IsClique (t : Set (Fin n)) → t = s}

def pick {m : ℕ} (c : Fin m → Bool) (i : Fin m) : Fin (2 * m) :=
  ⟨if c i then i.val + m else i.val, by split <;> have := i.isLt <;> omega⟩

def chosen {m : ℕ} (c : Fin m → Bool) : Finset (Fin (2 * m)) :=
  Finset.univ.image (pick c)

lemma pick_eq_index {m : ℕ} (c d : Fin m → Bool) {i j : Fin m}
    (h : pick c i = pick d j) : i = j := by
  have h' := congrArg Fin.val h
  simp only [pick] at h'
  have := i.isLt
  have := j.isLt
  split at h' <;> split at h' <;> apply Fin.ext <;> omega

lemma chosen_inj {m : ℕ} : Function.Injective (@chosen m) := by
  intro c d h
  funext i
  have mem : pick c i ∈ chosen d := h ▸ Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩
  obtain ⟨j, _, hj⟩ := Finset.mem_image.mp mem
  have ji := pick_eq_index d c hj
  subst j
  have he := congrArg Fin.val hj
  simp only [pick] at he
  have := i.isLt
  cases hc : c i <;> cases hd : d i <;> simp [hc, hd] at he ⊢ <;> omega

/-- A choice of one endpoint per antipodal pair forms a maximal clique. -/
lemma chosen_max {m : ℕ} (hm : 0 < m) (c : Fin m → Bool) :
    chosen c ∈ maxSets (powerGraph (rim (2 * m)) (m - 1)) := by
  constructor
  · intro u hu v hv hn
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hu
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hv
    refine ⟨hn, rim_reach _ _, (near_iff hm _ _).2 ?_⟩
    have hij : i.val ≠ j.val := fun h => hn (congrArg (pick c) (Fin.ext h))
    have := i.isLt
    have := j.isLt
    simp only [pick]
    split <;> split <;> omega
  · intro t hsub hcl
    apply Finset.Subset.antisymm _ hsub
    intro u hu
    let i : Fin m := ⟨if u.val < m then u.val else u.val - m, by
      split <;> have := u.isLt <;> omega⟩
    have selected : pick c i ∈ chosen c := Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩
    by_contra hn
    have ne : u ≠ pick c i := fun e => hn (e ▸ selected)
    have hadj := hcl hu (hsub selected) ne
    have hnear := (near_iff hm u (pick c i)).1 hadj.2.2
    have hval : u.val ≠ (pick c i).val := fun e => ne (Fin.ext e)
    simp only [pick] at hnear hval
    have hi : i.val = if u.val < m then u.val else u.val - m := rfl
    have := u.isLt
    by_cases a : u.val < m <;> cases b : c i <;> simp [a, b] at hi hnear hval <;> omega

/-- Distinct binary choices produce distinct maximal cliques. -/
lemma clique_bound {m : ℕ} (hm : 0 < m) :
    2 ^ m ≤ (maxSets (powerGraph (rim (2 * m)) (m - 1))).ncard := by
  let f : (Fin m → Bool) → maxSets (powerGraph (rim (2 * m)) (m - 1)) :=
    fun c => ⟨chosen c, chosen_max hm c⟩
  have hinj : Function.Injective f := fun _ _ h => chosen_inj (congrArg Subtype.val h)
  have h := Nat.card_le_card_of_injective f hinj
  rw [Nat.card_fun, Nat.card_fin, Nat.card_coe_set_eq] at h
  simpa [Nat.card_eq_fintype_card] using h

lemma beats_polynomial (C d : ℕ) : ∃ m : ℕ, 0 < m ∧ C * (2 * m + 1) ^ d < 2 ^ m := by
  have ht := tendsto_pow_const_div_const_pow_of_one_lt d (show (1 : ℝ) < 2 by norm_num)
  have eps : (0 : ℝ) < 1 / ((C : ℝ) * 3 ^ d + 1) := by positivity
  obtain ⟨m, hm, hh⟩ := (Filter.eventually_ge_atTop 1 |>.and
    (ht.eventually (gt_mem_nhds eps))).exists
  have hh' : (m : ℝ) ^ d / 2 ^ m < 1 / ((C : ℝ) * 3 ^ d + 1) := hh
  have hh'' := (div_lt_div_iff₀ (by positivity : (0 : ℝ) < 2 ^ m) (by positivity :
    (0 : ℝ) < (C : ℝ) * 3 ^ d + 1)).mp hh'
  have hnat : m ^ d * (C * 3 ^ d + 1) < 2 ^ m := by exact_mod_cast (by simpa using hh'' :
    (m : ℝ) ^ d * ((C : ℝ) * 3 ^ d + 1) < 2 ^ m)
  refine ⟨m, by omega, lt_of_le_of_lt ?_ hnat⟩
  calc
    C * (2 * m + 1) ^ d ≤ C * (3 * m) ^ d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _)
    _ = m ^ d * (C * 3 ^ d) := by rw [mul_pow]; ac_rfl
    _ ≤ m ^ d * (C * 3 ^ d + 1) := Nat.mul_le_mul_left _ (Nat.le_succ _)

end CycleNeighborhood

open CycleNeighborhood in
theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_448118.main) := by
  intro bound
  obtain ⟨C, d, _, h⟩ := bound 2
  obtain ⟨m, hm, large⟩ := beats_polynomial C d
  have hw : widthTwo (rim (2 * m)) := by
    obtain ⟨s, hs⟩ := Nat.exists_eq_succ_of_ne_zero (show 2 * m ≠ 0 by omega)
    rw [hs]
    exact rim_width s
  have hb : (maxSets (powerGraph (rim (2 * m)) (m - 1))).ncard ≤ C * (2 * m + 1) ^ d :=
    h _ _ hw (m - 1)
  exact (Nat.not_lt_of_ge ((clique_bound hm).trans hb)) large
