import ServeCert.Ctx

/-!
# Proofs about the Context use-count model
-/

namespace ServeCert.Ctx

theorem stepThread_cases {c c' : Ctx} {t k : List Instr} {l : Label}
    (h : stepThread c t = some (l, c', k)) :
    (∃ b k0, t = .run b :: k0 ∧
      ((c.released = false ∧ l = .acqOk ∧ c' = { c with users := c.users + 1 } ∧
          k = b.map Prog.toInstr ++ .rel :: k0) ∨
        (c.released = true ∧ l = .acqFail ∧ c' = c ∧ k = k0))) ∨
    (∃ k0, t = .rel :: k0 ∧ l = .rel ∧ c' = release c ∧ k = k0) ∨
    (∃ k0, t = .Release :: k0 ∧ c.users = 0 ∧ k = k0 ∧
      ((c.released = true ∧ l = .noop ∧ c' = c) ∨
        (c.released = false ∧ l = .destroy ∧
          c' = { c with released := true, destroys := c.destroys + 1 }))) := by
  match t, h with
  | .run b :: k0, h =>
    left
    cases hr : c.released
    · simp [stepThread, acquire, hr] at h
      exact ⟨b, k0, rfl, Or.inl ⟨rfl, h.1.symm, h.2.1.symm, h.2.2.symm⟩⟩
    · simp [stepThread, acquire, hr] at h
      exact ⟨b, k0, rfl, Or.inr ⟨rfl, h.1.symm, h.2.1.symm, h.2.2.symm⟩⟩
  | .rel :: k0, h =>
    simp [stepThread] at h
    exact Or.inr (Or.inl ⟨k0, rfl, h.1.symm, h.2.1.symm, h.2.2.symm⟩)
  | .Release :: k0, h =>
    right; right
    by_cases hu : 0 < c.users
    · simp [stepThread, releaseAttempt, hu] at h
    · have hu0 : c.users = 0 := by omega
      cases hr : c.released
      · simp [stepThread, releaseAttempt, hu0, hr] at h
        exact ⟨k0, rfl, hu0, h.2.2.symm, Or.inr ⟨rfl, h.1.symm, by rw [← h.2.1, hu0]⟩⟩
      · simp [stepThread, releaseAttempt, hu0, hr] at h
        exact ⟨k0, rfl, hu0, h.2.2.symm, Or.inl ⟨rfl, h.1.symm, h.2.1.symm⟩⟩

theorem step_destroys {s s' : Sys} {l : Label} (h : Step s l s')
    (hi : s.ctx.destroys = if s.ctx.released then 1 else 0) :
    s'.ctx.destroys = if s'.ctx.released then 1 else 0 := by
  cases h with
  | mk _ i hj c k e =>
    dsimp only
    rcases stepThread_cases e with ⟨b, k0, _, ⟨hf, _, rfl, _⟩ | ⟨_, _, rfl, _⟩⟩ | ⟨k0, _, _, rfl, _⟩ |
      ⟨k0, _, _, _, ⟨_, _, rfl⟩ | ⟨hf, _, rfl⟩⟩
    · exact hi
    · exact hi
    · exact hi
    · exact hi
    · simp only [hf] at hi; simp [hi]

/-! ## a. Safety -/

theorem destroy_needs_zero_users {s s' : Sys} (h : Step s .destroy s') : s.ctx.users = 0 := by
  cases h with
  | mk _ i hi c k e =>
    rcases stepThread_cases e with ⟨b, k0, _, ⟨_, hl, _⟩ | ⟨_, hl, _⟩⟩ | ⟨k0, _, hl, _⟩ |
      ⟨k0, _, hu, _⟩
    all_goals first | exact hu | cases hl

theorem destroys_le_one {ps : List (List Prog)} {s : Sys} (h : Reach (Sys.init ps) s) :
    s.ctx.destroys ≤ 1 := by
  have : s.ctx.destroys = if s.ctx.released then 1 else 0 := by
    induction h with
    | refl => rfl
    | tail _ hs ih => exact step_destroys hs ih
  rw [this]; split <;> omega

theorem released_stable {s s' : Sys} {l : Label} (h : Step s l s') :
    s.ctx.released = true → s'.ctx.released = true := by
  intro hr
  cases h with
  | mk _ i hi c k e =>
    dsimp only
    rcases stepThread_cases e with ⟨b, k0, _, ⟨hf, _⟩ | ⟨_, _, rfl, _⟩⟩ | ⟨k0, _, _, rfl, _⟩ |
      ⟨k0, _, _, _, ⟨_, _, rfl⟩ | ⟨hf, _⟩⟩
    · rw [hr] at hf; cases hf
    · exact hr
    · exact hr
    · exact hr
    · rw [hr] at hf; cases hf

theorem released_no_acquire {s s' : Sys} (h : s.ctx.released = true) : ¬ Step s .acqOk s' := by
  intro hs
  cases hs with
  | mk _ i hi c k e =>
    rcases stepThread_cases e with ⟨b, k0, _, ⟨hf, _⟩ | ⟨_, hl, _⟩⟩ | ⟨k0, _, hl, _⟩ |
      ⟨k0, _, _, _, ⟨_, hl, _⟩ | ⟨_, hl, _⟩⟩
    · rw [h] at hf; cases hf
    all_goals cases hl

/-! ## b. Acquire does not depend on a waiting Release -/

/-- A thread about to `acquire` can always step, and the outcome depends only on
`released`: not on `users`, and not on any other thread (a thread waiting in
Release included). -/
theorem acquire_outcome (c : Ctx) (body : List Prog) (k : List Instr) :
    (stepThread c (.run body :: k)).map (·.1) =
      some (if c.released then .acqFail else .acqOk) := by
  cases hr : c.released <;> simp [stepThread, acquire, hr]

mutual
/-- No Release anywhere inside. -/
def Prog.relFree : Prog → Bool
  | .run b => relFreeList b
  | .Release => false
def relFreeList : List Prog → Bool
  | [] => true
  | p :: ps => p.relFree && relFreeList ps
end

/-- A thread program calls Release only at top level, not inside a Run. -/
def TopOk (p : List Prog) : Prop :=
  ∀ x ∈ p, match x with
    | .run b => relFreeList b = true
    | .Release => True

/-- Pending `release`s in a thread: Runs it has entered and not left. -/
def relCount : List Instr → Nat
  | [] => 0
  | .rel :: k => relCount k + 1
  | .run _ :: k => relCount k
  | .Release :: k => relCount k

def AOk : Instr → Prop
  | .rel => True
  | .run b => relFreeList b = true
  | .Release => False

def BOk : Instr → Prop
  | .rel => False
  | .run b => relFreeList b = true
  | .Release => True

/-- A thread's code is Run bodies and pending releases, then the rest of its
top-level program. -/
def Shape (t : List Instr) : Prop :=
  ∃ A B, t = A ++ B ∧ (∀ x ∈ A, AOk x) ∧ (∀ x ∈ B, BOk x)

structure SysInv (s : Sys) : Prop where
  users : s.ctx.users = (s.th.map relCount).sum
  shape : ∀ t ∈ s.th, Shape t

theorem relCount_append : ∀ A B : List Instr, relCount (A ++ B) = relCount A + relCount B := by
  intro A B
  induction A with
  | nil => simp [relCount]
  | cons x A ih => cases x <;> simp [relCount, ih] <;> omega

theorem relCount_toInstr : ∀ b : List Prog, relCount (b.map Prog.toInstr) = 0 := by
  intro b
  induction b with
  | nil => rfl
  | cons p b ih => cases p <;> simp [Prog.toInstr, relCount, ih]

theorem relCount_B : ∀ B : List Instr, (∀ x ∈ B, BOk x) → relCount B = 0 := by
  intro B
  induction B with
  | nil => intro _; rfl
  | cons x B ih =>
    intro h
    have hx := h x (List.mem_cons_self ..)
    have := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    cases x <;> simp_all [relCount, BOk]

theorem relFreeList_mem : ∀ b : List Prog, relFreeList b = true →
    ∀ p ∈ b, ∃ b', p = .run b' ∧ relFreeList b' = true := by
  intro b
  induction b with
  | nil => simp
  | cons p b ih =>
    intro h q hq
    simp only [relFreeList, Bool.and_eq_true] at h
    rcases List.mem_cons.mp hq with rfl | hq
    · cases q with
      | run b' => exact ⟨b', rfl, by simpa [Prog.relFree] using h.1⟩
      | Release => simp [Prog.relFree] at h
    · exact ih h.2 q hq

theorem AOk_toInstr {b : List Prog} (h : relFreeList b = true) : ∀ x ∈ b.map Prog.toInstr, AOk x := by
  intro x hx
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
  obtain ⟨b', rfl, hb'⟩ := relFreeList_mem b h p hp
  exact hb'

theorem step_shape {c c' : Ctx} {t k : List Instr} {l : Label} (hs : Shape t)
    (h : stepThread c t = some (l, c', k)) : Shape k := by
  obtain ⟨A, B, rfl, hA, hB⟩ := hs
  cases A with
  | cons a A =>
    have ha := hA a (List.mem_cons_self ..)
    have hA' : ∀ x ∈ A, AOk x := fun x hx => hA x (List.mem_cons_of_mem _ hx)
    rcases stepThread_cases h with ⟨b, k0, ht, ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩⟩ |
        ⟨k0, ht, _, _, rfl⟩ | ⟨k0, ht, _, rfl, _⟩
    · simp only [List.cons_append, List.cons.injEq] at ht
      obtain ⟨rfl, rfl⟩ := ht
      refine ⟨b.map Prog.toInstr ++ .rel :: A, B, by simp, ?_, hB⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact AOk_toInstr ha x hx
      · rcases List.mem_cons.mp hx with rfl | hx
        · trivial
        · exact hA' x hx
    · simp only [List.cons_append, List.cons.injEq] at ht
      obtain ⟨rfl, rfl⟩ := ht
      exact ⟨A, B, rfl, hA', hB⟩
    · simp only [List.cons_append, List.cons.injEq] at ht
      obtain ⟨rfl, rfl⟩ := ht
      exact ⟨A, B, rfl, hA', hB⟩
    · simp only [List.cons_append, List.cons.injEq] at ht
      obtain ⟨rfl, rfl⟩ := ht
      exact absurd ha id
  | nil =>
    simp only [List.nil_append] at h ⊢
    rcases stepThread_cases h with ⟨b, k0, ht, ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩⟩ |
        ⟨k0, ht, _, _, rfl⟩ | ⟨k0, ht, _, rfl, _⟩ <;> subst ht
    · have hb : relFreeList b = true := hB _ (List.mem_cons_self ..)
      refine ⟨b.map Prog.toInstr ++ [.rel], k0, by simp, ?_,
        fun x hx => hB x (List.mem_cons_of_mem _ hx)⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact AOk_toInstr hb x hx
      · simp at hx; subst hx; trivial
    · exact ⟨[], _, rfl, by simp, fun x hx => hB x (List.mem_cons_of_mem _ hx)⟩
    · exact absurd (hB _ (List.mem_cons_self ..)) id
    · exact ⟨[], _, rfl, by simp, fun x hx => hB x (List.mem_cons_of_mem _ hx)⟩

theorem step_users {c c' : Ctx} {t k : List Instr} {l : Label} (hle : relCount t ≤ c.users)
    (h : stepThread c t = some (l, c', k)) : c'.users + relCount t = c.users + relCount k := by
  rcases stepThread_cases h with ⟨b, k0, rfl, ⟨_, _, rfl, rfl⟩ | ⟨_, _, rfl, rfl⟩⟩ |
      ⟨k0, rfl, _, rfl, rfl⟩ | ⟨k0, rfl, _, rfl, ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩⟩
  · simp [relCount, relCount_append, relCount_toInstr]; try omega
  · simp [relCount]
  · simp [relCount, release] at hle ⊢; omega
  · simp [relCount]
  · simp [relCount]

theorem sum_set {α : Type} (f : α → Nat) (x : α) : ∀ (l : List α) (i : Nat) (h : i < l.length),
    ((l.set i x).map f).sum + f l[i] = (l.map f).sum + f x := by
  intro l
  induction l with
  | nil => intro i h; simp at h
  | cons a l ih =>
    intro i h
    cases i with
    | zero => simp; omega
    | succ i =>
      have := ih i (by simpa using h)
      simp only [List.set_cons_succ, List.map_cons, List.sum_cons, List.getElem_cons_succ]
      omega

theorem le_sum {α : Type} (f : α → Nat) : ∀ (l : List α) (t : α), t ∈ l → f t ≤ (l.map f).sum := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
    intro t ht
    rcases List.mem_cons.mp ht with rfl | ht
    · simp
    · have := ih t ht; simp; omega

theorem sum_pos {α : Type} (f : α → Nat) : ∀ (l : List α), 0 < (l.map f).sum →
    ∃ j, ∃ h : j < l.length, 0 < f l[j] := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
    intro hs
    by_cases ha : 0 < f a
    · exact ⟨0, by simp, by simpa using ha⟩
    · simp at hs
      obtain ⟨j, hj, hp⟩ := ih (by omega)
      exact ⟨j + 1, by simpa using hj, by simpa using hp⟩

theorem SysInv.step {s s' : Sys} {l : Label} (hI : SysInv s) (h : Step s l s') : SysInv s' := by
  match h with
  | .mk _ i hi _ c k e =>
    have hmem := List.getElem_mem hi
    have hle := le_sum relCount s.th _ hmem
    have hu := step_users (by rw [← hI.users] at hle; exact hle) e
    have hsum := sum_set relCount k s.th i hi
    refine ⟨?_, ?_⟩
    · dsimp only; have := hI.users; omega
    · intro t ht
      rcases List.mem_or_eq_of_mem_set ht with ht | rfl
      · exact hI.shape t ht
      · exact step_shape (hI.shape _ hmem) e

theorem SysInv.init {ps : List (List Prog)} (hp : ∀ p ∈ ps, TopOk p) : SysInv (Sys.init ps) := by
  refine ⟨?_, ?_⟩
  · simp only [Sys.init, Ctx.init, List.map_map]
    suffices h : ∀ l : List (List Prog), 0 = (l.map (relCount ∘ fun p => p.map Prog.toInstr)).sum from h ps
    intro l; induction l with
    | nil => rfl
    | cons p l ih => simp [relCount_toInstr]; exact ih
  · intro t ht
    simp only [Sys.init, List.mem_map] at ht
    obtain ⟨p, hp', rfl⟩ := ht
    refine ⟨[], p.map Prog.toInstr, rfl, by simp, ?_⟩
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    have := hp p hp' q hq
    cases q with
    | run b => exact this
    | Release => trivial

theorem shape_Release {k : List Instr} (h : Shape (.Release :: k)) : relCount (.Release :: k) = 0 := by
  obtain ⟨A, B, hAB, hA, hB⟩ := h
  cases A with
  | nil => simp at hAB; rw [hAB]; exact relCount_B B hB
  | cons a A =>
    simp only [List.cons_append, List.cons.injEq] at hAB
    have := hA a (List.mem_cons_self ..)
    rw [← hAB.1] at this; exact absurd this id

theorem step_of_head {s : Sys} (i : Nat) (hi : i < s.th.length) (x : Instr) (k : List Instr)
    (ht : s.th[i] = x :: k) (hx : x = .Release → s.ctx.users = 0) : ∃ l s', Step s l s' := by
  have : ∃ l c k', stepThread s.ctx s.th[i] = some (l, c, k') := by
    rw [ht]
    cases x with
    | run b => cases hr : s.ctx.released <;> simp [stepThread, acquire, hr]
    | rel => simp [stepThread]
    | Release =>
      have hu := hx rfl
      cases hr : s.ctx.released <;> simp [stepThread, releaseAttempt, hr, hu]
  obtain ⟨l, c, k', e⟩ := this
  exact ⟨l, _, Step.mk s i hi l c k' e⟩

theorem SysInv.progress {s : Sys} (hI : SysInv s) : s.done ∨ ∃ l s', Step s l s' := by
  by_cases hd : s.done
  · exact Or.inl hd
  right
  simp only [Sys.done, Classical.not_forall] at hd
  obtain ⟨t, ht, hne⟩ := hd
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
  match hx : s.th[i] with
  | [] => exact absurd hx hne
  | .run b :: k => exact step_of_head i hi _ k hx (by intro h; cases h)
  | .rel :: k => exact step_of_head i hi _ k hx (by intro h; cases h)
  | .Release :: k =>
    by_cases hu : s.ctx.users = 0
    · exact step_of_head i hi _ k hx (fun _ => hu)
    · have hpos : 0 < (s.th.map relCount).sum := by rw [← hI.users]; omega
      obtain ⟨j, hj, hp⟩ := sum_pos relCount s.th hpos
      match hy : s.th[j] with
      | [] => rw [hy] at hp; simp [relCount] at hp
      | .run b :: k' => exact step_of_head j hj _ k' hy (by intro h; cases h)
      | .rel :: k' => exact step_of_head j hj _ k' hy (by intro h; cases h)
      | .Release :: k' =>
        have := shape_Release (hy ▸ hI.shape _ (List.getElem_mem hj))
        rw [hy] at hp; omega

/-- `users` counts exactly the Runs that threads have entered and not left. -/
theorem users_eq_pending {ps : List (List Prog)} {s : Sys} (h : Reach (Sys.init ps) s) :
    s.ctx.users = (s.th.map relCount).sum := by
  induction h with
  | refl =>
    simp only [Sys.init, Ctx.init, List.map_map]
    suffices h : ∀ l : List (List Prog), 0 = (l.map (relCount ∘ fun p => p.map Prog.toInstr)).sum from h ps
    intro l; induction l with
    | nil => rfl
    | cons p l ih => simp [relCount_toInstr]; exact ih
  | tail _ hs ih =>
    match hs with
    | .mk _ i hi _ c k e =>
      have hmem := List.getElem_mem hi
      have hle := le_sum relCount _ _ hmem
      have hu := step_users (by rw [← ih] at hle; exact hle) e
      have hsum := sum_set relCount k _ i hi
      dsimp only; omega

/-- The destroy happens only when no thread is inside a Run. -/
theorem destroy_no_active_run {ps : List (List Prog)} {s s' : Sys} (h : Reach (Sys.init ps) s)
    (hd : Step s .destroy s') : ∀ t ∈ s.th, relCount t = 0 := by
  have h0 := destroy_needs_zero_users hd
  rw [users_eq_pending h] at h0
  intro t ht
  have := le_sum relCount _ _ ht
  omega

/-- With Release never called inside Run, no reachable state is stuck. -/
theorem no_deadlock {ps : List (List Prog)} (hp : ∀ p ∈ ps, TopOk p) {s : Sys}
    (h : Reach (Sys.init ps) s) : s.done ∨ ∃ l s', Step s l s' := by
  have : SysInv s := by
    induction h with
    | refl => exact SysInv.init hp
    | tail _ hs ih => exact ih.step hs
  exact this.progress

/-! ## The 406668ecd scenario: nested Run while Release waits -/

/-- Thread 0 nests one Run inside another; thread 1 calls Release. -/
def scenario : List (List Prog) := [[.run [.run []]], [.Release]]

/-- Thread 0 inside its outer Run, thread 1 a pending writer waiting for it. -/
def oStuck : OSys :=
  { ctx := { readers := 1, pending := true, released := false, destroys := 0 },
    th := [[.run [], .runlock], [.lockWait]] }

/-- Thread 0 inside its outer Run, thread 1 not yet started. -/
def oMid : OSys :=
  { ctx := { readers := 1, pending := false, released := false, destroys := 0 },
    th := [[.run [], .runlock], [.Release]] }

theorem oStuck_reach : OReach (OSys.init scenario) oStuck := by
  have s1 : OStep (OSys.init scenario) oMid := OStep.mk _ 0 (by decide) _ _ rfl
  have s2 : OStep oMid oStuck := OStep.mk _ 1 (by decide) _ _ rfl
  exact .tail (.tail .refl s1) s2

theorem oStuck_stuck (s' : OSys) : ¬ OStep oStuck s' := by
  intro h
  match h with
  | .mk _ 0 _ c k e => simp [oStuck, ostepThread] at e
  | .mk _ 1 _ c k e => simp [oStuck, ostepThread] at e
  | .mk _ (n + 2) hi c k e => simp [oStuck] at hi; omega

/-- The RWMutex model reaches a state where no thread can move and not all
are finished. -/
theorem old_deadlocks :
    ∃ s, OReach (OSys.init scenario) s ∧ (∃ t ∈ s.th, t ≠ []) ∧ ∀ s', ¬ OStep s s' :=
  ⟨oStuck, oStuck_reach, ⟨_, List.mem_cons_self .., by simp⟩, oStuck_stuck⟩

/-- In the use-count model, the same point (outer Run entered, Release
waiting) is reachable, Release cannot step there, and the nested acquire
succeeds. -/
theorem new_same_point_progresses :
    ∃ s, Reach (Sys.init scenario) s ∧ s.ctx.users = 1 ∧
      s.th = [[.run [], .rel], [.Release]] ∧
      stepThread s.ctx [.Release] = none ∧ ∃ s', Step s .acqOk s' := by
  refine ⟨_, .tail .refl (Step.mk _ 0 (by decide) .acqOk _ _ rfl), rfl, rfl, rfl,
    _, Step.mk _ 0 (by decide) .acqOk _ _ rfl⟩

/-- And the scenario runs to completion with one destroy. -/
theorem new_scenario_completes :
    ∃ s, Reach (Sys.init scenario) s ∧ s.done ∧ s.ctx.destroys = 1 := by
  refine ⟨_, .tail (.tail (.tail (.tail (.tail .refl
      (Step.mk _ 0 (by decide) .acqOk _ _ rfl))
      (Step.mk _ 0 (by decide) .acqOk _ _ rfl))
      (Step.mk _ 0 (by decide) .rel _ _ rfl))
      (Step.mk _ 0 (by decide) .rel _ _ rfl))
      (Step.mk _ 1 (by decide) .destroy _ _ rfl), ?_, rfl⟩
  simp [Sys.done, Sys.init, scenario, List.set]

theorem scenario_no_deadlock {s : Sys} (h : Reach (Sys.init scenario) s) :
    s.done ∨ ∃ l s', Step s l s' := by
  refine no_deadlock ?_ h
  intro p hp
  simp only [scenario, List.mem_cons, List.mem_nil_iff, or_false] at hp
  rcases hp with rfl | rfl <;> intro x hx <;> simp at hx <;> subst hx <;> first | rfl | trivial

end ServeCert.Ctx
