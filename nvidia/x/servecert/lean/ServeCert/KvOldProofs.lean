import ServeCert.KvOld

/-!
# The pre-fix allocator breaks conservation

In the pre-fix model, Release can give back a sequence table's hold on a
block. The conservation invariant then fails, and a later allocation hands
the block to a second sequence.
-/

namespace ServeCert.KvOld

/-- Occurrences of block `b` across all sequence tables. -/
def occ (seqs : List Seq) (b : Nat) : Nat := (seqs.map fun q => q.table.count b).sum

/-- The conservation invariant. `ret` is the ghost count of Retain holds. -/
structure Inv (s : St) : Prop where
  cons : ∀ b, b < s.total → s.holders b = (occ s.seqs b : Int) + (s.ret b : Int)
  freeIff : ∀ b, b < s.total → (b ∈ s.freeRev ↔ s.holders b = 0)
  nodup : s.freeRev.Nodup
  freeLt : ∀ b ∈ s.freeRev, b < s.total
  tblLt : ∀ q ∈ s.seqs, ∀ b ∈ q.table, b < s.total
  ids : (s.seqs.map (·.id)).Nodup

theorem inv_of_decide {s : St}
    (h1 : ∀ b, b < s.total → s.holders b = (occ s.seqs b : Int) + (s.ret b : Int))
    (h2 : ∀ b, b < s.total → (b ∈ s.freeRev ↔ s.holders b = 0))
    (h3 : s.freeRev.Nodup) (h4 : ∀ b ∈ s.freeRev, b < s.total)
    (h5 : ∀ q ∈ s.seqs, ∀ b ∈ q.table, b < s.total) (h6 : (s.seqs.map (·.id)).Nodup) : Inv s :=
  ⟨h1, h2, h3, h4, h5, h6⟩

/-- After `alloc 1 1` on a one-block pool, the invariant holds, Release of the
sequence's block succeeds, and the invariant is broken: the block is free
while still in sequence 1's table. -/
theorem release_breaks_inv :
    Inv (alloc (init 1 1) 1 [] 1).2 ∧
    (release (alloc (init 1 1) 1 [] 1).2 [0]).1 = true ∧
    ¬ Inv (release (alloc (init 1 1) 1 [] 1).2 [0]).2 := by
  refine ⟨inv_of_decide (by decide) (by decide) (by decide) (by decide) (by decide) (by decide),
    by decide, fun h => ?_⟩
  have := h.cons 0 (by decide)
  revert this
  decide

/-- The conservation invariant is not preserved by the pre-fix Release. -/
theorem inv_not_preserved_by_release :
    ¬ ∀ (s : St) (bs : List Int), Inv s → Inv (release s bs).2 := by
  intro H
  exact release_breaks_inv.2.2 (H _ _ release_breaks_inv.1)

/-- The consequence in Go terms: two live sequences own block 0. -/
theorem two_owners :
    (run (init 1 1) [.alloc 1 1 [], .release [0], .alloc 2 1 []]).seqs.map (fun q => (q.id, q.table))
      = [(1, [0]), (2, [0])] := by
  decide

end ServeCert.KvOld
