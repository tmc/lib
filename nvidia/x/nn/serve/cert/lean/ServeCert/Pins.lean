import ServeCert.KvProofs
import ServeCert.KvOldProofs
import ServeCert.CtxProofs

/-!
# Pins

Each headline theorem's statement (`#check`) and trust base (`#print axioms`).
The expected text is copied from Lean's output; a changed statement or a new
axiom fails the build.
-/

/--
info: ServeCert.Kv.inv_init (bs total : Nat) (hb : 0 < bs) : ServeCert.Kv.Inv (ServeCert.Kv.init bs total)
-/
#guard_msgs in
#check ServeCert.Kv.inv_init

/--
info: 'ServeCert.Kv.inv_init' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_init

/--
info: ServeCert.Kv.inv_alloc (s : ServeCert.Kv.St) (id : Int) (sh : List Int) (t : Int) (h : ServeCert.Kv.Inv s) :
  ServeCert.Kv.Inv (ServeCert.Kv.alloc s id sh t).snd
-/
#guard_msgs in
#check ServeCert.Kv.inv_alloc

/--
info: 'ServeCert.Kv.inv_alloc' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_alloc

/--
info: ServeCert.Kv.inv_append (s : ServeCert.Kv.St) (id : Int) (h : ServeCert.Kv.Inv s) :
  ServeCert.Kv.Inv (ServeCert.Kv.append s id).snd
-/
#guard_msgs in
#check ServeCert.Kv.inv_append

/--
info: 'ServeCert.Kv.inv_append' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_append

/--
info: ServeCert.Kv.inv_free (s : ServeCert.Kv.St) (id : Int) (h : ServeCert.Kv.Inv s) :
  ServeCert.Kv.Inv (ServeCert.Kv.free s id)
-/
#guard_msgs in
#check ServeCert.Kv.inv_free

/--
info: 'ServeCert.Kv.inv_free' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_free

/--
info: ServeCert.Kv.inv_retain (s : ServeCert.Kv.St) (bs : List Int) (h : ServeCert.Kv.Inv s) :
  ServeCert.Kv.Inv (ServeCert.Kv.retain s bs).snd
-/
#guard_msgs in
#check ServeCert.Kv.inv_retain

/--
info: 'ServeCert.Kv.inv_retain' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_retain

/--
info: ServeCert.Kv.inv_release (s : ServeCert.Kv.St) (bs : List Int) (h : ServeCert.Kv.Inv s) :
  ServeCert.Kv.Inv (ServeCert.Kv.release s bs).snd
-/
#guard_msgs in
#check ServeCert.Kv.inv_release

/--
info: 'ServeCert.Kv.inv_release' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.inv_release

/--
info: ServeCert.Kv.alloc_err (s : ServeCert.Kv.St) (id : Int) (sh : List Int) (t : Int) :
  (ServeCert.Kv.alloc s id sh t).fst = false → (ServeCert.Kv.alloc s id sh t).snd = s
-/
#guard_msgs in
#check ServeCert.Kv.alloc_err

/--
info: 'ServeCert.Kv.alloc_err' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.alloc_err

/--
info: ServeCert.Kv.append_err (s : ServeCert.Kv.St) (id : Int) :
  (ServeCert.Kv.append s id).fst = false → (ServeCert.Kv.append s id).snd = s
-/
#guard_msgs in
#check ServeCert.Kv.append_err

/--
info: 'ServeCert.Kv.append_err' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.append_err

/--
info: ServeCert.Kv.retain_err (s : ServeCert.Kv.St) (bs : List Int) :
  (ServeCert.Kv.retain s bs).fst = false → (ServeCert.Kv.retain s bs).snd = s
-/
#guard_msgs in
#check ServeCert.Kv.retain_err

/--
info: 'ServeCert.Kv.retain_err' depends on axioms: [propext]
-/
#guard_msgs in
#print axioms ServeCert.Kv.retain_err

/--
info: ServeCert.Kv.release_err (s : ServeCert.Kv.St) (bs : List Int) :
  (ServeCert.Kv.release s bs).fst = false → (ServeCert.Kv.release s bs).snd = s
-/
#guard_msgs in
#check ServeCert.Kv.release_err

/--
info: 'ServeCert.Kv.release_err' depends on axioms: [propext]
-/
#guard_msgs in
#print axioms ServeCert.Kv.release_err

/--
info: ServeCert.Kv.take_fresh (s s' : ServeCert.Kv.St) (b : Nat) (h : ServeCert.Kv.Inv s)
  (ht : ServeCert.Kv.take s = some (b, s')) :
  b < s.total ∧ s.holders b = 0 ∧ ServeCert.Kv.occ s.seqs b = 0 ∧ s.retained b = 0
-/
#guard_msgs in
#check ServeCert.Kv.take_fresh

/--
info: 'ServeCert.Kv.take_fresh' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.take_fresh

/--
info: ServeCert.Kv.release_accept (s : ServeCert.Kv.St) (bs : List Int) (h : (ServeCert.Kv.release s bs).fst = true)
  (b : Int) : b ∈ bs → 0 ≤ b ∧ b < ↑s.total ∧ List.count b bs ≤ s.retained b.toNat
-/
#guard_msgs in
#check ServeCert.Kv.release_accept

/--
info: 'ServeCert.Kv.release_accept' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.release_accept

/--
info: ServeCert.Kv.retain_accept (s : ServeCert.Kv.St) (bs : List Int) (h : (ServeCert.Kv.retain s bs).fst = true) (b : Int) :
  b ∈ bs → 0 ≤ b ∧ b < ↑s.total ∧ 0 < s.holders b.toNat
-/
#guard_msgs in
#check ServeCert.Kv.retain_accept

/--
info: 'ServeCert.Kv.retain_accept' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.retain_accept

/--
info: ServeCert.Kv.alloc_accept (s : ServeCert.Kv.St) (id : Int) (sh : List Int) (t : Int)
  (h : (ServeCert.Kv.alloc s id sh t).fst = true) :
  ServeCert.Kv.lookup s id = none ∧
    0 ≤ t ∧
      sh.length ≤ t.toNat / s.bs ∧
        sh.Nodup ∧
          (∀ (b : Int), b ∈ sh → 0 ≤ b ∧ b < ↑s.total ∧ 0 < s.holders b.toNat) ∧
            ServeCert.Kv.ceilDiv t.toNat s.bs - sh.length ≤ s.freeRev.length
-/
#guard_msgs in
#check ServeCert.Kv.alloc_accept

/--
info: 'ServeCert.Kv.alloc_accept' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.alloc_accept

/--
info: ServeCert.Kv.release_ok_iff (s : ServeCert.Kv.St) (bs : List Int) :
  (ServeCert.Kv.release s bs).fst = true ↔
    ∀ (b : Int), b ∈ bs → 0 ≤ b ∧ b < ↑s.total ∧ 0 < s.holders b.toNat ∧ List.count b bs ≤ s.retained b.toNat
-/
#guard_msgs in
#check ServeCert.Kv.release_ok_iff

/--
info: 'ServeCert.Kv.release_ok_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.release_ok_iff

/--
info: ServeCert.Kv.retain_ok_iff (s : ServeCert.Kv.St) (bs : List Int) :
  (ServeCert.Kv.retain s bs).fst = true ↔ ∀ (b : Int), b ∈ bs → 0 ≤ b ∧ b < ↑s.total ∧ 0 < s.holders b.toNat
-/
#guard_msgs in
#check ServeCert.Kv.retain_ok_iff

/--
info: 'ServeCert.Kv.retain_ok_iff' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.retain_ok_iff

/--
info: ServeCert.Kv.alloc_ok_iff (s : ServeCert.Kv.St) (id : Int) (sh : List Int) (t : Int) :
  (ServeCert.Kv.alloc s id sh t).fst = true ↔
    ServeCert.Kv.lookup s id = none ∧
      0 ≤ t ∧
        sh.length ≤ t.toNat / s.bs ∧
          sh.Nodup ∧
            (∀ (b : Int), b ∈ sh → 0 ≤ b ∧ b < ↑s.total ∧ 0 < s.holders b.toNat) ∧
              ServeCert.Kv.ceilDiv t.toNat s.bs - sh.length ≤ s.freeRev.length
-/
#guard_msgs in
#check ServeCert.Kv.alloc_ok_iff

/--
info: 'ServeCert.Kv.alloc_ok_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.alloc_ok_iff

/--
info: ServeCert.Kv.table_not_free (s : ServeCert.Kv.St) (h : ServeCert.Kv.Inv s) (q : ServeCert.Kv.Seq) (hq : q ∈ s.seqs)
  (b : Nat) (hb : b ∈ q.table) : 0 < s.holders b ∧ ¬b ∈ s.freeRev
-/
#guard_msgs in
#check ServeCert.Kv.table_not_free

/--
info: 'ServeCert.Kv.table_not_free' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Kv.table_not_free

/--
info: ServeCert.Kv.table_capacity (s : ServeCert.Kv.St) (h : ServeCert.Kv.Inv s) (q : ServeCert.Kv.Seq) (hq : q ∈ s.seqs) :
  q.table.length = ServeCert.Kv.ceilDiv q.len s.bs
-/
#guard_msgs in
#check ServeCert.Kv.table_capacity

/--
info: 'ServeCert.Kv.table_capacity' does not depend on any axioms
-/
#guard_msgs in
#print axioms ServeCert.Kv.table_capacity

/--
info: ServeCert.KvOld.release_breaks_inv :
  ServeCert.KvOld.Inv (ServeCert.KvOld.alloc (ServeCert.KvOld.init 1 1) 1 [] 1).snd ∧
    (ServeCert.KvOld.release (ServeCert.KvOld.alloc (ServeCert.KvOld.init 1 1) 1 [] 1).snd [0]).fst = true ∧
      ¬ServeCert.KvOld.Inv
          (ServeCert.KvOld.release (ServeCert.KvOld.alloc (ServeCert.KvOld.init 1 1) 1 [] 1).snd [0]).snd
-/
#guard_msgs in
#check ServeCert.KvOld.release_breaks_inv

/--
info: 'ServeCert.KvOld.release_breaks_inv' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.KvOld.release_breaks_inv

/--
info: ServeCert.KvOld.inv_not_preserved_by_release :
  ¬∀ (s : ServeCert.KvOld.St) (bs : List Int),
      ServeCert.KvOld.Inv s → ServeCert.KvOld.Inv (ServeCert.KvOld.release s bs).snd
-/
#guard_msgs in
#check ServeCert.KvOld.inv_not_preserved_by_release

/--
info: 'ServeCert.KvOld.inv_not_preserved_by_release' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.KvOld.inv_not_preserved_by_release

/--
info: ServeCert.KvOld.two_owners :
  List.map (fun q => (q.id, q.table))
      (ServeCert.KvOld.run (ServeCert.KvOld.init 1 1)
          [ServeCert.KvOld.Op.alloc 1 1 [], ServeCert.KvOld.Op.release [0], ServeCert.KvOld.Op.alloc 2 1 []]).seqs =
    [(1, [0]), (2, [0])]
-/
#guard_msgs in
#check ServeCert.KvOld.two_owners

/--
info: 'ServeCert.KvOld.two_owners' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.KvOld.two_owners

/--
info: ServeCert.Ctx.destroy_needs_zero_users {s s' : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Step s ServeCert.Ctx.Label.destroy s') : s.ctx.users = 0
-/
#guard_msgs in
#check ServeCert.Ctx.destroy_needs_zero_users

/--
info: 'ServeCert.Ctx.destroy_needs_zero_users' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.destroy_needs_zero_users

/--
info: ServeCert.Ctx.users_eq_pending {ps : List (List ServeCert.Ctx.Prog)} {s : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ps) s) : s.ctx.users = (List.map ServeCert.Ctx.relCount s.th).sum
-/
#guard_msgs in
#check ServeCert.Ctx.users_eq_pending

/--
info: 'ServeCert.Ctx.users_eq_pending' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.users_eq_pending

/--
info: ServeCert.Ctx.destroy_no_active_run {ps : List (List ServeCert.Ctx.Prog)} {s s' : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ps) s) (hd : ServeCert.Ctx.Step s ServeCert.Ctx.Label.destroy s')
  (t : List ServeCert.Ctx.Instr) : t ∈ s.th → ServeCert.Ctx.relCount t = 0
-/
#guard_msgs in
#check ServeCert.Ctx.destroy_no_active_run

/--
info: 'ServeCert.Ctx.destroy_no_active_run' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.destroy_no_active_run

/--
info: ServeCert.Ctx.destroys_le_one {ps : List (List ServeCert.Ctx.Prog)} {s : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ps) s) : s.ctx.destroys ≤ 1
-/
#guard_msgs in
#check ServeCert.Ctx.destroys_le_one

/--
info: 'ServeCert.Ctx.destroys_le_one' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.destroys_le_one

/--
info: ServeCert.Ctx.released_stable {s s' : ServeCert.Ctx.Sys} {l : ServeCert.Ctx.Label} (h : ServeCert.Ctx.Step s l s') :
  s.ctx.released = true → s'.ctx.released = true
-/
#guard_msgs in
#check ServeCert.Ctx.released_stable

/--
info: 'ServeCert.Ctx.released_stable' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.released_stable

/--
info: ServeCert.Ctx.released_no_acquire {s s' : ServeCert.Ctx.Sys} (h : s.ctx.released = true) :
  ¬ServeCert.Ctx.Step s ServeCert.Ctx.Label.acqOk s'
-/
#guard_msgs in
#check ServeCert.Ctx.released_no_acquire

/--
info: 'ServeCert.Ctx.released_no_acquire' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.released_no_acquire

/--
info: ServeCert.Ctx.acquire_outcome (c : ServeCert.Ctx.Ctx) (body : List ServeCert.Ctx.Prog) (k : List ServeCert.Ctx.Instr) :
  Option.map (fun x => x.fst) (ServeCert.Ctx.stepThread c (ServeCert.Ctx.Instr.run body :: k)) =
    some (if c.released = true then ServeCert.Ctx.Label.acqFail else ServeCert.Ctx.Label.acqOk)
-/
#guard_msgs in
#check ServeCert.Ctx.acquire_outcome

/--
info: 'ServeCert.Ctx.acquire_outcome' depends on axioms: [propext]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.acquire_outcome

/--
info: ServeCert.Ctx.no_deadlock {ps : List (List ServeCert.Ctx.Prog)}
  (hp : ∀ (p : List ServeCert.Ctx.Prog), p ∈ ps → ServeCert.Ctx.TopOk p) {s : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ps) s) : s.done ∨ ∃ l s', ServeCert.Ctx.Step s l s'
-/
#guard_msgs in
#check ServeCert.Ctx.no_deadlock

/--
info: 'ServeCert.Ctx.no_deadlock' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.no_deadlock

/--
info: ServeCert.Ctx.old_deadlocks :
  ∃ s,
    ServeCert.Ctx.OReach (ServeCert.Ctx.OSys.init ServeCert.Ctx.scenario) s ∧
      (∃ t, t ∈ s.th ∧ t ≠ []) ∧ ∀ (s' : ServeCert.Ctx.OSys), ¬ServeCert.Ctx.OStep s s'
-/
#guard_msgs in
#check ServeCert.Ctx.old_deadlocks

/--
info: 'ServeCert.Ctx.old_deadlocks' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.old_deadlocks

/--
info: ServeCert.Ctx.new_same_point_progresses :
  ∃ s,
    ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ServeCert.Ctx.scenario) s ∧
      s.ctx.users = 1 ∧
        s.th = [[ServeCert.Ctx.Instr.run [], ServeCert.Ctx.Instr.rel], [ServeCert.Ctx.Instr.Release]] ∧
          ServeCert.Ctx.stepThread s.ctx [ServeCert.Ctx.Instr.Release] = none ∧
            ∃ s', ServeCert.Ctx.Step s ServeCert.Ctx.Label.acqOk s'
-/
#guard_msgs in
#check ServeCert.Ctx.new_same_point_progresses

/--
info: 'ServeCert.Ctx.new_same_point_progresses' depends on axioms: [propext]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.new_same_point_progresses

/--
info: ServeCert.Ctx.new_scenario_completes :
  ∃ s, ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ServeCert.Ctx.scenario) s ∧ s.done ∧ s.ctx.destroys = 1
-/
#guard_msgs in
#check ServeCert.Ctx.new_scenario_completes

/--
info: 'ServeCert.Ctx.new_scenario_completes' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.new_scenario_completes

/--
info: ServeCert.Ctx.scenario_no_deadlock {s : ServeCert.Ctx.Sys}
  (h : ServeCert.Ctx.Reach (ServeCert.Ctx.Sys.init ServeCert.Ctx.scenario) s) :
  s.done ∨ ∃ l s', ServeCert.Ctx.Step s l s'
-/
#guard_msgs in
#check ServeCert.Ctx.scenario_no_deadlock

/--
info: 'ServeCert.Ctx.scenario_no_deadlock' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms ServeCert.Ctx.scenario_no_deadlock
