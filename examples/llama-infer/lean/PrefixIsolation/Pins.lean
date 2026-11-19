import PrefixIsolation.Isolation
import PrefixIsolation.Witness

/-!
# Pins

The statement and trust base of each theorem the README cites. A changed
statement or a new axiom fails the build.
-/

namespace PrefixIsolation

/-- info: reuse_isolated : ∀ (cfg : Config),
  cfg.Honest →
    ∀ (nslots capacity : Nat) (evs : List Event) (parts : List Part),
      have σ := run cfg (State.init nslots capacity) evs;
      match restored cfg σ parts with
      | (d, pls) =>
        ∀ (pl : Plan),
          pl ∈ pls →
            pl.isFirst = true → ∀ (j : Nat), j < pl.start → d.kv pl.slot j = Cell.row (List.take (j + 1) pl.seq) -/
#guard_msgs in #check @reuse_isolated

/-- info: 'PrefixIsolation.reuse_isolated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms reuse_isolated

/-- info: attend_isolated : ∀ (cfg : Config),
  cfg.Honest →
    ∀ (nslots capacity : Nat) (evs : List Event) (parts : List Part),
      have σ := run cfg (State.init nslots capacity) evs;
      match restored cfg σ parts with
      | (d, pls) => attends d pls -/
#guard_msgs in #check @attend_isolated

/-- info: 'PrefixIsolation.attend_isolated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms attend_isolated

/-- info: good_run : ∀ (cfg : Config),
  cfg.Honest → ∀ (nslots capacity : Nat) (evs : List Event), Good cfg.B (run cfg (State.init nslots capacity) evs) -/
#guard_msgs in #check @good_run

/-- info: 'PrefixIsolation.good_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms good_run

/-- info: trust_violates : Violates { B := 2, trust := true } 1 0
  [Event.admit 1 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 1 100 true true] Outcome.ok, Event.release 1,
    Event.admit 2 [9, 9, 9, 9, 9] [] true]
  [Part.prompt 2 100 true true] -/
#guard_msgs in #check @trust_violates

/-- info: 'PrefixIsolation.trust_violates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms trust_violates

/-- info: noFlushReset_violates : Violates { B := 2, flushReset := false } 2 2
  [Event.admit 1 [1, 2, 3] [7] true, Event.step [Part.prompt 1 100 true true] Outcome.failStore,
    Event.admit 2 [1, 2, 3] [7] true]
  [Part.prompt 2 100 true true] -/
#guard_msgs in #check @noFlushReset_violates

/-- info: 'PrefixIsolation.noFlushReset_violates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms noFlushReset_violates

/-- info: honest_reuses_slot : Reuses { B := 2 } 1 0
  [Event.admit 1 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 1 100 true true] Outcome.ok, Event.release 1,
    Event.admit 2 [1, 2, 3, 4, 9] [] true]
  [Part.prompt 2 100 true true] false -/
#guard_msgs in #check @honest_reuses_slot

/-- info: 'PrefixIsolation.honest_reuses_slot' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms honest_reuses_slot

/-- info: honest_reuses_pool : Reuses { B := 2 } 2 2
  [Event.admit 1 [1, 2, 3] [7] true, Event.step [Part.prompt 1 100 true true] Outcome.ok,
    Event.admit 2 [1, 2, 3] [7] true]
  [Part.prompt 2 100 true true] true -/
#guard_msgs in #check @honest_reuses_pool

/-- info: 'PrefixIsolation.honest_reuses_pool' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms honest_reuses_pool

/-- info: guard_slot_tokens : ¬Violates { B := 2 } 1 0
    [Event.admit 1 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 1 100 true true] Outcome.ok, Event.release 1,
      Event.admit 2 [9, 9, 9, 9, 9] [] true]
    [Part.prompt 2 100 true true] -/
#guard_msgs in #check @guard_slot_tokens

/-- info: 'PrefixIsolation.guard_slot_tokens' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_slot_tokens

/-- info: guard_tokens : ¬Violates { B := 2 } 2 2
    [Event.admit 1 [1, 2, 3] [7] true, Event.step [Part.prompt 1 100 true true] Outcome.ok,
      Event.admit 2 [5, 6, 3] [7] true]
    [Part.prompt 2 100 true true] -/
#guard_msgs in #check @guard_tokens

/-- info: 'PrefixIsolation.guard_tokens' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_tokens

/-- info: guard_lineage : ¬Violates { B := 2 } 3 2
    [Event.admit 1 [1, 2, 3, 4, 5] [7, 8] true, Event.step [Part.prompt 1 100 true true] Outcome.ok,
      Event.admit 2 [9, 9, 3, 4, 5] [7, 8] true, Event.step [Part.prompt 2 100 true true] Outcome.ok,
      Event.admit 3 [9, 9, 3, 4, 5] [7, 8] true]
    [Part.prompt 3 100 true true] -/
#guard_msgs in #check @guard_lineage

/-- info: 'PrefixIsolation.guard_lineage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_lineage

/-- info: guard_fail_invalidates : ¬Violates { B := 2 } 1 0
    [Event.admit 1 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 1 100 true true] Outcome.ok, Event.release 1,
      Event.admit 2 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 2 100 true true] Outcome.failCompute,
      Event.release 2, Event.admit 3 [1, 2, 3, 4, 5] [] true]
    [Part.prompt 3 100 true true] -/
#guard_msgs in #check @guard_fail_invalidates

/-- info: 'PrefixIsolation.guard_fail_invalidates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_fail_invalidates

/-- info: guard_commit_last : ¬Violates { B := 2 } 1 0
    [Event.admit 1 [1, 2, 3, 4, 5] [] true, Event.step [Part.prompt 1 2 true true] Outcome.ok, Event.release 1,
      Event.admit 2 [1, 2, 3, 4, 5] [] true]
    [Part.prompt 2 100 true true] -/
#guard_msgs in #check @guard_commit_last

/-- info: 'PrefixIsolation.guard_commit_last' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_commit_last

/-- info: guard_abort_reset : ¬Violates { B := 2 } 2 2
    [Event.admit 1 [1, 2, 3] [7] true, Event.step [Part.prompt 1 100 true true] Outcome.failRestore,
      Event.admit 2 [1, 2, 3] [7] true]
    [Part.prompt 2 100 true true] -/
#guard_msgs in #check @guard_abort_reset

/-- info: 'PrefixIsolation.guard_abort_reset' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms guard_abort_reset

end PrefixIsolation
