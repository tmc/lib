import PrefixIsolation.Events

/-!
# Isolation

The headline theorems. A configuration is honest when it has neither
planted mutant's reuse (`trust`) and a failed store flush resets the pool
(`flushReset`); the block size, the eviction choice and the counter
mutant are arbitrary.

In every state the model reaches from the initial one, by any trace of
admissions, steps (any parts, any outcome, any junk a failure leaves),
releases, cancellations and slot resets, the next step's restores leave
each request's slot holding, in the rows it reuses, keys and values
computed from exactly its own tokens.
-/

namespace PrefixIsolation

/-- reuse_isolated: when a step's first chunk of a prompt reuses positions
`[0, start)`, in place or restored from the pool, rows `[0, start)` of its
slot were computed from exactly the prompt's tokens `[0, j]`, row by row. -/
theorem reuse_isolated (cfg : Config) (hc : cfg.Honest) (nslots capacity : Nat)
    (evs : List Event) (parts : List Part) :
    let σ := run cfg (State.init nslots capacity) evs
    let (d, pls) := restored cfg σ parts
    ∀ pl ∈ pls, pl.isFirst = true → ∀ j, j < pl.start → d.kv pl.slot j = .row (pl.seq.take (j + 1)) := by
  intro σ
  obtain ⟨seen, hi⟩ := (good_run cfg hc nslots capacity evs).plan cfg hc.1 parts
  intro pl hpl _ j hj
  exact hi.restored pl hpl j hj

/-- attend_isolated: every prefill chunk and decode row of the step, computed
in order after the restores, attends only to rows of its slot computed
from its own sequence. -/
theorem attend_isolated (cfg : Config) (hc : cfg.Honest) (nslots capacity : Nat)
    (evs : List Event) (parts : List Part) :
    let σ := run cfg (State.init nslots capacity) evs
    let (d, pls) := restored cfg σ parts
    attends d pls := by
  intro σ
  obtain ⟨seen, hi⟩ := (good_run cfg hc nslots capacity evs).plan cfg hc.1 parts
  exact attends_of_own _ _ hi.planSlots hi.restored

end PrefixIsolation
