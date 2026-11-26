namespace PTXSync

/-- An already projected, finite path. Branch and PTX parsing facts are external. -/
inductive Step where
  | localStep
  | barrier (id : Nat)
  | unsupported
  deriving Repr

/-- A single thread's traversal, with its barrier arrivals in order. -/
inductive Runs : List Step → List Nat → Prop where
  | done : Runs [] []
  | localStep : Runs prog arrivals → Runs (.localStep :: prog) arrivals
  | barrier : {id : Nat} → id < 16 → Runs prog arrivals →
      Runs (.barrier id :: prog) (id :: arrivals)

def schedule : List Step → Option (List Nat)
  | [] => some []
  | .localStep :: prog => schedule prog
  | .barrier id :: prog =>
    if id < 16 then (schedule prog).map (id :: ·) else none
  | .unsupported :: _ => none

def check (prog : List Step) : Option (List Nat) :=
  match schedule prog with
  | some (id :: rest) => some (id :: rest)
  | _ => none

theorem schedule_sound (h : schedule prog = some arrivals) : Runs prog arrivals := by
  induction prog generalizing arrivals with
  | nil =>
    simp [schedule] at h
    subst arrivals
    exact .done
  | cons step tail ih =>
    cases step with
    | localStep => exact .localStep (ih h)
    | unsupported => simp [schedule] at h
    | barrier id =>
      by_cases bound : id < 16
      · cases next : schedule tail with
        | none => simp [schedule, bound, next] at h
        | some rest =>
          simp [schedule, bound, next] at h
          subst arrivals
          exact .barrier bound (ih next)
      · simp [schedule, bound] at h

theorem runs_schedule (h : Runs prog arrivals) : schedule prog = some arrivals := by
  induction h with
  | done => rfl
  | localStep _ ih => exact ih
  | barrier bound _ ih => simp [schedule, bound, ih]

theorem checked_agreement (h : check prog = some arrivals) :
    arrivals ≠ [] ∧ Runs prog arrivals ∧
      ∀ other, Runs prog other → other = arrivals := by
  generalize hs : schedule prog = result at h
  cases result with
  | none => simp [check, hs] at h
  | some path =>
    cases path with
    | nil => simp [check, hs] at h
    | cons id rest =>
      simp [check, hs] at h
      subst arrivals
      refine ⟨List.cons_ne_nil id rest, schedule_sound hs, ?_⟩
      intro other run
      exact Option.some.inj ((runs_schedule run).symm.trans hs)

#guard check [.localStep, .barrier 0, .barrier 15] == some [0, 15]
#guard check [.barrier 0, .unsupported, .barrier 1] == none
#guard check [.barrier 16] == none
#guard check [.localStep] == none

end PTXSync
