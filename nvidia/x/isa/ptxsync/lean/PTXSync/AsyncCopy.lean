namespace PTXSync.AsyncCopy

inductive Step where
  | store
  | sharedProxyFence
  | bulkCopy
  | commit
  | fullWait
  | unsupported
  deriving DecidableEq

inductive Phase where
  | empty
  | staged
  | fenced
  | issued
  | committed
  | completed

/-- Only the generic store, CTA shared proxy fence, bulk copy,
commit, and full wait transitions are modeled. Hardware progress and
the interpretation of these events are external premises. -/
inductive Transition : Phase → Step → Phase → Prop where
  | store : Transition .empty .store .staged
  | fence : Transition .staged .sharedProxyFence .fenced
  | copy : Transition .fenced .bulkCopy .issued
  | commit : Transition .issued .commit .committed
  | wait : Transition .committed .fullWait .completed

inductive Execute : Phase → List Step → Phase → Prop where
  | done : Execute phase [] phase
  | next : Transition start step middle → Execute middle rest final →
      Execute start (step :: rest) final

structure Pattern where
  oneCTA : Bool
  exclusiveDestination : Bool
  storedObject : String
  copiedObject : String
  bytes : Nat
  waitGroups : Nat
  steps : List Step

def orderedSteps : List Step :=
  [.store, .sharedProxyFence, .bulkCopy, .commit, .fullWait]

def check (p : Pattern) : Bool :=
  p.oneCTA && p.exclusiveDestination &&
  p.storedObject == p.copiedObject && p.bytes == 16 &&
  p.waitGroups == 0 && p.steps == orderedSteps

theorem check_execution (p : Pattern) (h : check p = true) :
    p.oneCTA = true ∧ p.exclusiveDestination = true ∧
    p.storedObject = p.copiedObject ∧ p.bytes = 16 ∧ p.waitGroups = 0 ∧
    Execute .empty p.steps .completed := by
  simp [check, and_assoc] at h
  rcases h with ⟨oneCTA, exclusive, source, bytes, wait, steps⟩
  refine ⟨oneCTA, exclusive, source, bytes, wait, ?_⟩
  rw [steps]
  exact .next .store (.next .fence (.next .copy (.next .commit (.next .wait .done))))

end PTXSync.AsyncCopy
