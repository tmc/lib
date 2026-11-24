package ckpt

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
)

// ErrRecovery reports that a failed strategy left the target in an
// unrecoverable state (or ranks diverged on finalize) and the chain must stop.
var ErrRecovery = errors.New("ckpt: unrecoverable strategy state")

// StrategyError marks an expected strategy miss or dirty failure.
// When Mutated is true, the chain calls [Target.Reinit] before trying the
// next strategy.
type StrategyError struct {
	Strategy string
	Mutated  bool
	Err      error
}

func (e *StrategyError) Error() string {
	if e == nil {
		return "<nil>"
	}
	state := "clean"
	if e.Mutated {
		state = "mutated"
	}
	if e.Err != nil {
		return fmt.Sprintf("ckpt: strategy %s failed (%s): %v", e.Strategy, state, e.Err)
	}
	return fmt.Sprintf("ckpt: strategy %s failed (%s)", e.Strategy, state)
}

func (e *StrategyError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// Target is the engine-owned model state loaded by a [Chain].
// Reinit must release old device allocations before allocating fresh ones.
type Target interface {
	Reinit(ctx context.Context) error
}

// RankGatherer exchanges one phase-tagged state value across all ranks.
// A nil RankGatherer runs single-rank without synchronization.
type RankGatherer interface {
	AllGather(ctx context.Context, phase string, local []byte) ([][]byte, error)
}

// Strategy is one self-contained weight-loading path.
// Available must not mutate Target or perform network or disk writes.
type Strategy interface {
	Name() string
	Available(ctx context.Context) (bool, error)
	Prepare(ctx context.Context, dst Target) error
	Load(ctx context.Context, dst Target) error
	Finalize(ctx context.Context, dst Target) error
	Abort(ctx context.Context, dst Target) error
	Rollback(ctx context.Context) error
}

// Chain executes an ordered list of strategies with multi-rank phase agreement
// (eligible -> prepare -> load -> finalize) and mutation-aware rollback.
type Chain struct {
	Strategies []Strategy
	Gatherer   RankGatherer // optional; nil for single-rank
}

const (
	phaseSucceeded = "succeeded"
	phaseFailed    = "failed"
	phaseFatal     = "fatal"
)

type phaseEnvelope struct {
	Phase   string          `json:"phase"`
	Payload json.RawMessage `json:"payload"`
}

type eligiblePayload struct {
	Names []string `json:"names"`
	Err   string   `json:"err,omitempty"`
}

type outcomePayload struct {
	Outcome string `json:"outcome"`
}

func (c *Chain) gather(ctx context.Context, phase string, payload any) ([]json.RawMessage, error) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("ckpt: encode phase %q: %w", phase, err)
	}
	if c.Gatherer == nil {
		return []json.RawMessage{raw}, nil
	}
	envBytes, err := json.Marshal(phaseEnvelope{Phase: phase, Payload: raw})
	if err != nil {
		return nil, fmt.Errorf("ckpt: encode envelope %q: %w", phase, err)
	}
	gathered, err := c.Gatherer.AllGather(ctx, phase, envBytes)
	if err != nil {
		return nil, fmt.Errorf("ckpt: gather phase %q: %w", phase, err)
	}
	if len(gathered) == 0 {
		return nil, fmt.Errorf("ckpt: gather phase %q returned no ranks: %w", phase, ErrRecovery)
	}
	out := make([]json.RawMessage, len(gathered))
	for rank, b := range gathered {
		var env phaseEnvelope
		if err := json.Unmarshal(b, &env); err != nil {
			return nil, fmt.Errorf("ckpt: decode rank %d phase %q: %w", rank, phase, errors.Join(ErrRecovery, err))
		}
		if env.Phase != phase {
			return nil, fmt.Errorf("ckpt: ranks out of step: local at %q, rank %d at %q: %w", phase, rank, env.Phase, ErrRecovery)
		}
		out[rank] = env.Payload
	}
	return out, nil
}

func (c *Chain) eligibleOnEveryRank(ctx context.Context) ([]Strategy, error) {
	var eligible []Strategy
	var localErr error
	var localErrMsg string
	// Check every strategy even after an error so collective availability
	// checks on later strategies do not deadlock peer ranks.
	for _, s := range c.Strategies {
		if s == nil {
			continue
		}
		ok, err := s.Available(ctx)
		if err != nil {
			if localErr == nil {
				localErr = err
				localErrMsg = fmt.Sprintf("%s: %v", s.Name(), err)
			}
			continue
		}
		if ok {
			eligible = append(eligible, s)
		}
	}
	names := make([]string, len(eligible))
	for i, s := range eligible {
		names[i] = s.Name()
	}
	raws, err := c.gather(ctx, "eligible", eligiblePayload{Names: names, Err: localErrMsg})
	if err != nil {
		return nil, err
	}
	if localErr != nil {
		return nil, localErr
	}
	perRank := make([][]string, len(raws))
	anyEligible := false
	for rank, r := range raws {
		var p eligiblePayload
		if err := json.Unmarshal(r, &p); err != nil {
			return nil, fmt.Errorf("ckpt: decode rank %d eligible payload: %w", rank, errors.Join(ErrRecovery, err))
		}
		if p.Err != "" {
			return nil, fmt.Errorf("ckpt: rank %d availability check failed: %s", rank, p.Err)
		}
		if len(p.Names) > 0 {
			anyEligible = true
		}
		perRank[rank] = p.Names
	}

	common := make(map[string]struct{}, len(names))
	for _, n := range names {
		common[n] = struct{}{}
	}
	for _, peer := range perRank {
		peerSet := make(map[string]struct{}, len(peer))
		for _, n := range peer {
			peerSet[n] = struct{}{}
		}
		for n := range common {
			if _, ok := peerSet[n]; !ok {
				delete(common, n)
			}
		}
	}

	var canonicalOrder []string
	for rank, peer := range perRank {
		var order []string
		for _, n := range peer {
			if _, ok := common[n]; ok {
				order = append(order, n)
			}
		}
		if rank == 0 {
			canonicalOrder = order
		} else if !slices.Equal(canonicalOrder, order) {
			return nil, fmt.Errorf("ckpt: ranks order eligible strategies differently (rank 0: %v, rank %d: %v)", canonicalOrder, rank, order)
		}
	}

	var shared []Strategy
	for _, s := range eligible {
		if _, ok := common[s.Name()]; ok {
			shared = append(shared, s)
		}
	}
	if len(shared) == 0 && anyEligible {
		return nil, errors.New("ckpt: no loading strategy is eligible on every rank")
	}
	return shared, nil
}

func (c *Chain) gatherOutcomes(ctx context.Context, phase, local string) ([]string, error) {
	raws, err := c.gather(ctx, phase, outcomePayload{Outcome: local})
	if err != nil {
		return nil, err
	}
	outcomes := make([]string, len(raws))
	for rank, r := range raws {
		var p outcomePayload
		if err := json.Unmarshal(r, &p); err != nil {
			return nil, fmt.Errorf("ckpt: decode rank %d outcome for %q: %w", rank, phase, errors.Join(ErrRecovery, err))
		}
		outcomes[rank] = p.Outcome
	}
	return outcomes, nil
}

func classifyErr(err error) string {
	if err == nil {
		return phaseSucceeded
	}
	if errors.Is(err, ErrRecovery) {
		return phaseFatal
	}
	return phaseFailed
}

func isMutated(err error) bool {
	var se *StrategyError
	return errors.As(err, &se) && se.Mutated
}

func recoverAfterFailure(ctx context.Context, s Strategy, dst Target, mutated bool) error {
	if err := s.Rollback(ctx); err != nil {
		return fmt.Errorf("rollback %s: %w", s.Name(), err)
	}
	if !mutated {
		return nil
	}
	if dst == nil {
		return fmt.Errorf("strategy %s mutated target but target is nil", s.Name())
	}
	if err := dst.Reinit(ctx); err != nil {
		return fmt.Errorf("reinit after %s: %w", s.Name(), err)
	}
	return nil
}

// Run executes the chain until one strategy succeeds on all ranks.
// It returns the winning strategy name on success.
func (c *Chain) Run(ctx context.Context, dst Target) (winner string, err error) {
	eligible, err := c.eligibleOnEveryRank(ctx)
	if err != nil {
		return "", err
	}

	// recoveryFailure holds a local Rollback or Target.Reinit error from a
	// failed strategy. Raising it immediately would leave peer ranks waiting at
	// the next strategy's prepare barrier, so the next prepare reports it as
	// fatal across all ranks.
	var recoveryFailure error
	var lastErr error

	for _, s := range eligible {
		name := s.Name()

		// Phase 1: Prepare
		prepOutcome := phaseSucceeded
		var prepErr error
		if recoveryFailure != nil {
			prepOutcome = phaseFatal
			prepErr = recoveryFailure
		} else {
			prepErr = s.Prepare(ctx, dst)
			prepOutcome = classifyErr(prepErr)
		}
		prepOutcomes, gErr := c.gatherOutcomes(ctx, "prepare:"+name, prepOutcome)
		if gErr != nil {
			if prepOutcome == phaseSucceeded {
				_ = s.Abort(ctx, dst)
			}
			_ = s.Rollback(ctx)
			return "", gErr
		}
		if !allEqual(prepOutcomes, phaseSucceeded) {
			if prepOutcome == phaseSucceeded {
				_ = s.Abort(ctx, dst)
			}
			if prepOutcome == phaseFatal || slices.Contains(prepOutcomes, phaseFatal) {
				_ = s.Rollback(ctx)
				return "", wrapRecovery(name, "prepare", prepErr)
			}
			lastErr = prepErr
			if lastErr == nil {
				lastErr = &StrategyError{
					Strategy: name,
					Mutated:  false,
					Err:      fmt.Errorf("prepare failed on %d of %d ranks", countNot(prepOutcomes, phaseSucceeded), len(prepOutcomes)),
				}
			}
			if rErr := recoverAfterFailure(ctx, s, dst, isMutated(prepErr)); rErr != nil {
				recoveryFailure = rErr
			}
			continue
		}

		// Phase 2: Load
		loadErr := s.Load(ctx, dst)
		loadOutcome := classifyErr(loadErr)
		loadOutcomes, gErr := c.gatherOutcomes(ctx, "load:"+name, loadOutcome)
		if gErr != nil {
			_ = s.Abort(ctx, dst)
			_ = s.Rollback(ctx)
			return "", gErr
		}
		if !allEqual(loadOutcomes, phaseSucceeded) {
			_ = s.Abort(ctx, dst)
			if loadOutcome == phaseFatal || slices.Contains(loadOutcomes, phaseFatal) {
				_ = s.Rollback(ctx)
				return "", wrapRecovery(name, "load", loadErr)
			}
			// A rank whose Load succeeded while another rank failed has mutated
			// its target and must reinitialize before falling back.
			mutated := loadErr == nil || isMutated(loadErr)
			lastErr = loadErr
			if lastErr == nil {
				lastErr = &StrategyError{
					Strategy: name,
					Mutated:  true,
					Err:      fmt.Errorf("load failed on %d of %d ranks", countNot(loadOutcomes, phaseSucceeded), len(loadOutcomes)),
				}
			}
			if rErr := recoverAfterFailure(ctx, s, dst, mutated); rErr != nil {
				recoveryFailure = rErr
			}
			continue
		}

		// Phase 3: Finalize
		finErr := s.Finalize(ctx, dst)
		finOutcome := classifyErr(finErr)
		finOutcomes, gErr := c.gatherOutcomes(ctx, "finalize:"+name, finOutcome)
		if gErr != nil {
			_ = s.Rollback(ctx)
			return "", gErr
		}
		if allEqual(finOutcomes, phaseSucceeded) {
			return name, nil
		}
		if finOutcome == phaseFatal || slices.Contains(finOutcomes, phaseFatal) {
			_ = s.Rollback(ctx)
			return "", wrapRecovery(name, "finalize", finErr)
		}
		if !allEqual(finOutcomes, phaseFailed) {
			// Partial finalize: some ranks finalized (and may have registered
			// weights) while others failed, so no rank may fall back.
			_ = s.Rollback(ctx)
			succeeded := len(finOutcomes) - countNot(finOutcomes, phaseSucceeded)
			if finErr != nil {
				return "", fmt.Errorf("ckpt: strategy %s finalized on %d of %d ranks: %w", name, succeeded, len(finOutcomes), errors.Join(ErrRecovery, finErr))
			}
			return "", fmt.Errorf("ckpt: strategy %s finalized on %d of %d ranks: %w", name, succeeded, len(finOutcomes), ErrRecovery)
		}
		// Every rank failed finalize: fall back together.
		lastErr = finErr
		if rErr := recoverAfterFailure(ctx, s, dst, isMutated(finErr)); rErr != nil {
			recoveryFailure = rErr
		}
	}

	if recoveryFailure != nil {
		return "", fmt.Errorf("ckpt: no loading strategy succeeded: %w", errors.Join(ErrRecovery, recoveryFailure))
	}
	if lastErr != nil {
		return "", fmt.Errorf("ckpt: no loading strategy succeeded: %w", lastErr)
	}
	return "", errors.New("ckpt: no loading strategy succeeded")
}

func wrapRecovery(name, phase string, err error) error {
	if err == nil {
		return fmt.Errorf("ckpt: peer rank unrecoverable in %s %s: %w", name, phase, ErrRecovery)
	}
	if errors.Is(err, ErrRecovery) {
		return err
	}
	return fmt.Errorf("ckpt: unrecoverable in %s %s: %w", name, phase, errors.Join(ErrRecovery, err))
}

func allEqual(xs []string, want string) bool {
	for _, x := range xs {
		if x != want {
			return false
		}
	}
	return true
}

func countNot(xs []string, want string) int {
	n := 0
	for _, x := range xs {
		if x != want {
			n++
		}
	}
	return n
}

var (
	strategyMu       sync.RWMutex
	strategyRegistry = make(map[string]func() Strategy)
)

// RegisterStrategy registers a named strategy factory in the process-wide
// registry. Strategies produced by the registered factory are wrapped so that
// any panic during Prepare, Load, or Finalize is converted into a mutated
// [*StrategyError].
func RegisterStrategy(name string, factory func() Strategy) error {
	if name == "" {
		return errors.New("ckpt: strategy name must not be empty")
	}
	if factory == nil {
		return fmt.Errorf("ckpt: strategy %q factory must not be nil", name)
	}
	strategyMu.Lock()
	defer strategyMu.Unlock()
	if _, exists := strategyRegistry[name]; exists {
		return fmt.Errorf("ckpt: strategy %q is already registered", name)
	}
	strategyRegistry[name] = func() Strategy {
		return safeStrategy{name: name, inner: factory()}
	}
	return nil
}

// LookupStrategy returns the registered factory for name, if present.
func LookupStrategy(name string) (func() Strategy, bool) {
	strategyMu.RLock()
	defer strategyMu.RUnlock()
	f, ok := strategyRegistry[name]
	return f, ok
}

// RegisteredStrategies returns the sorted names of all registered strategies.
func RegisteredStrategies() []string {
	strategyMu.RLock()
	defer strategyMu.RUnlock()
	names := make([]string, 0, len(strategyRegistry))
	for name := range strategyRegistry {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

type safeStrategy struct {
	name  string
	inner Strategy
}

func (s safeStrategy) Name() string {
	if s.inner == nil {
		return s.name
	}
	if n := s.inner.Name(); n != "" {
		return n
	}
	return s.name
}

func (s safeStrategy) Available(ctx context.Context) (ok bool, err error) {
	if s.inner == nil {
		return false, fmt.Errorf("ckpt: registered strategy %q returned nil", s.name)
	}
	return s.inner.Available(ctx)
}

func (s safeStrategy) Prepare(ctx context.Context, dst Target) (err error) {
	if s.inner == nil {
		return &StrategyError{Strategy: s.name, Mutated: false, Err: errors.New("nil strategy")}
	}
	defer func() {
		if r := recover(); r != nil {
			err = &StrategyError{Strategy: s.Name(), Mutated: true, Err: fmt.Errorf("panic in prepare: %v", r)}
		}
	}()
	return s.inner.Prepare(ctx, dst)
}

func (s safeStrategy) Load(ctx context.Context, dst Target) (err error) {
	if s.inner == nil {
		return &StrategyError{Strategy: s.name, Mutated: false, Err: errors.New("nil strategy")}
	}
	defer func() {
		if r := recover(); r != nil {
			err = &StrategyError{Strategy: s.Name(), Mutated: true, Err: fmt.Errorf("panic in load: %v", r)}
		}
	}()
	return s.inner.Load(ctx, dst)
}

func (s safeStrategy) Finalize(ctx context.Context, dst Target) (err error) {
	if s.inner == nil {
		return &StrategyError{Strategy: s.name, Mutated: false, Err: errors.New("nil strategy")}
	}
	defer func() {
		if r := recover(); r != nil {
			err = &StrategyError{Strategy: s.Name(), Mutated: true, Err: fmt.Errorf("panic in finalize: %v", r)}
		}
	}()
	return s.inner.Finalize(ctx, dst)
}

func (s safeStrategy) Abort(ctx context.Context, dst Target) error {
	if s.inner == nil {
		return nil
	}
	return s.inner.Abort(ctx, dst)
}

func (s safeStrategy) Rollback(ctx context.Context) error {
	if s.inner == nil {
		return nil
	}
	return s.inner.Rollback(ctx)
}
