package cudahotswap

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// moduleKernel presents one entry of a loaded image to the replay engine.
type moduleKernel struct {
	image ModuleImage
	entry int
}

func (k moduleKernel) Launch(cfg cudalaunch.Config, args ...any) error {
	return k.image.Launch(k.entry, cfg, args...)
}

func (k moduleKernel) Wait(ctx context.Context, stream *cuda.Stream) error {
	return k.image.Wait(ctx, stream)
}

func (k moduleKernel) replayDevice() *cuda.Device {
	if owner, ok := k.image.(interface{ replayDevice() *cuda.Device }); ok {
		return owner.replayDevice()
	}
	return nil
}

// RecordFixture records a replay fixture for one entry of the selected
// generation, with the contract of Service.RecordFixture. The fixture acquires
// that generation until Close, and is used by naming it in ModuleCheck.Fixtures
// under the same entry.
func (m *Module) RecordFixture(ctx context.Context, entry string, config FixtureConfig) (*Fixture, error) {
	if ctx == nil {
		return nil, errors.New("record module fixture: nil context")
	}
	if m == nil {
		return nil, errors.New("record module fixture: nil module")
	}
	i, ok := m.index[entry]
	if !ok {
		return nil, fmt.Errorf("record module fixture: %q is not an entry of %q", entry, m.name)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s := m.service
	s.requests.RLock()
	defer s.requests.RUnlock()
	s.mutations.Lock()
	defer s.mutations.Unlock()
	if err := s.available(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	full := len(s.fixtures) >= 32
	s.mu.Unlock()
	if full {
		return nil, errors.New("record module fixture: retained fixture limit reached")
	}
	if s.newReplay == nil {
		return nil, errors.New("record module fixture: loader does not provide native replay")
	}
	r := &s.modules
	r.mu.RLock()
	sel := m.current.Load()
	if sel == nil {
		r.mu.RUnlock()
		return nil, errors.New("record module fixture: module is closed")
	}
	g := sel.gen
	g.pins.Add(1)
	r.mu.RUnlock()
	var released atomic.Bool
	release := func() error {
		r.mu.Lock()
		defer r.mu.Unlock()
		if !released.Swap(true) {
			g.pins.Add(-1)
		}
		return r.collectLocked()
	}
	spec := replaySpec{Signature: g.signatures[i], Args: config.Args, Config: config.Launch}
	var bindings []replayDeviceBinding
	for _, b := range config.Buffers {
		spec.Buffers = append(spec.Buffers, replayBuffer{Arg: b.Arg, Bytes: b.Bytes, Stable: b.Stable})
		bindings = append(bindings, replayDeviceBinding{Arg: b.Arg, Slice: b.Buffer})
	}
	for _, o := range config.Outputs {
		spec.Outputs = append(spec.Outputs, replayOutput{Arg: o.Arg, Elem: o.Elem})
	}
	policy := replayPolicy(config.Policy)
	if err := validateReplay(spec, policy); err != nil {
		return nil, errors.Join(err, release())
	}
	backend, err := s.newReplay(m.name, spec, policy, bindings)
	if err == nil && backend == nil {
		err = errors.New("record module fixture: missing replay backend")
	}
	if err != nil {
		return nil, errors.Join(err, release())
	}
	replay, err := recordReplay(ctx, backend, replayArm{Kernel: moduleKernel{g.image, i}, Release: release}, spec, policy)
	f := &Fixture{service: s, state: sel.state, replay: replay, module: m, entry: i}
	s.mu.Lock()
	if s.fixtures == nil {
		s.fixtures = make(map[*Fixture]struct{})
	}
	s.fixtures[f] = struct{}{}
	s.mu.Unlock()
	s.observeError(err)
	return f, err
}
