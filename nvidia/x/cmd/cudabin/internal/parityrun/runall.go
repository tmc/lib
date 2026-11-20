package parityrun

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// A Plan is everything one verify re-runs.
type Plan struct {
	Subjects []Subject
	Oracles  []Oracle
	Cases    []Case
	// CPUParallel bounds concurrent CPU oracle processes; zero means 1.
	CPUParallel int
}

// A Result holds the fresh outputs of a Plan.
type Result struct {
	// DeviceName and GPUDriver are what the GPU runs observed.
	DeviceName string
	GPUDriver  string
	// Driver is the digest of the driver that ran.
	Driver string
	// Subjects maps subject -> case -> call -> outputs.
	Subjects map[string]map[string]map[int][]Tensor
	// Oracles maps oracle -> case -> outputs.
	Oracles map[string]map[string][]Tensor
	// Ports maps each ported subject to whether its port re-applied to
	// its original and gave its recorded digest. A subject whose port
	// fails is not run; the caller reports the mismatch.
	Ports map[string]bool
	// EnvObserved maps each subject that ran to the environment it
	// observed (SLICE1 §20.6). It is the same on every case.
	EnvObserved map[string]*receipt.EnvObserved
}

// RunPlan runs every subject and oracle on every case. GPU runs go one at
// a time; CPU oracles run alongside them. The first run error stops the
// GPU sequence and is returned; a run error is never folded into a
// result.
func (r *Runner) RunPlan(ctx context.Context, p Plan) (*Result, error) {
	res := &Result{
		Driver:   r.DriverDigest(),
		Subjects: make(map[string]map[string]map[int][]Tensor),
		Oracles:  make(map[string]map[string][]Tensor),
		Ports:    make(map[string]bool),

		EnvObserved: make(map[string]*receipt.EnvObserved),
	}
	var mu sync.Mutex
	device := func(info *Info) error {
		mu.Lock()
		defer mu.Unlock()
		if res.DeviceName == "" {
			res.DeviceName, res.GPUDriver = info.DeviceName, info.GPUDriver
			return nil
		}
		if info.DeviceName != res.DeviceName || info.GPUDriver != res.GPUDriver {
			return fmt.Errorf("runs saw device %q (driver %s) and %q (driver %s)",
				res.DeviceName, res.GPUDriver, info.DeviceName, info.GPUDriver)
		}
		return nil
	}

	var runnable []Subject
	for _, s := range p.Subjects {
		if _, err := port(r.opts.Files, &s); err != nil {
			if errors.Is(err, ErrNoFile) {
				return nil, err
			}
			res.Ports[s.ID] = false
			continue
		}
		if s.Original != "" {
			res.Ports[s.ID] = true
		}
		runnable = append(runnable, s)
		res.Subjects[s.ID] = make(map[string]map[int][]Tensor)
	}
	for _, o := range p.Oracles {
		res.Oracles[o.ID] = make(map[string][]Tensor)
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	var errs []error
	fail := func(err error) {
		mu.Lock()
		errs = append(errs, err)
		mu.Unlock()
		cancel()
	}
	sem := make(chan struct{}, max(p.CPUParallel, 1))
	for _, o := range p.Oracles {
		if o.Device != "cpu" {
			continue
		}
		for _, c := range p.Cases {
			wg.Add(1)
			go func() {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				if ctx.Err() != nil {
					return
				}
				outs, _, err := r.RunOracle(ctx, o, c)
				if err != nil {
					fail(err)
					return
				}
				mu.Lock()
				res.Oracles[o.ID][c.ID] = outs
				mu.Unlock()
			}()
		}
	}

	gpu := func() error {
		for _, c := range p.Cases {
			for _, o := range p.Oracles {
				if o.Device == "cpu" {
					continue
				}
				outs, info, err := r.RunOracle(ctx, o, c)
				if err != nil {
					return err
				}
				if err := device(info); err != nil {
					return err
				}
				mu.Lock()
				res.Oracles[o.ID][c.ID] = outs
				mu.Unlock()
			}
			for _, s := range runnable {
				outs, info, err := r.RunSubject(ctx, s, c)
				if err != nil {
					return err
				}
				if err := device(info); err != nil {
					return err
				}
				obs, err := ObserveEnv(info, s.Env)
				if err != nil {
					return fmt.Errorf("subject %s on %s: %w", s.ID, c.ID, err)
				}
				mu.Lock()
				res.Subjects[s.ID][c.ID] = outs
				res.EnvObserved[s.ID] = obs
				mu.Unlock()
			}
		}
		return nil
	}
	if err := gpu(); err != nil {
		fail(err)
	}
	wg.Wait()
	if len(errs) > 0 {
		// Report the first cause, not the cancellations it caused.
		return nil, errs[0]
	}
	return res, nil
}
