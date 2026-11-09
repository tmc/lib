//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// initDescriptors sets b up to drive its steps through descriptors when
// opts asks for it.
func (b *serveBackend) initDescriptors(opts serveDescriptorOptions, modelPath string) error {
	if !opts.enabled {
		return nil
	}
	if snapshot := b.step.runtimeSnapshot; snapshot != nil && snapshot.Model.SpecNgram > 0 {
		combined := *snapshot
		combined.Server.ServeDescriptors = true
		if err := combined.Validate(); err != nil {
			return fmt.Errorf("serve descriptors: %w", err)
		}
	}
	if err := b.step.descTracing(); err != nil {
		return fmt.Errorf("serve descriptors: %w", err)
	}
	p := &serveDescPlanner{
		eager: b.step.eager, trace: b.step.iket != nil,
		tiled: b.step.tiled, tile: servePrefillTile,
		correlating: serveLiveCorrelating,
		epoch:       1,
	}
	if opts.logPath != "" {
		hash, err := serveModelHash(modelPath, b.step.cfg)
		if err != nil {
			return fmt.Errorf("serve descriptors: %w", err)
		}
		settings := b.step.descSettings()
		settings.Env = serveSettingsEnv(os.Environ())
		pre, err := newServeDescPreamble(hash, settings)
		if err != nil {
			return err
		}
		if p.log, err = stepdesc.OpenLog(opts.logPath, pre, opts.maxBytes, opts.keep); err != nil {
			return fmt.Errorf("serve descriptors: %w", err)
		}
	}
	b.desc = p
	return nil
}

// runStep runs one step of rows. With descriptors on, the planner writes
// the step's descriptor and the executor runs only that; plan is unused
// then, as initDescriptors refuses request tracing.
func (b *serveBackend) runStep(ctx context.Context, rows []serveRow, outputs []int, plan *serveStepTrace) ([]int32, error) {
	p := b.desc
	if p == nil {
		return b.step.runTraced(ctx, rows, outputs, plan)
	}
	d, err := p.plan(serveDescRows(rows), outputs)
	if err != nil {
		return nil, err
	}
	next, err := b.step.runDescriptor(ctx, d)
	if lerr := p.record(d, next, err); lerr != nil {
		return nil, errors.Join(err, lerr)
	}
	return next, err
}

// runReplayDescriptors replays the descriptor log at path on the model cfg
// names and writes the replay report to stdout as JSON. It fails if the
// log is for another model or settings, or if any sequence diverged.
func runReplayDescriptors(ctx context.Context, cfg Config, path string) error {
	files, err := serveReplayFiles(path)
	if err != nil {
		return fmt.Errorf("replay descriptors: %w", err)
	}
	var readers []io.Reader
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			return fmt.Errorf("replay descriptors: %w", err)
		}
		defer f.Close()
		readers = append(readers, f)
	}
	r := stepdesc.NewLogReader(io.MultiReader(readers...))
	eng, err := GetOrCompileCudaEngine(cfg)
	if err != nil {
		return fmt.Errorf("replay descriptors: cuda initialization: %w", err)
	}
	if eng.weights.DType() != WeightBF16 {
		return errors.New("replay descriptors: needs bfloat16 serving weights")
	}
	hash, err := serveModelHash(cfg.ModelPath, eng.mCfg)
	if err != nil {
		return fmt.Errorf("replay descriptors: %w", err)
	}
	var step *serveStep
	defer func() { _ = step.close() }()
	rep, err := stepdesc.Replay(ctx, r, stepdesc.ExecutorFunc(func(ctx context.Context, d *stepdesc.Descriptor) ([]int32, error) {
		return step.runDescriptor(ctx, d)
	}), func(p stepdesc.Preamble) error {
		var logged serveDescSettings
		if err := json.Unmarshal(p.Settings, &logged); err != nil {
			return fmt.Errorf("log settings: %w", err)
		}
		var err error
		if step, err = newServeStepIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, logged.Slots, false); err != nil {
			return err
		}
		return checkServeDescPreamble(p, hash, step.descSettings())
	})
	if err != nil {
		return fmt.Errorf("replay descriptors: %w", err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(rep); err != nil {
		return err
	}
	if rep.Truncated {
		fmt.Fprintf(os.Stderr, "replay descriptors: the log ends inside step %d's records, as a killed server leaves it; replayed the %d steps before\n", rep.Steps+1, rep.Steps)
	}
	if d := rep.Diverged(); len(d) > 0 {
		return fmt.Errorf("replay descriptors: %d of %d sequences diverged", len(d), len(rep.Seqs))
	}
	return nil
}
