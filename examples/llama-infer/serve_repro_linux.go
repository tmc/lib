//go:build linux && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/tmc/lib/examples/internal/stepreproducer"
	fr "github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

// runReplayReproducer replays the step reproducer bundle at path on the
// model cfg names: it builds the step the reproducer's settings describe,
// restores the KV state, checks the KV and input hashes, and times one
// warm-up run and then two blocks of runs of the step. It writes the
// report to stdout as JSON. A hash that does not match refuses the replay
// before any step is timed.
func runReplayReproducer(ctx context.Context, cfg Config, path string, runs int, delay time.Duration) error {
	if runs <= 0 {
		return fmt.Errorf("replay reproducer: %d runs per block", runs)
	}
	if delay < 0 || delay > time.Second {
		return fmt.Errorf("replay reproducer: test delay %v out of range", delay)
	}
	r, pages, err := stepreproducer.Load(path)
	if err != nil {
		return fmt.Errorf("replay reproducer: refused: %w", err)
	}
	var set stepreproducer.Settings
	if err := json.Unmarshal(r.Settings, &set); err != nil {
		return fmt.Errorf("replay reproducer: settings: %w", err)
	}
	eng, err := GetOrCompileCudaEngine(cfg)
	if err != nil {
		return fmt.Errorf("replay reproducer: cuda initialization: %w", err)
	}
	if eng.weights.DType() != WeightBF16 {
		return errors.New("replay reproducer: needs bfloat16 serving weights")
	}
	modelHash, err := serveModelHash(cfg.ModelPath, eng.mCfg)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	weights, err := stepreproducer.WeightsHash(modelHash)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	step, err := newServeStepWithSettingsIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, set.Slots, &set.Snapshot, set.IKETKernels)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	defer step.close()
	if delay > 0 {
		if step.stepDelay, err = step.newFlightDelay(0, uint64(delay)); err != nil {
			return fmt.Errorf("replay reproducer: %w", err)
		}
		defer step.stepDelay.close()
	}
	plan, err := stepreproducer.PlanReplay(r, step.slots, min(step.prefillRows, step.maxRows))
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}

	// Restore the KV state the step reads and check it.
	ranges, err := stepreproducer.KVRanges(stepreproducer.Spans(r, plan.Slots), step.kvLayout)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	shadow := stepreproducer.NewShadow(step.slots, step.cfg.MaxSeqLen)
	switch r.KVSource {
	case fr.KVPages:
		err = step.writeKV(ranges, pages)
	case fr.KVPrefill:
		for _, rows := range plan.Rebuild {
			if _, err = step.run(ctx, serveRowsOf(rows), nil); err != nil {
				break
			}
			shadow.Write(rows)
		}
	}
	if err != nil {
		return fmt.Errorf("replay reproducer: restore kv: %w", err)
	}
	h := sha256.New()
	if err := step.readKV(ranges, h); err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	kvHash := hex.EncodeToString(h.Sum(nil))
	if kvHash != r.KVHash {
		return fmt.Errorf("replay reproducer: refused: %w: kv hash %s after %s restore, recorded %s", fr.ErrReproducerMismatch, kvHash, r.KVSource, r.KVHash)
	}

	// Recompute the input hash from what this replay loaded.
	rows := serveRowsOf(plan.Rows)
	sh, err := step.layout(rows, plan.Outputs)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	module, err := step.serveModuleHash()
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	settings, err := stepreproducer.NewSettings(step.slots, step.iketKernels, step.runtimeSnapshot)
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	graphKey := serveGraphKey(sh.rows, sh.outputs, sh.singles, sh.tiles)
	loaded, _, err := stepreproducer.Build(plan.Rows, plan.Outputs, shadow, stepreproducer.Meta{
		StepID: r.StepID, KVSource: r.KVSource, KVFile: r.KVFile, KVHash: kvHash,
		GraphKey: graphKey, Eager: r.Eager,
		Kernels:     step.serveReproKernels(sh, module),
		WeightsHash: weights, DType: serveReproDType(step.fp8), Settings: settings,
		StepTimeNs: r.StepTimeNs, Cause: r.Cause, Tracing: r.Tracing,
	})
	if err != nil {
		return fmt.Errorf("replay reproducer: %w", err)
	}
	if loaded.InputHash != r.InputHash {
		return fmt.Errorf("replay reproducer: refused: %w: input hash %s, recorded %s; differs in %s", fr.ErrReproducerMismatch, loaded.InputHash, r.InputHash, stepreproducer.Diff(r, loaded))
	}

	ctl := &serveStepControl{eager: r.Eager, correlating: serveCorrelateOff, graphKey: graphKey}
	timed := func() (int64, error) {
		if _, err := step.runWith(ctx, rows, plan.Outputs, nil, nil, ctl); err != nil {
			return 0, err
		}
		return int64(step.lastHostEndNs - step.lastHostStartNs), nil
	}
	if _, err := timed(); err != nil {
		return fmt.Errorf("replay reproducer: warm-up: %w", err)
	}
	rep := stepreproducer.NewReport(r)
	for b := range rep.Blocks {
		for range runs {
			ns, err := timed()
			if err != nil {
				return fmt.Errorf("replay reproducer: block %d: %w", b, err)
			}
			rep.Blocks[b] = append(rep.Blocks[b], ns)
		}
	}
	if err := stepreproducer.Summarize(rep); err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(rep)
}

func serveRowsOf(rows []stepreproducer.Row) []serveRow {
	rs := make([]serveRow, len(rows))
	for i, r := range rows {
		rs[i] = serveRow{token: r.Token, slot: r.Slot, pos: r.Pos, prompt: r.Prompt}
	}
	return rs
}
