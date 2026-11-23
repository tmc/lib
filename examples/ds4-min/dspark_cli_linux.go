//go:build linux

package main

import (
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
)

type cudaDSparkPreparedAdapter struct {
	*cudaDSparkDrafter
}

func (a *cudaDSparkPreparedAdapter) PrepareHistory(history []int) error {
	return a.prepare(history)
}

func unwrapCUDAStateSession(b sessionBackend) (*cudaStateAdapter, *cudaRequestState, error) {
	var base *stateSessionBackend
	switch v := b.(type) {
	case *stateSessionBackend:
		base = v
	case *batchStateSessionBackend:
		base = v.stateSessionBackend
	default:
		return nil, nil, fmt.Errorf("dspark-model requires CUDA state session backend: %w", dsv4.ErrUnimplemented)
	}
	if base == nil {
		return nil, nil, dsv4.ErrClosed
	}
	adapter, ok := base.backend.(*cudaStateAdapter)
	if !ok || adapter == nil {
		return nil, nil, fmt.Errorf("dspark-model requires CUDA backend: %w", dsv4.ErrUnimplemented)
	}
	state, ok := base.state.(*cudaRequestState)
	if !ok || state == nil {
		return nil, nil, fmt.Errorf("dspark-model requires CUDA request state: %w", dsv4.ErrUnimplemented)
	}
	return adapter, state, nil
}

func openDSparkCLIController(b sessionBackend, cfg config, log io.Writer) (_ *dsparkCLIController, err error) {
	adapter, state, err := unwrapCUDAStateSession(b)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(cfg.dsparkModel)
	if err != nil {
		return nil, fmt.Errorf("open dspark model: %w", err)
	}
	var weights *cudaDSparkWeights
	var drafter *cudaDSparkDrafter
	var spec *dsv4.Speculator
	cleanupResources := func() error {
		var errs []error
		if spec != nil {
			if e := spec.Close(); e != nil {
				errs = append(errs, e)
			} else {
				spec = nil
			}
		}
		if drafter != nil {
			if e := drafter.Close(); e != nil {
				errs = append(errs, e)
			} else {
				drafter = nil
			}
		}
		if weights != nil {
			if e := weights.Close(); e != nil {
				errs = append(errs, e)
			} else {
				weights = nil
			}
		}
		return errors.Join(errs...)
	}
	defer func() {
		if err != nil {
			err = finishDSparkOpen(err, dsparkCloseFunc(cleanupResources), f)
		}
	}()

	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat dspark model: %w", err)
	}
	sum, err := sha256File(f)
	if err != nil {
		return nil, fmt.Errorf("hash dspark model: %w", err)
	}
	model, err := readDSparkModel(f, info.Size(), sum)
	if err != nil {
		return nil, err
	}
	weights, err = newCUDADSparkWeights(adapter.runtime.device, model)
	if err != nil {
		return nil, err
	}
	drafter, spec, err = newCUDADSparkSpeculator(adapter, state, weights, defaultDSparkConfidence)
	if err != nil {
		return nil, err
	}
	// Release the initial speculator wrapper without closing drafter.verifier;
	// runSpeculativeDecode constructs its own stop-filtered Speculator when
	// running greedy mode.
	if err := spec.Close(); err != nil {
		return nil, err
	}
	spec = nil

	seededSampling := os.Getenv("DS4_CUDA_DSPARK_SEEDED_SAMPLING") == "1"
	incomingGreedy := cfg.sampling.Temperature == 0 && os.Getenv("DS4_CUDA_DSPARK_INCOMING_GREEDY") == "1"
	incomingSampled := cfg.sampling.Temperature > 0 && os.Getenv("DS4_CUDA_DSPARK_INCOMING_SAMPLED") == "1"
	if incomingSampled && !seededSampling {
		return nil, errors.New("dspark incoming sampled requires same-seed sampling")
	}
	var incoming func([]int, int, int) ([]int, error)
	if incomingGreedy || incomingSampled {
		if !drafter.verifier.exactGrouped {
			return nil, errors.New("dspark incoming decode requires the exact grouped verifier")
		}
		incoming = drafter.proposeIncoming
	}

	if err := finishDSparkOpen(nil, dsparkCloseFunc(cleanupResources), f); err != nil {
		return nil, err
	}

	maxDrafts := min(cfg.dsparkDraftTokens, model.block)
	if log != nil {
		fmt.Fprintf(log, "ds4-min: dspark loaded %s (sha256=%s stages=%d block=%d max_draft=%d grouped=%v)\n",
			cfg.dsparkModel, model.sha256[:12], model.stages, model.block, maxDrafts, drafter.verifier.batched)
	}
	return &dsparkCLIController{
		verifier:       drafter.verifier,
		drafter:        &cudaDSparkPreparedAdapter{cudaDSparkDrafter: drafter},
		maxDrafts:      maxDrafts,
		incoming:       incoming,
		seededSampling: seededSampling,
		closeOwner:     cleanupResources,
	}, nil
}

type dsparkCloseFunc func() error

func (f dsparkCloseFunc) Close() error { return f() }
