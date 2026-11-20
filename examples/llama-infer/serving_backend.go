//go:build !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

var errServingBackendUnavailable = errors.New("serving backend unavailable")

// servingBackend owns request state and device resources used by the serving
// scheduler. PrefillBatch and DecodeBatch return one result per request, in
// order. They observe cancellation before submission; after submission they
// wait for device completion before publishing results or releasing state.
// Close is called only after the scheduler has drained all requests.
// checkGenericServing refuses settings that only the bfloat16 serving
// backend implements. The generic backend serves other weight dtypes; without
// this check it would run without a requested step log, prefix cache or
// green-context SM split and report nothing.
func checkGenericServing(dtype WeightDType, s *servesettings.Snapshot) error {
	if s == nil {
		return nil
	}
	t, err := effectiveServeTracingSettings(s)
	if err != nil {
		return err
	}
	green, err := servesettings.ParseGreenSplit(s.Scheduler.GreenDecodeSMs)
	if err != nil {
		return err
	}
	switch {
	case s.Compiler.FP8Exact:
		return fmt.Errorf("serve.fp8_exact requires the CUDA M8 backend, not %s", dtype)
	case t.StepLogPath != "":
		return fmt.Errorf("serve.step_log_path requires bfloat16 serving weights, not %s", dtype)
	case s.Prefill.PrefixCache:
		return fmt.Errorf("serve.prefix_cache requires bfloat16 serving weights, not %s", dtype)
	case s.Model.NVFP4KV:
		return fmt.Errorf("kv.nvfp4_enabled requires bfloat16 serving weights, not %s", dtype)
	case !green.Off():
		return fmt.Errorf("serve.green_decode_sms requires bfloat16 serving weights, not %s", dtype)
	}
	return nil
}

type servingBackend interface {
	continuousbatch.Backend
	continuousbatch.BatchPrefiller
	Close()
}

type servingPrefixCache interface {
	prefixCacheMetrics() (PrefixCacheMetrics, bool)
}

func newServingScheduler(backend servingBackend, cfg continuousbatch.Config) (*continuousbatch.Scheduler, error) {
	if backend == nil {
		return nil, errServingBackendUnavailable
	}
	if observer, ok := backend.(interface {
		observeRequest(continuousbatch.RequestObservation)
	}); ok {
		previous := cfg.ObserveRequest
		cfg.ObserveRequest = func(o continuousbatch.RequestObservation) {
			observer.observeRequest(o)
			if previous != nil {
				previous(o)
			}
		}
	}
	return continuousbatch.New(backend, cfg)
}
