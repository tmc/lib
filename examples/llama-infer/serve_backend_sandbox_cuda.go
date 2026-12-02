//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
)

// kernelSandbox returns the sandbox over b's serving step, built on first
// use. Its probe step compiles serve.cu as the serving step does.
func (b *serveBackend) kernelSandbox() (*kernelSandbox, error) {
	b.sandboxMu.Lock()
	defer b.sandboxMu.Unlock()
	if b.sandbox != nil {
		return b.sandbox, nil
	}
	switch {
	case b.green != nil:
		return nil, errors.New("kernel sandbox: green prefill lanes load their own serve.cu")
	case b.autotuneStop != nil:
		return nil, errors.New("kernel sandbox: the autotune shadow step loads its own serve.cu")
	case b.drafter != nil:
		return nil, errors.New("kernel sandbox: speculative drafting is not supported")
	}
	live := b.step
	snap := *defaultServeSettingsSnapshot()
	snap.Model.WeightDType = "bf16"
	snap.Compiler.PDL = live.pdl
	eng := b.engine
	sb, err := newKernelSandbox([]*serveStep{live}, serveKernelsCUDA, servePhysicalLinesEnabled(), func() (*serveStep, error) {
		return newServeStepWithSettingsIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, 1, &snap, live.iketKernels)
	})
	if err != nil {
		return nil, err
	}
	b.sandbox = sb
	return sb, nil
}

// closeKernelSandbox unloads the generations b's step does not serve.
func (b *serveBackend) closeKernelSandbox() error {
	b.sandboxMu.Lock()
	defer b.sandboxMu.Unlock()
	if b.sandbox == nil {
		return nil
	}
	err := b.sandbox.Close()
	b.sandbox = nil
	return err
}

// serveBackendOf returns srv's bfloat16 continuous serving backend, or nil.
func serveBackendOf(srv *TelemetryServer) *serveBackend {
	if srv == nil {
		return nil
	}
	b, _ := srv.continuousEngine.(*serveBackend)
	return b
}

// applyServeKernelSource installs spec.KernelSource, an edited serve.cu,
// in b's sandbox, checks it, deeply if spec.Deep is set, times it if
// spec.Timing is set, and promotes it. A candidate that fails the check is
// uninstalled and the serving kernels stay.
func applyServeKernelSource(ctx context.Context, ctrl *CandidateController, b *serveBackend, label string, spec CandidateSpec) error {
	sb, err := b.kernelSandbox()
	if err != nil {
		return fmt.Errorf("candidate controller: %w", err)
	}
	c, err := sb.Install(ctx, []byte(spec.KernelSource), label)
	if err != nil {
		return fmt.Errorf("candidate controller: %w", err)
	}
	check := sb.Check
	if spec.Deep {
		check = sb.CheckDeep
	}
	r, err := check(ctx, c)
	if err != nil {
		return fmt.Errorf("candidate controller: %w", errors.Join(err, sb.Uninstall()))
	}
	if !r.Passed {
		ctrl.kernelSwap = &kernelSwapResult{Check: &r, State: sb.Status()}
		return fmt.Errorf("candidate controller: serve.cu candidate failed check: %s%v", r.Reason, errPrefix(sb.Uninstall()))
	}
	if spec.Timing {
		if r, err = sb.Time(ctx, c); err != nil {
			return fmt.Errorf("candidate controller: %w", errors.Join(err, sb.Uninstall()))
		}
	}
	st, err := sb.Promote(ctx, c)
	ctrl.kernelSwap = &kernelSwapResult{Check: &r, State: st}
	if err != nil {
		return fmt.Errorf("candidate controller: %w", errors.Join(err, sb.Uninstall()))
	}
	return nil
}

// errPrefix formats err after a message, or nothing.
func errPrefix(err error) string {
	if err == nil {
		return ""
	}
	return "; " + err.Error()
}
