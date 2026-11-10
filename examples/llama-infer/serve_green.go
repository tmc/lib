//go:build !tpu

package main

import (
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudagreen"
)

// With serve.green_decode_sms set, the serving backend splits the device's
// SMs between two green contexts. Decode steps run on the decode partition
// and prefill steps, on a second serving step that shares the weights and
// KV cache but not the activations, run on the prefill partition at the
// same time. Off, prompts are prefilled inside decode steps as before.

// The partitions of a serving green plan, in plan order.
const (
	serveGreenPrefill = iota
	serveGreenDecode
)

// serveGreenPlan carves total SMs of a device of arch, split at granularity
// g, into a prefill and a decode partition, in that order. The decode
// partition gets at least the SMs split asks for, rounded up to the split
// granule; the prefill partition gets the rest of what the device can
// split, at least one granule.
func serveGreenPlan(split servesettings.GreenSplit, arch string, total int, g cudagreen.Granularity) (cudagreen.Plan, error) {
	if split.Off() {
		return cudagreen.Plan{}, fmt.Errorf("serve green plan: no split")
	}
	if total <= 0 {
		return cudagreen.Plan{}, fmt.Errorf("serve green plan: %d SMs", total)
	}
	decode := split.SMs
	if split.Percent > 0 {
		decode = max(1, int(math.Round(split.Percent*float64(total)/100)))
	}
	frac := float64(decode) / float64(total)
	plan, err := cudagreen.ComputePlan(arch, total, g, []cudagreen.Spec{
		serveGreenPrefill: {Role: cudagreen.RoleCompute, Fraction: 1 - frac},
		serveGreenDecode:  {Role: cudagreen.RoleDecode, MinSMs: decode, Fraction: frac},
	})
	if err != nil {
		return cudagreen.Plan{}, fmt.Errorf("serve green plan: %d decode SMs of %d: %w", decode, total, err)
	}
	if err := cudagreen.VerifyPlan(plan); err != nil {
		return cudagreen.Plan{}, fmt.Errorf("serve green plan: %w", err)
	}
	return plan, nil
}

// serveGreenSummary describes plan for the startup log.
func serveGreenSummary(plan cudagreen.Plan) string {
	p, d := plan.Partitions[serveGreenPrefill], plan.Partitions[serveGreenDecode]
	return fmt.Sprintf("serve: green contexts on %s: prefill %d SMs, decode %d SMs, %d of %d SMs unassigned (granule %d)",
		plan.Arch, p.SMs, d.SMs, plan.Unassigned, plan.TotalSMs, plan.Granularity.Granule())
}

// A serveGreenWorker runs at most one goroutine that calls step while
// pending reports work. pending is called with the worker's lock held, so
// work queued before a kick is seen either by the running goroutine or by
// the one the kick starts.
type serveGreenWorker struct {
	pending func() bool
	step    func()

	mu      sync.Mutex
	running bool
	wg      sync.WaitGroup
}

// kick starts the worker unless it is running.
func (w *serveGreenWorker) kick() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.running {
		return
	}
	w.running = true
	w.wg.Add(1)
	go w.loop()
}

func (w *serveGreenWorker) loop() {
	defer w.wg.Done()
	for {
		w.mu.Lock()
		if !w.pending() {
			w.running = false
			w.mu.Unlock()
			return
		}
		w.mu.Unlock()
		w.step()
	}
}

// wait waits for the running goroutine, if any, to find no work.
func (w *serveGreenWorker) wait() { w.wg.Wait() }
