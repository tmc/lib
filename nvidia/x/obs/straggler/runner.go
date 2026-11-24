package straggler

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
)

// WorkloadBackend executes straggler workloads on GPUs.
// Tests can supply a deterministic in-memory implementation without CUDA hardware.
type WorkloadBackend interface {
	// Devices returns the visible GPUs on this node.
	Devices(ctx context.Context) ([]DeviceIdentity, error)
	// RunWorkload executes a single workload on dev and returns its window samples.
	RunWorkload(ctx context.Context, dev DeviceIdentity, workload Workload, cfg RunConfig) (GPURun, error)
}

// RunAll discovers GPUs from backend, filters them by cfg.Devices (when non-empty),
// and runs each enabled workload concurrently across all selected GPUs (one
// goroutine per GPU with no inter-GPU communication).
func RunAll(ctx context.Context, backend WorkloadBackend, cfg RunConfig) ([]GPURun, error) {
	if backend == nil {
		return nil, errors.New("straggler: nil workload backend")
	}
	if cfg.Window <= 0 {
		cfg.Window = DefaultRunConfig().Window
	}

	devs, err := backend.Devices(ctx)
	if err != nil {
		return nil, fmt.Errorf("straggler: list devices: %w", err)
	}
	if len(devs) == 0 {
		return nil, errors.New("straggler: no GPUs found")
	}

	selected := filterDevices(devs, cfg.Devices)
	if len(selected) == 0 {
		return nil, fmt.Errorf("straggler: none of requested devices %v found", cfg.Devices)
	}
	if cfg.Node != "" {
		for i := range selected {
			if selected[i].Node == "" {
				selected[i].Node = cfg.Node
			}
		}
	}

	var allRuns []GPURun
	for _, w := range AllWorkloads() {
		if cfg.DurationFor(w) <= 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		results := make([]GPURun, len(selected))
		errs := make([]error, len(selected))
		var wg sync.WaitGroup
		for i, dev := range selected {
			wg.Add(1)
			go func(idx int, d DeviceIdentity) {
				defer wg.Done()
				run, runErr := backend.RunWorkload(ctx, d, w, cfg)
				if runErr != nil {
					errs[idx] = fmt.Errorf("gpu %d (%s): %w", d.GPU, w, runErr)
					return
				}
				if run.Device.Node == "" {
					run.Device.Node = d.Node
				}
				if run.Device.GPU == 0 && d.GPU != 0 {
					run.Device.GPU = d.GPU
				}
				mergeIdentity(&run.Device, d)
				run.Workload = w
				results[idx] = run
			}(i, dev)
		}
		wg.Wait()

		var joined []error
		for _, e := range errs {
			if e != nil {
				joined = append(joined, e)
			}
		}
		if len(joined) > 0 {
			return nil, fmt.Errorf("straggler: workload %s: %w", w, errors.Join(joined...))
		}
		allRuns = append(allRuns, results...)
	}

	return allRuns, nil
}

func filterDevices(devs []DeviceIdentity, want []int) []DeviceIdentity {
	if len(want) == 0 {
		out := append([]DeviceIdentity(nil), devs...)
		sort.Slice(out, func(i, j int) bool { return out[i].GPU < out[j].GPU })
		return out
	}
	allow := make(map[int]bool, len(want))
	for _, id := range want {
		allow[id] = true
	}
	var out []DeviceIdentity
	for _, d := range devs {
		if allow[d.GPU] {
			out = append(out, d)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].GPU < out[j].GPU })
	return out
}
