package hotswap

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/launchcheck"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// Every admission point goes through these two functions, so a clause
// registered with kernel.Default runs at load, bind and swap alike.

// admitLoad admits c's module before it loads: the clauses registered with
// [kernel.Default], with c's PTX as the image and, when c was compiled
// to native code, its CUBIN as the native image. Native NVRTC staging
// requires that the checked PTX and CUBIN share compiler custody.
// A custom loader remains responsible for the artifact it loads.
func admitLoad(c *Compilation) error {
	return admitLoadEntries(c, []string{c.Entry})
}

func admitLoadEntries(c *Compilation, entries []string) error {
	native, err := checkNativeEntries(c, entries)
	if err != nil {
		return fmt.Errorf("admit load: %w", err)
	}
	return kernel.Admit(kernel.Subject{Point: kernel.Load, Kernel: c.Entry, Image: []byte(c.PTX), Native: native})
}

func checkNativeEntries(c *Compilation, entries []string) ([]byte, error) {
	if c == nil || c.loader == nil && c.native == nil {
		return c.nativeImage()
	}
	for _, entry := range entries {
		if err := kernelcheck.CheckPTX([]byte(c.PTX), entry); err != nil {
			return nil, err
		}
	}
	native, err := c.CUBIN()
	if err != nil {
		return nil, fmt.Errorf("static admission: %w", err)
	}
	return native, nil
}

// checkBinding admits contract c's kernel bound to args at point: the
// clauses registered with [kernel.Default], then c's own.
func checkBinding(point kernel.Point, c Contract, cfg GraphLaunchConfig, args []any) error {
	if err := launchcheck.Grid(uint64(cfg.Grid.X), uint64(cfg.Grid.Y), uint64(cfg.Grid.Z)); err != nil {
		return fmt.Errorf("%s launch: %w", point, err)
	}
	return kernel.Admit(kernel.Subject{Point: point, Kernel: c.Kernel, Args: args}, c.Clauses(cfg.Identity)...)
}
