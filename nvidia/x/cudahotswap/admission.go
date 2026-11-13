package cudahotswap

import "github.com/tmc/lib/nvidia/x/cudaadmit"

// Every admission point goes through these two functions, so a clause
// registered with cudaadmit.Default runs at load, bind and swap alike.

// admitLoad admits c's module before it loads: the clauses registered with
// [cudaadmit.Default], with c's PTX as the image and, when c was compiled
// to native code, its CUBIN as the native image.
func admitLoad(c *Compilation) error {
	native, err := c.CUBIN()
	if err != nil {
		native = nil // a loader that does not compile to native code
	}
	return cudaadmit.Admit(cudaadmit.Subject{Point: cudaadmit.Load, Kernel: c.Entry, Image: []byte(c.PTX), Native: native})
}

// checkBinding admits contract c's kernel bound to args at point: the
// clauses registered with [cudaadmit.Default], then c's own.
func checkBinding(point cudaadmit.Point, c Contract, cfg GraphLaunchConfig, args []any) error {
	return cudaadmit.Admit(cudaadmit.Subject{Point: point, Kernel: c.Kernel, Args: args}, c.Clauses(cfg.Identity)...)
}
