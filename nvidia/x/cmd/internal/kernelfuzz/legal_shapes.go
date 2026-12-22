package kernelfuzz

import (
	"context"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/sancheck"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// ParamBound, LegalShapeSpec, and LegalShape alias [sancheck] so kernelfuzz
// and the sanitizer gate share one canonical legal-shape specification.
type (
	ParamBound     = sancheck.ParamBound
	LegalShapeSpec = sancheck.LegalShapeSpec
	LegalShape     = sancheck.LegalShape
)

// DefaultSanpatchTimeout bounds a single sanpatch-instrumented launch.
const DefaultSanpatchTimeout = sancheck.DefaultSanpatchTimeout

// LegalShapeSet enumerates tested, edge, and fuzzed legal shapes for spec.
func LegalShapeSet(spec LegalShapeSpec, maxCases int) ([]LegalShape, error) {
	return sancheck.LegalShapeSet(spec, maxCases)
}

// DefaultSanpatchConfig returns a [sanpatch.Config] wired with global bounds,
// shared-memory bounds, and barrier divergence hooks.
func DefaultSanpatchConfig(patchCubin []byte) sanpatch.Config {
	return sancheck.DefaultSanpatchConfig(patchCubin)
}

// RunSanpatchLaunch runs fn under a bounded timeout and enforces fail-closed
// [sanpatch.CheckLiveness] on oracle.
func RunSanpatchLaunch(ctx context.Context, timeout time.Duration, oracle *sanpatch.Oracle, fn func(context.Context) error) error {
	return sancheck.RunSanpatchLaunch(ctx, timeout, oracle, fn)
}
