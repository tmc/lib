package cudamega

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// ErrInvalidConfig reports an invalid cooperative grid or Llama decode
// megakernel configuration.
var ErrInvalidConfig = errors.New("cudamega: invalid configuration")

// CooperativeGrid describes an occupancy-bounded persistent CTA grid whose
// blocks can all reside simultaneously on the device across grid-wide barriers.
//
// The zero value is not usable; construct one with [PrepareCooperativeGrid].
type CooperativeGrid struct {
	CTAs                uint32
	ThreadsPerCTA       uint32
	SharedBytes         uint32
	MaxActivePerSM      int
	MultiProcessorCount int
}

// MaxResidentCTAs returns the hardware residency ceiling
// MaxActivePerSM * MultiProcessorCount.
func (g CooperativeGrid) MaxResidentCTAs() uint32 {
	if g.MaxActivePerSM <= 0 || g.MultiProcessorCount <= 0 {
		return 0
	}
	return uint32(g.MaxActivePerSM * g.MultiProcessorCount)
}

// Validate checks that g is a non-empty occupancy-bounded cooperative grid.
func (g CooperativeGrid) Validate() error {
	if g.MaxActivePerSM <= 0 || g.MultiProcessorCount <= 0 {
		return fmt.Errorf("cudamega: cooperative grid requires positive maxActivePerSM (%d) and multiProcessorCount (%d): %w",
			g.MaxActivePerSM, g.MultiProcessorCount, ErrInvalidConfig)
	}
	if g.ThreadsPerCTA < 32 || g.ThreadsPerCTA > 1024 || g.ThreadsPerCTA%32 != 0 || g.ThreadsPerCTA&(g.ThreadsPerCTA-1) != 0 {
		return fmt.Errorf("cudamega: threadsPerCTA %d must be a power-of-two multiple of 32 in [32, 1024]: %w",
			g.ThreadsPerCTA, ErrInvalidConfig)
	}
	maxRes := g.MaxResidentCTAs()
	if g.CTAs == 0 || g.CTAs > maxRes {
		return fmt.Errorf("cudamega: requested %d CTAs outside residency bound [1, %d] (%d blocks/SM * %d SMs): %w: %w",
			g.CTAs, maxRes, g.MaxActivePerSM, g.MultiProcessorCount, ErrInvalidConfig, cudaerrors.ErrUnsupported)
	}
	return nil
}

// Admission returns the [Admission] corresponding to g.
func (g CooperativeGrid) Admission() Admission {
	shared := g.SharedBytes
	if shared == 0 {
		shared = 256
	}
	return Admission{
		ResidentCTAs:  g.CTAs,
		WorkerThreads: g.ThreadsPerCTA,
		SharedBytes:   shared,
	}
}

// PrepareCooperativeGrid bounds and validates a persistent cooperative grid
// against the per-SM occupancy limit from cudaOccupancyMaxActiveBlocksPerMultiprocessor
// and the device's multiprocessor count. When requestedCTAs is zero, the full
// resident ceiling maxActivePerSM * multiProcessorCount is selected; when
// requestedCTAs exceeds the resident ceiling, PrepareCooperativeGrid returns an
// error wrapping [ErrInvalidConfig] and [cudaerrors.ErrUnsupported] instead of
// admitting a grid that would deadlock at a grid-wide barrier.
func PrepareCooperativeGrid(requestedCTAs, threadsPerCTA, sharedBytes uint32, maxActivePerSM, multiProcessorCount int) (CooperativeGrid, error) {
	if maxActivePerSM <= 0 || multiProcessorCount <= 0 {
		return CooperativeGrid{}, fmt.Errorf("cudamega: cooperative grid requires positive maxActivePerSM (%d) and multiProcessorCount (%d): %w",
			maxActivePerSM, multiProcessorCount, ErrInvalidConfig)
	}
	maxRes := uint32(maxActivePerSM * multiProcessorCount)
	ctas := requestedCTAs
	if ctas == 0 {
		ctas = maxRes
	}
	g := CooperativeGrid{
		CTAs:                ctas,
		ThreadsPerCTA:       threadsPerCTA,
		SharedBytes:         sharedBytes,
		MaxActivePerSM:      maxActivePerSM,
		MultiProcessorCount: multiProcessorCount,
	}
	if err := g.Validate(); err != nil {
		return CooperativeGrid{}, err
	}
	return g, nil
}
