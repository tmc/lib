package cudalayer

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// A DecodeOption configures [NewLlamaDecodeMegakernelGPU] and
// [NewLlamaDecodeMegakernelGPUBenchmark].
type DecodeOption func(*decodeOptions)

type decodeOptions struct {
	stream *cuda.Stream
	sms    int
}

// WithDecodeStream runs the runner's kernel launches on s, in s's device's
// context, instead of on a stream of the runner's own, with a persistent
// grid of sms CTAs: one per SM that work on s may use. s must belong to
// the runner's device. A stream from [cuda.Device.NewGreenStream] confines
// the runner to that green context's SMs, and sms must then be the green
// context's SM count, or the grid barrier waits for CTAs that cannot be
// resident. The runner does not close s.
func WithDecodeStream(s *cuda.Stream, sms int) DecodeOption {
	return func(o *decodeOptions) {
		o.stream, o.sms = s, sms
	}
}

// decodeSetup applies opts to cfg for dev, whose SM count is devSMs (zero
// if unknown), and returns the stream to adopt, or nil to create one, and
// the number of SMs the runner's launches may use.
func decodeSetup(dev *cuda.Device, devSMs int, cfg LlamaDecodeConfig, opts []DecodeOption) (LlamaDecodeConfig, *cuda.Stream, int, error) {
	var o decodeOptions
	for _, opt := range opts {
		opt(&o)
	}
	if o.stream == nil {
		if devSMs > 0 && cfg.GridCTAs >= 48 {
			cfg.GridCTAs = devSMs
		}
		return cfg, nil, devSMs, nil
	}
	if o.stream.Device() != dev {
		return cfg, nil, 0, errors.New("cudalayer: decode stream belongs to another device")
	}
	if o.sms <= 0 || o.sms > 256 {
		return cfg, nil, 0, fmt.Errorf("%w: decode stream SM count %d outside [1, 256]", ErrInvalidConfig, o.sms)
	}
	cfg.GridCTAs = o.sms
	return cfg, o.stream, o.sms, nil
}

// streamSMs returns the SMs work on s may use, as the driver reports them
// for s: its green context's, or else its device's. Drivers before CUDA
// 13.1 lack cuStreamGetDevResource, so it asks the stream for its green
// context instead.
func streamSMs(s *cuda.Stream) (int, error) {
	n := 0
	err := s.WithHandle(func(raw driver.Stream) error {
		return s.Device().WithContext(func() error {
			if driver.Has("cuStreamGetDevResource") {
				res, err := raw.DevResource(driver.DevResourceTypeSm)
				n = int(res.Sm().SmCount)
				return err
			}
			_, green, err := raw.CtxV2()
			if err != nil {
				return err
			}
			if green == 0 {
				n, err = s.Device().MultiprocessorCount()
				return err
			}
			res, err := green.DevResource(driver.DevResourceTypeSm)
			n = int(res.Sm().SmCount)
			return err
		})
	})
	if err != nil {
		return 0, fmt.Errorf("cudalayer: decode stream SM count: %w", err)
	}
	return n, nil
}

// residentGrid returns the most CTAs of fn, in blocks of threads, that sms
// SMs of dev hold at once: the largest grid whose barrier can complete.
func residentGrid(dev *cuda.Device, fn *cuda.Kernel, threads, sms int) (int, error) {
	if sms <= 0 {
		return 0, fmt.Errorf("%w: unknown SM count", ErrInvalidConfig)
	}
	var perSM int32
	err := dev.WithContext(func() error {
		var err error
		perSM, err = fn.Raw().MaxActiveBlocksPerMultiprocessor(int32(threads), 0)
		return err
	})
	if err != nil {
		return 0, fmt.Errorf("cudalayer: occupancy: %w", err)
	}
	return int(perSM) * sms, nil
}

// checkResident refuses a grid of more than maxGrid CTAs. The
// megakernel's grid barrier waits for every CTA, so a CTA that cannot be
// resident until the others finish would stall the grid until the
// barrier timeout aborts it.
func checkResident(cfg LlamaDecodeConfig, maxGrid int) error {
	if cfg.GridCTAs > maxGrid {
		return fmt.Errorf("%w: grid of %d CTAs of %d threads exceeds the %d that can be resident at once", ErrInvalidConfig, cfg.GridCTAs, cfg.ThreadsPerCTA, maxGrid)
	}
	return nil
}

// A decodeStream is where a runner's launches go: a [cuda.Stream].
type decodeStream interface {
	WithHandle(func(driver.Stream) error) error
	Synchronize(context.Context) error
	Close() error
}

// A decodeKernel is the runner's compiled megakernel: a [cuda.Kernel].
type decodeKernel interface {
	LaunchEx(config *driver.LaunchConfig, args []unsafe.Pointer) error
}

// launch runs one step of the megakernel on g's stream and waits for it.
// It is the runner's only launch: every step goes through it. It refuses
// a grid that cannot be resident at once, and launches it cooperatively,
// so that the driver refuses one too rather than start a grid whose
// barrier cannot complete.
func (g *LlamaDecodeMegakernelGPU) launch(ctx context.Context, args []unsafe.Pointer) error {
	if err := checkResident(g.cfg, g.maxGrid); err != nil {
		return err
	}
	attrs := []driver.LaunchAttribute{cudalaunch.CooperativeAttr(true)}
	if err := g.stream.WithHandle(func(raw driver.Stream) error {
		return g.fn.LaunchEx(&driver.LaunchConfig{
			GridDim:  driver.Dim3{X: uint32(g.cfg.GridCTAs), Y: 1, Z: 1},
			BlockDim: driver.Dim3{X: uint32(g.cfg.ThreadsPerCTA), Y: 1, Z: 1},
			HStream:  raw,
			Attrs:    attrs,
		}, args)
	}); err != nil {
		return fmt.Errorf("cudalayer: launch %s: %w", g.entry, err)
	}
	if err := g.stream.Synchronize(ctx); err != nil {
		return fmt.Errorf("cudalayer: synchronize: %w", err)
	}
	return nil
}
