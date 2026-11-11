package cudalayer

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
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
// if unknown), and returns the stream to adopt, or nil to create one.
func decodeSetup(dev *cuda.Device, devSMs int, cfg LlamaDecodeConfig, opts []DecodeOption) (LlamaDecodeConfig, *cuda.Stream, error) {
	var o decodeOptions
	for _, opt := range opts {
		opt(&o)
	}
	if o.stream == nil {
		if devSMs > 0 && cfg.GridCTAs >= 48 {
			cfg.GridCTAs = devSMs
		}
		return cfg, nil, nil
	}
	if o.stream.Device() != dev {
		return cfg, nil, errors.New("cudalayer: decode stream belongs to another device")
	}
	if o.sms <= 0 || o.sms > 256 {
		return cfg, nil, fmt.Errorf("%w: decode stream SM count %d outside [1, 256]", ErrInvalidConfig, o.sms)
	}
	cfg.GridCTAs = o.sms
	return cfg, o.stream, nil
}

// A decodeStream is where a runner's launches go: a [cuda.Stream].
type decodeStream interface {
	WithHandle(func(driver.Stream) error) error
	Synchronize(context.Context) error
	Close() error
}

// A decodeKernel is the runner's compiled megakernel: a [cuda.Kernel].
type decodeKernel interface {
	Launch(grid, block [3]uint32, sharedBytes uint32, stream driver.Stream, args []unsafe.Pointer) error
}

// launch runs one step of the megakernel on g's stream and waits for it.
// It is the runner's only launch: every step goes through it.
func (g *LlamaDecodeMegakernelGPU) launch(ctx context.Context, args []unsafe.Pointer) error {
	if err := g.stream.WithHandle(func(raw driver.Stream) error {
		return g.fn.Launch(
			[3]uint32{uint32(g.cfg.GridCTAs), 1, 1},
			[3]uint32{uint32(g.cfg.ThreadsPerCTA), 1, 1},
			0,
			raw,
			args,
		)
	}); err != nil {
		return fmt.Errorf("cudalayer: launch %s: %w", g.entry, err)
	}
	if err := g.stream.Synchronize(ctx); err != nil {
		return fmt.Errorf("cudalayer: synchronize: %w", err)
	}
	return nil
}
