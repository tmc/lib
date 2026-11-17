package mega

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

var _ timing.Background = (*TileBackground)(nil)

// BackgroundKernelDigest returns a digest of [BackgroundKernelSource],
// which keys the tile's measured block times in
// github.com/tmc/lib/nvidia/x/corun: a block time measured on other
// source does not bound this one.
func BackgroundKernelDigest() string {
	sum := sha256.Sum256([]byte(BackgroundKernelSource()))
	return hex.EncodeToString(sum[:8])
}

// A TileDevice runs the background tile kernel, [BackgroundKernelSource],
// on its own SMs, such as a green context's.
type TileDevice interface {
	// Launch zeroes the tile's words and launches it, each CTA running
	// up to budget blocks. It does not wait.
	Launch(budget uint64) error
	// Yield sets the yield word of the running launch.
	Yield() error
	// Wait waits for the launch to finish and returns the blocks its
	// CTAs ran and the abort word. It returns when ctx ends, whether or
	// not the launch has, so that a caller's deadline always fires.
	Wait(ctx context.Context) (blocks uint64, abort uint32, err error)
}

// ErrBudgetSpent reports a background tile whose CTAs ran out of blocks
// before Stop asked them to yield, so that the window it reports was
// partly idle and its rate is too low.
var ErrBudgetSpent = errors.New("cudamega: background tile spent its budget before stop")

// A TileBackground is a github.com/tmc/lib/nvidia/x/corun.Background that
// runs the tile on a [TileDevice]. Its work is in FLOPs and its time in microseconds of the host clock,
// from Launch to the end of Wait, so it includes the launch and the last
// block, which a yield cannot cut short.
type TileBackground struct {
	Device     TileDevice
	CTAs       int           // CTAs per launch
	BlockFLOPs int64         // FLOPs of one CTA's block
	Budget     uint64        // blocks per CTA, enough to outlast a segment
	Window     time.Duration // length of a Solo window

	Now   func() time.Time                                 // nil means time.Now
	Sleep func(ctx context.Context, d time.Duration) error // nil sleeps on a timer

	start   time.Time
	running bool
}

func (b *TileBackground) now() time.Time {
	if b.Now != nil {
		return b.Now()
	}
	return time.Now()
}

func (b *TileBackground) sleep(ctx context.Context, d time.Duration) error {
	if b.Sleep != nil {
		return b.Sleep(ctx, d)
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Start launches the tile.
func (b *TileBackground) Start(ctx context.Context) error {
	if b.running {
		return errors.New("cudamega: background tile already running")
	}
	if b.CTAs <= 0 || b.BlockFLOPs <= 0 || b.Budget == 0 {
		return fmt.Errorf("cudamega: background tile needs positive CTAs, BlockFLOPs and Budget, have %d, %d, %d", b.CTAs, b.BlockFLOPs, b.Budget)
	}
	b.start = b.now()
	if err := b.Device.Launch(b.Budget); err != nil {
		return fmt.Errorf("launch background tile: %w", err)
	}
	b.running = true
	return nil
}

// Stop raises the yield word, waits for the tile to leave and returns
// what it did. It returns an error wrapping [ErrBudgetSpent] if every
// CTA ran its whole budget, and an error if the tile aborted.
func (b *TileBackground) Stop(ctx context.Context) (timing.Work, error) {
	if !b.running {
		return timing.Work{}, errors.New("cudamega: background tile not running")
	}
	b.running = false
	yerr := b.Device.Yield()
	blocks, abort, err := b.Device.Wait(ctx)
	if err := errors.Join(yerr, err); err != nil {
		return timing.Work{}, fmt.Errorf("stop background tile: %w", err)
	}
	w := timing.Work{
		Units: float64(blocks) * float64(b.BlockFLOPs),
		Time:  float64(b.now().Sub(b.start)) / float64(time.Microsecond),
	}
	if abort != 0 {
		return w, fmt.Errorf("cudamega: background tile aborted with cause %d", abort)
	}
	if blocks >= uint64(b.CTAs)*b.Budget {
		return w, fmt.Errorf("%w: %d blocks of %d CTAs x %d", ErrBudgetSpent, blocks, b.CTAs, b.Budget)
	}
	return w, nil
}

// Solo runs the tile alone for b.Window.
func (b *TileBackground) Solo(ctx context.Context) (timing.Work, error) {
	if err := b.Start(ctx); err != nil {
		return timing.Work{}, err
	}
	if err := b.sleep(ctx, b.Window); err != nil {
		_, serr := b.Stop(context.WithoutCancel(ctx))
		return timing.Work{}, errors.Join(err, serr)
	}
	return b.Stop(ctx)
}
