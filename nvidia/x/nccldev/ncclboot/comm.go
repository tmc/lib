package ncclboot

import (
	"context"
	"errors"
	"fmt"
	"runtime"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
)

// Rank is this process's member of a communicator created by InitComm.
type Rank struct {
	Config  Config
	Comm    nccl.Comm
	Device  driver.Device
	Context driver.Context // primary context of Device
}

// InitComm shares the launch's unique id (see ShareID), makes the primary
// context of device cfg.LocalRank current on the calling thread, and calls
// nccl.CommInitRank. The caller must lock its goroutine to its OS thread
// and keep it locked while it uses the communicator.
//
// NCCL cannot interrupt CommInitRank. If cfg.Timeout passes or ctx is done
// first, InitComm returns an error and leaves the call running; it
// destroys the communicator if the call later succeeds. The process should
// exit.
func InitComm(ctx context.Context, cfg Config) (*Rank, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	d := cfg.timeout()
	ctx, cancel := context.WithTimeoutCause(ctx, d, fmt.Errorf("ncclboot: bootstrap timeout %v", d))
	defer cancel()

	if err := driver.Init(0); err != nil {
		return nil, fmt.Errorf("ncclboot: cuInit: %w", err)
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		return nil, fmt.Errorf("ncclboot: device count: %w", err)
	}
	if cfg.LocalRank >= n {
		return nil, fmt.Errorf("ncclboot: rank %d: local rank %d, but host has %d devices", cfg.Rank, cfg.LocalRank, n)
	}
	r := &Rank{Config: cfg}
	if r.Device, err = driver.DeviceGet(cfg.LocalRank); err != nil {
		return nil, fmt.Errorf("ncclboot: device %d: %w", cfg.LocalRank, err)
	}
	if r.Context, err = r.Device.PrimaryCtxRetain(); err != nil {
		return nil, fmt.Errorf("ncclboot: device %d: retain primary context: %w", cfg.LocalRank, err)
	}
	if err := r.Context.SetCurrent(); err != nil {
		r.Device.PrimaryCtxRelease()
		return nil, fmt.Errorf("ncclboot: device %d: set context: %w", cfg.LocalRank, err)
	}
	id, err := ShareID(ctx, cfg, nil)
	if err != nil {
		r.Device.PrimaryCtxRelease()
		return nil, err
	}
	var abandoned bool
	if r.Comm, abandoned, err = commInitRank(ctx, r.Context, cfg, id); err != nil {
		if !abandoned {
			r.Device.PrimaryCtxRelease()
		}
		return nil, err
	}
	return r, nil
}

// commInitRank calls nccl.CommInitRank on a thread with pctx current and
// waits for it until ctx is done. It reports whether it abandoned the call.
func commInitRank(ctx context.Context, pctx driver.Context, cfg Config, id nccl.UniqueId) (_ nccl.Comm, abandoned bool, _ error) {
	type result struct {
		comm nccl.Comm
		err  error
	}
	ch := make(chan result) // unbuffered: the goroutine learns if no one received
	gone := make(chan struct{})
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		var res result
		if res.err = pctx.SetCurrent(); res.err == nil {
			res.comm, res.err = nccl.CommInitRank(int32(cfg.NRanks), id, int32(cfg.Rank))
		}
		select {
		case ch <- res:
		case <-gone:
			if res.err == nil {
				res.comm.Destroy()
			}
		}
	}()
	select {
	case res := <-ch:
		if res.err != nil {
			return 0, false, fmt.Errorf("ncclboot: rank %d of %d: CommInitRank: %w", cfg.Rank, cfg.NRanks, res.err)
		}
		return res.comm, false, nil
	case <-ctx.Done():
		close(gone)
		return 0, true, fmt.Errorf("ncclboot: rank %d of %d: CommInitRank did not return: %w", cfg.Rank, cfg.NRanks, context.Cause(ctx))
	}
}

// Close destroys the communicator and releases the primary context. The
// calling thread must be the one InitComm ran on, or one that has made
// r.Context current.
func (r *Rank) Close() error {
	var errs []error
	if err := r.Context.SetCurrent(); err != nil {
		errs = append(errs, fmt.Errorf("set context: %w", err))
	}
	if err := r.Comm.Destroy(); err != nil {
		errs = append(errs, fmt.Errorf("destroy communicator: %w", err))
	}
	if err := r.Device.PrimaryCtxRelease(); err != nil {
		errs = append(errs, fmt.Errorf("release primary context: %w", err))
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("ncclboot: rank %d: close: %w", r.Config.Rank, err)
	}
	return nil
}
