package cudagreen

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// ErrPartitionEscaped reports work that ran on more SMs than its partition
// holds: the green context was accepted, and the launch ignored it.
var ErrPartitionEscaped = errors.New("cudagreen: work ran outside its partition")

// An SMSpread is the set of physical SMs a probe launch ran on.
type SMSpread struct {
	Blocks int      // blocks the probe launched, all of which reported
	SMs    []uint32 // distinct %smid values, ascending
	Limit  int      // SMs the partition holds
}

// CheckSMSpread returns the distinct SMs in smids, one %smid per probe
// block, and an error wrapping [ErrPartitionEscaped] if there are more than
// limit of them. A probe that reported nothing proves nothing, so an empty
// smids is an error too.
func CheckSMSpread(smids []uint32, limit int) (SMSpread, error) {
	if limit <= 0 {
		return SMSpread{}, fmt.Errorf("cudagreen: sm limit %d not positive", limit)
	}
	if len(smids) == 0 {
		return SMSpread{}, errors.New("cudagreen: probe reported no blocks")
	}
	sms := slices.Compact(slices.Sorted(slices.Values(smids)))
	s := SMSpread{Blocks: len(smids), SMs: sms, Limit: limit}
	if len(sms) > limit {
		return s, fmt.Errorf("%w: %d blocks ran on %d SMs, partition holds %d", ErrPartitionEscaped, len(smids), len(sms), limit)
	}
	return s, nil
}

// CheckSMSpreadIn is [CheckSMSpread] against the SMs a partition may use
// rather than their count: it returns the distinct SMs in smids, with
// Limit the number of allowed SMs, and an error wrapping
// [ErrPartitionEscaped] that names each SM not in allowed. A count misses
// work that escaped onto as many SMs as the partition holds; this does
// not. An empty smids or allowed is an error.
func CheckSMSpreadIn(smids []uint32, allowed []int) (SMSpread, error) {
	if len(allowed) == 0 {
		return SMSpread{}, errors.New("cudagreen: no allowed SMs")
	}
	if len(smids) == 0 {
		return SMSpread{}, errors.New("cudagreen: probe reported no blocks")
	}
	in := make(map[uint32]bool, len(allowed))
	for _, sm := range allowed {
		in[uint32(sm)] = true
	}
	sms := slices.Compact(slices.Sorted(slices.Values(smids)))
	s := SMSpread{Blocks: len(smids), SMs: sms, Limit: len(in)}
	var out []uint32
	for _, sm := range sms {
		if !in[sm] {
			out = append(out, sm)
		}
	}
	if len(out) > 0 {
		return s, fmt.Errorf("%w: %d blocks ran on SMs %v, outside the %d allowed", ErrPartitionEscaped, len(smids), out, len(in))
	}
	return s, nil
}

// SMProbePTX is the probe kernel smid_probe(u32 *out, u64 spin_ns). Thread
// 0 of each block spins for spin_ns nanoseconds of %globaltimer, so that the
// blocks of one launch are resident together and the block scheduler has
// to spread them, then writes the block's %smid to out[blockIdx.x].
//
// It is PTX, not CUDA C, so that the check needs no compiler: the driver
// JIT-compiles it for any device from sm_70 on.
const SMProbePTX = `.version 7.0
.target sm_70
.address_size 64

.visible .entry smid_probe(
	.param .u64 smid_probe_out,
	.param .u64 smid_probe_spin_ns
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<8>;

	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra DONE;
	ld.param.u64 %rd1, [smid_probe_spin_ns];
	mov.u64 %rd2, %globaltimer;
	add.u64 %rd3, %rd2, %rd1;
SPIN:
	mov.u64 %rd4, %globaltimer;
	setp.lt.u64 %p1, %rd4, %rd3;
	@%p1 bra SPIN;
	mov.u32 %r2, %smid;
	mov.u32 %r3, %ctaid.x;
	ld.param.u64 %rd5, [smid_probe_out];
	cvta.to.global.u64 %rd5, %rd5;
	mul.wide.u32 %rd6, %r3, 4;
	add.u64 %rd7, %rd5, %rd6;
	st.global.u32 [%rd7], %r2;
DONE:
	ret;
}
`

const (
	// probeUnwritten fills the output before a launch; no SM has this id.
	probeUnwritten = ^uint32(0)
	probeBlock     = 32
	probeSpinNs    = 50_000
)

// An SMProbe launches [SMProbePTX] in one context and reads back where its
// blocks ran. The zero SMProbe is not usable; call [NewSMProbe].
type SMProbe struct {
	ctx    driver.Context
	mod    driver.Module
	fn     driver.Function
	out    driver.DevicePtr
	grid   int
	spinNs uint64
}

// withCurrent runs fn with ctx current on the calling thread and then
// makes current again whatever context was current before, or none. A
// probe must not leave its context current: the context may be a green
// context its caller destroys next, and a later cuCtxSetCurrent of a
// destroyed context faults.
func withCurrent(ctx driver.Context, fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	prev, err := driver.CtxGetCurrent()
	if err != nil {
		return fmt.Errorf("cudagreen: probe: get context: %w", err)
	}
	if err := ctx.SetCurrent(); err != nil {
		return fmt.Errorf("cudagreen: probe: set context: %w", err)
	}
	err = fn()
	if rerr := prev.SetCurrent(); rerr != nil && err == nil {
		err = fmt.Errorf("cudagreen: probe: restore context: %w", rerr)
	}
	return err
}

// NewSMProbe loads the probe in ctx with an output buffer for grid blocks.
// Choose grid to be several times the device's SM count, so that an
// unpartitioned launch reaches every SM. Like every SMProbe method, it
// makes ctx current only while it works and then restores the thread's
// current context.
func NewSMProbe(ctx driver.Context, grid int) (_ *SMProbe, err error) {
	if grid <= 0 {
		return nil, fmt.Errorf("cudagreen: probe grid %d not positive", grid)
	}
	p := &SMProbe{ctx: ctx, grid: grid, spinNs: probeSpinNs}
	defer func() {
		if err != nil {
			p.Close()
		}
	}()
	err = withCurrent(ctx, func() error {
		var err error
		if p.mod, err = driver.ModuleLoadData([]byte(SMProbePTX)); err != nil {
			return fmt.Errorf("cudagreen: probe: load: %w", err)
		}
		if p.fn, err = p.mod.Function("smid_probe"); err != nil {
			return fmt.Errorf("cudagreen: probe: function: %w", err)
		}
		if p.out, err = driver.MemAllocBytes(uint(4 * grid)); err != nil {
			return fmt.Errorf("cudagreen: probe: alloc: %w", err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return p, nil
}

// Function returns the loaded probe kernel, for adding it to a graph.
func (p *SMProbe) Function() driver.Function { return p.fn }

// Grid returns the number of blocks a probe launch runs.
func (p *SMProbe) Grid() int { return p.grid }

// Block returns the number of threads in a probe block.
func (p *SMProbe) Block() int { return probeBlock }

// Out and SpinNs return the probe's two kernel arguments, for a caller that
// launches it some other way (a graph node, a library kernel).
func (p *SMProbe) Out() driver.DevicePtr { return p.out }

// SpinNs returns the nanoseconds each probe block spins.
func (p *SMProbe) SpinNs() uint64 { return p.spinNs }

// Reset marks every output slot unwritten. Launch calls it; a caller that
// launches the probe some other way must call it first.
func (p *SMProbe) Reset() error {
	return withCurrent(p.ctx, func() error {
		if err := p.out.MemsetD32(probeUnwritten, uint(p.grid)); err != nil {
			return fmt.Errorf("cudagreen: probe: reset: %w", err)
		}
		return nil
	})
}

// Launch resets the output and launches the probe on s. It does not wait.
func (p *SMProbe) Launch(s driver.Stream) error {
	if err := p.Reset(); err != nil {
		return err
	}
	return p.launch(s)
}

// launch launches the probe on s without resetting its output.
func (p *SMProbe) launch(s driver.Stream) error {
	out, spin := p.out, p.spinNs
	args := []unsafe.Pointer{unsafe.Pointer(&out), unsafe.Pointer(&spin)}
	return withCurrent(p.ctx, func() error {
		if err := p.fn.LaunchKernel(driver.Dim3{X: uint32(p.grid), Y: 1, Z: 1}, driver.Dim3{X: probeBlock, Y: 1, Z: 1}, 0, s, args); err != nil {
			return fmt.Errorf("cudagreen: probe: launch: %w", err)
		}
		return nil
	})
}

// Read waits for the device and returns the %smid of every probe block. It
// fails if any block left its slot unwritten.
func (p *SMProbe) Read() ([]uint32, error) {
	smids := make([]uint32, p.grid)
	err := withCurrent(p.ctx, func() error {
		if err := driver.CtxSynchronize(); err != nil {
			return fmt.Errorf("cudagreen: probe: synchronize: %w", err)
		}
		if err := p.out.CopyToHost(smids); err != nil {
			return fmt.Errorf("cudagreen: probe: copy: %w", err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i, v := range smids {
		if v == probeUnwritten {
			return nil, fmt.Errorf("cudagreen: probe: block %d of %d did not run", i, p.grid)
		}
	}
	return smids, nil
}

// Close frees the probe's buffer and unloads its module.
func (p *SMProbe) Close() error {
	return withCurrent(p.ctx, func() error {
		var first error
		if p.out != 0 {
			if err := p.out.Free(); err != nil {
				first = err
			}
			p.out = 0
		}
		if p.mod != 0 {
			if err := p.mod.Close(); err != nil && first == nil {
				first = err
			}
		}
		return first
	})
}

// probeGridPerSM is how many probe blocks [Partitions.Verify] launches per
// SM of the whole device.
const probeGridPerSM = 4

// Verify launches the SM probe on the i'th partition's stream and checks,
// from the %smid each block recorded, that the launch ran on no more SMs
// than the partition holds. It returns an error wrapping
// [ErrPartitionEscaped] if it did not. Call it after [Open] and before
// trusting a partition: the driver accepts a green context in places where
// it does not confine the work.
func (p *Partitions) Verify(i int) (SMSpread, error) {
	if i < 0 || i >= len(p.ctxs) {
		return SMSpread{}, fmt.Errorf("cudagreen: partition %d of %d", i, len(p.ctxs))
	}
	ctx, err := driver.CtxFromGreenCtx(p.ctxs[i])
	if err != nil {
		return SMSpread{}, fmt.Errorf("cudagreen: partition %d: context: %w", i, err)
	}
	probe, err := NewSMProbe(ctx, probeGridPerSM*p.Plan.TotalSMs)
	if err != nil {
		return SMSpread{}, err
	}
	defer probe.Close()
	if err := probe.Launch(p.streams[i]); err != nil {
		return SMSpread{}, err
	}
	smids, err := probe.Read()
	if err != nil {
		return SMSpread{}, err
	}
	return CheckSMSpread(smids, p.Plan.Partitions[i].SMs)
}
