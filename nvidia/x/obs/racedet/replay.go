package racedet

import (
	"context"
	_ "embed"
	"encoding/binary"
	"fmt"
	"os"
	"slices"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

//go:embed replay.cu.inc
var replaySrc string

// replaySiteFile is the file name the replay kernel passes with each
// access; the line is the event's index plus one.
const replaySiteFile = "racedet"

// Limits detsched places on a launch.
const (
	maxReplayBlocks  = 4096
	maxReplayThreads = 1024
)

// A Replayer checks traces under detsched's happens-before rules. It
// holds a compiled detsched worker; Close releases it.
type Replayer struct {
	w *hostemu.DetWorker
}

// NewReplayer compiles the replay kernel in dir with the host C++
// compiler. It returns an error wrapping [hostemu.ErrNoCompiler] when the
// host has none.
func NewReplayer(ctx context.Context, dir string) (*Replayer, error) {
	return newReplayer(ctx, dir, 0)
}

// newReplayer builds the replay kernel with RACEDET_REPLAY_MUTATE set to
// mutate, the detector self-mutation check.
func newReplayer(ctx context.Context, dir string, mutate int) (*Replayer, error) {
	k := hostemu.DetKernel{
		Source:     replaySrc,
		KernelName: "racedet_replay",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "prog", CType: "unsigned"},
			{Name: "gate", CType: "unsigned"},
		},
	}
	if mutate != 0 {
		k.Flags = []string{fmt.Sprintf("-DRACEDET_REPLAY_MUTATE=%d", mutate)}
	}
	w, err := hostemu.CompileDetWorker(ctx, dir, k)
	if err != nil {
		return nil, fmt.Errorf("compile replay kernel: %w", err)
	}
	return &Replayer{w: w}, nil
}

// Close stops the replay worker.
func (r *Replayer) Close() error { return r.w.Close() }

// Replay compiles a replay kernel in a temporary directory, replays tr
// and returns its races. See [Replayer.Replay].
func Replay(ctx context.Context, tr *Trace) ([]Race, error) {
	dir, err := os.MkdirTemp("", "racedet-replay-*")
	if err != nil {
		return nil, fmt.Errorf("replay: %w", err)
	}
	defer os.RemoveAll(dir)
	r, err := NewReplayer(ctx, dir)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	return r.Replay(ctx, tr)
}

// Replay runs tr under detsched and returns the shared memory races it
// finds, with Engine set to [EngineDevice] and sites taken from the
// trace's PTX lines.
//
// Each thread replays its own events in program order: a Load or Store
// is a tracked access of its bytes, and a Bar is __syncthreads. Accesses
// within a CTA keep the order of the trace, so a conflict's kind is the
// one the device's order gives. Since every access waits for its turn
// in that order and barriers complete by count, detsched's schedule
// cannot change the races, and the replay runs one fixed schedule.
//
// Replay refuses, rather than skips, what detsched cannot model here: a
// barrier other than bar.sync 0 over the whole CTA, an access size other
// than 1, 2, 4, 8 or 16 bytes, an event outside the trace's grid or
// block, and a trace that dropped events. A trace whose barriers cannot
// all complete is an error too.
func (r *Replayer) Replay(ctx context.Context, tr *Trace) ([]Race, error) {
	if tr.Dropped > 0 {
		return nil, fmt.Errorf("replay: %w: %d", ErrDropped, tr.Dropped)
	}
	nblocks, nthreads := tr.Grid.Size(), tr.Block.Size()
	if tr.Grid.X <= 0 || tr.Grid.Y <= 0 || tr.Grid.Z <= 0 || nblocks > maxReplayBlocks {
		return nil, fmt.Errorf("replay: grid %+v: want 1 to %d blocks", tr.Grid, maxReplayBlocks)
	}
	if tr.Block.X <= 0 || tr.Block.Y <= 0 || tr.Block.Z <= 0 || nthreads > maxReplayThreads {
		return nil, fmt.Errorf("replay: block %+v: want 1 to %d threads", tr.Block, maxReplayThreads)
	}

	nfibers := nblocks * nthreads
	perFiber := make([][]int, nfibers)
	seq := make([]uint32, nblocks)
	eseq := make([]uint32, len(tr.Events))
	smem := 16
	for i, e := range tr.Events {
		if e.CTA < 0 || e.CTA >= nblocks || e.Thread < 0 || e.Thread >= nthreads {
			return nil, fmt.Errorf("replay: event %d: thread %d of CTA %d is outside the launch", i, e.Thread, e.CTA)
		}
		switch e.Kind {
		case Load, Store:
			switch e.Size {
			case 1, 2, 4, 8, 16:
			default:
				return nil, fmt.Errorf("replay: event %d: %d-byte access", i, e.Size)
			}
			if e.Offset < 0 || e.Offset%e.Size != 0 {
				return nil, fmt.Errorf("replay: event %d: offset %d is not aligned to its %d-byte access", i, e.Offset, e.Size)
			}
			smem = max(smem, e.Offset+e.Size)
			eseq[i] = seq[e.CTA]
			seq[e.CTA]++
		case Bar:
			if e.BarID != 0 {
				return nil, fmt.Errorf("replay: event %d: named barrier %d is not modeled", i, e.BarID)
			}
			if e.Count != 0 && e.Count != nthreads {
				return nil, fmt.Errorf("replay: event %d: barrier over %d of %d threads is not modeled", i, e.Count, nthreads)
			}
		default:
			return nil, fmt.Errorf("replay: event %d: unknown kind %d", i, e.Kind)
		}
		f := e.CTA*nthreads + e.Thread
		perFiber[f] = append(perFiber[f], i)
	}
	if int64(len(tr.Events))*5+int64(nfibers)*2 > 1<<30 {
		return nil, fmt.Errorf("replay: %d events is too many", len(tr.Events))
	}

	prog := make([]uint32, 2*nfibers, 2*nfibers+5*len(tr.Events))
	for f, evs := range perFiber {
		prog[2*f] = uint32(len(prog))
		prog[2*f+1] = uint32(len(evs))
		for _, i := range evs {
			e := tr.Events[i]
			prog = append(prog, uint32(e.Kind), uint32(e.Size), uint32(e.Offset), eseq[i], uint32(i+1))
		}
	}
	progBytes := make([]byte, 4*len(prog))
	for i, v := range prog {
		binary.LittleEndian.PutUint32(progBytes[4*i:], v)
	}

	res, err := r.w.Run(ctx, hostemu.DetLaunch{
		Grid:        hostemu.Dim3{X: tr.Grid.X, Y: tr.Grid.Y, Z: tr.Grid.Z},
		Block:       hostemu.Dim3{X: tr.Block.X, Y: tr.Block.Y, Z: tr.Block.Z},
		SMCount:     nblocks,
		SharedBytes: (smem + 15) &^ 15,
		MaxSteps:    64*(len(tr.Events)+nfibers) + 200000,
		UseSeed:     true,
		Seed:        1,
		Buffers:     [][]byte{progBytes, make([]byte, 4*nblocks)},
	})
	if err != nil {
		return nil, fmt.Errorf("replay: %w", err)
	}
	if res.Status != hostemu.DetOK {
		return nil, fmt.Errorf("replay: detsched status %v: the trace cannot run to completion (hazards %+v)", res.Status, res.Hazards)
	}
	var races []Race
	for _, h := range res.Hazards {
		race, err := replayRace(tr, h, nthreads)
		if err != nil {
			return nil, fmt.Errorf("replay: %w", err)
		}
		races = append(races, race)
	}
	return races, nil
}

// replayRace converts a hazard of the replay kernel, whose sites name the
// trace's events.
func replayRace(tr *Trace, h hostemu.DetHazard, nthreads int) (Race, error) {
	r, err := FromDet(h, nthreads)
	if err != nil {
		return Race{}, err
	}
	ia, err := replayEvent(h.SiteA, len(tr.Events))
	if err != nil {
		return Race{}, err
	}
	ib, err := replayEvent(h.SiteB, len(tr.Events))
	if err != nil {
		return Race{}, err
	}
	a, b := tr.Events[ia], tr.Events[ib]
	if a.CTA != r.CTA || b.CTA != r.CTA || a.Thread != r.Peer || b.Thread != r.Thread {
		return Race{}, fmt.Errorf("race %+v names events %d and %d of other threads", h, ia, ib)
	}
	lo, hi := max(a.Offset, b.Offset), min(a.Offset+a.Size, b.Offset+b.Size)
	if lo >= hi {
		return Race{}, fmt.Errorf("race %+v names events %d and %d, which do not overlap", h, ia, ib)
	}
	r.Offset, r.Size = lo, hi-lo
	r.SiteA = Site{PTXLine: a.PTXLine}
	r.SiteB = Site{PTXLine: b.PTXLine}
	r.Engine = EngineDevice
	return r, nil
}

// detsched's site id is FNV-1a over the file's base name, then the line
// xored in and one more multiply by the FNV prime, with 0 mapped to 1
// (detsched.h, eg_det_site_id). The multiply is invertible mod 2^32, so
// the line can be recovered.
const fnvPrime = 16777619

var (
	replaySiteBase = fnv1a(replaySiteFile)
	fnvPrimeInv    = inverseOdd(fnvPrime)
)

func fnv1a(s string) uint32 {
	h := uint32(2166136261)
	for i := 0; i < len(s); i++ {
		h ^= uint32(s[i])
		h *= fnvPrime
	}
	return h
}

// inverseOdd returns the inverse of odd x mod 2^32, by Newton's iteration.
func inverseOdd(x uint32) uint32 {
	y := x // correct to 3 bits for odd x
	for range 5 {
		y *= 2 - x*y
	}
	return y
}

// siteID is detsched's site id for line of replaySiteFile.
func siteID(line uint32) uint32 {
	h := (replaySiteBase ^ line) * fnvPrime
	if h == 0 {
		return 1
	}
	return h
}

// replayEvent returns the index of the event whose replayed access has
// detsched site id site, in a trace of n events.
func replayEvent(site uint32, n int) (int, error) {
	cands := []uint32{site}
	if site == 1 {
		cands = append(cands, 0) // eg_det_site_id maps 0 to 1
	}
	var found []int
	for _, h := range cands {
		line := (h * fnvPrimeInv) ^ replaySiteBase
		if line >= 1 && uint64(line) <= uint64(n) && siteID(line) == site {
			found = append(found, int(line)-1)
		}
	}
	slices.Sort(found)
	found = slices.Compact(found)
	switch len(found) {
	case 0:
		return 0, fmt.Errorf("site id %#x names no event of %d", site, n)
	case 1:
		return found[0], nil
	}
	return 0, fmt.Errorf("site id %#x names events %v", site, found)
}
