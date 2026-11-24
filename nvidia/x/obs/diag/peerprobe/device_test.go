package peerprobe_test

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/diag/peerprobe"
)

var (
	out    = flag.String("peerprobe.out", "", "file to write one JSON line per device pair to; created or truncated")
	rounds = flag.Int("peerprobe.rounds", 10000, "round trips per pair")
	warmup = flag.Int("peerprobe.warmup", 100, "round trips per pair left out of the summary")
	limit  = flag.Uint64("peerprobe.limit", 1<<24, "polls before a side gives up on a round")
)

// A line is one record of the -peerprobe.out file: a pair's round trips,
// or why the pair was not measured.
type line struct {
	A, B         int // ping and pong device ordinals
	NameA, NameB string
	Rounds       int // round trips run, warmups included
	Warmup       int
	Limit        uint64
	Method       string `json:",omitempty"`
	peerprobe.Summary
	Unsupported string `json:",omitempty"`
}

const method = "one thread per GPU; ping on A stores value then flag (st.relaxed.sys, st.release.sys) into B's inbox in B's memory through peer access, " +
	"polls its own inbox flag (ld.acquire.sys); pong on B polls, logs the value, sends it back; " +
	"round trip = %globaltimer on A around one round; OneWayNs = median round trip / 2, an estimate; " +
	"both kernels launched on non-blocking streams of the two devices, pong first; every received value checked against its round"

// TestPeerHop times the round trip between one thread on each of every
// pair of devices with peer access both ways. It skips with fewer than two
// devices or no such pair, and fails if a run's received values are not
// its round numbers or a side gave up polling.
func TestPeerHop(t *testing.T) {
	cudatest.RequireOwned(context.Background(), t)
	n, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	if n < 2 {
		t.Skipf("SKIPPED, NOT VERIFIED: %d CUDA device; the hop needs 2", n)
	}
	if *rounds <= *warmup || *warmup < 0 {
		t.Fatalf("-peerprobe.rounds %d must exceed -peerprobe.warmup %d >= 0", *rounds, *warmup)
	}

	var w *json.Encoder
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := f.Close(); err != nil {
				t.Error(err)
			}
		}()
		w = json.NewEncoder(f)
	}
	emit := func(l line) {
		if w != nil {
			if err := w.Encode(l); err != nil {
				t.Fatal(err)
			}
		}
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	measured := 0
	for a := range n {
		for b := a + 1; b < n; b++ {
			l := line{A: a, B: b, Rounds: *rounds, Warmup: *warmup, Limit: *limit}
			sum, err := hop(&l)
			var np noPeer
			if errors.As(err, &np) {
				l.Unsupported = err.Error()
				t.Logf("devices %d and %d: %v", a, b, err)
				emit(l)
				continue
			}
			if err != nil {
				t.Fatalf("devices %d and %d: %v", a, b, err)
			}
			l.Method, l.Summary = method, sum
			measured++
			t.Logf("devices %d (%s) and %d (%s): round trip median %.0f ns, min %.0f, max %.0f, mean over span %.0f; one way about %.0f ns",
				a, l.NameA, b, l.NameB, sum.MedianNs, sum.MinNs, sum.MaxNs, sum.MeanNs, sum.OneWayNs)
			emit(l)
		}
	}
	if measured == 0 {
		t.Skipf("SKIPPED, NOT VERIFIED: no pair of the %d devices has peer access both ways", n)
	}
}

// noPeer reports that two devices cannot access each other's memory.
type noPeer struct{ err error }

func (e noPeer) Error() string { return e.err.Error() }

// A gpu is one side of the ping-pong.
type gpu struct {
	dev    driver.Device
	ctx    driver.Context
	mod    driver.Module
	stream driver.Stream
	inbox  driver.DevicePtr
	log    driver.DevicePtr
	undo   []func() error // run in reverse with ctx current
	peers  []func() error // peer access this side enabled, run with ctx current before any side closes

	setCurrent func() error // makes ctx current; nil means ctx.SetCurrent
}

// makeCurrent makes g's context current on the calling thread.
func (g *gpu) makeCurrent() error {
	if g.setCurrent != nil {
		return g.setCurrent()
	}
	return g.ctx.SetCurrent()
}

// disablePeers disables the peer access g enabled. It runs on both sides
// before either closes: disabling access to a peer's context after that
// context was released acts on a context that may be destroyed.
//
// The disable calls act on the current context, so if g's context cannot
// be made current they are not run; the error is returned and the other
// side still tears down.
func (g *gpu) disablePeers() error {
	if len(g.peers) == 0 {
		return nil
	}
	var errs []error
	if g.ctx != 0 {
		if err := g.makeCurrent(); err != nil {
			g.peers = nil
			return fmt.Errorf("select context to disable peer access: %w", err)
		}
	}
	for i := len(g.peers) - 1; i >= 0; i-- {
		errs = append(errs, g.peers[i]())
	}
	g.peers = nil
	return errors.Join(errs...)
}

// teardown disables peer access on every side, then closes every side.
// Nil sides, from an open that failed, are skipped.
func teardown(gs ...*gpu) error {
	var errs []error
	for _, g := range gs {
		if g != nil {
			errs = append(errs, g.disablePeers())
		}
	}
	for _, g := range gs {
		if g != nil {
			errs = append(errs, g.close())
		}
	}
	return errors.Join(errs...)
}

func (g *gpu) close() error {
	var errs []error
	if g.ctx != 0 {
		errs = append(errs, g.makeCurrent())
	}
	for i := len(g.undo) - 1; i >= 0; i-- {
		errs = append(errs, g.undo[i]())
	}
	return errors.Join(errs...)
}

// alloc allocates n zeroed bytes in g's context, freed by close.
func (g *gpu) alloc(n int) (driver.DevicePtr, error) {
	p, err := driver.MemAllocBytes(uint(n))
	if err != nil {
		return 0, fmt.Errorf("allocate %d bytes: %w", n, err)
	}
	g.undo = append(g.undo, p.Free)
	if err := p.MemsetD8(0, uint(n)); err != nil {
		return 0, fmt.Errorf("zero %d bytes: %w", n, err)
	}
	return p, nil
}

// open retains ordinal's primary context, makes it current, and loads the
// kernels for its architecture.
func open(ordinal int) (*gpu, error) {
	dev, err := driver.DeviceGet(ordinal)
	if err != nil {
		return nil, err
	}
	g := &gpu{dev: dev}
	if g.ctx, err = dev.PrimaryCtxRetain(); err != nil {
		return nil, err
	}
	g.undo = append(g.undo, dev.PrimaryCtxRelease)
	if err := g.ctx.SetCurrent(); err != nil {
		return g, err
	}
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return g, err
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return g, err
	}
	cm, err := nvrtc.Compile(peerprobe.Source, nvrtc.WithName("peerprobe.cu"), nvrtc.WithPhysicalArch(int(major), int(minor)), nvrtc.WithNoCache())
	if err != nil {
		return g, fmt.Errorf("compile: %w", err)
	}
	if g.mod, err = driver.ModuleLoadData(cm.CUBIN()); err != nil {
		return g, fmt.Errorf("load: %w", err)
	}
	g.undo = append(g.undo, g.mod.Close)
	if g.stream, err = driver.NewStream(driver.StreamNonBlocking); err != nil {
		return g, err
	}
	g.undo = append(g.undo, g.stream.Close)
	return g, nil
}

// enablePeer enables access from from's context to to's memory, undone
// by from.disablePeers only if this call enabled it.
func enablePeer(from, to *gpu) error {
	if err := from.ctx.SetCurrent(); err != nil {
		return err
	}
	switch err := to.ctx.EnablePeerAccess(0); {
	case errors.Is(err, driver.ErrPeerAccessAlreadyEnabled):
	case errors.Is(err, driver.ErrPeerAccessUnsupported):
		return noPeer{err}
	case err != nil:
		return fmt.Errorf("enable peer access: %w", err)
	default:
		from.peers = append(from.peers, to.ctx.DisablePeerAccess)
	}
	return nil
}

// hop runs the ping-pong between devices l.A and l.B, fills in their
// names, checks the run and returns its summary.
func hop(l *line) (sum peerprobe.Summary, err error) {
	var ga, gb *gpu
	defer func() {
		// Peer access goes first on both sides, while both contexts
		// exist; then each side frees its own memory and releases its
		// context.
		err = errors.Join(err, teardown(gb, ga))
	}()
	if ga, err = open(l.A); err != nil {
		return sum, fmt.Errorf("open device %d: %w", l.A, err)
	}
	if gb, err = open(l.B); err != nil {
		return sum, fmt.Errorf("open device %d: %w", l.B, err)
	}
	if l.NameA, err = ga.dev.Name(); err != nil {
		return sum, err
	}
	if l.NameB, err = gb.dev.Name(); err != nil {
		return sum, err
	}
	for _, p := range [][2]*gpu{{ga, gb}, {gb, ga}} {
		ok, err := p[0].dev.CanAccessPeer(p[1].dev)
		if err != nil {
			return sum, err
		}
		if ok == 0 {
			return sum, noPeer{errors.New("cuDeviceCanAccessPeer says one cannot access the other's memory")}
		}
	}
	if err := enablePeer(ga, gb); err != nil {
		return sum, err
	}
	if err := enablePeer(gb, ga); err != nil {
		return sum, err
	}

	r := l.Rounds
	logBytes := 8 * r
	if err := gb.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	if gb.inbox, err = gb.alloc(16); err != nil {
		return sum, err
	}
	if gb.log, err = gb.alloc(logBytes); err != nil {
		return sum, err
	}
	if err := ga.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	if ga.inbox, err = ga.alloc(16); err != nil {
		return sum, err
	}
	if ga.log, err = ga.alloc(logBytes); err != nil {
		return sum, err
	}
	times, err := ga.alloc(logBytes)
	if err != nil {
		return sum, err
	}
	state, err := ga.alloc(8 * peerprobe.StateWords)
	if err != nil {
		return sum, err
	}

	ur, lim := uint32(r), l.Limit
	one := driver.Dim3{X: 1, Y: 1, Z: 1}
	if err := gb.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	pong, err := gb.mod.Function(peerprobe.PongKernel)
	if err != nil {
		return sum, err
	}
	args := []unsafe.Pointer{unsafe.Pointer(&ga.inbox), unsafe.Pointer(&gb.inbox), unsafe.Pointer(&gb.log), unsafe.Pointer(&ur), unsafe.Pointer(&lim), unsafe.Pointer(&state)}
	if err := pong.LaunchKernel(one, one, 0, gb.stream, args); err != nil {
		return sum, fmt.Errorf("launch pong: %w", err)
	}
	if err := ga.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	ping, err := ga.mod.Function(peerprobe.PingKernel)
	if err != nil {
		return sum, err
	}
	args = []unsafe.Pointer{unsafe.Pointer(&gb.inbox), unsafe.Pointer(&ga.inbox), unsafe.Pointer(&ga.log), unsafe.Pointer(&times), unsafe.Pointer(&ur), unsafe.Pointer(&lim), unsafe.Pointer(&state)}
	if err := ping.LaunchKernel(one, one, 0, ga.stream, args); err != nil {
		return sum, fmt.Errorf("launch ping: %w", err)
	}
	if err := ga.stream.Synchronize(); err != nil {
		return sum, fmt.Errorf("run ping: %w", err)
	}
	if err := gb.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	if err := gb.stream.Synchronize(); err != nil {
		return sum, fmt.Errorf("run pong: %w", err)
	}
	pongLog := make([]uint64, r)
	if err := gb.log.CopyToHost(pongLog); err != nil {
		return sum, err
	}
	if err := ga.ctx.SetCurrent(); err != nil {
		return sum, err
	}
	pingLog := make([]uint64, r)
	if err := ga.log.CopyToHost(pingLog); err != nil {
		return sum, err
	}
	rt := make([]uint64, r)
	if err := times.CopyToHost(rt); err != nil {
		return sum, err
	}
	st := make([]uint64, peerprobe.StateWords)
	if err := state.CopyToHost(st); err != nil {
		return sum, err
	}
	if err := peerprobe.Check(r, st, pingLog, pongLog); err != nil {
		return sum, err
	}
	return peerprobe.Summarize(rt, l.Warmup, st[peerprobe.StateSpanNs])
}
