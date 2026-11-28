package nvl72

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func TestSummarizeLatency(t *testing.T) {
	seq := func(n int) []int64 {
		s := make([]int64, n)
		for i := range s {
			s[i] = int64(n - i) // descending: summarizeLatency must sort
		}
		return s
	}
	tests := []struct {
		name string
		in   []int64
		want latencySummary
	}{
		{"empty", nil, latencySummary{}},
		{"one", []int64{7}, latencySummary{N: 1, Min: 7, P10: 7, Median: 7, P90: 7, P99: 7, Max: 7}},
		{"two", []int64{9, 3}, latencySummary{N: 2, Min: 3, P10: 3, Median: 3, P90: 9, P99: 9, Max: 9}},
		{"ten", seq(10), latencySummary{N: 10, Min: 1, P10: 1, Median: 5, P90: 9, P99: 10, Max: 10}},
		{"hundred", seq(100), latencySummary{N: 100, Min: 1, P10: 10, Median: 50, P90: 90, P99: 99, Max: 100}},
		{"thousand", seq(1000), latencySummary{N: 1000, Min: 1, P10: 100, Median: 500, P90: 900, P99: 990, Max: 1000}},
		{"outlier", []int64{100, 100, 100, 100, 100, 100, 100, 100, 100, 1e6},
			latencySummary{N: 10, Min: 100, P10: 100, Median: 100, P90: 100, P99: 1e6, Max: 1e6}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := slices.Clone(tt.in)
			if got := summarizeLatency(in); got != tt.want {
				t.Errorf("summarizeLatency = %+v, want %+v", got, tt.want)
			}
			if !slices.Equal(in, tt.in) {
				t.Errorf("summarizeLatency modified its input: %v", in)
			}
		})
	}
}

func TestLatencySummaryString(t *testing.T) {
	s := latencySummary{N: 3, Min: 1, P10: 1, Median: 2, P90: 3, P99: 3, Max: 3}
	const want = "n=3 median 2 ns, p10 1, p90 3, p99 3 (min 1, max 3)"
	if got := s.String(); got != want {
		t.Errorf("String() = %q, want %q", got, want)
	}
}

// c2cReference returns the outputs and sums verifyC2CDoorbellRounds
// accepts.
func c2cReference(w, x []float32, rounds, rows, cols int) (y, ysum []float32) {
	y, ysum = make([]float32, rounds*rows), make([]float32, rounds)
	for r := range rounds {
		for i := range rows {
			for j := range cols {
				y[r*rows+i] += w[i*cols+j] * x[r*cols+j]
			}
			ysum[r] += y[r*rows+i]
		}
	}
	return y, ysum
}

func TestVerifyC2CDoorbellRounds(t *testing.T) {
	const rounds, rows, cols = 5, 3, 4
	x, w := c2cDoorbellInputs(rounds, rows, cols)
	tests := []struct {
		name    string
		mutate  func(y, ysum []float32)
		wantErr string
	}{
		{"correct", func(y, ysum []float32) {}, ""},
		{"output not written", func(y, ysum []float32) { y[2*rows+1] = float32(math.NaN()) }, "round 2 row 1: worker wrote NaN"},
		{"output off by 1/8", func(y, ysum []float32) { y[0] += 0.125 }, "round 0 row 0"},
		{"previous round's output", func(y, ysum []float32) { copy(y[3*rows:4*rows], y[2*rows:3*rows]) }, "round 3 row 0"},
		{"kernel sum read before the handoff", func(y, ysum []float32) { ysum[4] = float32(math.NaN()) }, "round 4: kernel read sum NaN"},
		{"kernel sum of the previous round", func(y, ysum []float32) { ysum[1] = ysum[0] }, "round 1: kernel read sum"},
		{"short y", nil, "buffer lengths"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			y, ysum := c2cReference(w, x, rounds, rows, cols)
			if tt.mutate != nil {
				tt.mutate(y, ysum)
			} else {
				y = y[:len(y)-1]
			}
			err := verifyC2CDoorbellRounds(w, x, y, ysum, rounds, rows, cols)
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("verify: %v, want nil", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("verify: %v, want error containing %q", err, tt.wantErr)
			}
		})
	}
}

func TestC2CDoorbellInputsDiscriminate(t *testing.T) {
	// For every shape the device test runs, a round that gets its
	// neighbour's output must change the sum.
	for _, shape := range [][2]int{{16, 64}, {1, 1}} {
		const rounds = 1000
		rows, cols := shape[0], shape[1]
		x, w := c2cDoorbellInputs(rounds, rows, cols)
		_, ysum := c2cReference(w, x, rounds, rows, cols)
		for r := 1; r < rounds; r++ {
			if ysum[r] == ysum[r-1] {
				t.Fatalf("%dx%d: rounds %d and %d have the same sum %v", rows, cols, r-1, r, ysum[r])
			}
		}
	}
}

func TestC2CSpanAt(t *testing.T) {
	buf := make([]byte, 65) // extra byte so one-past-end offset 64 passes -race checkptr
	s := c2cSpan{host: unsafe.Pointer(&buf[0]), dev: 0x1000, n: 64}
	tests := []struct {
		addr uint64
		n    uintptr
		ok   bool
		off  int
	}{
		{0x1000, 64, true, 0},
		{0x1010, 16, true, 16},
		{0x1040, 0, true, 64},
		{0x1039, 8, false, 0},
		{0x1041, 0, false, 0},
		{0x0fff, 1, false, 0},
		{0x1000, 65, false, 0},
		{math.MaxUint64, 8, false, 0},
	}
	for _, tt := range tests {
		p, ok := s.at(tt.addr, tt.n)
		if ok != tt.ok || ok && uintptr(p)-uintptr(s.host) != uintptr(tt.off) {
			t.Errorf("at(%#x, %d) = %v, %v; want offset %d, %v", tt.addr, tt.n, p, ok, tt.off, tt.ok)
		}
	}
}

func TestC2CDoorbellDeviceSource(t *testing.T) {
	for _, k := range []C2CDoorbellKernel{
		{Name: "c2c_doorbell", Rounds: 4, Rows: 16, Cols: 64},
		{Name: "c2c_doorbell", Rounds: 4, Rows: 1, Cols: 1, SplitCompletion: true, PollSleepNs: 100},
	} {
		src, err := c2cDoorbellDeviceSource(k)
		if err != nil {
			t.Fatal(err)
		}
		for _, bad := range []string{"eg_c2c_worker(", "#include <chrono>", "#include <thread>", "std::chrono::steady_clock::now() - t0"} {
			if strings.Contains(src, bad) {
				t.Errorf("device source contains host code %q", bad)
			}
		}
		if !strings.Contains(src, "__global__ void __launch_bounds__(32) c2c_doorbell(") {
			t.Errorf("device source lost the kernel")
		}
		if err := AuditC2CCoherence(src); err != nil {
			t.Errorf("device source: %v", err)
		}
		t.Run(fmt.Sprintf("nvrtc/%dx%d", k.Rows, k.Cols), func(t *testing.T) {
			major, minor := cudatest.RequireNVRTC(t)
			if major < 7 {
				t.Skipf("nvrtc compiles for sm_%d%d at most; __nanosleep needs sm_70", major, minor)
			}
			if _, err := cudatest.CompileSource(src, major, minor); err != nil {
				t.Fatalf("nvrtc sm_%d%d: %v", major, minor, err)
			}
		})
	}
}

// emulateC2CDoorbellKernel does what the C2CDoorbellKernel kernel does,
// on a goroutine, with device addresses xDev and yDev for the worker to
// translate. postX, if non-nil, replaces the input address it posts for
// round r. It stops early if stop is set.
func emulateC2CDoorbellKernel(slot []uint64, done int, xDev, yDev uint64, y, ysum []float32, rounds, rows, cols int,
	postX func(r int) uint64, stop *atomic.Bool) error {
	for r := range rounds {
		seq := uint64(r) + 1
		slot[C2CSlotTaskKind/8] = uint64(TaskColdMoESingleToken) | 1<<32
		slot[C2CSlotInputAddr/8] = xDev + uint64(4*r*cols)
		if postX != nil {
			slot[C2CSlotInputAddr/8] = postX(r)
		}
		slot[C2CSlotOutputAddr/8] = yDev + uint64(4*r*rows)
		atomic.StoreUint64(&slot[C2CSlotSeqNo/8], seq)
		for atomic.LoadUint64(&slot[done]) != seq {
			if stop.Load() {
				return fmt.Errorf("round %d: worker stopped", r)
			}
			runtime.Gosched()
		}
		var acc float32
		for i := range rows {
			acc += y[r*rows+i]
		}
		ysum[r] = acc
	}
	return nil
}

// TestC2CDoorbellWorkerHost runs c2cWorker against a Go emulation of the
// kernel through a slot in ordinary memory, with device addresses that
// differ from host addresses, and verifies the rounds as the device test
// does.
func TestC2CDoorbellWorkerHost(t *testing.T) {
	const xDev, yDev = 0x7000_0000, 0x9000_0000
	tests := []struct {
		name       string
		rows, cols int
		split      bool
		postX      func(r int) uint64
		wantErr    string
	}{
		{name: "16x64", rows: 16, cols: 64},
		{name: "16x64 split", rows: 16, cols: 64, split: true},
		{name: "1x1 split", rows: 1, cols: 1, split: true},
		{name: "input outside x", rows: 2, cols: 3, postX: func(r int) uint64 { return xDev + 4*3*uint64(r) + 4*3*100 }, wantErr: "outside x"},
		{name: "host address posted", rows: 2, cols: 3, postX: func(r int) uint64 { return 8 }, wantErr: "outside x"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const rounds = 50
			x, w := c2cDoorbellInputs(rounds, tt.rows, tt.cols)
			y := make([]float32, rounds*tt.rows)
			for i := range y {
				y[i] = float32(math.NaN())
			}
			ysum := make([]float32, rounds)
			slot := make([]uint64, C2CSplitSlotBytes/8)
			done := C2CSlotCompletionSeq / 8
			if tt.split {
				done = C2CSplitCompletionOffset / 8
			}
			wk := &c2cWorker{
				Slot: slot, Done: done, W: w, Rows: tt.rows, Cols: tt.cols, Timeout: 5 * time.Second,
				X: c2cSpan{host: unsafe.Pointer(&x[0]), dev: xDev, n: uintptr(4 * len(x))},
				Y: c2cSpan{host: unsafe.Pointer(&y[0]), dev: yDev, n: uintptr(4 * len(y))},
			}
			var stop atomic.Bool
			werr := make(chan error, 1)
			go func() {
				err := wk.Run(rounds)
				if err != nil {
					stop.Store(true)
				}
				werr <- err
			}()
			kerr := emulateC2CDoorbellKernel(slot, done, xDev, yDev, y, ysum, rounds, tt.rows, tt.cols, tt.postX, &stop)
			err := <-werr
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("worker: %v, want error containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil || kerr != nil {
				t.Fatalf("worker: %v; kernel: %v", err, kerr)
			}
			if tt.split && slot[C2CSlotCompletionSeq/8] != 0 {
				t.Fatalf("split completion also written in the slot line")
			}
			if err := verifyC2CDoorbellRounds(w, x, y, ysum, rounds, tt.rows, tt.cols); err != nil {
				t.Fatal(err)
			}
			cycle, service, turnaround := wk.hostSamples()
			if len(cycle) != rounds-1 || len(service) != rounds || len(turnaround) != rounds-1 {
				t.Fatalf("samples %d, %d, %d; want %d, %d, %d", len(cycle), len(service), len(turnaround), rounds-1, rounds, rounds-1)
			}
			for r := range rounds - 1 {
				if cycle[r] != service[r]+turnaround[r] || service[r] < 0 || turnaround[r] < 0 {
					t.Fatalf("round %d: cycle %d != service %d + turnaround %d", r, cycle[r], service[r], turnaround[r])
				}
			}
		})
	}
}
