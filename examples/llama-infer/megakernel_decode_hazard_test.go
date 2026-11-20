//go:build !tpu

package main

import (
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestServeMegakernelHazards runs the healthy two-CTA launch of
// TestServeMegakernelHostEmuHealthy under the host race detector, which
// orders the kernel's shared-memory accesses by __syncthreads and reports
// any pair that no barrier orders. The kernel's grid barriers go through
// global atomics, which the detector does not track.
//
// The kernel passes most of its shared buffers to device functions as raw
// pointers. With clang the test checks those accesses too
// (TrackRawPointers); with another compiler a clean run covers s_stop
// only, the one array the detector's source rewriting reaches. The log
// line says which.
func TestServeMegakernelHazards(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles the megakernel under the race detector")
	}
	t.Parallel()
	cxx, err := hostemu.Compiler()
	if err != nil {
		t.Skip(err)
	}
	family, err := hostemu.CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	raw := family == "clang"
	const ctas = 2
	launch := fmt.Sprintf("run([](dim3 g, dim3 b, size_t s, auto k, auto... a) { eg_emu_launch_cluster(g, b, s, %d, k, a...); });", ctas)
	rep, err := hostemu.CheckHazards(testDeadlineContext(t), "#include <thread>\n"+serveMegakernelSource,
		hostemu.Launch{Kernel: fmt.Sprintf(serveMegaEmuLaunch, "", ctas, uint64(30*time.Second), launch), TrackRawPointers: raw},
		hostemu.BufferArg("abort_word", "unsigned int", make([]byte, 4*(serveMegaAbortCTA0+ctas))),
		hostemu.BufferArg("ready", "unsigned long long", make([]byte, 8)),
		hostemu.BufferArg("elapsed", "unsigned long long", make([]byte, 8)),
		hostemu.BufferArg("norm_x", "unsigned short", hostemu.Poison(64*2)),
	)
	if err != nil {
		t.Fatalf("CheckHazards: %v", err)
	}
	for _, h := range rep.Hazards {
		t.Errorf("hazard: %+v", h)
	}
	c := rep.Coverage
	scope := "the kernel source's loads and stores, through raw pointers too"
	if !raw {
		scope = "s_stop only; shared buffers passed to device functions as raw pointers are not checked"
	}
	t.Logf("tracked (%s): %d shared bytes read, %d written; syncs %v", scope, c.SharedReadBytes, c.SharedWriteBytes, c.Syncs)
	if c.SharedReadBytes == 0 || c.SharedWriteBytes == 0 || c.Syncs["__syncthreads"] == 0 {
		t.Errorf("checker tracked no shared memory or barriers: %+v", c)
	}
}
