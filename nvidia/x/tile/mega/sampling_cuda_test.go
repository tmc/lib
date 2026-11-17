// SPDX-License-Identifier: Apache-2.0

package mega_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestGumbelHeaderCompiles runs GumbelHeader and the draws kernel
// through NVRTC, so a syntax or type error shows without a device.
func TestGumbelHeaderCompiles(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	if _, err := nvrtc.Compile(mega.GumbelHeader+drawsSource,
		nvrtc.WithName("cudamega_gumbel_draws.cu"),
		nvrtc.WithPhysicalArch(major, minor)); err != nil {
		t.Fatal(err)
	}
}

// TestGumbelDeviceDistributionCUDA is [TestGumbelDeviceDistribution] on
// a device: the device's logf may differ from the host's by an ulp, so a
// draw may leave the host's only at a near tie.
func TestGumbelDeviceDistributionCUDA(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() })
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := nvrtc.Compile(mega.GumbelHeader+drawsSource,
		nvrtc.WithName("cudamega_gumbel_draws.cu"),
		nvrtc.WithPhysicalArch(major, minor))
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(mod.Close); err != nil {
			t.Error(err)
		}
	})
	fn, err := mod.Function("gumbel_draws")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})

	arms := sampleArms()
	vocab := len(arms[0].logits)
	var logits []float32
	var rows []mega.SampleRow
	var pos []uint32
	var arm []int32
	for a, d := range arms {
		logits = append(logits, d.logits...)
		rows = append(rows, d.rows...)
		pos = append(pos, d.pos...)
		for range d.rows {
			arm = append(arm, int32(a))
		}
	}
	n := len(rows)
	out := make([]int32, n)
	for i := range out {
		out[i] = -7
	}
	err = dev.WithContext(func() error {
		a := cuda.NewArena(dev)
		defer a.Close()
		dLogits := cuda.AllocIn[float32](a, "logits", len(logits))
		dRows := cuda.AllocIn[mega.SampleRow](a, "rows", n)
		dPos := cuda.AllocIn[uint32](a, "pos", n)
		dArm := cuda.AllocIn[int32](a, "arm", n)
		dOut := cuda.AllocIn[int32](a, "out", n)
		if err := a.Err(); err != nil {
			return err
		}
		for _, err := range []error{
			dLogits.CopyFromHost(logits), dRows.CopyFromHost(rows), dPos.CopyFromHost(pos),
			dArm.CopyFromHost(arm), dOut.CopyFromHost(out),
		} {
			if err != nil {
				return err
			}
		}
		err := cuda.RawKernel(fn).On(stream).
			Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).
			Launch(dLogits, dRows, dPos, dArm, dOut, int32(n), int32(vocab))
		if err != nil {
			return err
		}
		if err := stream.Synchronize(t.Context()); err != nil {
			return err
		}
		return dOut.CopyToHost(out)
	})
	if err != nil {
		t.Fatal(err)
	}
	draws := make([][]int32, len(arms))
	off := 0
	for a, d := range arms {
		draws[a] = out[off : off+len(d.rows)]
		off += len(d.rows)
	}
	judgeArms(t, arms, draws, 1e-5)
}
