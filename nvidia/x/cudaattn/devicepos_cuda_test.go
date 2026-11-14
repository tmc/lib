package cudaattn_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaattn"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// TestCausalFlashAttentionDecodeDevicePos checks that the device-position
// entry point computes exactly what CausalFlashAttentionDecode computes at the
// clamped position: bit for bit, since both run the same body.
//
// The caches hold rows past max_seq_len and pos_ptr[1] holds a different
// position, so a kernel that skips the upper clamp or reads the wrong slot
// produces a different output rather than the same one by accident.
func TestCausalFlashAttentionDecodeDevicePos(t *testing.T) {
	dev := cudatest.Require(t)
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := cudaattn.Compile(major, minor)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer mod.Close()
	decode, err := mod.Function("CausalFlashAttentionDecode")
	if err != nil {
		t.Fatal(err)
	}
	devicePos, err := mod.Function("CausalFlashAttentionDecodeDevicePos")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	const (
		qHeads  = 4
		kvHeads = 2
		headDim = 6
		maxSeq  = 64
		rows    = maxSeq + 8 // readable rows past max_seq_len
		decoy   = 5          // pos_ptr[1]
	)
	q := make([]float32, qHeads*headDim)
	k := make([]float32, rows*kvHeads*headDim)
	v := make([]float32, len(k))
	for i := range q {
		q[i] = float32((i*17)%29-14) / 7
	}
	for i := range k {
		k[i] = float32((i*11)%31-15) / 9
		v[i] = float32((i*7)%23-11) / 13
	}
	scale := float32(1 / math.Sqrt(headDim))
	dq := deviceSlice(t, dev, q)
	dk := deviceSlice(t, dev, k)
	dv := deviceSlice(t, dev, v)
	dout := deviceZeros[float32](t, dev, qHeads*headDim)
	dpos := deviceZeros[int32](t, dev, 2)
	for _, free := range []func() error{dq.Free, dk.Free, dv.Free, dout.Free, dpos.Free} {
		defer free()
	}

	run := func(t *testing.T, launch func() error) []float32 {
		t.Helper()
		if err := launch(); err != nil {
			t.Fatalf("launch: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("synchronize: %v", err)
		}
		got := make([]float32, qHeads*headDim)
		if err := dev.WithContext(func() error { return dout.CopyToHost(got) }); err != nil {
			t.Fatal(err)
		}
		return got
	}
	launcher := func(fn driver.Function, threads uint32, tokens int) *cudalaunch.Launcher {
		shared, err := cudaattn.DecodeSharedMemoryBytes(tokens, int(threads))
		if err != nil {
			t.Fatalf("DecodeSharedMemoryBytes: %v", err)
		}
		return cudalaunch.Kernel(fn).Grid(qHeads, 1, 1).Block(threads, 1, 1).SharedMem(uint32(shared)).On(stream)
	}

	tests := []struct {
		pos  int32 // stored at pos_ptr[0]
		want int   // position CausalFlashAttentionDecode runs at
	}{
		{0, 0},
		{17, 17},
		{maxSeq - 1, maxSeq - 1},
		{-5, 0},
		{maxSeq, maxSeq - 1},
		{maxSeq + 3, maxSeq - 1},
	}
	for _, threads := range []uint32{1, 32, 128} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("block%d/pos%d", threads, tt.pos), func(t *testing.T) {
				want := run(t, func() error {
					return launcher(decode, threads, tt.want+1).Launch(
						dq, dk, dv, dout,
						int32(tt.want), int32(maxSeq), int32(qHeads), int32(kvHeads), int32(headDim), scale)
				})
				if err := dev.WithContext(func() error { return dpos.CopyFromHost([]int32{tt.pos, decoy}) }); err != nil {
					t.Fatal(err)
				}
				got := run(t, func() error {
					return launcher(devicePos, threads, maxSeq).Launch(
						dq, dk, dv, dout,
						dpos, int32(maxSeq), int32(qHeads), int32(kvHeads), int32(headDim), scale)
				})
				bad := 0
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						if bad < 4 {
							t.Errorf("out[%d] = %v, want %v", i, got[i], want[i])
						}
						bad++
					}
				}
				if bad != 0 {
					t.Fatalf("pos_ptr[0]=%d: %d of %d elements differ from CausalFlashAttentionDecode at position %d", tt.pos, bad, len(want), tt.want)
				}
			})
		}
	}
}
