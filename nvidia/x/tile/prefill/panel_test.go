package prefill

import (
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestBlockFP8PanelAssemble measures compiler decisions without CUDA custody.
func TestBlockFP8PanelAssemble(t *testing.T) {
	path := os.Getenv("TILEIR_FP8_PREFILL_ASSEMBLER")
	if path == "" {
		t.Skip("set TILEIR_FP8_PREFILL_ASSEMBLER for offline sm_121 compilation")
	}
	for _, n := range []int{145, 1024, 5120, 17408} {
		p := BlockFP8{Tokens: 277, Outputs: n, Depth: 5120}
		for _, mode := range []struct {
			name string
			wide bool
		}{
			{"base", false},
			{"panel", true},
		} {
			t.Run(fmt.Sprintf("%s/%d", mode.name, n), func(t *testing.T) {
				mod, err := p.module(true, mode.wide)
				if err != nil {
					t.Fatal(err)
				}
				code, err := mod.EncodeBytecode()
				if err != nil {
					t.Fatal(err)
				}
				result, err := tileir.Assemble(t.Context(), code, tileir.WithArch(12, 1), tileir.WithPath(path), tileir.WithRemarks("all"))
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("bytecode_sha256=%x cubin_sha256=%x bytes=%d TMA misses=%d MMA misses=%d",
					sha256.Sum256(code), sha256.Sum256(result.CUBIN), len(result.CUBIN),
					len(result.TMAFailures()), len(result.TensorCoreFailures()))
				if dest := os.Getenv("TILEIR_FP8_PANEL_ARTIFACT_DIR"); dest != "" {
					name := filepath.Join(dest, fmt.Sprintf("%s-277-%d-5120.cubin", mode.name, n))
					if err := os.WriteFile(name, result.CUBIN, 0o600); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	}
}

// TestBlockFP8PanelNative compares the fixed baseline and panel emission
// on the same allocations. It measures kernel launches without quantization.
func TestBlockFP8PanelNative(t *testing.T) {
	dev, stream, opts := requireNativePrefill(t)
	for _, n := range []int{1024, 5120, 17408} {
		p := BlockFP8{Tokens: 277, Outputs: n, Depth: 5120}
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			base, err := p.CompileDynamic(t.Context(), opts...)
			if err != nil {
				t.Fatal(err)
			}
			panel, err := p.CompilePanel(t.Context(), opts...)
			if err != nil {
				t.Fatal(err)
			}
			a := loadNativePrefill(t, base, dev)
			b := loadNativePrefill(t, panel, dev)
			x, w, xs, ws := nativeProjectionInputs(p)
			y := make([]float32, p.Tokens*p.Outputs)
			for i := range y {
				y[i] = float32(math.NaN())
			}
			xBuf := upload(t, dev, append(x, 0))
			first := Buffers{
				Activations: xBuf.Slice(0, len(x)), Weights: upload(t, dev, w),
				ActivationScales: upload(t, dev, xs), WeightScales: upload(t, dev, ws),
				Output: upload(t, dev, y),
			}
			wide := first
			wide.Output = upload(t, dev, y)
			misaligned := wide
			misaligned.Activations = xBuf.Slice(1, len(x)+1)
			if err := b.Launch(stream, misaligned); err == nil || !strings.Contains(err.Error(), "16-byte aligned") {
				t.Fatalf("misaligned panel buffer: %v", err)
			}

			for range 3 {
				if err := a.Launch(stream, first); err != nil {
					t.Fatal(err)
				}
				if err := b.Launch(stream, wide); err != nil {
					t.Fatal(err)
				}
			}
			if err := stream.Synchronize(t.Context()); err != nil {
				t.Fatal(err)
			}
			want, got := make([]float32, len(y)), make([]float32, len(y))
			if err := first.Output.CopyToHost(want); err != nil {
				t.Fatal(err)
			}
			if err := wide.Output.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("element %d: panel=%v baseline=%v", i, v, want[i])
				}
			}
			t.Logf("bitwise matched %d finite outputs", len(got))

			for i := range 3 {
				a0 := panelTime(t, dev, stream, a, first)
				b0 := panelTime(t, dev, stream, b, wide)
				b1 := panelTime(t, dev, stream, b, wide)
				a1 := panelTime(t, dev, stream, a, first)
				t.Logf("ABBA %d mean/launch base=%v panel=%v panel=%v base=%v", i, a0, b0, b1, a1)
			}
		})
	}
}

func panelTime(t *testing.T, dev *cuda.Device, stream *cuda.Stream, k *Kernel, b Buffers) time.Duration {
	t.Helper()
	start, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer start.Close()
	end, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer end.Close()
	if err := start.Record(stream); err != nil {
		t.Fatal(err)
	}
	const launches = 20
	for range launches {
		if err := k.Launch(stream, b); err != nil {
			t.Fatal(err)
		}
	}
	if err := end.Record(stream); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(t.Context()); err != nil {
		t.Fatal(err)
	}
	dur, err := end.ElapsedSince(start)
	if err != nil {
		t.Fatal(err)
	}
	return dur / launches
}
