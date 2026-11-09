//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestServeArgmaxDifferential needs no model weights. Both input buffers are
// tested at all float offsets within a vector, including the headScale layout.
func TestServeArgmaxDifferential(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	k, closeKernel := serveArgmaxKernel(t, dev, serveKernelsCUDA)
	defer closeKernel()
	for _, vocab := range []int{255, 256, 257, 4099, 4100, 50257, 50260, 128256} {
		logits, scales, _, _ := serveArgmaxEdges(vocab)
		if vocab == 128256 {
			logits, scales = serveArgmaxNormal(vocab)
		}
		for rowOffset := range 4 {
			for scaleOffset := range 4 {
				t.Run(fmt.Sprintf("vocab%d/logits%d/scales%d", vocab, rowOffset, scaleOffset), func(t *testing.T) {
					for _, ws := range [][]float32{nil, scales} {
						want := serveArgmaxReference(logits, ws, vocab)
						got := runServeArgmax(t, dev, k, logits, ws, vocab, rowOffset, scaleOffset)
						if !slices.Equal(got, want) {
							t.Fatalf("scaled=%t got %v, want %v", ws != nil, got, want)
						}
					}
				})
			}
		}
	}
}

func TestServeArgmaxScanMutants(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	for _, test := range []struct {
		name, old, new string
		vocab          int
		rowOffset      int
	}{
		{"drop-scale", "if (w_scale) {", "if (false) {", 50260, 0},
		{"drop-fourth-component", "j < 4", "j < 3", 50260, 0},
		{"drop-last-vector", "i < vocab / 4", "i < vocab / 4 - 1", 50260, 0},
		{"drop-last-scalar", "i < vocab;", "i < vocab - 1;", 50257, 0},
		{"last-scalar-tie", "v == best && i < index", "v == best && i > index", 50257, 0},
		{"last-vector-tie", "values[j] == best && c < index", "values[j] == best && c > index", 50260, 0},
		{"wrong-scale-component", "v.w *= w.w", "v.w *= w.z", 128256, 0},
		{"ignore-row-alignment", "((unsigned long long)row & 15u) == 0", "true", 50260, 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			start := strings.Index(serveKernelsCUDA, "void ServeArgmax(")
			end := strings.Index(serveKernelsCUDA[start:], "// smem_addr") + start
			scan := serveKernelsCUDA[start:end]
			if strings.Count(scan, test.old) != 1 {
				t.Fatalf("mutation target %q is not unique", test.old)
			}
			mutated := strings.Replace(scan, test.old, test.new, 1)
			if test.rowOffset != 0 {
				// An invalid vector load can poison the CUDA context for all
				// remaining tests. Detect entry into the forbidden branch
				// with a uniform CTA tripwire before the first vector load.
				const target = "const float4* row4 ="
				if strings.Count(mutated, target) != 1 {
					t.Fatal("missing alignment tripwire target")
				}
				mutated = strings.Replace(mutated, target, `if (((unsigned long long)row & 15u) != 0) {
    if (threadIdx.x == 0) tokens[r] = -1;
    return;
}
        `+target, 1)
			}
			src := serveKernelsCUDA[:start] + mutated + serveKernelsCUDA[end:]
			k, closeKernel := serveArgmaxKernel(t, dev, src)
			defer closeKernel()
			logits, scales, want, _ := serveArgmaxEdges(test.vocab)
			if test.name == "wrong-scale-component" {
				logits, scales = serveArgmaxNormal(test.vocab)
				want = serveArgmaxReference(logits, scales, test.vocab)
			}
			got := runServeArgmax(t, dev, k, logits, scales, test.vocab, test.rowOffset, 0)
			if slices.Equal(got, want) {
				t.Fatalf("mutant survived: %v", got)
			}
			t.Logf("rejected: got %v, want %v", got, want)
		})
	}
}

func serveArgmaxKernel(t *testing.T, dev *cuda.Device, src string) (*cuda.Kernel, func()) {
	t.Helper()
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithName("llama_serve_argmax.cu"), nvrtcx.WithDeviceArch(dev), nvrtcx.WithDefines("CUDAPROFILE_DISABLE=1"))
	if err != nil {
		t.Fatal(err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		t.Fatal(err)
	}
	var kernels serveKernels
	if err := cudalaunch.BindOwned(mod, &kernels); err != nil {
		mod.Close()
		t.Fatal(err)
	}
	return kernels.Argmax, func() { mod.Close() }
}

func runServeArgmax(t *testing.T, dev *cuda.Device, k *cuda.Kernel, logits, scales []float32, vocab, rowOffset, scaleOffset int) []int32 {
	t.Helper()
	rows := len(logits) / vocab
	got := make([]int32, rows)
	err := dev.WithContext(func() error {
		in, err := cudamem.Alloc[float32](dev, len(logits)+rowOffset)
		if err != nil {
			return err
		}
		defer in.Free()
		row := in.Slice(rowOffset, in.Len())
		if err := row.CopyFromHost(logits); err != nil {
			return err
		}
		var ws driver.DevicePtr
		if scales != nil {
			buf, err := cudamem.Alloc[float32](dev, len(scales)+scaleOffset)
			if err != nil {
				return err
			}
			defer buf.Free()
			w := buf.Slice(scaleOffset, buf.Len())
			if err := w.CopyFromHost(scales); err != nil {
				return err
			}
			ws = w.Ptr()
		}
		out, err := cudamem.Alloc[int32](dev, rows)
		if err != nil {
			return err
		}
		defer out.Free()
		stream, err := dev.NewStream()
		if err != nil {
			return err
		}
		defer stream.Close()
		if err := cudalaunch.OwnedKernel(k).On(stream).Grid(uint32(rows), 1, 1).Block(1024, 1, 1).Launch(row, ws, out, int32(vocab)); err != nil {
			return err
		}
		if err := out.CopyToHostAsync(got, stream); err != nil {
			return err
		}
		return stream.Synchronize(context.Background())
	})
	if err != nil {
		t.Fatal(err)
	}
	return got
}
