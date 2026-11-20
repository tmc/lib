//go:build ptxcubin_physical

package ptxcubin_test

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestPhysical compiles the Example's kernel with each tool, runs it on
// device 0 and checks every element. Run it on an sm_121a device with
//
//	go test -tags ptxcubin_physical -run Physical ./x/compile/ptxcubin
func TestPhysical(t *testing.T) {
	mod, err := vectorAdd().Module()
	if err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	const n = 100003
	x, y := make([]float32, n), make([]float32, n)
	for i := range x {
		x[i], y[i] = float32(i)*0.5, float32(n-i)
	}
	for _, tool := range []string{ptxcubin.NVJitLink, ptxcubin.PTXAS} {
		t.Run(tool, func(t *testing.T) {
			res, err := ptxcubin.Compile(context.Background(), []byte(mod.String()), ptxcubin.Options{Tool: tool})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s %s (%s): %d-byte cubin for %s", res.Tool, res.Version, res.Path, len(res.CUBIN), res.Arch)
			m, err := cuda.LoadModule(dev, res.CUBIN)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			k, err := m.Function("vadd")
			if err != nil {
				t.Fatal(err)
			}
			var bufs [3]cuda.Slice[float32]
			for i := range bufs {
				if bufs[i], err = cuda.Alloc[float32](dev, n); err != nil {
					t.Fatal(err)
				}
				defer bufs[i].Close()
			}
			if err := bufs[0].CopyFromHost(x); err != nil {
				t.Fatal(err)
			}
			if err := bufs[1].CopyFromHost(y); err != nil {
				t.Fatal(err)
			}
			if err := k.Grid((n+255)/256, 1, 1).Block(256, 1, 1).Launch(bufs[0], bufs[1], bufs[2], uint32(n)); err != nil {
				t.Fatal(err)
			}
			z := make([]float32, n)
			if err := bufs[2].CopyToHost(z); err != nil {
				t.Fatal(err)
			}
			for i := range z {
				if want := x[i] + y[i]; z[i] != want {
					t.Fatalf("z[%d] = %v, want %v", i, z[i], want)
				}
			}
		})
	}
}
