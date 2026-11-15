package cudalower

import (
	"bytes"
	"context"
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// loadGEMMNative compiles Prelude and g's CUDA to machine code for dev and
// returns the M = m instantiation.
func loadGEMMNative(t *testing.T, dev *cuda.Device, g SkinnyGEMM, m int) driver.Function {
	t.Helper()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	src, err := g.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	expr := fmt.Sprintf("%s<%d>", g.Name, m)
	cm, err := nvrtcx.Compile(Prelude+"\n"+src,
		nvrtcx.WithName(g.Name+".cu"),
		nvrtcx.WithPhysicalArch(major, minor),
		nvrtcx.WithNameExpressions(expr),
		nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	name, ok := cm.LoweredName(expr)
	if !ok {
		t.Fatalf("no lowered name for %s", expr)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(mod.Close); err != nil {
			t.Error(err)
		}
	})
	fn, err := mod.Function(name)
	if err != nil {
		t.Fatal(err)
	}
	return fn
}

// runGEMMNative launches fn twice on x, w and the F32 extras with out
// poisoned and the workspace zeroed, and returns out and the workspace.
// word < 0 passes a null fault word; withFault false passes none.
func runGEMMNative(dev *cuda.Device, g SkinnyGEMM, fn driver.Function, m int, x, w []uint16, withFault bool, word int32, extras ...[]float32) (out, ws []byte, err error) {
	cols := g.N
	if g.GLU {
		cols = g.N / 2
	}
	grid, block, err := g.Grid()
	if err != nil {
		return nil, nil, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return nil, nil, err
	}
	defer stream.Close()
	err = dev.WithContext(func() error {
		dx, err := cudamem.Alloc[uint16](dev, len(x))
		if err != nil {
			return err
		}
		defer dx.Free()
		dw, err := cudamem.Alloc[uint16](dev, len(w))
		if err != nil {
			return err
		}
		defer dw.Free()
		outBytes := m * cols * g.Out.Bits() / 8
		dout, err := cudamem.Alloc[byte](dev, outBytes)
		if err != nil {
			return err
		}
		defer dout.Free()
		if err := dx.CopyFromHost(x); err != nil {
			return err
		}
		if err := dw.CopyFromHost(w); err != nil {
			return err
		}
		if err := dout.CopyFromHost(poison(outBytes)); err != nil {
			return err
		}
		args := []any{dx, dw}
		for _, e := range extras {
			de, err := cudamem.Alloc[float32](dev, len(e))
			if err != nil {
				return err
			}
			defer de.Free()
			if err := de.CopyFromHost(e); err != nil {
				return err
			}
			args = append(args, de)
		}
		args = append(args, dout)
		var dws cudamem.Slice[byte]
		if n := g.WorkspaceBytes(); n > 0 {
			if dws, err = cudamem.Alloc[byte](dev, n); err != nil {
				return err
			}
			defer dws.Free()
			if err := dws.CopyFromHost(make([]byte, n)); err != nil {
				return err
			}
			args = append(args, dws)
		}
		if withFault {
			if word < 0 {
				args = append(args, driver.DevicePtr(0))
			} else {
				df, err := cudamem.Alloc[int32](dev, 1)
				if err != nil {
					return err
				}
				defer df.Free()
				if err := df.CopyFromHost([]int32{word}); err != nil {
					return err
				}
				args = append(args, df)
			}
		}
		for range 2 {
			if err := cudalaunch.Kernel(fn).On(stream).Grid(uint32(grid[0]), uint32(grid[1]), 1).Block(uint32(block[0]), 1, 1).Launch(args...); err != nil {
				return err
			}
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}
		out = make([]byte, outBytes)
		if err := dout.CopyToHost(out); err != nil {
			return err
		}
		if dws.Len() > 0 {
			ws = make([]byte, dws.Len())
			if err := dws.CopyToHost(ws); err != nil {
				return err
			}
		}
		return nil
	})
	return out, ws, err
}

// TestSkinnyGEMMFaultSkipNative runs each fault-skip case on the device: a
// clean or null word gives the plain kernel's bytes and a nonzero word
// leaves out and the workspace untouched.
func TestSkinnyGEMMFaultSkipNative(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() })
	for _, tt := range faultSkipCases {
		t.Run(tt.name, func(t *testing.T) {
			plain := tt.g
			plain.Name = "gemm_plain_" + tt.name
			skip := tt.g
			skip.Name = "gemm_skip_" + tt.name
			skip.FaultSkip = true
			r := rand.New(rand.NewPCG(3, 4))
			x := randBF16(r, tt.m*tt.g.K, 1)
			w := randBF16(r, tt.g.N*tt.g.K, 0.05)
			wantOut, wantWS, err := runGEMMNative(dev, plain, loadGEMMNative(t, dev, plain, tt.m), tt.m, x, w, false, 0)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Equal(wantOut, poison(len(wantOut))) {
				t.Fatal("plain kernel wrote nothing")
			}
			fn := loadGEMMNative(t, dev, skip, tt.m)
			for _, word := range []int32{0, -1, 1, 8, 1 << 30} {
				out, ws, err := runGEMMNative(dev, skip, fn, tt.m, x, w, true, word)
				if err != nil {
					t.Fatal(err)
				}
				if word <= 0 {
					if !bytes.Equal(out, wantOut) || !bytes.Equal(ws, wantWS) {
						t.Errorf("word %d: output differs from the plain kernel's", word)
					}
					continue
				}
				if !bytes.Equal(out, poison(len(out))) {
					t.Errorf("word %#x: kernel wrote out", word)
				}
				if !bytes.Equal(ws, make([]byte, len(ws))) {
					t.Errorf("word %#x: kernel wrote its workspace", word)
				}
			}
		})
	}
}
