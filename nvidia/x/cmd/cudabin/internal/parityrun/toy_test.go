package parityrun

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The toy tests run the real embedded driver on a GPU host. Set
// PARITYRUN_PYTHON to the runtime interpreter (with torch) and
// PARITYRUN_CUDA_HOME to the toolkit, and run under gpu-lock:
//
//	gpu-lock go test -run Toy ./cudabin/internal/parityrun
func toyRunner(t *testing.T, timeout time.Duration) *Runner {
	t.Helper()
	py := os.Getenv("PARITYRUN_PYTHON")
	if py == "" {
		t.Skip("PARITYRUN_PYTHON not set")
	}
	ix, err := IndexDirs("testdata/toy")
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(Options{
		Python:     py,
		CUDAHome:   os.Getenv("PARITYRUN_CUDA_HOME"),
		WorkDir:    t.TempDir(),
		RunTimeout: timeout,
		Files:      ix,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

func toyFile(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata/toy", name))
	if err != nil {
		t.Fatal(err)
	}
	return Digest(data)
}

const toyN = 4096

// toyCase returns bf16 inputs a[i] = i/16, b[i] = -i/32, exact in bf16
// for small i, rounded for large i.
func toyCase() Case {
	a := make([]byte, 2*toyN)
	b := make([]byte, 2*toyN)
	for i := range toyN {
		binary.LittleEndian.PutUint16(a[2*i:], bf16(float32(i)/16))
		binary.LittleEndian.PutUint16(b[2*i:], bf16(-float32(i)/32))
	}
	return Case{ID: "toy/nominal", Dims: map[string]int64{"N": toyN}, Inputs: []Tensor{
		{Name: "a", DType: "bf16", Shape: []int64{toyN}, SHA256: Digest(a), Data: a},
		{Name: "b", DType: "bf16", Shape: []int64{toyN}, SHA256: Digest(b), Data: b},
	}}
}

// bf16 rounds f to bfloat16, nearest even (no NaN inputs here).
func bf16(f float32) uint16 {
	u := math.Float32bits(f)
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

func toySubject(t *testing.T, file string) Subject {
	return Subject{ID: "candidate", SHA256: toyFile(t, file), Hint: file, Entry: "Model",
		Init: json.RawMessage(`[{"dim": "N"}]`), Env: map[string]string{}, Calls: 2,
		Outputs: []Output{{Name: "o", DType: "bf16", Shape: []int64{toyN}}}}
}

func TestToyDeterministic(t *testing.T) {
	r := toyRunner(t, 5*time.Minute)
	ctx := context.Background()
	s := toySubject(t, "add.py")
	o1, info, err := r.RunSubject(ctx, s, toyCase())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device %q gpu driver %q python %s torch %s (cuda %s) toolkit %s",
		info.DeviceName, info.GPUDriver, info.Python, info.Torch, info.TorchCUDA, info.CUDAToolkit)
	o2, _, err := r.RunSubject(ctx, s, toyCase())
	if err != nil {
		t.Fatal(err)
	}
	for _, call := range []int{1, 2} {
		if !bytes.Equal(o1[call][0].Data, o2[call][0].Data) {
			t.Errorf("call %d output differs across runs", call)
		}
	}
	if !bytes.Equal(o1[1][0].Data, o1[2][0].Data) {
		t.Errorf("call 2 output differs from call 1")
	}

	// The runtime the run observed, pinned, passes.
	s.Runtime = info.Runtime()
	if _, _, err := r.RunSubject(ctx, s, toyCase()); err != nil {
		t.Fatalf("pinned runtime: %v", err)
	}

	for _, dev := range []string{"gpu", "cpu"} {
		o := Oracle{ID: "fp64", SHA256: toyFile(t, "add_oracle.py"), Hint: "add_oracle.py", Entry: "add64",
			Device: dev, Outputs: []Output{{Name: "o", DType: "f64", Shape: []int64{toyN}}}}
		a, _, err := r.RunOracle(ctx, o, toyCase())
		if err != nil {
			t.Fatal(err)
		}
		b, _, err := r.RunOracle(ctx, o, toyCase())
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a[0].Data, b[0].Data) {
			t.Errorf("%s oracle output differs across runs", dev)
		}
		in := toyCase().Inputs
		for i := range toyN {
			want := bf16f(in[0].Data[2*i:]) + bf16f(in[1].Data[2*i:])
			if got := math.Float64frombits(binary.LittleEndian.Uint64(a[0].Data[8*i:])); got != want {
				t.Fatalf("%s oracle o[%d] = %v, want %v", dev, i, got, want)
			}
		}
	}
}

func bf16f(b []byte) float64 {
	return float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16))
}

func TestToyErrors(t *testing.T) {
	r := toyRunner(t, 60*time.Second)
	ctx := context.Background()
	tests := []struct {
		name string
		run  func() error
		want string
	}{
		{"crash", func() error {
			_, _, err := r.RunSubject(ctx, toySubject(t, "crash.py"), toyCase())
			return err
		}, "driver failed"},
		{"raise", func() error {
			_, _, err := r.RunSubject(ctx, toySubject(t, "raise.py"), toyCase())
			return err
		}, "SystemExit"},
		{"timeout", func() error {
			_, _, err := r.RunSubject(ctx, toySubject(t, "sleep.py"), toyCase())
			return err
		}, "timeout"},
		{"missing output", func() error {
			o := Oracle{ID: "fp64", SHA256: toyFile(t, "add_oracle.py"), Entry: "add64", Device: "gpu",
				Outputs: []Output{{Name: "o"}, {Name: "topk_margin"}}}
			_, _, err := r.RunOracle(ctx, o, toyCase())
			return err
		}, "no output topk_margin"},
		{"runtime mismatch", func() error {
			s := toySubject(t, "add.py")
			s.Runtime = Runtime{"torch": "0.0"}
			_, _, err := r.RunSubject(ctx, s, toyCase())
			return err
		}, "runtime mismatch"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			start := time.Now()
			err := tt.run()
			t.Logf("%.1fs: %v", time.Since(start).Seconds(), firstLine(err))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want it to mention %q", err, tt.want)
			}
		})
	}
}

func firstLine(err error) string {
	if err == nil {
		return "<nil>"
	}
	s, _, _ := strings.Cut(err.Error(), "\n")
	return s
}
