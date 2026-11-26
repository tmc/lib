package egcompilecmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

//go:generate go test -run ^TestResidualNormGolden$ -refresh-residual-norm-golden

const residualNormModelIR = "../../../../../../examples/internal/egraphfacts/testdata/pl20-residual-norm.modelir"

var refreshResidualNormGolden = flag.Bool("refresh-residual-norm-golden", false, "refresh the PL20 residual norm artifact digests")

func TestResidualNormGolden(t *testing.T) {
	out := filepath.Join(t.TempDir(), "out")
	var stderr bytes.Buffer
	if rc := run([]string{"residual-norm", "-modelir", residualNormModelIR, "-aot-out", out}, &bytes.Buffer{}, &stderr); rc != 0 {
		t.Fatalf("export residual norm: status %d: %s", rc, &stderr)
	}
	entries, err := os.ReadDir(out)
	if err != nil {
		t.Fatal(err)
	}
	var digests bytes.Buffer
	for _, entry := range entries {
		data, err := os.ReadFile(filepath.Join(out, entry.Name()))
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&digests, "%x  %s\n", sha256.Sum256(data), entry.Name())
	}
	const golden = "testdata/pl20-residual-norm.sha256"
	if *refreshResidualNormGolden {
		if err := os.WriteFile(golden, digests.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(digests.Bytes(), want) {
		t.Fatalf("PL20 residual norm artifact drift\ngot:\n%swant:\n%s", &digests, want)
	}
}

func TestResidualNormAOT(t *testing.T) {
	fixture := residualNormModelIR
	dir := t.TempDir()
	out := filepath.Join(dir, "out")
	invoke := func(path, flag, dest string, want int) string {
		t.Helper()
		var stderr bytes.Buffer
		if got := run([]string{"residual-norm", "-modelir", path, flag, dest}, &bytes.Buffer{}, &stderr); got != want {
			t.Fatalf("%s returned %d, want %d: %s", flag, got, want, &stderr)
		}
		return stderr.String()
	}
	invoke(fixture, "-aot-out", out, 0)
	invoke(fixture, "-aot-check", out, 0)
	read := func(name string) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	var receipt residualNormReceipt
	if err := json.Unmarshal(read("plan.json"), &receipt); err != nil {
		t.Fatal(err)
	}
	if receipt.Provenance != "handoff-derived substrate" || receipt.ModelIRSHA256 != residualNormModelIRSHA ||
		receipt.Target != "sm_103a" || receipt.Epsilon != 1e-5 || len(receipt.TileIR) != 1 || len(receipt.SHA256) != 2 ||
		receipt.CUDA.Entry == "" || receipt.CUDA.Rows != 1 || receipt.CUDA.Grid != [3]int{1, 1, 1} {
		t.Fatalf("unexpected launch receipt: %+v", receipt)
	}
	const width = 960
	if len(receipt.Inputs) != 3 || len(receipt.Outputs) != 2 {
		t.Fatalf("unexpected buffer manifest: %+v", receipt)
	}
	for _, tns := range append(receipt.Inputs, receipt.Outputs...) {
		wantType, wantShape := lower.BF16, []int{1, width}
		if tns.Name == "norm_weight" {
			wantType, wantShape = lower.F32, []int{width}
		}
		if tns.DType != wantType || !slices.Equal(tns.Shape, wantShape) {
			t.Fatalf("unexpected buffer %+v", tns)
		}
	}
	if !bytes.Contains(read(receipt.CUDA.File), []byte(receipt.CUDA.Entry+"(")) {
		t.Fatal("launch entry missing from CUDA source")
	}
	for name, want := range receipt.SHA256 {
		if got := fmt.Sprintf("%x", sha256.Sum256(read(name))); got != want {
			t.Errorf("%s: digest %s, want %s", name, got, want)
		}
	}

	residual, branch, sum, norm := make([]uint16, width), make([]uint16, width), make([]uint16, width), make([]uint16, width)
	weight := make([]float32, width)
	for i := range residual {
		residual[i] = cuda.BF16bits(1 + float32(i%5)/8)
		branch[i] = cuda.BF16bits(float32(i%3-1) / 256)
		weight[i] = 0.99123 + float32(i%7)/9
	}
	buffers := map[string]any{"residual": residual, "branch": branch, "norm_weight": weight, "residual_out": sum, "norm_out": norm}
	launch := receipt.TileIR[0]
	mod, err := tileir.ParseBytes(read(launch.File))
	if err != nil {
		t.Fatal(err)
	}
	fn := mod.Functions[0]
	if fn.Name != launch.Entry || len(fn.Params) != len(launch.Bindings) {
		t.Fatalf("Tile IR entry or parameter count disagrees with launch receipt: %+v", launch)
	}
	args := make(map[string]any)
	for i, b := range launch.Bindings {
		buf, ok := buffers[b.Tensor]
		if !ok || b.Parameter != fn.Params[i].Name {
			t.Fatalf("invalid launch binding %+v", b)
		}
		args[strings.TrimPrefix(b.Parameter, "%")] = buf
	}
	if err := lower.EvalBuffers(mod, launch.Grid, args); err != nil {
		t.Fatal(err)
	}
	var squareSum float64
	for i, got := range sum {
		want := cuda.BF16bits(cuda.BF16frombits(residual[i]) + cuda.BF16frombits(branch[i]))
		if got != want {
			t.Fatalf("pre-norm BF16 sum at %d: %#x, want %#x", i, got, want)
		}
		v := float64(cuda.BF16frombits(want))
		squareSum += v * v
	}
	inv := 1 / float32(math.Sqrt(float64(float32(squareSum/width)+1e-5)))
	for i, got := range norm {
		want := cuda.BF16bits(cuda.BF16frombits(sum[i]) * inv * weight[i])
		if got != want {
			t.Fatalf("normalized value at %d: %#x, want %#x", i, got, want)
		}
	}

	t.Run("CUDA", func(t *testing.T) {
		if _, err := hostemu.Compiler(); err != nil {
			t.Skip(err)
		}
		var bound []hostemu.Buffer
		for _, tns := range append(receipt.Inputs, receipt.Outputs...) {
			data, err := binary.Append(nil, binary.LittleEndian, buffers[tns.Name])
			if err != nil {
				t.Fatal(err)
			}
			if tns.Name == "residual_out" || tns.Name == "norm_out" {
				data = hostemu.Poison(len(data))
			}
			bound = append(bound, hostemu.Buffer{Name: tns.Name, CType: tns.DType.CType(), Data: data})
		}
		c := receipt.CUDA
		call := fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), 0, %s, %d, %s)",
			c.Grid[0], c.Grid[1], c.Grid[2], c.Block[0], c.Block[1], c.Block[2], c.Entry, c.Rows, strings.Join(c.Arguments, ", "))
		got, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source: string(read(c.File)), Launch: call, Buffers: bound, CheckStatus: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		for _, tns := range receipt.Outputs {
			want, err := binary.Append(nil, binary.LittleEndian, buffers[tns.Name])
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got[tns.Name], want) {
				t.Errorf("emulated CUDA %s differs from checked Tile IR output", tns.Name)
			}
		}
	})

	if err := os.WriteFile(filepath.Join(out, launch.File), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	if errText := invoke(fixture, "-aot-check", out, 1); !strings.Contains(errText, launch.File) {
		t.Fatalf("drift diagnostic omitted artifact: %s", errText)
	}
	raw, err := os.ReadFile(fixture)
	if err != nil {
		t.Fatal(err)
	}
	changed := filepath.Join(dir, "different.modelir")
	if err := os.WriteFile(changed, bytes.Replace(raw, []byte("eps=1e-5"), []byte("eps=1e-6"), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	unpublished := filepath.Join(dir, "unpublished")
	if errText := invoke(changed, "-aot-out", unpublished, 1); !strings.Contains(errText, "unsupported ModelIR sha256") {
		t.Fatalf("source mutation not rejected: %s", errText)
	}
	if _, err := os.Stat(unpublished); !os.IsNotExist(err) {
		t.Fatalf("mutated ModelIR left a partial publication: %v", err)
	}
}
