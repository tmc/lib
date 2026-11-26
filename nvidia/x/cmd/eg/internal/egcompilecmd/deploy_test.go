package egcompilecmd

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

//go:generate go test -run ^TestDeploymentGolden$ -refresh-aot-fixture

var refreshAOTFixture = flag.Bool("refresh-aot-fixture", false, "regenerate the reviewed deployment fixture digests")

func TestDeploymentGolden(t *testing.T) {
	out := filepath.Join(t.TempDir(), "out")
	var stdout, stderr bytes.Buffer
	invoke := func(mode string) {
		t.Helper()
		if rc := run([]string{"-deploy", "testdata/deploy.yaml", mode, out}, &stdout, &stderr); rc != 0 {
			t.Fatalf("%s status %d: %s", mode, rc, &stderr)
		}
	}
	invoke("-aot-out")
	invoke("-aot-check")
	var digests bytes.Buffer
	for _, name := range []string{"kernels.cu", "kernels_tvmffi.h", "plan.json"} {
		data, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&digests, "%x  %s\n", sha256.Sum256(data), name)
	}
	data := checkAOTTileIR(t)
	fmt.Fprintf(&digests, "%x  %s\n", sha256.Sum256(data), "m3-kernel000.tileir")
	golden := "testdata/deploy.sha256"
	if *refreshAOTFixture {
		if err := os.WriteFile(golden, digests.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(want, digests.Bytes()) {
		t.Fatalf("deployment artifact digests changed\ngot:\n%swant:\n%s", &digests, want)
	}
}

func TestReadDeployment(t *testing.T) {
	const valid = "facts: model.json\ndevice: NVIDIA H200\n"
	for _, test := range []struct {
		name string
		text string
		want string
	}{
		{"required facts", "device: NVIDIA H200\n", "facts and device are required"},
		{"duplicate key", valid + "facts: other.json\n", "unique deployment key"},
		{"unknown key", valid + "tp: 4\n", `unknown deployment key "tp"`},
		{"scalar buckets", valid + "buckets: 16\n", "buckets must be a list"},
		{"missing bucket", valid + "buckets: [1, , 16]\n", "empty bucket in list"},
		{"duplicate buckets", valid + "buckets: [1, 01]\n", "duplicate M bucket 1"},
		{"invalid sequence length", valid + "sequence_length: 0\n", "sequence length must be positive"},
		{"invalid boolean", valid + "tileir: yes\n", "tileir must be true or false"},
	} {
		t.Run(test.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "deploy.yaml")
			if err := os.WriteFile(path, []byte(test.text), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := readDeployment(path); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("got %v, want %q", err, test.want)
			}
		})
	}
}

func TestDeployRejectsUnsupportedTileIR(t *testing.T) {
	dir := t.TempDir()
	facts, err := filepath.Abs("testdata/llama-3.2-1b-instruct.facts.json")
	if err != nil {
		t.Fatal(err)
	}
	config := filepath.Join(dir, "deploy.yaml")
	if err := os.WriteFile(config, fmt.Appendf(nil, "facts: %q\ndevice: NVIDIA H200\nbuckets: [1]\nsequence_length: 256\ntileir: true\n", facts), 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	out := filepath.Join(dir, "out")
	if rc := run([]string{"-deploy", config, "-aot-out", out}, &bytes.Buffer{}, &stderr); rc != 1 || !strings.Contains(stderr.String(), "Tile IR export M=1") || !strings.Contains(stderr.String(), "PlanKernel.") {
		t.Fatalf("status %d, expected precise lowering failure: %s", rc, &stderr)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("export created a partial bundle: %v", err)
	}
}

func checkAOTTileIR(t *testing.T) []byte {
	t.Helper()
	row := &lower.RowKernel{
		Name: "identity", D: 32,
		Inputs:  []lower.RowTensor{{Name: "src", Kind: lower.RowData, DType: lower.F32}},
		Outputs: []lower.RowTensor{{Name: "dst", Kind: lower.RowData, DType: lower.F32, Value: "src"}},
	}
	bundle := compiledOutput{MultiBucketBundle: &plan.MultiBucketBundle{
		Buckets: []int{3},
		Layers:  map[int]*plan.CompiledLayer{3: {Plan: &lower.Plan{Kernels: []lower.PlanKernel{{Row: row}}}}},
	}}
	dir := filepath.Join(t.TempDir(), "row")
	if err := handleAOT(compileOptions{aotOut: dir, aotTileIR: true}, bundle); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "m3-kernel000.tileir"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tileir.ParseBytes(data); err != nil {
		t.Fatalf("parse generated Tile IR: %v\n%s", err, data)
	}
	if err := os.WriteFile(filepath.Join(dir, "review.txt"), []byte("reviewed"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := handleAOT(compileOptions{aotCheck: dir, aotTileIR: true}, bundle); err != nil {
		t.Fatalf("check current Tile IR: %v", err)
	}
	if err := handleAOT(compileOptions{aotCheck: dir}, bundle); err == nil || !strings.Contains(err.Error(), "unexpected Tile IR artifact") {
		t.Fatalf("check with stale Tile IR: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "m3-kernel000.tileir")); err != nil {
		t.Fatalf("check removed the stale artifact: %v", err)
	}
	return data
}
