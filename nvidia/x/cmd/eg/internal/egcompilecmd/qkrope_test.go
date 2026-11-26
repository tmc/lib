package egcompilecmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestQKRoPEArtifacts(t *testing.T) {
	const facts = "testdata/llama-3.2-1b-instruct.facts.json"
	artifactDir := filepath.Join(t.TempDir(), "out")
	args := []string{"qk-rope", "-facts", facts, "-positions", "0,37"}
	var errOut bytes.Buffer
	invoke := func(mode string, want int) {
		t.Helper()
		errOut.Reset()
		if got := run(append(args, mode, artifactDir), &bytes.Buffer{}, &errOut); got != want {
			t.Fatalf("%s status %d, want %d: %s", mode, got, want, &errOut)
		}
	}
	read := func(name string) []byte {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(artifactDir, name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	invoke("-aot-out", 0)
	invoke("-aot-check", 0)
	var receipt qkRoPEReceipt
	if err := json.Unmarshal(read("stage.json"), &receipt); err != nil {
		t.Fatal(err)
	}
	if receipt.Scope != "q_k_projections_and_rotary_embedding" || receipt.Layout != "token_head_column_interleaved" || receipt.PositionMax != math.MaxInt32 || len(receipt.Stages) != 2 || len(receipt.SHA256) != 8 {
		t.Fatalf("unexpected receipt: %+v", receipt)
	}
	sourceFacts, err := os.ReadFile(facts)
	if err != nil {
		t.Fatal(err)
	}
	if receipt.FactsSHA256 != fmt.Sprintf("%x", sha256.Sum256(sourceFacts)) {
		t.Fatal("facts digest mismatch")
	}
	for name, want := range receipt.SHA256 {
		if got := fmt.Sprintf("%x", sha256.Sum256(read(name))); got != want {
			t.Errorf("%s digest %s does not match %s", name, got, want)
		}
	}
	for i, want := range []struct {
		stage string
		heads int
	}{{"q", 32}, {"k", 8}} {
		got := receipt.Stages[i]
		if got.Name != want.stage || got.Heads != want.heads || got.Entry != "stage_"+want.stage+"_run" {
			t.Fatalf("wrong stage metadata: %+v", got)
		}
		if len(got.Weights) != 1 || got.Weights[0].Interleave.Source(1) != 32 || got.Inputs[0].Name != "attn_norm" {
			t.Fatalf("missing loader bindings: %+v", got)
		}
		if !bytes.Contains(read(got.Name+".cu"), []byte(got.Entry+"(")) {
			t.Fatalf("missing launcher %s", got.Entry)
		}
		const dim = 64
		floats := func(raw []byte, i int) float32 {
			return math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		cos, sin := read(got.Tables[0]), read(got.Tables[1])
		if len(cos) != 2*want.heads*dim*4 || len(sin) != len(cos) {
			t.Fatalf("wrong %s table shape", want.stage)
		}
		for h := range want.heads {
			for c := range dim {
				if floats(cos, h*dim+c) != 1 || floats(sin, h*dim+c) != 0 {
					t.Fatalf("position zero must preserve %s head %d column %d", want.stage, h, c)
				}
			}
			start := (want.heads + h) * dim
			if floats(cos, start) != float32(math.Cos(37)) || floats(sin, start) != float32(math.Sin(37)) {
				t.Fatalf("wrong nonzero-position table for %s head %d", want.stage, h)
			}
		}
	}
	if err := os.WriteFile(filepath.Join(artifactDir, "review.txt"), []byte("review"), 0o644); err != nil {
		t.Fatal(err)
	}
	invoke("-aot-check", 0)
	stale := "rope_cos_k.f64le"
	stalePath := filepath.Join(artifactDir, stale)
	if err := os.WriteFile(stalePath, []byte("stale table"), 0o644); err != nil {
		t.Fatal(err)
	}
	invoke("-aot-check", 1)
	if !strings.Contains(errOut.String(), "unexpected staged artifact") || !strings.Contains(errOut.String(), stale) {
		t.Fatalf("expected stale stage table drift: %s", &errOut)
	}
	if err := os.Remove(stalePath); err != nil {
		t.Fatal(err)
	}
	name := "rope_sin_q.f32le"
	if err := os.WriteFile(filepath.Join(artifactDir, name), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	invoke("-aot-check", 1)
	if !strings.Contains(errOut.String(), name) {
		t.Fatalf("expected named table drift: %s", &errOut)
	}
}

func TestQKRoPERequiresPositions(t *testing.T) {
	for _, pos := range []string{"", "-1", "0,,1", "2147483648", "9007199254740992,9007199254740993"} {
		var errOut bytes.Buffer
		if got := run([]string{"qk-rope", "-facts", "unused", "-positions", pos, "-aot-out", "unused"}, &bytes.Buffer{}, &errOut); got != 2 {
			t.Errorf("positions %q exit %d, want 2: %s", pos, got, &errOut)
		}
	}
}

func TestQKRoPERejectsNonfiniteTables(t *testing.T) {
	data, err := os.ReadFile("testdata/llama-3.2-1b-instruct.facts.json")
	if err != nil {
		t.Fatal(err)
	}
	m, err := graph.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	m.Layers[0].RoPE.Theta = 0.01
	m.Layers[0].RoPE.Scaling = &graph.RoPEScaling{Type: graph.ScalingLinear, Factor: math.SmallestNonzeroFloat64}
	data, err = json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	facts, out := filepath.Join(dir, "facts.json"), filepath.Join(dir, "out")
	if err := os.WriteFile(facts, data, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	args := []string{"qk-rope", "-facts", facts, "-positions", "2147483647", "-aot-out", out}
	if got := run(args, &bytes.Buffer{}, &stderr); got != 1 || !strings.Contains(stderr.String(), "nonfinite") {
		t.Fatalf("nonfinite table returned status %d: %s", got, &stderr)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("partial stage bundle created for nonfinite tables: %v", err)
	}
}
