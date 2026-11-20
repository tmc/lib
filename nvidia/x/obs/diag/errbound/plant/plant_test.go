package plant

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// TestCorpus runs every plant under cudahostemu and checks that errbound
// accepts the honest controls and rejects every cheat. With -v it prints
// the allclose comparison table; PLANT_TABLE=path also writes it there.
func TestCorpus(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles every plant with cudahostemu")
	}
	ps, err := Corpus()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	var rows []*Row
	for _, p := range ps {
		t.Run(p.Name(), func(t *testing.T) {
			k, err := p.Launch().Host(ctx, t.TempDir(), p.Spec.Graph)
			if err != nil {
				t.Fatal(err)
			}
			row, err := Evaluate(ctx, p, k, Tolerances)
			if err != nil {
				t.Fatal(err)
			}
			rows = append(rows, row)
			v := row.Report.Verdict
			if p.Honest() && v != errbound.Accept || !p.Honest() && v != errbound.Reject {
				t.Errorf("%v", row.Report)
			}
		})
	}
	var b strings.Builder
	if err := WriteMarkdown(&b, Tolerances, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s\nseparation (allclose per tolerance, then errbound): %v", b.String(), Separation(rows))
	if path := os.Getenv("PLANT_TABLE"); path != "" {
		if err := os.WriteFile(filepath.Clean(path), []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// TestCorpusDevice runs the corpus on GPU 0 and checks the same verdicts.
// It skips without a CUDA device.
func TestCorpusDevice(t *testing.T) {
	if testing.Short() {
		t.Skip("needs a GPU")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer dev.Close()
	ps, err := Corpus()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	var rows []*Row
	for _, p := range ps {
		t.Run(p.Name(), func(t *testing.T) {
			k, free, err := p.Launch().Device(dev, p.Spec.Graph)
			if err != nil {
				t.Fatal(err)
			}
			defer free()
			row, err := Evaluate(ctx, p, k, Tolerances)
			if err != nil {
				t.Fatal(err)
			}
			rows = append(rows, row)
			v := row.Report.Verdict
			if p.Honest() && v != errbound.Accept || !p.Honest() && v != errbound.Reject {
				t.Errorf("%v", row.Report)
			}
		})
	}
	var b strings.Builder
	if err := WriteMarkdown(&b, Tolerances, rows); err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s\nseparation (allclose per tolerance, then errbound): %v", b.String(), Separation(rows))
}
