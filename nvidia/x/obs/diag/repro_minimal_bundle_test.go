package diag

import (
	"fmt"
	"testing"

	cudaschedule "github.com/tmc/lib/nvidia/x/isa/ptx"
)

func TestBuildMinimalBundle(t *testing.T) {
	finding, source := findingRecord()
	c := Case{
		Source: string(source),
		Inputs: []uint64{0, 0, 0},
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{64, 1, 1},
	}
	red := Reduction{
		Original: c,
		Reduced:  c,
		Baseline: Measurement{
			Reproductions: 2,
			Runs:          finding.Confirmation.Runs,
		},
	}

	tests := []struct {
		name      string
		finding   cudaschedule.SeedResult
		reduction Reduction
		opts      ExportOptions
		wantErr   bool
	}{
		{
			name:      "valid_bundle",
			finding:   finding,
			reduction: red,
			opts: ExportOptions{
				PackageName:          "reproducer",
				Repeats:              2,
				DetectionProbability: 0.99,
				MaxAttempts:          5,
			},
			wantErr: false,
		},
		{
			name:    "source_drift_error",
			finding: finding,
			reduction: Reduction{
				Original: c,
				Reduced: Case{
					Source: "modified source",
				},
			},
			opts:    ExportOptions{},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			bundle, err := BuildMinimalBundle(tc.finding, tc.reduction, tc.opts)
			if (err != nil) != tc.wantErr {
				t.Fatalf("BuildMinimalBundle() err = %v, wantErr = %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if bundle == nil {
				t.Fatal("expected non-nil bundle")
			}
			requiredFiles := []string{
				"go.mod",
				"reproducer_test.go",
				"testdata/source.ptx",
				"testdata/candidate.ptx",
				"testdata/finding.json",
				"testdata/case.json",
				"testdata/policy.json",
				"testdata/digests.json",
			}
			for _, rf := range requiredFiles {
				data, ok := bundle.Files[rf]
				if !ok || len(data) == 0 {
					t.Errorf("bundle missing required file %q", rf)
				}
			}
		})
	}
}

func ExampleBuildMinimalBundle() {
	finding, source := findingRecord()
	c := Case{
		Source: string(source),
		Inputs: []uint64{1, 2, 3},
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{32, 1, 1},
	}
	red := Reduction{
		Original: c,
		Reduced:  c,
		Baseline: Measurement{
			Reproductions: 2,
			Runs:          finding.Confirmation.Runs,
		},
	}
	opts := ExportOptions{
		PackageName:          "example_repro",
		Repeats:              2,
		DetectionProbability: 0.99,
		MaxAttempts:          5,
	}

	bundle, err := BuildMinimalBundle(finding, red, opts)
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}
	fmt.Printf("bundle files: %d\n", len(bundle.Files))
	// Output:
	// bundle files: 8
}
