package diag_test

import (
	"encoding/json"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"os"
	"path/filepath"
)

func exampleReconstructionPlan(dir string) (*diag.ExperimentPlan, error) {
	path := filepath.Join(dir, "supplied-source")
	if err := os.WriteFile(path, []byte("supplied source bytes, never compiled"), 0600); err != nil {
		return nil, err
	}
	digest, size, err := diag.ComputeFileDigest(path)
	if err != nil {
		return nil, err
	}
	plan, _, err := diag.NewPlanFromIncident(diag.Incident{
		ID: "supplied-incident", Admitted: true,
		ObservedEnvironment: diag.Environment{Model: "supplied-model"},
	}, diag.PlanOptions{
		Sources: []diag.ArtifactRef{{Name: "source", Path: path, Digest: digest, SizeBytes: size}},
	})
	return plan, err
}

func ExampleCheckReconstruction() {
	dir, err := os.MkdirTemp("", "reconstruction-example-")
	if err != nil {
		fmt.Println(err)
		return
	}
	defer os.RemoveAll(dir)
	plan, err := exampleReconstructionPlan(dir)
	if err != nil {
		fmt.Println(err)
		return
	}
	// This environment is supplied by the caller; the check does not observe it.
	ok, blockers := diag.CheckReconstruction(plan, diag.Environment{Model: "supplied-model"})
	fmt.Println(ok, len(blockers))
	// Output: true 0
}

func ExampleExportMinimalReproducer() {
	dir, err := os.MkdirTemp("", "reproducer-example-")
	if err != nil {
		fmt.Println(err)
		return
	}
	defer os.RemoveAll(dir)
	plan, err := exampleReconstructionPlan(dir)
	if err != nil {
		fmt.Println(err)
		return
	}
	target := filepath.Join(dir, "export")
	if err := diag.ExportMinimalReproducer(plan, target); err != nil {
		fmt.Println(err)
		return
	}
	data, err := os.ReadFile(filepath.Join(target, "manifest.json"))
	if err != nil {
		fmt.Println(err)
		return
	}
	var manifest diag.Manifest
	if err := json.Unmarshal(data, &manifest); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("artifact closure:", manifest.ArtifactClosureValid)
	fmt.Println("host reconstruction:", manifest.Reconstructable)
	// Output:
	// artifact closure: true
	// host reconstruction: false
}
