package diag

import (
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"testing"
)

func TestWorkspaceHistoryLinkRequiresMatchingCompiler(t *testing.T) {
	p, e, c, o := historyFixture(t)
	spec := o.Artifact.Spec()
	var err error
	spec.Schema, err = kernel.NewSchema(kernel.Param{Name: "scratch", Type: "ptr", IsPointer: true})
	if err != nil {
		t.Fatal(err)
	}
	spec.Resources.Workspace = kernel.WorkspaceRequirements{Bytes: 4096, Alignment: 4096, Parameter: "scratch"}
	o.Artifact, err = kernel.NewArtifactFromSpec(spec)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LinkToProfileHistory(p, e, c, o); err == nil {
		t.Fatal("zero expected workspace accepted positive artifact")
	}
	o.Compiler.Workspace = spec.Resources.Workspace
	r, err := LinkToProfileHistory(p, e, c, o)
	if err != nil || r.Compiler.Workspace != spec.Resources.Workspace || r.Artifact.Resources().Workspace != spec.Resources.Workspace {
		t.Fatalf("matching workspace link: %v", err)
	}
	o.Compiler.Workspace.Alignment = 512
	if _, err := LinkToProfileHistory(p, e, c, o); err == nil {
		t.Fatal("wrong expected alignment accepted")
	}
}
