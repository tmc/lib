package kernel_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleWorkspaceRequirements() {
	schema, err := kernel.NewSchema(kernel.Param{Name: "scratch", Type: "ptr", IsPointer: true})
	if err != nil {
		fmt.Println(err)
		return
	}
	w := kernel.WorkspaceRequirements{Bytes: 4096, Alignment: 4096, Parameter: "scratch"}
	artifact, err := kernel.NewArtifact(kernel.KindPTX, []byte("descriptor fixture only"), "kernel", schema, "sm_80", kernel.WithResources(kernel.ResourceRequirements{Workspace: w}))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(artifact.Resources().Workspace)
	// Output: {4096 4096 scratch}
}

func ExampleWorkspaceRequirements_Validate() {
	fmt.Println((kernel.WorkspaceRequirements{}).Validate())
	// Output: <nil>
}
