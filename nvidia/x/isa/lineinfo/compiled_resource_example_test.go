package lineinfo_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
)

func ExampleCompiledResources_CorroboratedSpills() {
	n := uint64(4)
	r := lineinfo.CompiledResources{InstructionsKnown: true, SpillStoreBytes: lineinfo.ResourceFact{Value: &n, Category: "compiler reported"}, LocalStores: []uint64{32}}
	fmt.Println(r.CorroboratedSpills())
	// Output: true
}

func ExampleCompiledResources_CheckRegisterResidency() {
	r := new(lineinfo.CompiledResources)
	err := r.CheckRegisterResidency(lineinfo.RegisterResidencyClaim{}, lineinfo.LoadedResources{})
	fmt.Println(err)
	// Output: register residency: invalid identity
}

func ExampleInspector_InspectCompiledResources() {
	i, _ := lineinfo.NewInspector(".")
	_, err := i.InspectCompiledResources(nil, lineinfo.CompiledResourceInput{})
	fmt.Println(err)
	// Output: compiled resources: inspector and artifact required
}
