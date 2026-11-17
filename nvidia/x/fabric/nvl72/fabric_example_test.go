package nvl72_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"strings"
)

func ExampleFabricPlan_EmitPTX() {
	src, err := (nvl72.FabricPlan{Operation: nvl72.Put, Bytes: 256, Target: "sm_100a"}).EmitPTX()
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(src, "fabric.wait.sync_restrict::read 0;"))
	// Output: true
}
