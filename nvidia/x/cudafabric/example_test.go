package cudafabric_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudafabric"
)

func ExamplePlan_EmitPTX() {
	src, err := (cudafabric.Plan{Operation: cudafabric.Put, Bytes: 256, Target: "sm_100a"}).EmitPTX()
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(src, "fabric.wait.sync_restrict::read 0;"))
	// Output: true
}
