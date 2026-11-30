package contract_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
)

func TestGridHardwareLimits(t *testing.T) {
	c := contract.LaunchContract{KernelName: "entry", TargetArch: "sm_121a"}
	for _, tt := range []struct {
		grid contract.Dim3
		axis string
	}{
		{contract.Dim3{X: 1<<31 - 1, Y: 65535, Z: 65535}, ""},
		{contract.Dim3{X: 1 << 31, Y: 1, Z: 1}, "x"},
		{contract.Dim3{X: 1, Y: 65536, Z: 1}, "y"},
		{contract.Dim3{X: 1, Y: 1, Z: 65536}, "z"},
	} {
		err := contract.CheckHostLaunch(c, contract.HostLaunch{
			Grid: tt.grid, Block: contract.Dim3{X: 1, Y: 1, Z: 1},
			Cluster: contract.Dim3{X: 1, Y: 1, Z: 1},
		})
		if tt.axis == "" && err != nil ||
			tt.axis != "" && (err == nil || !strings.Contains(err.Error(), "grid "+tt.axis)) {
			t.Errorf("launch grid %v: got %v, want axis %q", tt.grid, err, tt.axis)
		}
		bounded := c
		bounded.Grid.Max = tt.grid
		err = bounded.Validate()
		if tt.axis == "" && err != nil ||
			tt.axis != "" && (err == nil || !strings.Contains(err.Error(), "grid "+tt.axis)) {
			t.Errorf("contract grid max %v: got %v, want axis %q", tt.grid, err, tt.axis)
		}
	}
}
