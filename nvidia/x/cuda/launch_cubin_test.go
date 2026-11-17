package cuda_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

func TestConfigFor(t *testing.T) {
	grid := shape.Grid3D{X: 16, Y: 1, Z: 1}
	tests := []struct {
		name    string
		k       elf.Kernel
		grid    shape.Grid3D
		block   driver.Dim3
		wantErr string
	}{
		{"reqntid", elf.Kernel{Name: "k", ReqNTID: [3]int{256, 1, 1}}, grid, driver.Dims(256, 1, 1), ""},
		{"3d", elf.Kernel{Name: "k", ReqNTID: [3]int{32, 4, 2}}, grid, driver.Dims(32, 4, 2), ""},
		{"no reqntid", elf.Kernel{Name: "k", MaxNTID: [3]int{1024, 1, 1}}, grid, driver.Dim3{}, "k: cubin records no REQNTID"},
		{"partial reqntid", elf.Kernel{Name: "k", ReqNTID: [3]int{128, 0, 0}}, grid, driver.Dim3{}, "no REQNTID"},
		{"zero grid", elf.Kernel{Name: "k", ReqNTID: [3]int{128, 1, 1}}, shape.Grid3D{X: 4}, driver.Dim3{}, "zero extent"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := cuda.ConfigFor(tt.k, tt.grid)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("ConfigFor err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if c.Block != tt.block || c.Grid != tt.grid {
				t.Errorf("ConfigFor = grid %v block %v, want %v %v", c.Grid, c.Block, tt.grid, tt.block)
			}
		})
	}
}

func ExampleConfigFor() {
	k := elf.Kernel{Name: "mm_decode_2048_loop", ReqNTID: [3]int{256, 1, 1}}
	c, err := cuda.ConfigFor(k, shape.Grid3D{X: 16, Y: 1, Z: 1})
	fmt.Println(c.Grid, c.Block, err)
	_, err = cuda.ConfigFor(elf.Kernel{Name: "plain"}, shape.Grid3D{X: 16, Y: 1, Z: 1})
	fmt.Println(err)
	// Output:
	// (16, 1, 1) 256x1x1 <nil>
	// cudalaunch: kernel plain: cubin records no REQNTID
}
