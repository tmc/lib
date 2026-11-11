package racktopology_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

func Example() {
	rack := racktopology.GB300NVL72
	rack.SpareTrays = 1
	fmt.Println(rack.GPUs(), "GPUs")
	fmt.Println("rank 13 is in tray", rack.Tray(13))
	fmt.Println("tray 3 holds", rack.Ranks(3))
	fmt.Println("spares", rack.Spares())
	// Output:
	// 72 GPUs
	// rank 13 is in tray 3
	// tray 3 holds [12 13 14 15]
	// spares [68 69 70 71]
}

func ExampleTopology_Domains() {
	rack := racktopology.Topology{Trays: 3, GPUsPerTray: 2}
	fmt.Println(rack.Domains())
	// Output:
	// [[0 1] [2 3] [4 5]]
}
