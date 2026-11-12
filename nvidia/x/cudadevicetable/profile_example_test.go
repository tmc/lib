package cudadevicetable_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

func ExampleLookupProfile() {
	p, err := cudadevicetable.LookupProfile("sm_103a")
	if err != nil {
		panic(err)
	}
	tcgen05, _ := p.Supports("tcgen05")
	fmt.Printf("%q %d %s\n", p.Product, p.SMs.Value, p.SMs.Source)
	fmt.Println(p.SharedPerBlockOptin.Value, tcgen05)
	// Output:
	// "" 0 unknown
	// 232448 true
}

func ExampleTargetName() {
	for _, cc := range [][2]int{{8, 9}, {9, 0}, {12, 1}} {
		target := cudadevicetable.TargetName(cc[0], cc[1])
		p, err := cudadevicetable.LookupProfile(target)
		if err != nil {
			panic(err)
		}
		fmt.Printf("%s %q %d\n", target, p.Product, p.SMs.Value)
	}
	// Output:
	// sm_89 "" 0
	// sm_90a "" 0
	// sm_121a "GB10" 48
}

func ExampleLookupDevice() {
	for _, name := range []string{"NVIDIA L4", "NVIDIA L40S", ""} {
		p, err := cudadevicetable.LookupDevice(name, 8, 9)
		if err != nil {
			fmt.Println(err)
			continue
		}
		fmt.Println(p.Product, p.MemoryGBps.Value)
	}
	// Output:
	// L4 300
	// L40S 864
	// cudadevicetable: device "" is not one sm_89 product: L40S, L4, RTX 4090 differ in bandwidth
}

func ExampleLookupDeviceName() {
	for _, name := range []string{"NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-40GB", "NVIDIA H100"} {
		p, err := cudadevicetable.LookupDeviceName(name)
		if err != nil {
			fmt.Println(err)
			continue
		}
		fmt.Println(p.Product, p.SMs.Value)
	}
	// Output:
	// H100 SXM 132
	// A100 SXM4 40GB 108
	// cudadevicetable: device "NVIDIA H100" names no listed product: unknown device
}

func ExampleLookupProfileReported() {
	p, err := cudadevicetable.LookupProfile("NVIDIA GB300 Max-Q")
	if err != nil {
		panic(err)
	}
	fmt.Println(p.Product, p.SMs.Value, p.SMs.Source)
	p, err = cudadevicetable.LookupProfileReported("NVIDIA GB300 Max-Q")
	if err != nil {
		panic(err)
	}
	fmt.Println(p.Product, p.SMs.Value, p.SMs.Source, p.SMs.Known())
	// Output:
	// GB300 Max-Q 0 unknown
	// GB300 Max-Q 152 reported false
}
