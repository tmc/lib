package cudadevicetable_test

import (
	"errors"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// A record written by cmd/cudadevicetable -measure makes its device
// answerable by the lookups. The record here was measured on a GB10; it is
// relabelled to stand for a device the table does not list.
func ExampleRegister() {
	data, err := os.ReadFile("testdata/facts-gb10.json")
	if err != nil {
		log.Fatal(err)
	}
	f, err := cudadevicetable.DecodeFacts(data)
	if err != nil {
		log.Fatal(err)
	}
	f.Device.Name = "NVIDIA Example Device"

	_, err = cudadevicetable.LookupDeviceName(f.Device.Name)
	fmt.Println(errors.Is(err, cudadevicetable.ErrUnknownDevice))

	if err := cudadevicetable.Register(f); err != nil {
		log.Fatal(err)
	}
	defer cudadevicetable.Unregister(f)
	p, err := cudadevicetable.LookupDeviceName(f.Device.Name)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(p.Target, p.Product, p.SMs.Value, p.SMs.Source, p.MemoryGBps.Value, p.MemoryGBps.Source)
	// Output:
	// true
	// sm_121a Example Device 48 probed 234 probed
}

func ExampleFacts_Compare() {
	fs, err := cudadevicetable.ReadFacts("testdata/facts-gb10.json")
	if err != nil {
		log.Fatal(err)
	}
	for _, d := range fs[0].Compare() {
		fmt.Println(d)
	}
	// Output:
	// memoryBandwidthGBps: record 234 (probed), built-in 273 (unverified)
}
