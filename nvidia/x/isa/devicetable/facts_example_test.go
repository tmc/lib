package devicetable_test

import (
	"errors"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// A record written by cmd/cudadevicetable -measure makes its device
// answerable by the lookups. The record here was measured on a GB10; it is
// relabelled to stand for a device the table does not list.
func ExampleRegister() {
	data, err := os.ReadFile("testdata/facts-gb10.json")
	if err != nil {
		log.Fatal(err)
	}
	f, err := devicetable.DecodeFacts(data)
	if err != nil {
		log.Fatal(err)
	}
	f.Device.Name = "NVIDIA Example Device"

	_, err = devicetable.LookupDeviceName(f.Device.Name)
	fmt.Println(errors.Is(err, devicetable.ErrUnknownDevice))

	if err := devicetable.Register(f); err != nil {
		log.Fatal(err)
	}
	defer devicetable.Unregister(f)
	p, err := devicetable.LookupDeviceName(f.Device.Name)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(p.Target, p.Product, p.SMs.Value, p.SMs.Source, p.MemoryReadGBps.Value, p.MemoryReadGBps.Source)
	// Output:
	// true
	// sm_121a Example Device 48 probed 234 probed
}

func ExampleFacts_Compare() {
	fs, err := devicetable.ReadFacts("testdata/facts-gb10.json")
	if err != nil {
		log.Fatal(err)
	}
	// A record that disagrees with the built-in probe.
	f := fs[0]
	v := f.Attributes["maxBlocksPerMultiprocessor"]
	v.Value = 16
	f.Attributes["maxBlocksPerMultiprocessor"] = v
	for _, d := range f.Compare() {
		fmt.Println(d)
	}
	// Output:
	// maxBlocksPerMultiprocessor: record 16 (probed), built-in 24 (probed)
}
