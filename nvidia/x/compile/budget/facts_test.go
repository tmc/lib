package budget

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"testing"
)

var writeKernelFacts = flag.Bool("write-kernel-facts", false, "write the generated kernel inventory")

func TestKernelInventoryFacts(t *testing.T) {
	var facts []KernelFact
	for _, u := range units() {
		for _, k := range u.kernels {
			for _, arch := range u.archs {
				facts = append(facts, KernelFact{Unit: u.name, Entry: k.entry, Arch: arch, Launcher: k.launcher, Block: k.block, SharedMem: k.smem, DeclaredSharedMem: k.declared})
			}
		}
	}
	data, err := json.MarshalIndent(facts, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, '\n')
	if *writeKernelFacts {
		if err := os.WriteFile("testdata/inventory.json", data, 0644); err != nil {
			t.Fatal(err)
		}
		return
	}
	if !bytes.Equal(data, inventoryJSON) {
		t.Fatal("kernel inventory is stale; run go generate ./x/compile/budget")
	}
}

func TestKernelFactsRecorded(t *testing.T) {
	facts, err := KernelFacts()
	if err != nil {
		t.Fatal(err)
	}
	recorded := 0
	for _, f := range facts {
		if f.ExternShared != nil {
			recorded++
		}
	}
	if recorded == 0 {
		t.Fatal("no inventoried kernel has recorded compiler facts")
	}
}

func ExampleKernelFacts() {
	facts, err := KernelFacts()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(facts) > 0)
	// Output: true
}
