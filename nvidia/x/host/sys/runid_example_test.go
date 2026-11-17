package sys_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func Example_runid() {
	settings, err := sys.SumJSON(map[string]any{"chunk_tokens": 512})
	if err != nil {
		fmt.Println(err)
		return
	}
	a := sys.ID{Commit: strings.Repeat("a", 40), Settings: settings, Arch: "sm_89"}
	b := a
	b.Settings, _ = sys.SumJSON(map[string]any{"chunk_tokens": 1024})
	fmt.Println(a.Digest() == b.Digest())
	for _, c := range sys.Diff(a, b) {
		fmt.Println(c.Field)
	}
	// Output:
	// false
	// settings
}

func ExampleID_Missing() {
	id := sys.ID{Arch: "sm_89", Driver: "580.173.02"}
	fmt.Println(id.Missing())
	// Output: [commit tree_hash weights config settings plan modules host.os host.arch host.cpus]
}
