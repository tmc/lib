package sass_test

import (
	"encoding/hex"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// A copy whose shared tile comes from memory can be neither proved apart
// from the read nor proved to overlap it. The async clause is then
// unproved, not a race, and the contract is still incomplete.
func ExampleUnprovedWaitError() {
	raw, err := os.ReadFile("testdata/asyncbuf.sm121a.cubin.hex")
	if err != nil {
		panic(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		panic(err)
	}
	im, err := sass.OpenCubin(cubin)
	if err != nil {
		panic(err)
	}
	listing, err := os.ReadFile("testdata/asyncbuf.sm121a.sass")
	if err != nil {
		panic(err)
	}
	dis, err := sass.ParseString(string(listing))
	if err != nil {
		panic(err)
	}
	for _, k := range []string{"double_buffer", "double_buffer_same", "indirect_buffer"} {
		c, err := im.Contract(dis.Function(k), k)
		if err != nil {
			panic(err)
		}
		ok, why := c.Derived(sass.ClauseAsync)
		why, _, _ = strings.Cut(why, ":")
		fmt.Printf("%s: async=%v %q complete=%v\n", k, ok, why, c.Complete())
	}
	// Output:
	// double_buffer: async=true "" complete=true
	// double_buffer_same: async=false "missing wait" complete=false
	// indirect_buffer: async=false "async wait unproved" complete=false
}
