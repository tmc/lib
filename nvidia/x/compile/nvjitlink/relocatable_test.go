package nvjitlink_test

import (
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"strings"
	"testing"

	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/host/cubin"
)

// readLinkFixture reads testdata/link/<name>.cubin.hex of the cubin
// package as an input.
func readLinkFixture(t *testing.T, name string) nvjitlink.Input {
	t.Helper()
	raw, err := os.ReadFile("../../host/cubin/testdata/link/" + name + ".cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	data, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	return nvjitlink.Input{Name: name + ".o", Kind: rawnvjitlink.InputCubin, Data: data}
}

// TestLinkRelocatableError checks that an error cubin.Link finds in
// inputs it handles is returned without falling back to nvJitLink, which
// need not be installed.
func TestLinkRelocatableError(t *testing.T) {
	// a.o calls helper and uses hits, which b.o defines.
	r, err := nvjitlink.LinkRelocatable([]nvjitlink.Input{readLinkFixture(t, "a")}, "-arch=sm_121a")
	if err == nil || !strings.Contains(err.Error(), "undefined reference") || r != nil {
		t.Errorf("LinkRelocatable(a.o) = %v, %v; want an undefined reference error", r, err)
	}
}

// This example links two objects that nvcc -rdc built for sm_121a: one
// calls a function and uses a global the other defines.
func ExampleLinkRelocatable() {
	var in []nvjitlink.Input
	for _, name := range []string{"a", "b"} {
		raw, err := os.ReadFile("../../host/cubin/testdata/link/" + name + ".cubin.hex")
		if err != nil {
			log.Fatal(err)
		}
		data, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
		if err != nil {
			log.Fatal(err)
		}
		in = append(in, nvjitlink.Input{Name: name + ".o", Kind: rawnvjitlink.InputCubin, Data: data})
	}
	r, err := nvjitlink.LinkRelocatable(in, "-arch=sm_121a")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Print(r.InfoLog)
	f, err := cubin.Parse(r.CUBIN)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.Header.Type, f.Symbol("_Z6helperf").Size)
	// Output:
	// linked by cubin.Link
	// ET_EXEC 256
}
