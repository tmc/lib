package sass_test

import (
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func parse(ptxFile, sassFile string) (*ptx.Module, *sass.Disassembly) {
	pf, err := os.Open(ptxFile)
	if err != nil {
		log.Fatal(err)
	}
	defer pf.Close()
	m, err := ptx.Parse(pf)
	if err != nil {
		log.Fatal(err)
	}
	sf, err := os.Open(sassFile)
	if err != nil {
		log.Fatal(err)
	}
	defer sf.Close()
	d, err := sass.Parse(sf)
	if err != nil {
		log.Fatal(err)
	}
	return m, d
}

// Two kernels call atomicAdd on the same address with the same arguments, and
// compile to the same atom.global.add.f32 in PTX. One of them reads the value
// the atomic returns; the other throws it away, and ptxas substitutes a
// reduction. Nothing in the PTX says which kernel got which.
func ExampleCompareLowering() {
	m, d := parse("testdata/lowering.sm90.ptx", "testdata/lowering.sm90.sass")

	r, err := sass.CompareLowering(m, d, nil)
	if err != nil {
		log.Fatal(err)
	}
	for _, div := range r.Divergences {
		fmt.Println(div)
	}
	// Output:
	// _Z10atomicDropPfPKfi: erased: 1 atom.global, no ATOMG
}

// A report turns into one error, for use as a gate.
func ExampleLoweringReport_Err() {
	m, d := parse("testdata/lowering.sm90.ptx", "testdata/lowering.sm90.rr24.sass")

	r, err := sass.CompareLowering(m, d, &sass.LoweringOptions{
		Lowerings: []sass.Lowering{
			{PTX: "st.local", SASS: []string{"STL"}, Exclusive: true, Spill: true},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(r.Err())
	// Output:
	// cudalowering: _Z7spillerPfPKfi: spill: 5 STL, no st.local
}

func ExampleVerifyNoSharedConversions() {
	m, err := ptx.Parse(strings.NewReader(".version 8.0\n.target sm_121\n.address_size 64\n.entry kernel() { ret; }\n"))
	if err != nil {
		log.Fatal(err)
	}
	d, err := sass.Parse(strings.NewReader("code for sm_121\nFunction : kernel\n/*0000*/ LDS R1, [R0];\n/*0010*/ EXIT;\n"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := sass.VerifyNoSharedConversions(m, d, "%sharedSlot")
	if err != nil {
		log.Fatal(err)
	}
	// This supported direct-access fragment contains no recognized conversion.
	hasSharedConv := false
	for _, div := range r.Divergences {
		if div.Kind == sass.SharedConversion {
			hasSharedConv = true
		}
	}
	fmt.Println("shared conversions found:", hasSharedConv)
	// Output:
	// shared conversions found: false
}
