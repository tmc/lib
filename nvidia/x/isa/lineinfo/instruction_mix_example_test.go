package lineinfo_test

import (
	"context"
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func ExampleReport_InstructionMix() {
	raw, err := os.ReadFile("../sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if err != nil {
		log.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		log.Fatal(err)
	}
	sass, err := os.ReadFile("../sass/testdata/roundtrip/sm121a-roundtrip.sass")
	if err != nil {
		log.Fatal(err)
	}
	i, err := lineinfo.NewInspector(os.TempDir())
	if err != nil {
		log.Fatal(err)
	}
	r, err := i.Report(context.Background(), cubin, lineinfo.Request{
		Symbol:   "addk",
		Required: []string{"precision_attribution"},
		SASS:     string(sass),
	})
	if err != nil {
		log.Fatal(err)
	}
	mix, state, err := r.InstructionMix()
	if err != nil {
		log.Fatal(err)
	}
	attr, err := obsmodel.AttributeFromMix(mix)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("state=%s precision=%s method=%s share=%.2f total=%d\n",
		state, attr.Precision, attr.Method, attr.Share, mix.Total())
	// Output:
	// state=observed precision=fp32 method=instruction_mix share=1.00 total=1
}
