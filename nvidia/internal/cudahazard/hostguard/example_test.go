package hostguard_test

import (
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudahazard/hostguard"
)

func ExampleCheck() {
	src, err := os.ReadFile("testdata/fa2_bug.cc")
	if err != nil {
		log.Fatal(err)
	}
	vs, err := hostguard.Check(src, hostguard.FA2)
	if err != nil {
		log.Fatal(err)
	}
	for _, v := range vs {
		if v.Row == 42 {
			fmt.Println(v)
		}
	}
	// Output:
	// row 42 mha_bwd:46 missing: no dominating seqlen_k > 0
	// row 42 mha_varlen_bwd:55 missing: no dominating seqlen_k > 0
}
