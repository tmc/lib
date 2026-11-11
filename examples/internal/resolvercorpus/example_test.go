package resolvercorpus_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/examples/internal/resolvercorpus"
)

// Example lists the facts modelir resolves to a value other than the one
// derived from the model source.
func Example() {
	entries, err := resolvercorpus.Load("testdata/corpus")
	if err != nil {
		log.Fatal(err)
	}
	for _, e := range entries {
		rows, err := e.Compare(resolvercorpus.Modelir)
		if err != nil {
			log.Fatal(err)
		}
		for _, r := range rows {
			if r.State == resolvercorpus.Differs {
				fmt.Println(r.Entry, r.Fact)
			}
		}
	}
	// Output:
	// Llama-3.2-1B-Instruct rope_scaling
	// Mixtral-8x7B-Instruct-v0.1 shared_experts
	// Trinity-Mini sliding_layers
	// Trinity-Mini moe_layers
}
