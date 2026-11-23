// SPDX-License-Identifier: Apache-2.0

package router_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/lm/router"
)

func Example() {
	policy := router.Policy{
		Tiers: []router.Tier{
			{Name: "small-8b", Model: "llama-3.1-8b-q4", MinComplexity: 0, InputUSDPer1M: 0.05, OutputUSDPer1M: 0.10},
			{Name: "large-405b", Model: "llama-3.1-405b", MinComplexity: 0.45, InputUSDPer1M: 3.00, OutputUSDPer1M: 15.00},
		},
	}
	r, err := router.NewRouter(policy, nil)
	if err != nil {
		fmt.Println(err)
		return
	}

	simple, _ := r.Route([]router.Message{{Role: "user", Content: "What is the capital of France?"}}, "")
	complexPrompt, _ := r.Route([]router.Message{{Role: "user", Content: "Prove that sqrt(2) is irrational by contradiction."}}, "")
	fmt.Println(simple.Tier.Name, "->", simple.Tier.Model)
	fmt.Println(complexPrompt.Tier.Name, "->", complexPrompt.Tier.Model)
	// Output:
	// small-8b -> llama-3.1-8b-q4
	// large-405b -> llama-3.1-405b
}

func ExampleEntropyScorer_Score() {
	var scorer router.EntropyScorer

	simple := scorer.Score([]router.Message{{Role: "user", Content: "What is the capital of France?"}})
	padded := scorer.Score([]router.Message{{Role: "user", Content: strings.Repeat("hello ", 500)}})
	proof := scorer.Score([]router.Message{{Role: "user", Content: "Prove that sqrt(2) is irrational by contradiction."}})

	fmt.Printf("simple high=%v\n", simple.Complexity >= 0.45)
	fmt.Printf("padded high=%v (word_entropy=%.1f)\n", padded.Complexity >= 0.45, padded.WordEntropy)
	fmt.Printf("proof  high=%v\n", proof.Complexity >= 0.45)
	// Output:
	// simple high=false
	// padded high=false (word_entropy=0.0)
	// proof  high=true
}
