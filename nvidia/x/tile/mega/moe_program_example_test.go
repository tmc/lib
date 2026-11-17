package mega_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
	"strings"
)

func ExampleNewMoEMixtureProgram() {
	config := mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17}
	p, err := mega.NewMoEMixtureProgram(config, mega.Grid{CTAs: 1, ThreadsPerCTA: 1, MaxElements: 8, Policy: mega.CountedPolicy}, mega.SM80)
	if err != nil {
		panic(err)
	}
	invocation, err := p.Invocation(8)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(p.Steps()), invocation.ScratchWords)
	// Output: 3 24
}

func ExampleMoEGateUpOperation() {
	op, err := mega.MoEGateUpOperation(mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17}, 1)
	if err != nil {
		panic(err)
	}
	descriptor, ok := op.MoE()
	fmt.Println(ok, descriptor.Expert)
	// Output: true 1
}

func ExampleMoECombineOperation() {
	op, err := mega.MoECombineOperation(mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17})
	if err != nil {
		panic(err)
	}
	descriptor, ok := op.MoE()
	fmt.Println(ok, descriptor.Expert)
	// Output: true -1
}

func ExampleBindMoE() {
	config := mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17}
	rows := config.Layers * config.Experts * 2 * config.Intermediate
	binding, err := mega.BindMoE(mega.MoEInput{Config: config, Weights: make([]byte, rows*config.Hidden), Scales: make([]float32, rows), Hidden: make([]float32, config.Hidden), Routing: [2]float32{0.25, 0.75}})
	if err != nil {
		panic(err)
	}
	input, err := binding.Snapshot()
	if err != nil {
		panic(err)
	}
	fmt.Println(input.Layer, len(input.Hidden), input.Routing)
	// Output: 0 17 [0.25 0.75]
}

func ExampleProgram_MoEOrdinarySource() {
	config := mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17}
	p, err := mega.NewMoEMixtureProgram(config, mega.Grid{CTAs: 1, ThreadsPerCTA: 1, MaxElements: 8, Policy: mega.CountedPolicy}, mega.SM80)
	if err != nil {
		panic(err)
	}
	source, err := p.MoEOrdinarySource()
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(source, "moe_weight_slab("), strings.Contains(source, "moe_mixture_ordinary("))
	// Output: true true
}
