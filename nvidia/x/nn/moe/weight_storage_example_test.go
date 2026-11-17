package moe_test

import (
	"context"
	"fmt"

	nnmoe "github.com/tmc/lib/nvidia/x/nn/moe"
)

func ExampleMoEWeightSource() {
	_, entry, err := nnmoe.MoEWeightSource(nnmoe.MoEWeightSlabConsumer)
	fmt.Println(entry, err)
	// Output: moe_weight_slab <nil>
}

func ExampleMoEWeightSchema() {
	schema, err := nnmoe.MoEWeightSchema()
	fmt.Println(len(schema.Params), schema.TotalParamBytes, err)
	// Output: 9 56 <nil>
}

func ExampleMoEWeightStorage_Stats() {
	var storage *nnmoe.MoEWeightStorage
	fmt.Println(storage.Stats())
	fmt.Println(storage.Close())
	// Output:
	// {0 0 0}
	// <nil>
}

func ExampleMoEWeightConsumer_Wait() {
	var consumer *nnmoe.MoEWeightConsumer
	fmt.Println(consumer.Wait(context.Background()))
	fmt.Println(consumer.Close())
	// Output:
	// <nil>
	// <nil>
}
