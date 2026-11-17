package attn_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"

	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
	"os"
)

func ExampleKDAConfig_Extents() {
	c := nnattn.KDAConfig{Dimension: 128, Heads: 1, Sequences: 1, Tokens: 1, Scale: 1}
	e, err := c.Extents()
	fmt.Println(e.Vectors, e.State, err)
	// Output: 128 16384 <nil>
}

// This device consumer requires an inherited GPU lock. It deliberately has no
// Output directive, so ordinary host example tests never dispatch hardware.
func ExampleKDA_Execute() {
	if _, err := lock.Inherited(os.Getenv); err != nil {
		panic(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		panic(err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		panic(err)
	}
	c := nnattn.KDAConfig{Dimension: 128, Heads: 1, Sequences: 1, Tokens: 1, Scale: 1}
	k, err := nnattn.CompileKDA(dev, c)
	if err != nil {
		if k != nil {
			k.Close()
		}
		stream.Close()
		panic(err)
	}
	var allocations []cuda.Slice[float32]
	defer func() {
		if err := k.Close(); err != nil {
			panic(err)
		}
		if err := stream.Close(); err != nil {
			panic(err)
		}
		for _, s := range allocations {
			if err := s.Close(); err != nil {
				panic(err)
			}
		}
	}()
	alloc := func(data []float32) cuda.Slice[float32] {
		s, err := cuda.Alloc[float32](dev, len(data))
		if err != nil {
			panic(err)
		}
		allocations = append(allocations, s)
		if err := s.CopyFromHost(data); err != nil {
			panic(err)
		}
		return s
	}
	unit := make([]float32, 128)
	unit[0] = 1
	value, decay := make([]float32, 128), make([]float32, 128)
	for i := range value {
		value[i] = 0.5
		decay[i] = 0.9
	}
	initialValues := make([]float32, 128*128)
	for i := range initialValues {
		initialValues[i] = 0.01
	}
	ids := []nnattn.KDAIdentity{{Sequence: "sequence-a", Mode: nnattn.KDAFP32}}
	initial, err := nnattn.NewKDAState(c, alloc(initialValues), ids)
	if err != nil {
		panic(err)
	}
	b := nnattn.KDABuffers{Q: alloc(unit), Key: alloc(unit), Value: alloc(value), Decay: alloc(decay), Beta: alloc([]float32{0.5}), FinalState: alloc(make([]float32, 128*128)), Output: alloc(make([]float32, 128))}
	result, err := k.Execute(context.Background(), stream, initial, ids, []int32{0, 1}, b)
	if result != nil {
		if waitErr := result.Wait(context.Background()); waitErr != nil {
			panic(waitErr)
		}
	}
	if err != nil {
		panic(err)
	}
	state, err := result.State()
	if err != nil {
		panic(err)
	}
	fmt.Println("published prefix:", state.Identities()[0].Prefix)
	// The imported initial snapshot remains unchanged and can start another arm.
}

func ExampleKDASchema() {
	schema, err := nnattn.KDASchema()
	fmt.Println(len(schema.Params), err)
	// Output: 13 <nil>
}
