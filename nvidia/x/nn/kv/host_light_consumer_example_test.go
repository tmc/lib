package kv_test

import (
	"context"
	"fmt"
	"log"

	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func ExampleHostCommandConsumer_ConsumeBatch() {
	ring, err := nnkv.NewDeviceCommandRing(4, 1)
	if err != nil {
		log.Fatal(err)
	}
	consumer, err := nnkv.NewHostCommandConsumer(ring, nnkv.HostCommandConfig{
		Mode:             "host-finite",
		Generation:       1,
		VocabSize:        16,
		MaxEntries:       2,
		MaxRegistryWords: 4,
		MaxBatch:         2,
		MaxBatchWords:    4,
	}, []nnkv.HostCommandInput{
		{SeqID: 3, Words: []uint32{8, 9}},
		{SeqID: 4, Words: []uint32{100}},
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, d := range []nnkv.Descriptor{{SeqID: 3, PromptToken: 2}, {SeqID: 4, PromptToken: 5}, {SeqID: 3}} {
		d.Generation = 1
		if err := ring.Publish(d); err != nil {
			log.Fatal(err)
		}
	}
	batch, err := consumer.ConsumeBatch(context.Background(), 2, func(_ context.Context, d nnkv.Descriptor, input []uint32) error {
		fmt.Println("sequence", d.SeqID, "token", d.PromptToken, "input", input)
		return nil
	})
	fmt.Printf("%+v %v, %d queued\n", batch, err, ring.Len())
	// Output:
	// sequence 3 token 2 input [8 9]
	// sequence 4 token 5 input [100]
	// {Consumed:2 Completed:2 Words:3} <nil>, 1 queued
}

func ExampleNewHostCommandConsumer_unsupported() {
	ring, err := nnkv.NewDeviceCommandRing(1, 1)
	if err != nil {
		log.Fatal(err)
	}
	_, err = nnkv.NewHostCommandConsumer(ring, nnkv.HostCommandConfig{Mode: "device-poll"}, nil)
	fmt.Println(err)
	// Output:
	// cudakv: host command capability unsupported: mode "device-poll"
}
