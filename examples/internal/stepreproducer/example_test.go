package stepreproducer_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/examples/internal/stepreproducer"
	fr "github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

func Example() {
	// Slot 5 holds a prompt of three tokens; the kept step decodes its
	// next token at position 3.
	shadow := stepreproducer.NewShadow(8, 64)
	shadow.Write([]stepreproducer.Row{{Token: 1, Slot: 5, Pos: 0}, {Token: 2, Slot: 5, Pos: 1}, {Token: 3, Slot: 5, Pos: 2}})
	rows := []stepreproducer.Row{{Token: 4, Slot: 5, Pos: 3}}

	r, slots, err := stepreproducer.Build(rows, []int{0}, shadow, stepreproducer.Meta{
		KVSource:    fr.KVPrefill,
		KVHash:      fr.KVDigest([]byte("kv pages")),
		Eager:       true,
		Kernels:     []fr.ReproducerKernel{{Name: "serve_decode", ModuleHash: strings.Repeat("ab", 32)}},
		WeightsHash: strings.Repeat("cd", 32),
		DType:       "bf16",
		StepTimeNs:  80_000_000,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("captured on slot", slots[0], "prefix", r.Rows[0].Prefix)

	p, err := stepreproducer.PlanReplay(r, 4, 2)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("rebuild steps", len(p.Rebuild), "replay row", p.Rows[0])
	// Output:
	// captured on slot 5 prefix [1 2 3]
	// rebuild steps 2 replay row {4 0 3 false}
}
