package iket_test

import (
	"bytes"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"log"
	"strings"
)

func ExampleBundle_Reproducer() {
	kv := []byte("kv pages read by the step")
	r := &iket.Reproducer{
		Version: iket.ReproducerVersion,
		Rows: []iket.ReproducerRow{
			{Kind: iket.RowDecode, Seq: 1, Pos: 9, SeqLen: 10, Tokens: []int32{42}},
		},
		KVSource:    iket.KVPages,
		KVFile:      "reproducer/kv.bin",
		KVHash:      iket.KVDigest(kv),
		GraphKey:    1,
		Kernels:     []iket.ReproducerKernel{{Name: "serve_decode", ModuleHash: strings.Repeat("ab", 32)}},
		WeightsHash: strings.Repeat("cd", 32),
		DType:       "fp8",
		StepTimeNs:  3_000_000,
	}
	sum, err := r.Digest()
	if err != nil {
		log.Fatal(err)
	}
	r.InputHash = sum

	b := iket.NewBundle(iket.Manifest{Reason: "tail", Reproducer: r})
	b.Files[r.KVFile] = kv
	var buf bytes.Buffer
	if err := iket.WriteBundle(&buf, b); err != nil {
		log.Fatal(err)
	}

	read, err := iket.ReadBundle(&buf)
	if err != nil {
		log.Fatal(err)
	}
	got, err := read.Reproducer()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(len(got.Rows), "row,", got.StepTimeNs, "ns")

	// A replay that rebuilt different KV pages must refuse the step.
	err = got.CheckKV([]byte("other pages"))
	fmt.Println(errors.Is(err, iket.ErrReproducerMismatch))
	// Output:
	// 1 row, 3000000 ns
	// true
}
