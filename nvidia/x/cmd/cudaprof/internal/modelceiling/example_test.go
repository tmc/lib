package modelceiling_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceiling"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func Example() {
	// Two of four experts per sequence, two sequences in the batch.
	u, err := modelceiling.ExpectedUnion(4, 2, 2)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("distinct experts:", u)

	shape, err := modelceiling.DecodeShape([]byte(`{
		"version": 1,
		"name": "constructed",
		"groups": [
			{"name": "attention", "kind": "dense", "op": "gemm", "match": "^attn\\."},
			{"name": "experts", "kind": "experts", "op": "moe", "match": "^experts\\.", "experts": 4, "top_k": 2}
		]
	}`))
	if err != nil {
		log.Fatal(err)
	}
	bound, err := shape.Bind([]modelceiling.Tensor{
		{Name: "attn.w", Bytes: 1000},
		{Name: "experts.0", Bytes: 500},
		{Name: "experts.1", Bytes: 500},
		{Name: "experts.2", Bytes: 500},
		{Name: "experts.3", Bytes: 500},
	})
	if err != nil {
		log.Fatal(err)
	}

	// A constructed record, not a measurement.
	rec := diag.BandwidthRecord{
		Version:      diag.BandwidthRecordVersion,
		Host:         "host-a",
		Device:       "NVIDIA GB10",
		Architecture: "sm_121",
		Residency:    diag.DeviceResident,
		Driver:       13000,
		Commit:       "0123456789abcdef0123456789abcdef01234567",
		Date:         time.Date(2026, 11, 10, 12, 0, 0, 0, time.UTC),
		Method:       "constructed example record",
		TotalSMs:     48,
		BufferBytes:  4 << 30,
		GBps:         200,
		Sweep: []diag.BandwidthPoint{
			{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 200, MedianGBps: 200, MaxGBps: 200},
		},
	}
	rep, err := modelceiling.Compute(bound, rec, modelceiling.Options{Batches: []int{2}, Contexts: []int{0}})
	if err != nil {
		log.Fatal(err)
	}
	row := rep.Rows[0]
	fmt.Printf("step: %d bytes, floor %v ns, %.0f tokens/s\n", row.StepBytes, row.FloorNs, row.TokensPerSec)
	// Output:
	// distinct experts: 3
	// step: 2500 bytes, floor 12.5 ns, 160000000 tokens/s
}
