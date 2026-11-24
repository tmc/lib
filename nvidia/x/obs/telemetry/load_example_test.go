package telemetry_test

import (
	"context"
	"fmt"
	"strings"
	"testing/fstest"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleRuntimeLoadFromExposition() {
	body := "# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{engine=\"0\"} 0.42\n"
	load, ok, err := telemetry.RuntimeLoadFromExposition(context.Background(), strings.NewReader(body), telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("ok=%v load=%.2f\n", ok, load)
	// Output:
	// ok=true load=0.42
}

func ExampleIBPortSampler() {
	fsys := fstest.MapFS{
		"mlx5_0/ports/1/rate":                    {Data: []byte("400 Gb/sec (4X NDR)\n")},
		"mlx5_0/ports/1/counters/port_xmit_data": {Data: []byte("0\n")},
		"mlx5_0/ports/1/counters/port_rcv_data":  {Data: []byte("0\n")},
	}
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	s, err := telemetry.NewIBPortSampler("mlx5_0", 1,
		telemetry.WithIBSysfsRoot(fsys),
		telemetry.WithIBClock(func() time.Time { return now }),
	)
	if err != nil {
		panic(err)
	}
	_, ok1, err := s.Sample()
	if err != nil {
		panic(err)
	}
	now = now.Add(time.Second)
	fsys["mlx5_0/ports/1/counters/port_xmit_data"] = &fstest.MapFile{Data: []byte("6250000000\n")}
	u, ok2, err := s.Sample()
	if err != nil {
		panic(err)
	}
	fmt.Printf("baseline_ok=%v sample_ok=%v util=%.2f\n", ok1, ok2, u)
	// Output:
	// baseline_ok=false sample_ok=true util=0.50
}
