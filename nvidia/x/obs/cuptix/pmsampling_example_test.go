package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"log"
	"time"
)

func ExampleTriggerMode_String() {
	fmt.Println(cuptix.TriggerModeSysclkInterval)
	fmt.Println(cuptix.TriggerModeTimeInterval)
	// Output:
	// SysclkInterval
	// TimeInterval
}

func ExampleAppendMode_String() {
	fmt.Println(cuptix.AppendModeKeepOldest)
	fmt.Println(cuptix.AppendModeKeepLatest)
	// Output:
	// KeepOldest
	// KeepLatest
}

func ExampleDecodeStopReason_String() {
	fmt.Println(cuptix.DecodeStopReasonOther)
	fmt.Println(cuptix.DecodeStopReasonCounterDataFull)
	fmt.Println(cuptix.DecodeStopReasonEndOfRecords)
	// Output:
	// Other
	// CounterDataFull
	// EndOfRecords
}

func ExamplePMSamplerConfig() {
	cfg := cuptix.PMSamplerConfig{
		DeviceIndex: 0,
		MetricNames: []string{"sm__throughput"},
	}
	lowLevel := cfg.Config([]byte("mock_config"))
	fmt.Println(lowLevel.DeviceIndex, len(lowLevel.MetricNames), lowLevel.HardwareBufferSize > 0)
	// Output: 0 1 true
}

func ExamplePMReader() {
	samples := []cuptix.PMSample{
		{
			Index:          0,
			StartTimestamp: 1000,
			EndTimestamp:   2000,
			DurationNs:     1000,
			Values:         map[string]float64{"sm_busy": 78.5},
		},
	}
	r := cuptix.NewPMReader(samples)
	sample, err := r.ReadSample()
	if err == nil {
		fmt.Printf("Sample %d: %dns sm_busy=%.1f\n", sample.Index, sample.DurationNs, sample.Values["sm_busy"])
	}
	// Output: Sample 0: 1000ns sm_busy=78.5
}

// ExampleCollector samples device-wide PM metrics around a workload. It needs
// a GPU, a current CUDA context and a qualified CUPTI, so it is not run.
func ExampleCollector() {
	const metric = "sm__cycles_elapsed.avg"
	c, err := cuptix.NewCollector(cuptix.CollectorConfig{Metrics: []string{metric}, Interval: 500 * time.Microsecond})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()
	if err := c.Start(); err != nil {
		log.Fatal(err)
	}
	t0, _ := cuptix.Timestamp()
	// Run the workload here, calling c.Drain periodically on long runs.
	t1, _ := cuptix.Timestamp()
	samples, err := c.Stop()
	if err != nil {
		log.Fatal(err)
	}
	for _, s := range samples {
		if s.StartTimestamp < t1 && s.EndTimestamp > t0 {
			fmt.Println(s.Index, s.Values[metric])
		}
	}
}
