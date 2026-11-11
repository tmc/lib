package cuptipmsampling_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

func ExampleTriggerMode_String() {
	fmt.Println(cuptipmsampling.TriggerModeSysclkInterval)
	fmt.Println(cuptipmsampling.TriggerModeTimeInterval)
	// Output:
	// SysclkInterval
	// TimeInterval
}

func ExampleAppendMode_String() {
	fmt.Println(cuptipmsampling.AppendModeKeepOldest)
	fmt.Println(cuptipmsampling.AppendModeKeepLatest)
	// Output:
	// KeepOldest
	// KeepLatest
}

func ExampleDecodeStopReason_String() {
	fmt.Println(cuptipmsampling.DecodeStopReasonOther)
	fmt.Println(cuptipmsampling.DecodeStopReasonCounterDataFull)
	fmt.Println(cuptipmsampling.DecodeStopReasonEndOfRecords)
	// Output:
	// Other
	// CounterDataFull
	// EndOfRecords
}

func ExampleSamplerConfig() {
	cfg := cuptipmsampling.SamplerConfig{
		DeviceIndex: 0,
		MetricNames: []string{"sm__throughput"},
	}
	lowLevel := cfg.Config([]byte("mock_config"))
	fmt.Println(lowLevel.DeviceIndex, len(lowLevel.MetricNames), lowLevel.HardwareBufferSize > 0)
	// Output: 0 1 true
}

func ExampleReader() {
	samples := []cuptipmsampling.Sample{
		{
			Index:          0,
			StartTimestamp: 1000,
			EndTimestamp:   2000,
			DurationNs:     1000,
			Values:         map[string]float64{"sm_busy": 78.5},
		},
	}
	r := cuptipmsampling.NewReader(samples)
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
	c, err := cuptipmsampling.NewCollector(cuptipmsampling.CollectorConfig{Metrics: []string{metric}, Interval: 500 * time.Microsecond})
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()
	if err := c.Start(); err != nil {
		log.Fatal(err)
	}
	t0, _ := cuptipmsampling.Timestamp()
	// Run the workload here, calling c.Drain periodically on long runs.
	t1, _ := cuptipmsampling.Timestamp()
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
