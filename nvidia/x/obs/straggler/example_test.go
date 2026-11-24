package straggler_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/straggler"
)

func ExampleAnalyze() {
	var runs []straggler.GPURun
	for gpu := 0; gpu < 8; gpu++ {
		windows := make([]straggler.WindowSample, 10)
		for w := range windows {
			dur := 100.0 + float64((gpu+w)%2)*0.1
			if gpu == 5 {
				dur = 104.5 + float64(w%2)*0.1
			}
			windows[w] = straggler.WindowSample{
				WindowIndex: w,
				DurationMS:  dur,
				Rate:        950.0,
				ClockMHz:    1950,
				PowerW:      680,
				TempC:       65,
			}
		}
		runs = append(runs, straggler.GPURun{
			Device: straggler.DeviceIdentity{
				Node:     "node-0",
				GPU:      gpu,
				UUID:     fmt.Sprintf("GPU-0000-000%d", gpu),
				Serial:   fmt.Sprintf("SN100%d", gpu),
				PCIBusID: fmt.Sprintf("0000:0%d:00.0", gpu),
			},
			Workload: straggler.WorkloadStep,
			Windows:  windows,
		})
	}

	rep, err := straggler.Analyze(runs, nil, straggler.DefaultThresholds())
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, f := range rep.FlaggedGPUs {
		fmt.Printf("%s gpu=%d workload=%s reason=%s uuid=%s\n",
			f.Device.Node, f.Device.GPU, f.Workload, f.Reason, f.Device.UUID)
	}
	// Output:
	// node-0 gpu=5 workload=step reason=slow uuid=GPU-0000-0005
}
