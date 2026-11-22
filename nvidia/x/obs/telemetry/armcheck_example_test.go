package telemetry_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleJudgeArms() {
	// A real caller gets each ArmCheck from an ArmObserver:
	//	o, err := telemetry.OpenArmObserver(0, telemetry.MonitorConfig{}, owned)
	//	err = o.Start("target")
	//	start := o.Now()
	//	... run the arm ...
	//	check := o.Finish(start, o.Now())
	arms := []telemetry.ArmCheck{{
		Arm:            "base",
		ProcessSamples: 2,
		ClockSamples:   5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040,
	}, {
		Arm:            "target",
		ProcessSamples: 2,
		Foreign:        []telemetry.DeviceProcess{{PID: 4242}},
		ClockSamples:   5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040,
	}}
	env := telemetry.JudgeArms(arms, 0)
	fmt.Println(env.State)
	for _, r := range env.Reasons {
		fmt.Printf("%s: %s\n", r.Kind, r.Text)
	}
	// Output:
	// void
	// foreign_process: arm target: foreign process 4242 on the device
}
