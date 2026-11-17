package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

func ExampleTrainingCheckpoint() {
	p := telemetry.TrainingCheckpoint{CheckpointID: "synthetic", State: "requested", SourceAttempt: "first", SavedStep: 0, WorldSize: 1, Evidence: "application:request"}
	fmt.Println(p.State, p.SavedStep)
	// Output: requested 0
}

func ExampleTrainingCheckpointContext() {
	c := telemetry.TrainingCheckpointContext{Version: 1, RunID: "synthetic", Checkpoints: []telemetry.TrainingCheckpoint{}}
	fmt.Println(c.Version, len(c.Checkpoints))
	// Output: 1 0
}

func ExampleTrainingRecovery() {
	var r telemetry.TrainingRecovery
	fmt.Println(r.RecoveryAvailable, r.ObservedAcceptedLoss == nil, r.UpdatePopulationComplete)
	// Output: false true false
}

func ExampleTrainingRecoverySummary() {
	var s telemetry.TrainingRecoverySummary
	fmt.Println(len(s.Recoveries))
	// Output: 0
}

func ExampleWriteTrainingCheckpointContext() {
	c := telemetry.TrainingCheckpointContext{Version: 1, RunID: "synthetic", Checkpoints: []telemetry.TrainingCheckpoint{}}
	var b bytes.Buffer
	err := telemetry.WriteTrainingCheckpointContext(&b, c, telemetry.WorkloadLimits{})
	fmt.Println(b.String(), err)
	// Output: {"version":1,"run_id":"synthetic","checkpoints":[]} <nil>
}

func ExampleReadTrainingCheckpointContext() {
	raw := `{"version":1,"run_id":"synthetic","checkpoints":[]}`
	e, c, err := telemetry.ReadTrainingCheckpointContext(strings.NewReader(raw), telemetry.WorkloadSource{Provider: "application", Version: "synthetic-v1", RunID: "synthetic"}, telemetry.WorkloadLimits{})
	fmt.Println(c.RunID, len(e.RawSHA256), err)
	// Output: synthetic 64 <nil>
}

func ExampleSummarizeTrainingRecovery() {
	// Synthetic application assertions; these do not certify durable storage.
	source := telemetry.WorkloadSource{Provider: "application", Version: "synthetic-v1", RunID: "synthetic"}
	training := telemetry.TrainingContext{Version: 1, RunID: source.RunID, Updates: []telemetry.TrainingUpdate{
		{Attempt: "a", Step: 11, WorldSize: 1, Outcome: "updated", Quality: "accepted", QualityPolicy: "application:oracle", Evidence: "application:update"},
	}}
	generation := uint64(1)
	publication := telemetry.TrainingCheckpoint{CheckpointID: "h", State: "published", Digest: strings.Repeat("a", 64), Storage: "application:storage", SourceAttempt: "a", SavedStep: 10, WorldSize: 1, Evidence: "application:publication"}
	restore := publication
	restore.State, restore.RestoredAttempt, restore.ResumeGeneration = "restored", "b", &generation
	restore.Evidence = "application:restore"
	checkpoints := telemetry.TrainingCheckpointContext{Version: 1, RunID: source.RunID, Checkpoints: []telemetry.TrainingCheckpoint{publication, restore}}
	var t, c bytes.Buffer
	if err := telemetry.WriteTrainingContext(&t, training, telemetry.WorkloadLimits{}); err != nil {
		panic(err)
	}
	if err := telemetry.WriteTrainingCheckpointContext(&c, checkpoints, telemetry.WorkloadLimits{}); err != nil {
		panic(err)
	}
	te, _, err := telemetry.ReadTrainingContext(&t, source, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	ce, _, err := telemetry.ReadTrainingCheckpointContext(&c, source, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	summary, err := telemetry.SummarizeTrainingRecovery(te, ce, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	r := summary.Recoveries[0]
	fmt.Println(r.RecoveryAvailable, *r.ObservedAcceptedLoss, r.UpdatePopulationComplete)
	// Output: true 1 false
}
