package nativecontrol_test

import "testing"

func TestPMSamplingWaitsForSuccessfulGraphCaptureToEnd(t *testing.T) {
	env := []string{"CUDAPROF_PM_SAMPLING=1", "CUDAPROF_CAPTURE_RANGE=cudaProfilerApi"}
	_, status, _ := runBuilt(t, controlBinary(t, cuda13Build...), env, "pmsampling-graph-capture")
	if status.ExitStatus() != 0 {
		t.Fatalf("PM sampling started during graph capture or failed to start after it: %v", status)
	}
}

func TestPMSamplingQueriesPreexistingStreamCapture(t *testing.T) {
	env := []string{"CUDAPROF_PM_SAMPLING=1", "CUDAPROF_CAPTURE_RANGE=cudaProfilerApi"}
	_, status, _ := runBuilt(t, controlBinary(t, cuda13Build...), env, "pmsampling-preexisting-graph-capture")
	if status.ExitStatus() != 0 {
		t.Fatalf("PM sampling did not respect the stream capture state: %v", status)
	}
}
