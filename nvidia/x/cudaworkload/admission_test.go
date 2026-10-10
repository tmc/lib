package cudaworkload

import "testing"

func TestJoinRejectsIncompleteIdentity(t *testing.T) {
	for _, tc := range []struct {
		name         string
		proc         ProcessGenID
		host, device ContextStreamID
	}{
		{"unknown generation", ProcessGenID{PID: 1}, ContextStreamID{Context: 1}, ContextStreamID{Context: 1}},
		{"different context", ProcessGenID{PID: 1, Generation: 2}, ContextStreamID{Context: 1}, ContextStreamID{Context: 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			j := NewJoiner(JoinConfig{})
			j.SubmitHost(HostSubmission{Process: tc.proc, OpID: 1, NativeCorrelationID: 7, Context: tc.host})
			got := j.SubmitDevice(DeviceActivity{Process: tc.proc, NativeCorrelationID: 7, Context: tc.device})
			if len(got) != 1 || got[0].Outcome == OutcomeExact {
				t.Fatalf("invalid exact join: %+v", got)
			}
		})
	}
}
func TestDeviceFirstDoesNotFlushConsumedActivity(t *testing.T) {
	j := NewJoiner(JoinConfig{})
	proc := ProcessGenID{PID: 1, Generation: 2}
	j.SubmitDevice(DeviceActivity{Process: proc, NativeCorrelationID: 7, StartNs: 5})
	j.SubmitHost(HostSubmission{Process: proc, OpID: 1, NativeCorrelationID: 7})
	if got := j.Flush(); len(got) != 0 {
		t.Fatalf("consumed activity emitted again: %+v", got)
	}
}

func TestConflictingNativeAndRuntimeIDs(t *testing.T) {
	j := NewJoiner(JoinConfig{})
	p := ProcessGenID{PID: 1, Generation: 2}
	j.SubmitHost(HostSubmission{Process: p, OpID: 1, NativeCorrelationID: 7})
	j.SubmitHost(HostSubmission{Process: p, OpID: 2, NativeCorrelationID: 8})
	got := j.SubmitDevice(DeviceActivity{Process: p, NativeCorrelationID: 7, RuntimeCorrelationID: 8})
	if len(got) != 1 || got[0].Outcome != OutcomeAmbiguous {
		t.Fatalf("conflicting IDs admitted: %+v", got)
	}
}
