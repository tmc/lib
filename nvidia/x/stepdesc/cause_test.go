package stepdesc

import "testing"

// TestAbortCodes pins every cause code. They are written by kernels and
// read back from logs and result bundles, so a renumbering is a format
// change, not a refactor.
func TestAbortCodes(t *testing.T) {
	tests := []struct {
		code uint32
		want uint32
		name string
	}{
		{AbortNone, 0, "none"},
		{AbortHostRequest, 1, "host request"},
		{AbortBadLaunch, 2, "bad launch"},
		{AbortBadExtent, 3, "bad extent"},
		{AbortSpinExhausted, 4, "spin exhausted"},
		{AbortBadCompletion, 5, "bad completion"},
		{AbortStaleCompletion, 6, "stale completion"},
		{AbortDeadline, 7, "deadline"},
		{AbortBadInstruction, 8, "bad instruction"},
		{AbortStaleEpoch, 16, "stale epoch"},
		{AbortBadDescriptor, 17, "bad descriptor"},
		{AbortRankLost, 18, "rank lost"},
		{AbortShutdown, 19, "shutdown"},
		{9, 9, "cause 9"}, {23, 23, "cause 23"},
	}
	for _, tt := range tests {
		if tt.code != tt.want {
			t.Errorf("%s = %d, want %d", tt.name, tt.code, tt.want)
		}
		if got := AbortName(tt.code); got != tt.name {
			t.Errorf("AbortName(%d) = %q, want %q", tt.code, got, tt.name)
		}
	}
	if len(abortNames) != len(tests)-2 {
		t.Errorf("table has %d names, test pins %d", len(abortNames), len(tests)-2)
	}
}
