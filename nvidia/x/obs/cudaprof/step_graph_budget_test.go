package cudaprof

import "testing"

func TestGraphNodeBudgetConfigurableAndDropTracking(t *testing.T) {
	origBudget := GraphNodeBudget()
	t.Cleanup(func() {
		SetGraphNodeBudget(origBudget)
		ResetGraphNodes()
	})

	ResetGraphNodes()
	SetGraphNodeBudget(3)
	if got := GraphNodeBudget(); got != 3 {
		t.Fatalf("GraphNodeBudget() = %d, want 3", got)
	}

	for i := uint64(1); i <= 3; i++ {
		if !RecordGraphNodeExternalID(1, i, 100+i) {
			t.Fatalf("RecordGraphNodeExternalID(%d) returned false within budget", i)
		}
	}
	if RecordGraphNodeExternalID(1, 4, 104) {
		t.Fatalf("RecordGraphNodeExternalID(4) succeeded past budget")
	}
	// Updating an existing node must succeed without incrementing dropped.
	if !RecordGraphNodeExternalID(1, 2, 202) {
		t.Fatalf("updating existing node 2 failed")
	}
	if !RecordGraphNodeClone(2, 10, 1, 1) {
		t.Fatalf("first clone failed")
	}
	if !RecordGraphNodeClone(2, 11, 1, 2) {
		t.Fatalf("second clone failed")
	}
	if !RecordGraphNodeClone(2, 12, 1, 3) {
		t.Fatalf("third clone failed")
	}
	if RecordGraphNodeClone(2, 13, 1, 1) {
		t.Fatalf("fourth clone succeeded past budget")
	}

	st := GraphNodeStats()
	if st.Budget != 3 || st.Nodes < 3 || st.Clones != 3 || st.Dropped != 2 {
		t.Fatalf("GraphNodeStats() = %+v, want Budget=3 Clones=3 Dropped=2", st)
	}

	// Non-positive restores DefaultGraphNodeBudget.
	SetGraphNodeBudget(0)
	if got := GraphNodeBudget(); got != DefaultGraphNodeBudget {
		t.Fatalf("GraphNodeBudget() after reset = %d, want %d", got, DefaultGraphNodeBudget)
	}
	ResetGraphNodes()
	if st := GraphNodeStats(); st.Nodes != 0 || st.Clones != 0 || st.Dropped != 0 {
		t.Fatalf("GraphNodeStats() after ResetGraphNodes = %+v, want all zero", st)
	}
}
