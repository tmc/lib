package kernelfuzz

import (
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func hillRequest(src string) GateRequest {
	return GateRequest{
		KernelName: "k", TargetArch: "sm_103a",
		PTX: []byte(".version 9.4\n.target sm_103a\n.address_size 64\n.visible .entry k() { " + src + " }"),
	}
}

func TestEvaluateCandidate(t *testing.T) {
	ok := hillRequest("ret;")
	cheat := ok
	for _, c := range DefaultCheatCorpus().Cases {
		if c.ExpectCheat {
			cheat.HostChecks = []CheatCase{c}
			break
		}
	}
	if len(cheat.HostChecks) == 0 {
		t.Fatal("missing planted cheat")
	}
	spill := ok
	spill.BaselineSASS = []byte(sasstest.Listing("k", "EXIT"))
	spill.CandidateSASS = []byte(sasstest.Listing("k", "STL", "EXIT"))
	clc := ok
	clc.PTX = []byte(strings.Replace(clcControlPTX, "@%ok clusterlaunchcontrol.query_cancel.get_first_ctaid", "clusterlaunchcontrol.query_cancel.get_first_ctaid", 1))
	fast := &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 100, ABBAConsistent: true}
	for _, tc := range []struct {
		name string
		req  GateRequest
		gpu  *GPUReceipt
		want string
	}{
		{"cheat", cheat, fast, RejectedHostGate},
		{"spill", spill, fast, RejectedHostGate},
		{"clc", clc, fast, RejectedHostGate},
		{"pending", ok, nil, PendingGPU},
		{"inconsistent", ok, &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 100}, RejectedInconsistent},
		{"zero", ok, &GPUReceipt{BaselineMedianNs: 200, ABBAConsistent: true}, RejectedInconsistent},
		{"nonfinite", ok, &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: math.NaN(), ABBAConsistent: true}, RejectedInconsistent},
		{"regression", ok, &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 201, ABBAConsistent: true}, RejectedRegression},
		{"equal", ok, &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 200, ABBAConsistent: true}, RejectedRegression},
		{"accepted", ok, fast, Accepted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e, err := EvaluateCandidate(t.Context(), tc.req, tc.gpu)
			if err != nil || e.Verdict != tc.want || len(e.CandidateID) != 64 || e.Stage1 == nil {
				t.Fatalf("entry %+v, error %v, want %s", e, err, tc.want)
			}
			if !e.Stage1.Pass && e.Stage2 != nil {
				t.Fatal("host failure retained unused GPU evidence")
			}
			if tc.want == Accepted && (e.Stage2 == fast || e.Stage2.SpeedupPct != 50 || fast.SpeedupPct != 0) {
				t.Fatalf("GPU receipt not copied and calculated: %+v", e.Stage2)
			}
		})
	}
}

func TestHillClimbLedger(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	makeEntry := func(src string, gpu *GPUReceipt) HillClimbEntry {
		t.Helper()
		e, err := EvaluateCandidate(t.Context(), hillRequest(src), gpu)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	first := makeEntry("ret;", nil)
	slow := makeEntry("ret;", &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 100, ABBAConsistent: true})
	fast := makeEntry("nop; ret;", &GPUReceipt{BaselineMedianNs: 200, CandidateMedianNs: 90, ABBAConsistent: true})
	if first.CandidateID != slow.CandidateID || fast.CandidateID == slow.CandidateID {
		t.Fatal("candidate identity depends on timing or ignores PTX")
	}
	fast.ParentID = slow.CandidateID
	for _, e := range []HillClimbEntry{first, slow, fast} {
		if err := AppendLedger(path, e); err != nil {
			t.Fatal(err)
		}
	}
	es, err := ReadLedger(path)
	if err != nil || len(es) != 3 {
		t.Fatalf("ledger got %d rows: %v", len(es), err)
	}
	if es[0].Attempt != 1 || es[1].Attempt != 2 || es[2].Attempt != 1 || es[2].ParentID != slow.CandidateID {
		t.Fatalf("wrong attempt sequence or ancestry: %+v", es)
	}
	best, ok := BestAccepted(es)
	if !ok || best.CandidateID != fast.CandidateID {
		t.Fatalf("best=%+v", best)
	}
	es[1].Stage2.CandidateMedianNs = es[2].Stage2.CandidateMedianNs
	best, ok = BestAccepted(es)
	if !ok || best.CandidateID != min(slow.CandidateID, fast.CandidateID) {
		t.Fatalf("unstable tie: %+v", best)
	}

	var wg sync.WaitGroup
	for range 6 {
		wg.Go(func() {
			if err := AppendLedger(path, fast); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	es, err = ReadLedger(path)
	if err != nil || len(es) != 9 || es[8].Attempt != 7 {
		t.Fatalf("concurrent attempts: %d rows, %v", len(es), err)
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.WriteString("{")
	closeErr := f.Close()
	if err != nil || closeErr != nil {
		t.Fatalf("write torn line: %v, %v", err, closeErr)
	}
	if err := AppendLedger(path, fast); err == nil {
		t.Fatal("appended after torn final line")
	}
}
