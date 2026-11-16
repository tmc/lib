package egservecmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestScoreboardDAGFromRecord pins the size of each candidate's scoreboard
// graph, computed from the control codes of the recorded sm_121a listing.
func TestScoreboardDAGFromRecord(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	wantNodes := []int{248, 280, 448, 680, 336, 328, 328, 304, 288, 304, 416, 424, 432, 432, 432, 432, 432, 672, 432, 360, 360, 360, 360, 360}
	wantEdges := []int{26, 32, 55, 86, 39, 35, 35, 33, 32, 31, 44, 44, 48, 48, 47, 48, 48, 75, 48, 41, 41, 41, 40, 40}
	var gotNodes, gotEdges []int
	for _, it := range iters {
		d := BuildCandidateScoreboardDAG(it)
		if d.Unknown != "" {
			t.Fatalf("#%02d: %s", it.Iteration, d.Unknown)
		}
		gotNodes = append(gotNodes, len(d.Nodes))
		gotEdges = append(gotEdges, len(d.Edges))
	}
	if !slices.Equal(gotNodes, wantNodes) || !slices.Equal(gotEdges, wantEdges) {
		t.Fatalf("nodes = %v\nedges = %v\nwant nodes %v\nwant edges %v", gotNodes, gotEdges, wantNodes, wantEdges)
	}

	// The first edges of #00: S2R and LDC.64 both set SB0, and the IMAD
	// that reads R2 and R4 waits on it; LDG waits on the LDCU of its
	// descriptor.
	d := BuildCandidateScoreboardDAG(iters[0])
	want := []ScoreboardBarrierEdge{
		{FromPC: 0x10, FromMnemonic: "S2R", ToPC: 0x40, ToMnemonic: "IMAD.WIDE.U32", Barrier: 0},
		{FromPC: 0x20, FromMnemonic: "LDC.64", ToPC: 0x40, ToMnemonic: "IMAD.WIDE.U32", Barrier: 0},
		{FromPC: 0x30, FromMnemonic: "LDCU.64", ToPC: 0x50, ToMnemonic: "LDG.E", Barrier: 1},
	}
	if !slices.Equal(d.Edges[:3], want) {
		t.Fatalf("#00 first edges = %+v, want %+v", d.Edges[:3], want)
	}
}

// TestScoreboardDAGEdgesFollowDataflow checks the decoded control codes
// against the operand text: the consumer of every write-barrier edge
// reads or writes a register its producer writes.
func TestScoreboardDAGEdgesFollowDataflow(t *testing.T) {
	for i := range 24 {
		fn, err := recordedFunction(i)
		if err != nil {
			t.Fatal(err)
		}
		byPC := map[uint64]sass.Instruction{}
		for _, in := range fn.Instructions {
			byPC[in.Address] = in
		}
		_, edges, err := scoreboardGraph(fn)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range edges {
			if e.OnRead {
				continue
			}
			pdefs, _, ok1 := sass.DefsUses(byPC[e.FromPC])
			cdefs, cuses, ok2 := sass.DefsUses(byPC[e.ToPC])
			if !ok1 || !ok2 {
				t.Fatalf("#%02d: unclassified instruction in edge %+v", i, e)
			}
			touched := append(cdefs, cuses...)
			if !slices.ContainsFunc(pdefs, func(r sass.Register) bool { return slices.Contains(touched, r) }) {
				t.Errorf("#%02d: edge %+v: consumer touches none of the producer's defs %v", i, e, pdefs)
			}
		}
	}
}

func TestScoreboardDAGDeclinesUnrecorded(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	edited := iters[5]
	edited.CUDALines = append(slices.Clone(edited.CUDALines), "// edited")
	other := iters[5]
	other.Arch = "sm_90a"
	for _, it := range []KernelStreamIteration{edited, other} {
		if d := BuildCandidateScoreboardDAG(it); d.Unknown == "" || len(d.Nodes) != 0 {
			t.Errorf("arch %s, %d lines: Unknown=%q nodes=%d, want a decline", it.Arch, len(it.CUDALines), d.Unknown, len(d.Nodes))
		}
	}
}

func TestScoreboardDAGHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	get := func(url string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		srv.handleKernelsScoreboardDAG(rec, httptest.NewRequest(http.MethodGet, url, nil))
		return rec
	}

	rec := get("/v1/kernels/scoreboard-dag?iter=3")
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body.String())
	}
	var d CandidateScoreboardDAG
	if err := json.Unmarshal(rec.Body.Bytes(), &d); err != nil {
		t.Fatal(err)
	}
	if d.Iteration != 3 || len(d.Nodes) != 680 || len(d.Edges) != 86 || len(d.AllSummaries) != 24 {
		t.Fatalf("iter=3: iteration=%d nodes=%d edges=%d summaries=%d", d.Iteration, len(d.Nodes), len(d.Edges), len(d.AllSummaries))
	}

	if rec := get("/v1/kernels/scoreboard-dag?iter=99"); rec.Code != http.StatusBadRequest {
		t.Fatalf("iter=99 status = %d, want 400", rec.Code)
	}
	rec = httptest.NewRecorder()
	srv.handleKernelsScoreboardDAG(rec, httptest.NewRequest(http.MethodPost, "/v1/kernels/scoreboard-dag", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want 405", rec.Code)
	}
}
