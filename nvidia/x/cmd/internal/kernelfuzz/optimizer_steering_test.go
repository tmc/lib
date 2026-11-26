package kernelfuzz

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

func TestSteeredOptimizerUsesHotspot(t *testing.T) {
	seed, err := os.ReadFile("../../../isa/sass/testdata/target-13.5-sm_121a.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(seed)), ""))
	if err != nil {
		t.Fatal(err)
	}
	request := GateRequest{KernelName: "k", TargetArch: "sm_121a", PTX: []byte(`
.version 9.5
.target sm_121a
.address_size 64
.file 1 "experiment/a.cu"
.visible .entry k() {
 .reg .b32 %r;
 .loc 1 10 0
 mov.u32 %r, 1;
 .loc 1 20 0
 ret;
}
`)}
	report := []byte(`{"kernel_name":"k","arch":"sm_121a","limiter":{
		"kernel":"k","limiter":"occupancy","confidence":0.9,
		"scores":[{"limiter":"occupancy","score":0.5}],
		"evidence":[{"name":"duration","unit":"ns","value":100}],
		"actions":[{"id":"raise-occupancy","relieves":"occupancy"}]
	}}`)
	for _, tt := range []struct {
		name        string
		first       uint64
		second      uint64
		provenance  bool
		wantBudget  int
		wantMessage string
	}{
		{"first hotspot", 90, 10, true, 2, ""},
		{"second hotspot", 10, 90, true, 3, ""},
		{"issued samples are not stalls", 90, 10, true, 3, ""},
		{"source tie", 50, 50, true, 0, "tied"},
		{"no site budget", 90, 10, true, 0, "no authorized register budget"},
		{"inconsistent PC list", 90, 10, true, 0, "unknown or duplicate PC"},
		{"inconsistent line reasons", 90, 10, true, 0, "line reasons disagree"},
		{"wrong PTX digest", 90, 10, false, 0, "does not bind"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cubinSHA := contract.SHA256Hex(cubin)
			m := stallmap.Map{Schema: stallmap.Schema, Kernel: "k", Arch: request.TargetArch,
				CubinSHA256: cubinSHA, TotalSamples: tt.first + tt.second,
				PCs: []stallmap.PC{
					{File: "a.cu", Line: 10, Offset: 0, Opcode: "MOV", Samples: tt.first, Stalls: map[string]uint64{"long_scoreboard": tt.first}},
					{File: "a.cu", Line: 20, Offset: 16, Opcode: "EXIT", Samples: tt.second, Stalls: map[string]uint64{"long_scoreboard": tt.second}},
				},
				Lines: []stallmap.Line{
					{File: "a.cu", Line: 10, PCs: []uint64{0}, Samples: tt.first},
					{File: "a.cu", Line: 20, PCs: []uint64{16}, Samples: tt.second},
				}}
			if tt.name == "issued samples are not stalls" {
				m.PCs[0].Stalls = map[string]uint64{"selected": tt.first}
			}
			if tt.name == "inconsistent PC list" {
				m.Lines[0].PCs = []uint64{16}
			}
			for i, pc := range m.PCs {
				m.Lines[i].Stalls = pc.Stalls
				m.Lines[i].Top = "untrusted summary"
			}
			if tt.name == "inconsistent line reasons" {
				m.Lines[0].Stalls = map[string]uint64{"barrier": tt.first}
			}
			stalls, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			ptxSHA := contract.SHA256Hex(request.PTX)
			if !tt.provenance {
				ptxSHA = contract.SHA256Hex([]byte("different PTX"))
			}
			policy := []byte(fmt.Sprintf(`{
				"baseline_ptx_sha256": %q, "baseline_cubin_sha256": %q,
				"kernel_report_sha256": %q, "stall_map_sha256": %q,
				"register_budgets": [
					{"file":"a.cu","line":10,"max_registers":2},
					{"file":"a.cu","line":20,"max_registers":3}
				]}`, ptxSHA, cubinSHA, contract.SHA256Hex(report), contract.SHA256Hex(stalls)))
			if tt.name == "no site budget" {
				policy = []byte(strings.ReplaceAll(string(policy), `"line":10`, `"line":11`))
			}
			p, err := ProposeSteeredOptimizerCandidate(t.Context(), request, report, stalls, cubin, policy, nil)
			if tt.wantMessage != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantMessage) {
					t.Fatalf("got plan %+v, error %v; want %q", p, err, tt.wantMessage)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if p.MaxRegisters != tt.wantBudget || p.Candidate.Verdict != PendingGPU ||
				p.SteeringSHA256 != contract.SHA256Hex(policy) || p.HotLine.Top != "long_scoreboard" ||
				!strings.Contains(p.CandidatePTX, fmt.Sprintf(".maxnreg %d", tt.wantBudget)) {
				t.Fatalf("unexpected steered plan: %+v", p)
			}
		})
	}
}
