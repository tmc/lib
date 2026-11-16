package egservecmd

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/nn/attn"
)

// ScoreboardBarrierEdge links an instruction that sets a scoreboard
// barrier to the first later instruction in its basic block that waits on
// that barrier. Several instructions may set the same barrier before one
// wait; each gets an edge to it.
type ScoreboardBarrierEdge struct {
	FromPC       uint64 `json:"from_pc"`
	FromMnemonic string `json:"from_mnemonic"`
	ToPC         uint64 `json:"to_pc"`
	ToMnemonic   string `json:"to_mnemonic"`
	Barrier      int    `json:"barrier"`
	OnRead       bool   `json:"on_read"` // the producer sets the barrier on read, not write
}

// ScoreboardNode is one instruction with its decoded control code.
// WriteBarrier and ReadBarrier are -1 when the instruction sets none.
type ScoreboardNode struct {
	PC           uint64 `json:"pc"`
	Mnemonic     string `json:"mnemonic"`
	Operands     string `json:"operands"`
	Stall        int    `json:"stall"`
	Yield        bool   `json:"yield"`
	WriteBarrier int    `json:"write_barrier"`
	ReadBarrier  int    `json:"read_barrier"`
	WaitMask     int    `json:"wait_mask"`
}

// ScoreboardDAGSummary counts one candidate's scoreboard graph.
type ScoreboardDAGSummary struct {
	Iteration int    `json:"iteration"`
	Phase     string `json:"phase"`
	Nodes     int    `json:"nodes"`
	Edges     int    `json:"edges"`
	Unknown   string `json:"unknown,omitempty"`
}

// CandidateScoreboardDAG is the scoreboard dependency graph of one
// candidate, built from the control codes cudasass decodes out of the
// recorded sm_121a encodings. It has no cycle counts: the record holds no
// latency measurement, and cudasass has no sm_121a latency table.
// Unknown says why a candidate has no graph.
type CandidateScoreboardDAG struct {
	Iteration    int                     `json:"iteration"`
	Phase        string                  `json:"phase"`
	Unknown      string                  `json:"unknown,omitempty"`
	Nodes        []ScoreboardNode        `json:"nodes,omitempty"`
	Edges        []ScoreboardBarrierEdge `json:"edges,omitempty"`
	AllSummaries []ScoreboardDAGSummary  `json:"all_summaries,omitempty"`
}

// BuildCandidateScoreboardDAG builds the scoreboard graph of candidate it
// from its recorded sm_121a listing. A candidate whose source or
// architecture differs from the record has no graph.
func BuildCandidateScoreboardDAG(it KernelStreamIteration) CandidateScoreboardDAG {
	d := CandidateScoreboardDAG{Iteration: it.Iteration, Phase: it.Phase}
	cands := attn.KernelStreamCandidates()
	switch {
	case it.Arch != simpleRecordArch:
		d.Unknown = "no complete listing recorded for " + it.Arch
		return d
	case it.Iteration < 0 || it.Iteration >= len(cands) || !slices.Equal(cands[it.Iteration].Lines, it.CUDALines):
		d.Unknown = "candidate source differs from the recorded compilation"
		return d
	}
	fn, err := recordedFunction(it.Iteration)
	if err != nil {
		d.Unknown = err.Error()
		return d
	}
	nodes, edges, err := scoreboardGraph(fn)
	if err != nil {
		d.Unknown = err.Error()
		return d
	}
	d.Nodes, d.Edges = nodes, edges
	return d
}

// scoreboardGraph decodes every instruction of fn and links each barrier
// set to its first waiter in the same basic block. A barrier awaited only
// in a later block has no edge.
func scoreboardGraph(fn *sass.Function) ([]ScoreboardNode, []ScoreboardBarrierEdge, error) {
	barrier := func(b uint8) int {
		if b == sass.NoBarrier {
			return -1
		}
		return int(b)
	}
	var nodes []ScoreboardNode
	var edges []ScoreboardBarrierEdge
	for _, b := range sass.BasicBlocks(fn) {
		type pending struct {
			idx    int
			onRead bool
		}
		open := map[int][]pending{} // barrier -> producers since its last wait
		for _, in := range b.Instructions {
			cc, err := sass.DecodeControl(in.Encoding, sass.SM121a)
			if err != nil {
				return nil, nil, fmt.Errorf("%s %#x: %w", fn.Name, in.Address, err)
			}
			mnemonic := in.Opcode
			if in.Predicate != "" {
				mnemonic = in.Predicate + " " + mnemonic
			}
			n := ScoreboardNode{
				PC:           in.Address,
				Mnemonic:     mnemonic,
				Operands:     in.Operands,
				Stall:        int(cc.Stall),
				Yield:        cc.Yield,
				WriteBarrier: barrier(cc.WriteBarrier),
				ReadBarrier:  barrier(cc.ReadBarrier),
				WaitMask:     int(cc.WaitMask),
			}
			for sb := range 6 {
				if !cc.Waits(sb) {
					continue
				}
				for _, p := range open[sb] {
					prod := nodes[p.idx]
					edges = append(edges, ScoreboardBarrierEdge{
						FromPC: prod.PC, FromMnemonic: prod.Mnemonic,
						ToPC: n.PC, ToMnemonic: n.Mnemonic,
						Barrier: sb, OnRead: p.onRead,
					})
				}
				delete(open, sb)
			}
			nodes = append(nodes, n)
			if n.WriteBarrier >= 0 {
				open[n.WriteBarrier] = append(open[n.WriteBarrier], pending{len(nodes) - 1, false})
			}
			if n.ReadBarrier >= 0 {
				open[n.ReadBarrier] = append(open[n.ReadBarrier], pending{len(nodes) - 1, true})
			}
		}
	}
	return nodes, edges, nil
}

// handleKernelsScoreboardDAG serves GET /v1/kernels/scoreboard-dag with the
// graph of candidate ?iter=K (default: the last) and a summary of every
// candidate.
func (s *EGServer) handleKernelsScoreboardDAG(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	mode := "simple"
	if raw := strings.TrimSpace(q.Get("mode")); raw != "" {
		mode = normalizeStreamMode(raw)
	}
	bucketRaw := q.Get("bucket")
	if bucketRaw == "" {
		bucketRaw = q.Get("bucket_m")
	}
	iters, err := s.BuildKernelStreamIterations(mode, normalizeBucketM(bucketRaw))
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if len(iters) == 0 {
		http.Error(w, "no kernel iterations available", http.StatusInternalServerError)
		return
	}
	selected := len(iters) - 1
	if iterStr := strings.TrimSpace(q.Get("iter")); iterStr != "" {
		idx, err := strconv.Atoi(iterStr)
		if err != nil || idx < 0 || idx >= len(iters) {
			http.Error(w, fmt.Sprintf("invalid iter %q (must be 0..%d)", iterStr, len(iters)-1), http.StatusBadRequest)
			return
		}
		selected = idx
	}

	var resp CandidateScoreboardDAG
	summaries := make([]ScoreboardDAGSummary, len(iters))
	for i, it := range iters {
		d := BuildCandidateScoreboardDAG(it)
		summaries[i] = ScoreboardDAGSummary{Iteration: d.Iteration, Phase: d.Phase, Nodes: len(d.Nodes), Edges: len(d.Edges), Unknown: d.Unknown}
		if i == selected {
			resp = d
		}
	}
	resp.AllSummaries = summaries

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(resp)
}
