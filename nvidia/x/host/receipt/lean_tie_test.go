package receipt_test

// The tie between Verify and the Lean model in lean/.
//
// TestLeanGolden regenerates a fixed corpus of receipts (valid ones and
// adversarial mutations of them, with runners that agree, disagree, skip or
// fail), checks that its projection still hashes to lean/testdata/cases.sha256,
// and checks that Verify's decision on every case equals the Lean model's
// decision recorded in lean/testdata/cases.golden. It needs no Lean toolchain.
//
// TestLeanLive runs only with RECEIPT_LEAN_LIVE=1. It builds the model with
// lake (or uses $RECEIPT_LEAN_MODEL) and runs fresh cases through it as a
// subprocess.
//
// To regenerate the golden after an intended change:
//
//	go test -run TestLeanGolden -write-lean-corpus=$DIR/cases.jsonl
//	cd lean && lake build && lake exe receiptmodel <$DIR/cases.jsonl >testdata/cases.golden

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

var writeLeanCorpus = flag.String("write-lean-corpus", "", "write the Lean corpus to `file` and update lean/testdata/cases.sha256")

const (
	leanCorpusSeed  = 1
	leanCorpusCases = 1000
	leanLiveCases   = 20000
)

// A tieCase is one input to both Verify and the Lean model.
type tieCase struct {
	r          *receipt.Receipt
	base, cand []byte
	static     tieRun
	parity     tieRun
	timing     tieRun
}

// A tieRun is what the fake runner returns for one check.
type tieRun struct {
	kind string // "obs", "skip", "err"
	// nilObs makes an "err" run return (nil, nil) instead of an error.
	nilObs bool

	staticVerdict receipt.Verdict
	factsAgree    bool
	nilFacts      bool

	corr receipt.Correctness
	ci0  float64
	// The re-timing's L2 mode and evidence.
	l2               string
	l2Bytes, scrub   int64
	persistenceReset bool
	postParity       *receipt.PostParity
}

type tieRunner struct{ c *tieCase }

var errTie = errors.New("tie runner failure")

func (tr tieRunner) RunStatic(_ context.Context, r *receipt.Receipt, _, _ []byte) (*receipt.StaticObservation, error) {
	run := tr.c.static
	switch run.kind {
	case "skip":
		return nil, receipt.ErrSkipCheck
	case "err":
		if run.nilObs {
			return nil, nil
		}
		return nil, errTie
	}
	obs := &receipt.StaticObservation{Verdict: run.staticVerdict}
	if r.Extensions.NVIDIA != nil && !run.nilFacts {
		nv := *r.Extensions.NVIDIA
		nv.Baseline.RequiredAlign = slices.Clone(nv.Baseline.RequiredAlign)
		nv.Candidate.RequiredAlign = slices.Clone(nv.Candidate.RequiredAlign)
		if !run.factsAgree {
			nv.Candidate.Registers++
		}
		obs.NVIDIA = &nv
	}
	return obs, nil
}

func (tr tieRunner) RunCorrectness(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.Correctness, error) {
	run := tr.c.parity
	switch run.kind {
	case "skip":
		return nil, receipt.ErrSkipCheck
	case "err":
		if run.nilObs {
			return nil, nil
		}
		return nil, errTie
	}
	c := run.corr
	return &c, nil
}

func (tr tieRunner) RunTiming(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.Timing, error) {
	run := tr.c.timing
	switch run.kind {
	case "skip":
		return nil, receipt.ErrSkipCheck
	case "err":
		if run.nilObs {
			return nil, nil
		}
		return nil, errTie
	}
	return &receipt.Timing{
		CI95: [2]float64{run.ci0, run.ci0 + 0.01},
		L2:   run.l2, L2Bytes: run.l2Bytes, L2ScrubBytes: run.scrub, PersistenceReset: run.persistenceReset,
		PostParity: run.postParity,
	}, nil
}

// goDecision renders Verify's decision in the model's output format.
func goDecision(c *tieCase) string {
	rep, err := receipt.Verify(context.Background(), c.r, c.base, c.cand, tieRunner{c})
	if err != nil {
		return "error\t-\t-\t-\t-\t-"
	}
	var fs []string
	factsAt, factsAgree := -1, true
	for _, f := range rep.Fields {
		if strings.HasPrefix(f.Field, "extensions.nvidia") {
			if factsAt < 0 {
				factsAt = len(fs)
				fs = append(fs, "")
			}
			factsAgree = factsAgree && f.Agree
			continue
		}
		fs = append(fs, fmt.Sprintf("%s:%s", f.Field, bit(f.Agree)))
	}
	if factsAt >= 0 {
		fs[factsAt] = "static.facts:" + bit(factsAgree)
	}
	outcome := "disagree"
	note := ""
	if rep.Agree {
		outcome = "agree"
		note = rep.StatusNote
	}
	cols := []string{outcome, string(rep.Timing), string(rep.Correctness),
		strings.Join(fs, ","), note, strings.Join(rep.Assumptions, ";")}
	for i, c := range cols {
		if c == "" {
			cols[i] = "-"
		}
	}
	return strings.Join(cols, "\t")
}

func bit(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

// Projection: the JSON the Lean model reads. Floats are bit patterns.

type pGrid struct {
	Mode            string   `json:"mode"`
	ElemsPerProgram int      `json:"elems_per_program"`
	Dims            []uint32 `json:"dims"`
	TileM           int      `json:"tile_m"`
	TileN           int      `json:"tile_n"`
}

type pArg struct {
	Name       string `json:"name"`
	Kind       string `json:"kind"`
	SizeBytes  int    `json:"size_bytes"`
	AlignBytes int    `json:"align_bytes"`
}

type pAssume struct {
	Param      string `json:"param"`
	MultipleOf int64  `json:"multiple_of"`
}

type pLaunch struct {
	Grid        pGrid     `json:"grid"`
	Block       []uint32  `json:"block"`
	Cluster     []uint32  `json:"cluster"`
	ParamOffset int       `json:"param_offset"`
	Args        []pArg    `json:"args"`
	Assumes     []pAssume `json:"assumes"`
}

type pArtifact struct {
	SHA256     string  `json:"sha256"`
	SourceHint string  `json:"source_hint"`
	Kernel     string  `json:"kernel"`
	Launch     pLaunch `json:"launch"`
}

type pCheck struct {
	Name             string `json:"name"`
	DefinitionDigest string `json:"definition_digest"`
	Tool             string `json:"tool"`
	ToolSHA256       string `json:"tool_sha256"`
	Verdict          string `json:"verdict"`
	Detail           string `json:"detail"`
}

type pTolerance struct {
	Mode   string  `json:"mode"`
	MaxULP *uint64 `json:"max_ulp"`
	ATol   *uint64 `json:"atol"`
	RTol   *uint64 `json:"rtol"`
	Bound  *pBound `json:"bound"`
}

type pBoundPrecision struct {
	Name       string `json:"name"`
	Input      string `json:"input"`
	Operand    string `json:"operand"`
	Compute    string `json:"compute"`
	Accumulate string `json:"accumulate"`
	Output     string `json:"output"`
	MathUnits  uint64 `json:"math_units"`
	FTZ        bool   `json:"ftz"`
}

type pBound struct {
	Source       string          `json:"source"`
	Algorithm    string          `json:"algorithm"`
	Precision    pBoundPrecision `json:"precision"`
	RefSHA256    string          `json:"ref_sha256"`
	ErrSHA256    string          `json:"err_sha256"`
	Certified    int64           `json:"certified"`
	Uncertified  int64           `json:"uncertified"`
	Looseness    uint64          `json:"looseness"`
	MaxLooseness uint64          `json:"max_looseness"`
}

func projectBound(b *receipt.BoundRef) *pBound {
	if b == nil {
		return nil
	}
	pr := b.Precision
	return &pBound{
		Source: b.Source, Algorithm: b.Algorithm,
		Precision: pBoundPrecision{
			Name: pr.Name, Input: pr.Input, Operand: pr.Operand, Compute: pr.Compute,
			Accumulate: pr.Accumulate, Output: pr.Output, MathUnits: bits(pr.MathUnits), FTZ: pr.FTZ,
		},
		RefSHA256: b.RefSHA256, ErrSHA256: b.ErrSHA256,
		Certified: b.Certified, Uncertified: b.Uncertified,
		Looseness: bits(b.Looseness), MaxLooseness: bits(b.MaxLooseness),
	}
}

type pCorrectness struct {
	Workload   string     `json:"workload"`
	Reference  string     `json:"reference"`
	Generator  string     `json:"generator"`
	N          int64      `json:"n"`
	DType      string     `json:"dtype"`
	Dims       []int64    `json:"dims"`
	Tolerance  pTolerance `json:"tolerance"`
	MaxAbsDiff uint64     `json:"max_abs_diff"`
	MaxULP     uint64     `json:"max_ulp"`
	Mismatches int64      `json:"mismatches"`
	Verdict    string     `json:"verdict"`
	Detail     string     `json:"detail"`
}

type pTiming struct {
	N                  int64  `json:"n"`
	Warmup             int    `json:"warmup"`
	Rounds             int    `json:"rounds"`
	OrderRandomization string `json:"order_randomization"`
	BootstrapResamples int    `json:"bootstrap_resamples"`
	BaselineMedianUs   uint64 `json:"baseline_median_us"`
	CandidateMedianUs  uint64 `json:"candidate_median_us"`
	MedianSpeedup      uint64 `json:"median_speedup"`
	CI0                uint64 `json:"ci0"`
	CI1                uint64 `json:"ci1"`
	Threshold          uint64 `json:"threshold"`
	DeviceName         string `json:"device_name"`
	DriverVersion      string `json:"driver_version"`
	L2                 string `json:"l2"`
	L2Bytes            int64  `json:"l2_bytes"`
	L2ScrubBytes       int64  `json:"l2_scrub_bytes"`
	PersistenceReset   bool   `json:"persistence_reset"`
	PostParity         *pPost `json:"post_parity"`
	Verdict            string `json:"verdict"`
	Detail             string `json:"detail"`
}

type pPost struct {
	Checked int `json:"checked"`
	Passed  int `json:"passed"`
}

func projectPost(p *receipt.PostParity) *pPost {
	if p == nil {
		return nil
	}
	return &pPost{Checked: p.Checked, Passed: p.Passed}
}

type pEndToEnd struct {
	Workload         string `json:"workload"`
	BaselineGoodput  uint64 `json:"baseline_goodput"`
	CandidateGoodput uint64 `json:"candidate_goodput"`
	Verdict          string `json:"verdict"`
	Detail           string `json:"detail"`
}

type pTMA struct {
	ParamOrdinal int   `json:"param_ordinal"`
	Rank         int   `json:"rank"`
	BoxDims      []int `json:"box_dims"`
	ElemBytes    int   `json:"elem_bytes"`
}

type pFacts struct {
	Registers         int    `json:"registers"`
	ParamBytes        int    `json:"param_bytes"`
	ParamCount        int    `json:"param_count"`
	SharedBytes       int    `json:"shared_bytes"`
	ReqNTID           []int  `json:"req_ntid"`
	RequiredAlign     []int  `json:"required_align"`
	EncodingsVerified bool   `json:"encodings_verified"`
	ContractComplete  bool   `json:"contract_complete"`
	LaunchOK          bool   `json:"launch_ok"`
	MisalignedControl string `json:"misaligned_control"`
	TMA               []pTMA `json:"tma"`
}

type pNVIDIA struct {
	SMTarget          string `json:"sm_target"`
	CUDADriverVersion string `json:"cuda_driver_version"`
	ToolkitVersion    string `json:"toolkit_version"`
	Baseline          pFacts `json:"baseline"`
	Candidate         pFacts `json:"candidate"`
}

type pReceipt struct {
	Format      string        `json:"format"`
	CreatedAt   string        `json:"created_at"`
	Verdict     string        `json:"verdict"`
	Scope       string        `json:"scope"`
	Baseline    pArtifact     `json:"baseline"`
	Candidate   pArtifact     `json:"candidate"`
	Checks      []pCheck      `json:"checks"`
	Correctness *pCorrectness `json:"correctness"`
	Timing      *pTiming      `json:"timing"`
	EndToEnd    *pEndToEnd    `json:"end_to_end"`
	NVIDIA      *pNVIDIA      `json:"nvidia"`
}

type pRun struct {
	Kind       string `json:"kind"`
	Verdict    string `json:"verdict"`
	FactsAgree bool   `json:"facts_agree"`
	Mismatches int64  `json:"mismatches"`
	MaxULP     uint64 `json:"max_ulp"`
	MaxAbsDiff uint64 `json:"max_abs_diff"`
	CI0        uint64 `json:"ci0"`
	L2         string `json:"l2"`
	L2Bytes    int64  `json:"l2_bytes"`
	L2Scrub    int64  `json:"l2_scrub_bytes"`
	Reset      bool   `json:"persistence_reset"`
	PostParity *pPost `json:"post_parity"`
}

type pGate struct {
	Static string `json:"static"`
	Parity string `json:"parity"`
	Timing string `json:"timing"`
}

type pCase struct {
	R           pReceipt `json:"r"`
	BaseDigest  string   `json:"base_digest"`
	CandDigest  string   `json:"cand_digest"`
	CreatedAtOK bool     `json:"created_at_ok"`
	Gate        pGate    `json:"gate"`
	Static      pRun     `json:"static"`
	Parity      pRun     `json:"parity"`
	Timing      pRun     `json:"timing"`
}

func bits(f float64) uint64 { return math.Float64bits(f) }

func bitsPtr(f *float64) *uint64 {
	if f == nil {
		return nil
	}
	b := bits(*f)
	return &b
}

func projectLaunch(lc receipt.LaunchContract) pLaunch {
	p := pLaunch{
		Grid: pGrid{
			Mode:            string(lc.Grid.Mode),
			ElemsPerProgram: lc.Grid.ElemsPerProgram,
			Dims:            lc.Grid.Dims[:],
			TileM:           lc.Grid.TileM,
			TileN:           lc.Grid.TileN,
		},
		Block:       lc.Block[:],
		ParamOffset: lc.ParamOffset,
	}
	if lc.Cluster != nil {
		p.Cluster = lc.Cluster[:]
	}
	for _, a := range lc.Args {
		p.Args = append(p.Args, pArg{Name: a.Name, Kind: string(a.Kind), SizeBytes: a.SizeBytes, AlignBytes: a.AlignBytes})
	}
	for _, a := range lc.Assumes {
		p.Assumes = append(p.Assumes, pAssume{Param: a.Param, MultipleOf: a.MultipleOf})
	}
	return p
}

func projectArtifact(ka receipt.KernelArtifact) pArtifact {
	return pArtifact{SHA256: ka.SHA256, SourceHint: ka.SourceHint, Kernel: ka.Kernel, Launch: projectLaunch(ka.Launch)}
}

func projectFacts(k receipt.NVIDIAKernelFacts) pFacts {
	p := pFacts{
		Registers:         k.Registers,
		ParamBytes:        k.ParamBytes,
		ParamCount:        k.ParamCount,
		SharedBytes:       k.SharedBytes,
		ReqNTID:           k.ReqNTID[:],
		RequiredAlign:     k.RequiredAlign,
		EncodingsVerified: k.EncodingsVerified,
		ContractComplete:  k.ContractComplete,
		LaunchOK:          k.LaunchOK,
		MisalignedControl: k.MisalignedControl,
	}
	for _, d := range k.TMADescriptors {
		p.TMA = append(p.TMA, pTMA{ParamOrdinal: d.ParamOrdinal, Rank: d.Rank, BoxDims: d.BoxDims, ElemBytes: d.ElemBytes})
	}
	return p
}

func projectRun(run tieRun) pRun {
	p := pRun{Kind: run.kind}
	if run.kind != "obs" {
		return p
	}
	p.Verdict = string(run.staticVerdict)
	p.FactsAgree = run.factsAgree && !run.nilFacts
	if run.corr.Verdict != "" {
		p.Verdict = string(run.corr.Verdict)
	}
	p.Mismatches = run.corr.Mismatches
	p.MaxULP = run.corr.MaxULP
	p.MaxAbsDiff = bits(run.corr.MaxAbsDiff)
	p.CI0 = bits(run.ci0)
	p.L2, p.L2Bytes, p.L2Scrub, p.Reset = run.l2, run.l2Bytes, run.scrub, run.persistenceReset
	p.PostParity = projectPost(run.postParity)
	return p
}

// project converts c to the model's input. Only data is copied; every
// predicate the model decides is recomputed in Lean, except the opaque
// inputs: binary digests, gate digests, and created_at parsing.
func project(c *tieCase) pCase {
	r := c.r
	p := pCase{
		R: pReceipt{
			Format:    r.Format,
			CreatedAt: r.CreatedAt,
			Verdict:   string(r.Verdict),
			Scope:     string(r.Scope),
			Baseline:  projectArtifact(r.Baseline),
			Candidate: projectArtifact(r.Candidate),
		},
		BaseDigest: receipt.DigestBytes(c.base),
		CandDigest: receipt.DigestBytes(c.cand),
		Gate:       pGate{Static: receipt.StaticContractGateDigest()},
		Static:     projectRun(c.static),
		Parity:     projectRun(c.parity),
		Timing:     projectRun(c.timing),
	}
	if ts, err := time.Parse(time.RFC3339Nano, r.CreatedAt); err == nil {
		_, off := ts.Zone()
		p.CreatedAtOK = off == 0
	}
	for _, ch := range r.Checks {
		p.R.Checks = append(p.R.Checks, pCheck{
			Name: ch.Name, DefinitionDigest: ch.DefinitionDigest, Tool: ch.Tool,
			ToolSHA256: ch.ToolSHA256, Verdict: string(ch.Verdict), Detail: ch.Detail,
		})
	}
	if cr := r.Correctness; cr != nil {
		p.Gate.Parity = receipt.DeviceParityGateDigest(*cr)
		p.R.Correctness = &pCorrectness{
			Workload: cr.Workload, Reference: cr.Reference, Generator: cr.Input.Generator,
			N: cr.Input.N, DType: cr.Input.DType, Dims: cr.Input.Dims,
			Tolerance: pTolerance{
				Mode: string(cr.Tolerance.Mode), MaxULP: cr.Tolerance.MaxULP,
				ATol: bitsPtr(cr.Tolerance.ATol), RTol: bitsPtr(cr.Tolerance.RTol),
				Bound: projectBound(cr.Tolerance.Bound),
			},
			MaxAbsDiff: bits(cr.MaxAbsDiff), MaxULP: cr.MaxULP, Mismatches: cr.Mismatches,
			Verdict: string(cr.Verdict), Detail: cr.Detail,
		}
	}
	if t := r.Timing; t != nil {
		p.Gate.Timing = receipt.PairedTimingGateDigest(*t)
		p.R.Timing = &pTiming{
			N: t.N, Warmup: t.Warmup, Rounds: t.Rounds, OrderRandomization: t.OrderRandomization,
			BootstrapResamples: t.BootstrapResamples,
			BaselineMedianUs:   bits(t.BaselineMedianUs), CandidateMedianUs: bits(t.CandidateMedianUs),
			MedianSpeedup: bits(t.MedianSpeedup), CI0: bits(t.CI95[0]), CI1: bits(t.CI95[1]),
			Threshold: bits(t.Threshold), DeviceName: t.DeviceName, DriverVersion: t.DriverVersion,
			L2: t.L2, L2Bytes: t.L2Bytes, L2ScrubBytes: t.L2ScrubBytes, PersistenceReset: t.PersistenceReset,
			PostParity: projectPost(t.PostParity),
			Verdict:    string(t.Verdict), Detail: t.Detail,
		}
	}
	if e := r.EndToEnd; e != nil {
		p.R.EndToEnd = &pEndToEnd{
			Workload: e.Workload, BaselineGoodput: bits(e.BaselineGoodput),
			CandidateGoodput: bits(e.CandidateGoodput), Verdict: string(e.Verdict), Detail: e.Detail,
		}
	}
	if nv := r.Extensions.NVIDIA; nv != nil {
		p.R.NVIDIA = &pNVIDIA{
			SMTarget: nv.SMTarget, CUDADriverVersion: nv.CUDADriverVersion, ToolkitVersion: nv.ToolkitVersion,
			Baseline: projectFacts(nv.Baseline), Candidate: projectFacts(nv.Candidate),
		}
	}
	return p
}

// Case generation.

// tieMutations each perturb one part of a case. Many keep the receipt valid;
// most break one rule, often at a boundary.
var tieMutations = []func(*rand.Rand, *tieCase){
	// Top level.
	func(_ *rand.Rand, c *tieCase) { c.r.Format = "kernelreceipt/v1" },
	func(rng *rand.Rand, c *tieCase) {
		c.r.CreatedAt = pick(rng, "2026-11-18T22:00:00+01:00", "yesterday", "2026-11-18T22:00:00.123456789Z", "2026-11-18T22:00:00+00:00", "")
	},
	func(rng *rand.Rand, c *tieCase) { c.r.Verdict = receipt.Verdict(pick(rng, "FAIL", "pass", "", "PASS")) },
	func(rng *rand.Rand, c *tieCase) { c.r.Scope = receipt.Scope(pick(rng, "end_to_end", "", "kernel")) },
	func(rng *rand.Rand, c *tieCase) {
		c.r.EndToEnd = &receipt.EndToEnd{
			Workload: pick(rng, "serve", " ", ""), BaselineGoodput: pickF(rng, 10, -1, math.NaN(), 0),
			CandidateGoodput: pickF(rng, 11, math.Inf(1), 0), Verdict: receipt.Verdict(pick(rng, "PASS", "FAIL", "maybe")),
			Detail: pick(rng, "", "/home/x"),
		}
	},
	// Binaries and artifacts.
	func(_ *rand.Rand, c *tieCase) { c.base, c.cand = c.cand, c.base },
	func(_ *rand.Rand, c *tieCase) { c.cand = append(slices.Clone(c.cand), 0) },
	func(rng *rand.Rand, c *tieCase) {
		a := pickArt(rng, c)
		a.SHA256 = pick(rng, strings.ToUpper(a.SHA256), "sha256:00", receipt.DigestBytes([]byte("other")), "md5:"+strings.Repeat("0", 64))
	},
	func(rng *rand.Rand, c *tieCase) {
		pickArt(rng, c).SourceHint = pick(rng, "a/b.cubin", `a\b`, "..", ".", "x..y", "", "ok.cubin")
	},
	func(rng *rand.Rand, c *tieCase) {
		pickArt(rng, c).Kernel = pick(rng, "", " ", "\u2003", "\u00a0", "add kernel", "add\tk", "k\u200b", "\u3000\u0085")
	},
	func(rng *rand.Rand, c *tieCase) {
		g := &pickArt(rng, c).Launch.Grid
		switch rng.IntN(6) {
		case 0:
			g.ElemsPerProgram = pick(rng, 0, -1, 1)
		case 1:
			g.Dims = [3]uint32{uint32(rng.IntN(2)), 1, 1}
		case 2:
			*g = receipt.FixedGrid(uint32(rng.IntN(2)), 1, uint32(rng.IntN(3)))
		case 3:
			*g = receipt.Tile2DGrid(pick(rng, 0, 64, -1), 64)
		case 4:
			g.Mode = receipt.GridMode(pick(rng, "ceil_div_2d", ""))
		case 5:
			g.TileM = 1
		}
	},
	func(rng *rand.Rand, c *tieCase) {
		lc := &pickArt(rng, c).Launch
		switch rng.IntN(4) {
		case 0:
			lc.Block[rng.IntN(3)] = 0
		case 1:
			cl := [3]uint32{uint32(rng.IntN(2)), 1, 1}
			lc.Cluster = &cl
		case 2:
			lc.ParamOffset = pick(rng, -1, 4, 0)
		case 3:
			lc.Args = nil
		}
	},
	func(rng *rand.Rand, c *tieCase) {
		lc := &pickArt(rng, c).Launch
		if len(lc.Args) == 0 {
			return
		}
		lc.Args = slices.Clone(lc.Args)
		a := &lc.Args[rng.IntN(len(lc.Args))]
		switch rng.IntN(4) {
		case 0:
			a.Kind = receipt.ArgKind(pick(rng, "pointer", "", "tensor_map"))
		case 1:
			a.SizeBytes = pick(rng, -1, 0)
		case 2:
			a.AlignBytes = pick(rng, 3, -2, 0, 1, 64, 6)
		case 3:
			a.Name = pick(rng, "/Users/me/x", "C:\\Users\\x", "ok")
		}
	},
	// Shape assumptions.
	func(rng *rand.Rand, c *tieCase) {
		lc := &pickArt(rng, c).Launch
		lc.Assumes = append(slices.Clone(lc.Assumes), receipt.ShapeAssumption{
			Param:      pick(rng, "n", "n", "n", "m", ""),
			MultipleOf: pick[int64](rng, 16, 4, 3, 7, 1<<26, 0, -16),
		})
	},
	func(rng *rand.Rand, c *tieCase) {
		if t := c.r.Timing; t != nil {
			t.N = pick[int64](rng, 1<<26+4, 1<<26+8, 48)
		}
		if cr := c.r.Correctness; cr != nil && rng.IntN(2) == 0 {
			cr.Input.N = pick[int64](rng, 1<<26+4, 30)
		}
	},
	// Checks.
	func(rng *rand.Rand, c *tieCase) {
		if len(c.r.Checks) > 0 {
			i := rng.IntN(len(c.r.Checks))
			c.r.Checks = slices.Delete(slices.Clone(c.r.Checks), i, i+1)
		}
	},
	func(rng *rand.Rand, c *tieCase) {
		if len(c.r.Checks) > 0 {
			c.r.Checks = append(slices.Clone(c.r.Checks), c.r.Checks[rng.IntN(len(c.r.Checks))])
		}
	},
	func(rng *rand.Rand, c *tieCase) {
		c.r.Checks = slices.Clone(c.r.Checks)
		rng.Shuffle(len(c.r.Checks), func(i, j int) { c.r.Checks[i], c.r.Checks[j] = c.r.Checks[j], c.r.Checks[i] })
	},
	func(rng *rand.Rand, c *tieCase) {
		if len(c.r.Checks) == 0 {
			return
		}
		c.r.Checks = slices.Clone(c.r.Checks)
		ch := &c.r.Checks[rng.IntN(len(c.r.Checks))]
		switch rng.IntN(7) {
		case 0:
			ch.Name = pick(rng, "custom-gate", "", " ", receipt.CheckPairedTiming, receipt.CheckDeviceParity)
		case 1:
			ch.DefinitionDigest = pick(rng, receipt.DigestBytes([]byte("x")), "sha256:zz")
		case 2:
			ch.Tool = pick(rng, "bin/cudabin", " ", "", "cudabin")
		case 3:
			ch.ToolSHA256 = "sha256:" + strings.Repeat("A", 64)
		case 4:
			ch.Verdict = receipt.Verdict(pick(rng, "FAIL", "PASS", "SKIP"))
		case 5:
			ch.Detail = pick(rng, "/var/folders/x", "fine")
		case 6:
			ch.Name = receipt.CheckStaticContract
		}
	},
	// Correctness.
	func(_ *rand.Rand, c *tieCase) { c.r.Correctness = nil },
	func(rng *rand.Rand, c *tieCase) {
		cr := c.r.Correctness
		if cr == nil {
			return
		}
		switch rng.IntN(10) {
		case 0:
			cr.Workload = pick(rng, "", "\t")
		case 1:
			cr.Input.N = pick[int64](rng, 0, -5, 1)
		case 2:
			cr.Input.Dims = []int64{4, pick[int64](rng, 0, -1, 2)}
		case 3:
			u := uint64(pick(rng, 0, 2))
			cr.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceMode(pick(rng, "bit_exact", "ulp", "fuzzy")), MaxULP: &u}
		case 4:
			a, r := pickF(rng, 1e-6, math.NaN(), -0.0, -1), pickF(rng, 0, math.Inf(1))
			cr.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &a, RTol: &r}
		case 5:
			cr.MaxAbsDiff = pickF(rng, math.NaN(), math.Copysign(0, -1), 5e-324, -1, math.Inf(1))
		case 6:
			cr.Mismatches = pick[int64](rng, -1, 1, cr.Input.N, cr.Input.N+1)
		case 7:
			cr.MaxULP = uint64(pick(rng, 1, 0))
		case 8:
			cr.Verdict = receipt.Verdict(pick(rng, "FAIL", "PASS", ""))
		case 9:
			cr.Detail = "/home/u"
		}
	},
	// Correctness with a bound tolerance: half honest, half with one rule
	// broken.
	func(rng *rand.Rand, c *tieCase) {
		k := 0
		if rng.IntN(2) == 0 {
			k = 1 + rng.IntN(boundRules)
		}
		boundCase(rng, c, k)
	},
	// Timing.
	func(_ *rand.Rand, c *tieCase) { c.r.Timing = nil },
	func(rng *rand.Rand, c *tieCase) {
		t := c.r.Timing
		if t == nil {
			return
		}
		switch rng.IntN(14) {
		case 0:
			t.N = pick[int64](rng, 0, -1)
		case 1:
			t.Warmup = pick(rng, -1, 0)
		case 2:
			t.Rounds = pick(rng, 9, 10)
		case 3:
			t.BootstrapResamples = pick(rng, 99, 100)
		case 4:
			t.OrderRandomization = pick(rng, "", " \u2028")
		case 5:
			*pickFloat(rng, t) = pickF(rng, math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1), -1, 5e-324)
		case 6:
			t.CI95[0] = math.Nextafter(t.MedianSpeedup, 2)
		case 7:
			t.CI95[1] = math.Nextafter(t.MedianSpeedup, 0)
		case 8:
			t.CI95 = [2]float64{t.MedianSpeedup, t.MedianSpeedup}
		case 9:
			t.Threshold = pick(rng, t.CI95[0], math.Nextafter(t.CI95[0], 2), 0)
		case 10:
			t.Verdict = receipt.Verdict(pick(rng, "FAIL", "PASS", ""))
		case 11:
			t.DeviceName = pick(rng, "", "\u3000", "/Volumes/gpu")
		case 12:
			t.DriverVersion = pick(rng, " ", "C:\\Users\\d")
		case 13:
			t.Detail = "/Users/x"
		}
	},
	// L2 mode and its evidence.
	func(rng *rand.Rand, c *tieCase) {
		t := c.r.Timing
		if t == nil {
			return
		}
		switch rng.IntN(5) {
		case 0:
			t.L2 = pick(rng, "", receipt.L2Warm, receipt.L2Flushed, "cold", " ")
		case 1:
			t.L2Bytes = pick[int64](rng, 0, -1, tieL2Bytes, tieL2Bytes+1)
		case 2:
			t.L2ScrubBytes = pick[int64](rng, 0, 2*tieL2Bytes-1, 2*tieL2Bytes, 1)
		case 3:
			t.PersistenceReset = !t.PersistenceReset
		case 4:
			// Claim flushed without any evidence.
			t.L2, t.L2Bytes, t.L2ScrubBytes, t.PersistenceReset = receipt.L2Flushed, 0, 0, false
		}
	},
	// Post-timing parity.
	func(rng *rand.Rand, c *tieCase) {
		t := c.r.Timing
		if t == nil {
			return
		}
		switch rng.IntN(5) {
		case 0:
			t.PostParity = nil
		case 1:
			t.PostParity = &receipt.PostParity{}
		case 2:
			t.PostParity = &receipt.PostParity{Checked: 25, Passed: 24}
		case 3:
			t.PostParity = &receipt.PostParity{Checked: t.Rounds + pick(rng, 0, 1), Passed: t.Rounds + pick(rng, 0, 1)}
		case 4:
			t.PostParity = &receipt.PostParity{Checked: 1, Passed: pick(rng, 1, 2)}
		}
	},
	// Consistent forgery: different numbers, same verdict, same gate digest.
	func(rng *rand.Rand, c *tieCase) {
		if t := c.r.Timing; t != nil {
			t.MedianSpeedup, t.CI95 = 1.30, [2]float64{1.28, 1.32}
			t.CandidateMedianUs = t.BaselineMedianUs / 1.30
			t.BaselineMedianUs *= pickF(rng, 1, 1.5)
		}
	},
	// Vendor extension.
	func(_ *rand.Rand, c *tieCase) { c.r.Extensions.NVIDIA = nil },
	func(rng *rand.Rand, c *tieCase) {
		nv := c.r.Extensions.NVIDIA
		if nv == nil {
			return
		}
		k := &nv.Baseline
		if rng.IntN(2) == 0 {
			k = &nv.Candidate
		}
		switch rng.IntN(9) {
		case 0:
			nv.SMTarget = pick(rng, "", " ")
		case 1:
			nv.ToolkitVersion = "/home/cuda"
		case 2:
			k.Registers = -1
		case 3:
			k.ReqNTID[rng.IntN(3)] = -1
		case 4:
			k.RequiredAlign = []int{pick(rng, 3, 0, -4, 8)}
		case 5:
			k.MisalignedControl = "/Users/x"
		case 6:
			k.TMADescriptors = []receipt.TMADescriptor{{ParamOrdinal: pick(rng, 0, -1), Rank: pick(rng, 0, 2), BoxDims: []int{pick(rng, 0, 64)}, ElemBytes: pick(rng, 2, -1)}}
		case 7:
			k.LaunchOK = false
		case 8:
			k.ContractComplete = false
		}
	},
}

func pick[T any](rng *rand.Rand, xs ...T) T { return xs[rng.IntN(len(xs))] }

func pickF(rng *rand.Rand, xs ...float64) float64 { return pick(rng, xs...) }

func pickArt(rng *rand.Rand, c *tieCase) *receipt.KernelArtifact {
	if rng.IntN(2) == 0 {
		return &c.r.Baseline
	}
	return &c.r.Candidate
}

// tieL2Bytes is the L2 size the tie's flushed receipts record (the GB10's).
const tieL2Bytes = 24 << 20

// flushTiming makes t an honest flushed-L2 timing section.
func flushTiming(t *receipt.Timing) {
	t.L2, t.L2Bytes, t.L2ScrubBytes, t.PersistenceReset = receipt.L2Flushed, tieL2Bytes, 4*tieL2Bytes, true
}

func pickFloat(rng *rand.Rand, t *receipt.Timing) *float64 {
	return pick(rng, &t.BaselineMedianUs, &t.CandidateMedianUs, &t.MedianSpeedup, &t.CI95[0], &t.CI95[1], &t.Threshold)
}

// cloneReceipt deep-copies r through JSON, which loses nothing Verify reads
// for the finite values sampleValidReceipt starts from.
func cloneReceipt(r *receipt.Receipt) *receipt.Receipt {
	b, err := json.Marshal(r)
	if err != nil {
		panic(err)
	}
	var out receipt.Receipt
	if err := json.Unmarshal(b, &out); err != nil {
		panic(err)
	}
	return &out
}

// genCase builds one case: the sample receipt, flipped to a FAIL receipt
// sometimes, up to three mutations, and a random runner.
func genCase(rng *rand.Rand, sample *receipt.Receipt, base, cand []byte) *tieCase {
	c := &tieCase{r: cloneReceipt(sample), base: base, cand: cand}
	if rng.IntN(5) == 0 {
		// An honest FAIL receipt: timing misses the threshold.
		c.r.Verdict = receipt.Fail
		c.r.Timing.CI95 = [2]float64{1.001, 1.009}
		c.r.Timing.MedianSpeedup = 1.005
		c.r.Timing.Verdict = receipt.Fail
		c.r.Checks[2].Verdict = receipt.Fail
		c.r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*c.r.Timing)
	}
	if rng.IntN(3) == 0 {
		// An honest flushed-L2 receipt.
		flushTiming(c.r.Timing)
		c.r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*c.r.Timing)
	}
	for range rng.IntN(4) {
		pick(rng, tieMutations...)(rng, c)
	}
	// Keep gate digests honest half the time, so the cases reach step 4.
	if rng.IntN(2) == 0 {
		for i := range c.r.Checks {
			if d, ok := receipt.ExpectedCheckDigest(c.r, c.r.Checks[i].Name); ok {
				c.r.Checks[i].DefinitionDigest = d
			}
		}
	}

	staticOnly := rng.IntN(2) == 0
	c.static = tieRun{kind: "obs", staticVerdict: receipt.Pass, factsAgree: true}
	if rng.IntN(8) == 0 {
		c.static.staticVerdict = receipt.Fail
	}
	if rng.IntN(8) == 0 {
		c.static.factsAgree = false
		c.static.nilFacts = rng.IntN(2) == 0
	}
	corr := receipt.Correctness{Verdict: receipt.Pass}
	if cr := c.r.Correctness; cr != nil {
		corr = receipt.Correctness{Verdict: cr.Verdict, Mismatches: cr.Mismatches, MaxULP: cr.MaxULP, MaxAbsDiff: cr.MaxAbsDiff}
	}
	if rng.IntN(6) == 0 {
		corr.Mismatches++
	}
	if rng.IntN(10) == 0 {
		corr.MaxAbsDiff = pickF(rng, math.NaN(), 1e-9, math.Copysign(0, -1))
	}
	c.parity = tieRun{kind: "obs", corr: corr}
	ci0 := 1.03
	if c.r.Timing != nil && c.r.Timing.Verdict != receipt.Pass {
		ci0 = 1.0
	}
	if rng.IntN(5) == 0 {
		ci0 = pickF(rng, 0.9, math.NaN(), math.Inf(1), 1.02, math.Nextafter(1.02, 0))
	}
	// The timer re-times in the recorded mode with honest evidence, unless
	// perturbed: the wrong mode, too small a scrub, or no persistence reset.
	c.timing = tieRun{kind: "obs", ci0: ci0, persistenceReset: true,
		postParity: &receipt.PostParity{Checked: 25, Passed: 25}}
	if c.r.Timing != nil && c.r.Timing.L2Mode() == receipt.L2Flushed {
		c.timing.l2, c.timing.l2Bytes, c.timing.scrub = receipt.L2Flushed, tieL2Bytes, 4*tieL2Bytes
	}
	switch rng.IntN(12) {
	case 0:
		// Another mode, with that mode's own evidence.
		c.timing.l2, c.timing.l2Bytes, c.timing.scrub = pick(rng, "", receipt.L2Warm, "cold"), 0, 0
		if rng.IntN(2) == 0 {
			c.timing.l2, c.timing.l2Bytes, c.timing.scrub = receipt.L2Flushed, tieL2Bytes, 4*tieL2Bytes
		}
	case 1:
		c.timing.scrub = pick[int64](rng, 0, 2*tieL2Bytes-1, 2*tieL2Bytes)
	case 2:
		c.timing.l2Bytes = pick[int64](rng, 0, -1)
	case 3:
		c.timing.persistenceReset = false
	case 4:
		c.timing.postParity = pick(rng, nil, &receipt.PostParity{}, &receipt.PostParity{Checked: 25, Passed: 24},
			&receipt.PostParity{Checked: 1, Passed: 1})
	}
	if staticOnly {
		c.parity.kind, c.timing.kind = "skip", "skip"
	}
	for _, run := range []*tieRun{&c.static, &c.parity, &c.timing} {
		if rng.IntN(25) == 0 {
			run.kind = pick(rng, "err", "skip")
			run.nilObs = rng.IntN(2) == 0
		}
	}
	return c
}

// boundCase makes c's correctness a bound tolerance: honest for k == 0,
// otherwise with rule k broken. It keeps the verdicts and the device-parity
// gate digest in step, so the broken rule is not masked by another.
func boundCase(rng *rand.Rand, c *tieCase, k int) {
	cr := c.r.Correctness
	if cr == nil {
		return
	}
	b := &receipt.BoundRef{
		Source: "errbound", Algorithm: "errbound/v1",
		Precision: receipt.BoundPrecision{Name: "f32", Input: "f32", Operand: "f32", Compute: "f32",
			Accumulate: "f32", Output: "f32", MathUnits: 8},
		RefSHA256: receipt.DigestBytes([]byte("ref")), ErrSHA256: receipt.DigestBytes([]byte("err")),
		Certified: cr.Input.N, Looseness: 0.003, MaxLooseness: 0.25,
	}
	cr.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceBound, Bound: b}
	cr.MaxULP = 0
	switch k {
	case 0: // honest
	case 1:
		cr.Tolerance.Bound = nil
	case 2:
		u := uint64(pick(rng, 0, 1))
		cr.Tolerance.MaxULP = &u
	case 3:
		a := pickF(rng, 0, 1e-6)
		cr.Tolerance.ATol = &a
	case 4:
		b.ErrSHA256 = pick(rng, "sha256:zz", "", b.RefSHA256[:70])
	case 5:
		b.Source = pick(rng, "", " ", "\t")
	case 6:
		b.Algorithm = pick(rng, "", "\n")
	case 7:
		b.Precision.Compute = pick(rng, "fp32", "e4m3", "F32", "tf32", "bf16", "bool")
	case 8:
		b.Precision.MathUnits = pickF(rng, 0, -1, math.NaN(), math.Inf(1), 5e-324)
	case 9: // counts that do not add up to n
		b.Certified, b.Uncertified = pick(rng, [2]int64{cr.Input.N - 1, 0}, [2]int64{cr.Input.N, 1})[0], 0
		if b.Certified == cr.Input.N {
			b.Uncertified = 1
		}
	case 10:
		b.MaxLooseness = pickF(rng, 0, 1, 1.5, math.NaN(), math.Nextafter(1, 2))
	case 11:
		b.Looseness = pickF(rng, -1, 0.25, 0.26, math.NaN(), math.Copysign(0, -1))
	case 12:
		b.Certified, b.Uncertified = cr.Input.N-1, 1
		cr.Mismatches = b.Certified + 1
	case 13:
		a, r := 1e-6, 0.0
		cr.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &a, RTol: &r, Bound: b}
	case 14:
		cr.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceBitExact, Bound: b}
	case 15:
		cr.Mismatches = pick[int64](rng, 0, 1)
	case 16:
		b.Certified, b.Uncertified = 0, cr.Input.N
	case 17:
		b.Certified, b.Uncertified = cr.Input.N+2, -2
	}
	cr.Verdict = receipt.Pass
	if cr.Mismatches > 0 && rng.IntN(4) != 0 {
		cr.Verdict = receipt.Fail
	}
	// Keep the device-parity check and the top-level verdict in step,
	// so a bound rule is not masked by a cross-section one.
	c.r.Checks = slices.Clone(c.r.Checks)
	for i := range c.r.Checks {
		if c.r.Checks[i].Name == receipt.CheckDeviceParity {
			c.r.Checks[i].Verdict = cr.Verdict
		}
	}
	if cr.Verdict == receipt.Fail {
		c.r.Verdict = receipt.Fail
	}
	if d, ok := receipt.ExpectedCheckDigest(c.r, receipt.CheckDeviceParity); ok {
		for i := range c.r.Checks {
			if c.r.Checks[i].Name == receipt.CheckDeviceParity {
				c.r.Checks[i].DefinitionDigest = d
			}
		}
	}
}

func genCases(seed uint64, n int) []*tieCase {
	sample, base, cand := sampleValidReceipt()
	rng := rand.New(rand.NewPCG(seed, 0x7265636569707473))
	cases := make([]*tieCase, n)
	fixed := min(n, 2*(boundRules+1))
	for i := range n - fixed {
		cases[i] = genCase(rng, sample, base, cand)
	}
	// End with bound receipts and nothing else, twice honest and twice
	// per broken rule, so each bound rule's acceptance and rejection is in
	// the corpus by construction, not masked by another mutation.
	for i := range fixed {
		cases[n-fixed+i] = genBoundCase(rng, sample, base, cand, i%(boundRules+1))
	}
	return cases
}

// boundRules is the number of rules boundCase can break.
const boundRules = 17

// genBoundCase is a receipt whose only change is a bound tolerance made by
// boundCase(k), checked by runners that observe it exactly.
func genBoundCase(rng *rand.Rand, sample *receipt.Receipt, base, cand []byte, k int) *tieCase {
	c := &tieCase{r: cloneReceipt(sample), base: base, cand: cand}
	boundCase(rng, c, k)
	cr := c.r.Correctness
	c.static = tieRun{kind: "obs", staticVerdict: receipt.Pass, factsAgree: true}
	c.parity = tieRun{kind: "obs", corr: receipt.Correctness{Verdict: cr.Verdict, Mismatches: cr.Mismatches, MaxULP: cr.MaxULP, MaxAbsDiff: cr.MaxAbsDiff}}
	c.timing = tieRun{kind: "obs", ci0: 1.03}
	return c
}

func encodeCases(t *testing.T, cases []*tieCase) []byte {
	t.Helper()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	for _, c := range cases {
		if err := enc.Encode(project(c)); err != nil {
			t.Fatal(err)
		}
	}
	return buf.Bytes()
}

func compareDecisions(t *testing.T, cases []*tieCase, lean []string, src string) {
	t.Helper()
	if len(lean) != len(cases) {
		t.Fatalf("%s: %d decisions for %d cases", src, len(lean), len(cases))
	}
	bad := 0
	for i, c := range cases {
		if got := goDecision(c); got != lean[i] {
			bad++
			if bad <= 5 {
				t.Errorf("case %d: Verify and the Lean model disagree\ngo:   %q\nlean: %q", i, got, lean[i])
			}
		}
	}
	if bad > 0 {
		t.Fatalf("%s: %d of %d cases disagree", src, bad, len(cases))
	}
}

func readLines(t *testing.T, data []byte) []string {
	t.Helper()
	var lines []string
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return lines
}

func TestLeanGolden(t *testing.T) {
	cases := genCases(leanCorpusSeed, leanCorpusCases)
	data := encodeCases(t, cases)
	sum := receipt.DigestBytes(data) + "\n"
	sumFile := filepath.Join("lean", "testdata", "cases.sha256")
	if *writeLeanCorpus != "" {
		if err := os.WriteFile(*writeLeanCorpus, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(sumFile, []byte(sum), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s; regenerate cases.golden with lake exe receiptmodel", *writeLeanCorpus)
		return
	}
	want, err := os.ReadFile(sumFile)
	if err != nil {
		t.Fatal(err)
	}
	if sum != string(want) {
		t.Fatalf("generated corpus hashes to %s, %s says %s; regenerate the corpus and golden", strings.TrimSpace(sum), sumFile, strings.TrimSpace(string(want)))
	}
	golden, err := os.ReadFile(filepath.Join("lean", "testdata", "cases.golden"))
	if err != nil {
		t.Fatal(err)
	}
	compareDecisions(t, cases, readLines(t, golden), "cases.golden")
}

func TestLeanLive(t *testing.T) {
	if os.Getenv("RECEIPT_LEAN_LIVE") != "1" {
		t.Skip("set RECEIPT_LEAN_LIVE=1 to build and run the Lean model")
	}
	bin := os.Getenv("RECEIPT_LEAN_MODEL")
	if bin == "" {
		// Build the model first: a failed build would leave a stale binary
		// in place, and a broken proof means a broken model.
		lake, err := exec.LookPath("lake")
		if err != nil {
			t.Fatal("RECEIPT_LEAN_LIVE=1 but lake is not on PATH; set RECEIPT_LEAN_MODEL to a built receiptmodel")
		}
		cmd := exec.Command(lake, "build", "receiptmodel")
		cmd.Dir = "lean"
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("lake build receiptmodel: %v\n%s", err, out)
		}
		bin = filepath.Join("lean", ".lake", "build", "bin", "receiptmodel")
	}
	n := leanLiveCases
	seed := uint64(time.Now().UnixNano())
	t.Logf("seed %d", seed)
	cases := genCases(seed, n)
	cmd := exec.Command(bin)
	cmd.Stdin = bytes.NewReader(encodeCases(t, cases))
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("%s: %v\n%s", bin, err, stderr.String())
	}
	compareDecisions(t, cases, readLines(t, out), "receiptmodel")
}

// FuzzVerify checks that Verify returns, without panicking, on any receipt
// Parse accepts, with every runner behaviour the model covers. The Lean model
// is total by construction; this is the Go side of that claim.
func FuzzVerify(f *testing.F) {
	sample, base, cand := sampleValidReceipt()
	rng := rand.New(rand.NewPCG(2, 2))
	for range 20 {
		c := genCase(rng, sample, base, cand)
		if b, err := json.Marshal(c.r); err == nil {
			f.Add(b, uint8(rng.IntN(256)))
		}
	}
	f.Fuzz(func(t *testing.T, data []byte, mode uint8) {
		r, err := receipt.Parse(data)
		if err != nil {
			return
		}
		kinds := []string{"obs", "skip", "err"}
		c := &tieCase{r: r, base: base, cand: cand,
			static: tieRun{kind: kinds[mode%3], staticVerdict: receipt.Pass, factsAgree: mode&8 != 0},
			parity: tieRun{kind: kinds[mode/3%3]},
			timing: tieRun{kind: kinds[mode/9%3], ci0: 1.03, persistenceReset: true,
				postParity: &receipt.PostParity{Checked: 25, Passed: 25}},
		}
		goDecision(c)
	})
}
