package egservecmd

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"golang.org/x/tools/txtar"
)

//go:generate go run gen_multiarch.go -ssh gpu-host

// multiarchTxtar is the record gen_multiarch.go wrote: for each target,
// ptxas -v output and the leading PTX and SASS instructions of each entry
// function of kernelstream's simple trajectory, or the compiler's error.
//
//go:embed testdata/multiarch.txtar
var multiarchTxtar []byte

// multiarchTargets are the report's targets, in report order.
var multiarchTargets = []string{"sm_90a", "sm_100a", "sm_121a", "sm_130a"}

// ArchTargetCodegen is one target's compilation of a simple-trajectory
// candidate, as recorded in testdata/multiarch.txtar.
//
// When the target was not compiled, Unavailable says why and the listing
// fields are empty.
type ArchTargetCodegen struct {
	Arch               string              `json:"arch"`
	Toolkit            string              `json:"toolkit,omitempty"`
	Unavailable        string              `json:"unavailable,omitempty"`
	RegistersPerThread int                 `json:"registers_per_thread,omitempty"`
	SpillBytes         int                 `json:"spill_bytes"`
	CUDALines          []string            `json:"cuda_lines"`
	PTXSnippet         string              `json:"ptx_snippet"`
	SASSInsts          []AnnotatedSASSInst `json:"sass_insts"` // control fields decoded where cudasass can
}

// MultiArchComparisonReport compares one candidate's compilation across
// sm_90a, sm_100a, sm_121a and sm_130a. Every target compiles the same
// CUDA source.
type MultiArchComparisonReport struct {
	SourceIteration int                 `json:"source_iteration"`
	SourcePhase     string              `json:"source_phase"`
	KernelName      string              `json:"kernel_name"`
	SourceSHA256    string              `json:"source_sha256"` // of the translation unit compiled
	Commands        string              `json:"commands"`
	Targets         []ArchTargetCodegen `json:"targets"`
}

// multiarchRecord is testdata/multiarch.txtar, parsed.
type multiarchRecord struct {
	toolkit   string
	sourceSum string
	commands  string
	files     map[string]string
	ptxas     map[string]*ptx.Report
}

var loadMultiarch = sync.OnceValues(func() (*multiarchRecord, error) {
	ar := txtar.Parse(multiarchTxtar)
	rec := &multiarchRecord{files: make(map[string]string), ptxas: make(map[string]*ptx.Report)}
	comment := string(ar.Comment)
	for line := range strings.Lines(comment) {
		if v, ok := strings.CutPrefix(line, "toolkit: "); ok {
			rec.toolkit = strings.TrimSpace(v)
		}
		if v, ok := strings.CutPrefix(line, "source: "); ok {
			f := strings.Fields(v)
			rec.sourceSum = f[len(f)-1]
		}
	}
	if _, cmds, ok := strings.Cut(comment, "commands:\n"); ok {
		rec.commands = strings.TrimSpace(cmds)
	}
	for _, f := range ar.Files {
		rec.files[f.Name] = string(f.Data)
		if arch, ok := strings.CutSuffix(f.Name, "/ptxas"); ok {
			r, err := ptx.ParsePTXASInfo(bytes.NewReader(f.Data))
			if err != nil {
				return nil, fmt.Errorf("parse %s: %w", f.Name, err)
			}
			rec.ptxas[arch] = r
		}
	}
	if rec.toolkit == "" || rec.sourceSum == "" {
		return nil, fmt.Errorf("multiarch record: missing toolkit or source line")
	}
	return rec, nil
})

// BuildMultiArchComparison reports how the candidate it compiles for each
// target, from the compilation recorded in testdata/multiarch.txtar. A
// candidate whose source differs from the recorded one has no listing.
func BuildMultiArchComparison(it KernelStreamIteration) (*MultiArchComparisonReport, error) {
	rec, err := loadMultiarch()
	if err != nil {
		return nil, err
	}
	kernelName := strings.TrimSpace(it.KernelName)
	if kernelName == "" {
		kernelName = "fused_rmsnorm_swiglu_gemv"
	}
	phase := strings.TrimSpace(it.Phase)
	if phase == "" {
		phase = "cugraphexec_zero_host_promoted"
	}

	recorded := false
	if cands := attn.KernelStreamCandidates(); it.Iteration >= 0 && it.Iteration < len(cands) {
		recorded = slices.Equal(cands[it.Iteration].Lines, it.CUDALines)
	}
	entry := fmt.Sprintf("cand_%02d_fused_rmsnorm_swiglu_gemv", it.Iteration)

	var targets []ArchTargetCodegen
	for _, arch := range multiarchTargets {
		t := ArchTargetCodegen{Arch: arch, CUDALines: slices.Clone(it.CUDALines)}
		switch e, failed := rec.files[arch+"/error"]; {
		case failed:
			t.Unavailable = "no toolkit for this target: " + rec.toolkit + " reports " + strings.TrimSpace(e)
		case !recorded:
			t.Unavailable = "candidate source differs from the recorded compilation"
		default:
			t.Toolkit = rec.toolkit
			if r := rec.ptxas[arch]; r != nil {
				if fn := r.Lookup(entry, arch); fn != nil {
					t.RegistersPerThread = fn.Registers
					t.SpillBytes = fn.SpillStores + fn.SpillLoads
				}
			}
			t.PTXSnippet = strings.TrimSpace(rec.files[arch+"/"+entry+".ptx"])
			t.SASSInsts = withControls(parseRecordedSASS(rec.files[arch+"/"+entry+".sass"]), arch)
			if t.PTXSnippet == "" || len(t.SASSInsts) == 0 {
				t.Unavailable = "no recorded listing for " + entry
			}
		}
		targets = append(targets, t)
	}

	return &MultiArchComparisonReport{
		SourceIteration: it.Iteration,
		SourcePhase:     phase,
		KernelName:      kernelName,
		SourceSHA256:    rec.sourceSum,
		Commands:        rec.commands,
		Targets:         targets,
	}, nil
}

var recordedSASSRe = regexp.MustCompile(`^/\*([0-9a-f]+)\*/\s+(@!?U?P[0-9T]\s+)?(\S+)\s*(.*?)\s*;(?:\s*/\* (0x[0-9a-f]{16}) \*/)?$`)

// parseRecordedSASS parses nvdisasm -c -hex instruction lines, keeping each
// instruction's encoding words for [withControl].
func parseRecordedSASS(text string) []AnnotatedSASSInst {
	var out []AnnotatedSASSInst
	hi := false // whether a following encoding word belongs to out's last instruction
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(line)
		if w, ok := sassHiWord(line); ok {
			if hi {
				out[len(out)-1].enc.Hi = w
			}
			hi = false
			continue
		}
		hi = false
		m := recordedSASSRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		pc, err := strconv.ParseUint(m[1], 16, 64)
		if err != nil {
			continue
		}
		mnemonic := m[3]
		if p := strings.TrimSpace(m[2]); p != "" {
			mnemonic = p + " " + mnemonic
		}
		out = append(out, AnnotatedSASSInst{PC: pc, Mnemonic: mnemonic, Operands: m[4], enc: sass.Encoding{Lo: parseEncodingWord(m[5])}})
		hi = m[5] != ""
	}
	return out
}

// handleKernelsMultiArch serves GET /v1/kernels/multiarch (optional ?iter=23).
func (s *EGServer) handleKernelsMultiArch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	iters, err := s.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if len(iters) == 0 {
		http.Error(w, "no kernel stream iterations available", http.StatusInternalServerError)
		return
	}
	selectedIdx := len(iters) - 1
	if rawIter := strings.TrimSpace(r.URL.Query().Get("iter")); rawIter != "" {
		if idx, err := strconv.Atoi(rawIter); err == nil && idx >= 0 && idx < len(iters) {
			selectedIdx = idx
		}
	}
	report, err := BuildMultiArchComparison(iters[selectedIdx])
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(report)
}
