package cudaprof

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// DispatchVerdictStatus is the tri-state outcome of [VerifyDispatchProof].
type DispatchVerdictStatus string

const (
	// DispatchVerdictPass reports that every required kernel executed with
	// verified identity and no forbidden kernel ran.
	DispatchVerdictPass DispatchVerdictStatus = "PASS"
	// DispatchVerdictFail reports a definite mismatch: a missing kernel,
	// insufficient launch count, wrong CUBIN/module digest, or a forbidden
	// stale/fallback kernel execution.
	DispatchVerdictFail DispatchVerdictStatus = "FAIL"
	// DispatchVerdictUnproven reports that the trace lacked sufficient
	// kernel or CUBIN identity metadata (such as a graph-trace-only capture)
	// to prove the expectation. Callers gating CI should treat UNPROVEN as
	// fail-closed.
	DispatchVerdictUnproven DispatchVerdictStatus = "UNPROVEN"
)

// CubinVerificationStatus classifies CUBIN identity verification for a
// required kernel rule.
const (
	CubinStatusVerified             = "verified"
	CubinStatusMismatch             = "mismatch"
	CubinStatusUnprovenMissingCubin = "unproven_missing_cubin"
	CubinStatusUnprovenGraphTrace   = "unproven_graph_trace_only"
	CubinStatusNotRequired          = "not_required"
)

// DispatchTrace is the normalized trace input to [VerifyDispatchProof].
// It can be populated from a CUPTI capture/journal via [ExtractDispatchTrace]
// or decoded directly from a JSON trace artifact.
type DispatchTrace struct {
	Launches          []DispatchLaunch      `json:"launches,omitempty"`
	Modules           []DispatchModule      `json:"modules,omitempty"`
	GraphReplays      []DispatchGraphReplay `json:"graph_replays,omitempty"`
	GraphTraceOnly    bool                  `json:"graph_trace_only,omitempty"`
	SampledGraphNodes bool                  `json:"sampled_graph_nodes,omitempty"`
}

// DispatchLaunch describes one observed kernel dispatch (or an aggregated
// group of identical dispatches when Count > 1).
type DispatchLaunch struct {
	Name        string `json:"name"`
	Journal     string `json:"journal,omitempty"`
	Stream      uint32 `json:"stream,omitempty"`
	Device      uint32 `json:"device,omitempty"`
	GraphID     uint32 `json:"graph_id,omitempty"`
	GraphNodeID uint64 `json:"graph_node_id,omitempty"`
	ModuleID    uint32 `json:"module_id,omitempty"`
	CubinSHA256 string `json:"cubin_sha256,omitempty"`
	SassSHA256  string `json:"sass_sha256,omitempty"`
	Count       int    `json:"count,omitempty"`
}

// DispatchModule maps a driver module ID to its loaded CUBIN SHA-256 digest.
type DispatchModule struct {
	ID          string `json:"id,omitempty"`
	Journal     string `json:"journal,omitempty"`
	DriverID    uint32 `json:"driver_id,omitempty"`
	Name        string `json:"name,omitempty"`
	CubinSHA256 string `json:"cubin_sha256,omitempty"`
}

// DispatchGraphReplay records a CUDA graph replay envelope observed in the trace.
type DispatchGraphReplay struct {
	GraphID uint32 `json:"graph_id,omitempty"`
	Stream  uint32 `json:"stream,omitempty"`
	Device  uint32 `json:"device,omitempty"`
	Opaque  bool   `json:"opaque,omitempty"`
}

// DispatchExpectation specifies which kernels and CUBIN identities must (or
// must not) have executed on the target stream or graph.
type DispatchExpectation struct {
	TargetStream      *uint32             `json:"target_stream,omitempty"`
	TargetGraphID     *uint32             `json:"target_graph_id,omitempty"`
	RequireCubinProof bool                `json:"require_cubin_proof,omitempty"`
	Required          []KernelExpectation `json:"required,omitempty"`
	Forbidden         []ForbiddenKernel   `json:"forbidden,omitempty"`
}

// KernelExpectation defines one required kernel rule.
type KernelExpectation struct {
	Name    string `json:"name,omitempty"`
	Pattern string `json:"pattern,omitempty"`
	// ExpectedSassSHA256 additionally accepts the SHA-256 of the exact
	// executable .text.<symbol> section bytes in the driver-loaded image.
	ExpectedSassSHA256     []string `json:"expected_sass_sha256,omitempty"`
	ExpectedCubinSHA256    []string `json:"expected_cubin_sha256,omitempty"`
	ExpectedModuleIDs      []uint32 `json:"expected_module_ids,omitempty"`
	MinLaunches            int      `json:"min_launches,omitempty"`
	MinGraphNodeExecutions int      `json:"min_graph_node_executions,omitempty"`
}

// ForbiddenKernel defines a stale or fallback kernel that must not execute.
type ForbiddenKernel struct {
	Name    string `json:"name,omitempty"`
	Pattern string `json:"pattern,omitempty"`
	Reason  string `json:"reason,omitempty"`
}

// DispatchProofVerdict is the structured result of [VerifyDispatchProof].
type DispatchProofVerdict struct {
	Status              DispatchVerdictStatus  `json:"status"`
	Summary             string                 `json:"summary"`
	Reasons             []string               `json:"reasons,omitempty"`
	TotalLaunches       int                    `json:"total_launches"`
	GraphTraceOnly      bool                   `json:"graph_trace_only,omitempty"`
	OpaqueGraphReplays  int                    `json:"opaque_graph_replays,omitempty"`
	RequiredResults     []RequiredKernelResult `json:"required_results,omitempty"`
	MissingRequired     []string               `json:"missing_required,omitempty"`
	UnexpectedForbidden []ForbiddenKernelMatch `json:"unexpected_forbidden,omitempty"`
	ObservedKernels     []ObservedKernel       `json:"observed_kernels,omitempty"`
}

// RequiredKernelResult records the evaluation of one [KernelExpectation].
type RequiredKernelResult struct {
	Name                   string                `json:"name,omitempty"`
	Pattern                string                `json:"pattern,omitempty"`
	Status                 DispatchVerdictStatus `json:"status"`
	CubinStatus            string                `json:"cubin_status"`
	MatchedLaunches        int                   `json:"matched_launches"`
	GraphNodeExecutions    int                   `json:"graph_node_executions"`
	MinLaunches            int                   `json:"min_launches"`
	MinGraphNodeExecutions int                   `json:"min_graph_node_executions,omitempty"`
	ObservedSymbols        []string              `json:"observed_symbols,omitempty"`
	ExpectedCubinSHA256    []string              `json:"expected_cubin_sha256,omitempty"`
	ObservedCubinSHA256    []string              `json:"observed_cubin_sha256,omitempty"`
	ExpectedSassSHA256     []string              `json:"expected_sass_sha256,omitempty"`
	ObservedSassSHA256     []string              `json:"observed_sass_sha256,omitempty"`
	MismatchedCubinSHA256  []string              `json:"mismatched_cubin_sha256,omitempty"`
	ExpectedModuleIDs      []uint32              `json:"expected_module_ids,omitempty"`
	ObservedModuleIDs      []uint32              `json:"observed_module_ids,omitempty"`
	Reason                 string                `json:"reason,omitempty"`
}

// ForbiddenKernelMatch records executions of a forbidden stale/fallback kernel.
type ForbiddenKernelMatch struct {
	Name                string   `json:"name,omitempty"`
	Pattern             string   `json:"pattern,omitempty"`
	Reason              string   `json:"reason,omitempty"`
	MatchedSymbols      []string `json:"matched_symbols"`
	Launches            int      `json:"launches"`
	ObservedCubinSHA256 []string `json:"observed_cubin_sha256,omitempty"`
}

// ObservedKernel summarizes all launches of one kernel symbol in the filtered trace.
type ObservedKernel struct {
	Name                string   `json:"name"`
	Launches            int      `json:"launches"`
	GraphNodeExecutions int      `json:"graph_node_executions,omitempty"`
	Streams             []uint32 `json:"streams,omitempty"`
	GraphIDs            []uint32 `json:"graph_ids,omitempty"`
	ModuleIDs           []uint32 `json:"module_ids,omitempty"`
	CubinSHA256         []string `json:"cubin_sha256,omitempty"`
}

type journalModule struct {
	journal string
	id      uint32
}

// ExtractDispatchTrace builds a [DispatchTrace] from decoded CUPTI timeline
// records and optional capture module metadata.
func ExtractDispatchTrace(records timeline.Records, modules []Module) DispatchTrace {
	return extractDispatchTrace(records, modules, nil)
}

// ExtractCaptureDispatchTrace also hashes the executable sections of retained
// CUBINs whose image digest agrees with the load evidence.
func ExtractCaptureDispatchTrace(records timeline.Records, capture *Capture) DispatchTrace {
	return extractDispatchTrace(records, capture.Modules, capture.Files)
}

func extractDispatchTrace(records timeline.Records, modules []Module, files map[string][]byte) DispatchTrace {
	var trace DispatchTrace

	modDigests := make(map[uint32]string, len(modules))
	sassByImage := make(map[string]map[string]string)
	journalDigests := make(map[journalModule]string, len(records.ModuleImages))
	for _, m := range records.ModuleImages {
		digest := normalizeDigest(m.SHA256)
		if m.ID == 0 || digest == "" {
			continue
		}
		key := journalModule{m.Journal, m.ID}
		if old, ok := journalDigests[key]; ok && old != digest {
			journalDigests[key] = ""
			continue
		}
		journalDigests[key] = digest
		trace.Modules = append(trace.Modules, DispatchModule{Journal: m.Journal, DriverID: m.ID, CubinSHA256: digest})
	}
	for _, m := range modules {
		digest := normalizeDigest(m.ImageSHA256)
		trace.Modules = append(trace.Modules, DispatchModule{
			ID:          m.ID,
			DriverID:    m.DriverID,
			Name:        m.Name,
			CubinSHA256: digest,
		})
		if m.DriverID != 0 && digest != "" {
			if old, ok := modDigests[m.DriverID]; ok && old != digest {
				modDigests[m.DriverID] = ""
			} else {
				modDigests[m.DriverID] = digest
			}
			if blob := files[m.Code.CUBIN]; len(blob) != 0 && sassByImage[digest] == nil {
				sum := sha256.Sum256(blob)
				if hex.EncodeToString(sum[:]) == digest {
					sassByImage[digest] = dispatchSectionDigests(blob)
				}
			}
		}
	}

	resolvedGraphs := make(map[uint32]bool)
	for _, a := range records.Activities {
		if a.Subtype != "" && a.Subtype != "kernel" {
			continue
		}
		if syntheticCLCLaunch(a.Name, a.Module) {
			continue
		}
		digest, resolved := journalDigests[journalModule{a.Journal, a.Module}]
		if !resolved && len(records.Journals) <= 1 {
			digest = modDigests[a.Module]
		}
		if a.GraphID != 0 {
			resolvedGraphs[a.GraphID] = true
		}
		trace.Launches = append(trace.Launches, DispatchLaunch{
			Name:        a.Name,
			Journal:     a.Journal,
			Stream:      a.Stream,
			Device:      a.Device,
			GraphID:     a.GraphID,
			GraphNodeID: a.GraphNodeID,
			ModuleID:    a.Module,
			CubinSHA256: digest,
			SassSHA256:  sassByImage[digest][a.Name],
			Count:       1,
		})
	}

	opaqueCount := 0
	for _, g := range records.Graphs {
		opaque := records.GraphNodes == 0 || g.GraphID == 0 || !resolvedGraphs[g.GraphID]
		if opaque {
			opaqueCount++
		}
		trace.GraphReplays = append(trace.GraphReplays, DispatchGraphReplay{
			GraphID: g.GraphID,
			Stream:  g.Stream,
			Device:  g.Device,
			Opaque:  opaque,
		})
	}
	if opaqueCount > 0 && len(trace.Launches) == 0 {
		trace.GraphTraceOnly = true
	}

	for _, j := range records.Journals {
		if j.GraphNodeSampling != nil && j.GraphNodeSampling.SampleEvery > 1 {
			trace.SampledGraphNodes = true
			break
		}
	}
	return trace
}

func syntheticCLCLaunch(name string, module uint32) bool {
	return name == "<false>" && module == 0
}

func dispatchSectionDigests(blob []byte) map[string]string {
	f, err := elfinspect.OpenCubin(bytes.NewReader(blob))
	if err != nil || f.Machine != elf.EM_CUDA {
		return nil
	}
	digests := make(map[string]string)
	remaining := uint64(len(blob))
	for _, sec := range f.Sections {
		name, ok := strings.CutPrefix(sec.Name, ".text.")
		if !ok || name == "" || sec.Type != elf.SHT_PROGBITS ||
			sec.Flags&elf.SHF_EXECINSTR == 0 || sec.Flags&elf.SHF_COMPRESSED != 0 ||
			sec.Size == 0 || sec.Size > remaining {
			continue
		}
		remaining -= sec.Size
		code, err := sec.Data()
		if err != nil {
			continue
		}
		sum := sha256.Sum256(code)
		if _, exists := digests[name]; exists {
			digests[name] = ""
		} else {
			digests[name] = hex.EncodeToString(sum[:])
		}
	}
	return digests
}

// VerifyDispatchProof checks whether trace proves expectation.
//
// It returns a structured [DispatchProofVerdict] distinguishing PASS, FAIL
// (missing required kernels, insufficient launches, wrong/stale CUBIN digest,
// or forbidden fallback kernels), and UNPROVEN (missing CUBIN identity or
// graph-trace-only capture lacking per-node kernel/CUBIN evidence).
func VerifyDispatchProof(trace DispatchTrace, expectation DispatchExpectation) (DispatchProofVerdict, error) {
	if len(expectation.Required) == 0 && len(expectation.Forbidden) == 0 {
		return DispatchProofVerdict{}, errors.New("dispatch proof: expectation must declare at least one required or forbidden kernel")
	}

	reqMatchers := make([]kernelMatcher, len(expectation.Required))
	for i, req := range expectation.Required {
		m, err := compileKernelMatcher(req.Name, req.Pattern)
		if err != nil {
			return DispatchProofVerdict{}, fmt.Errorf("dispatch proof: required[%d]: %w", i, err)
		}
		reqMatchers[i] = m
	}

	forbMatchers := make([]kernelMatcher, len(expectation.Forbidden))
	for i, forb := range expectation.Forbidden {
		m, err := compileKernelMatcher(forb.Name, forb.Pattern)
		if err != nil {
			return DispatchProofVerdict{}, fmt.Errorf("dispatch proof: forbidden[%d]: %w", i, err)
		}
		forbMatchers[i] = m
	}

	modDigests := make(map[journalModule]string, len(trace.Modules))
	for _, m := range trace.Modules {
		if m.DriverID != 0 {
			if d := normalizeDigest(m.CubinSHA256); d != "" {
				key := journalModule{m.Journal, m.DriverID}
				if old, ok := modDigests[key]; ok && old != d {
					modDigests[key] = ""
				} else {
					modDigests[key] = d
				}
			}
		}
	}

	// Filter launches by target stream / graph and resolve module digests.
	filtered := make([]DispatchLaunch, 0, len(trace.Launches))
	totalLaunches := 0
	for _, l := range trace.Launches {
		if syntheticCLCLaunch(l.Name, l.ModuleID) {
			continue
		}
		if expectation.TargetStream != nil && l.Stream != *expectation.TargetStream {
			continue
		}
		if expectation.TargetGraphID != nil && l.GraphID != *expectation.TargetGraphID {
			continue
		}
		l.CubinSHA256 = normalizeDigest(l.CubinSHA256)
		l.SassSHA256 = normalizeDigest(l.SassSHA256)
		if l.CubinSHA256 == "" && l.ModuleID != 0 {
			l.CubinSHA256 = modDigests[journalModule{l.Journal, l.ModuleID}]
		}
		if l.Count <= 0 {
			l.Count = 1
		}
		totalLaunches += l.Count
		filtered = append(filtered, l)
	}

	opaqueReplays := 0
	for _, g := range trace.GraphReplays {
		if expectation.TargetStream != nil && g.Stream != *expectation.TargetStream {
			continue
		}
		if expectation.TargetGraphID != nil && g.GraphID != *expectation.TargetGraphID {
			continue
		}
		if g.Opaque {
			opaqueReplays++
		}
	}
	graphTraceOnly := trace.GraphTraceOnly || (opaqueReplays > 0 && len(filtered) == 0)

	verdict := DispatchProofVerdict{
		Status:             DispatchVerdictPass,
		TotalLaunches:      totalLaunches,
		GraphTraceOnly:     graphTraceOnly,
		OpaqueGraphReplays: opaqueReplays,
		ObservedKernels:    summarizeObservedKernels(filtered),
	}

	hasFail := false
	hasUnproven := false

	// Evaluate forbidden kernels first: any execution is a definite FAIL.
	for i, forb := range expectation.Forbidden {
		m := forbMatchers[i]
		symSet := make(map[string]struct{})
		digestSet := make(map[string]struct{})
		count := 0
		for _, l := range filtered {
			if !m.match(l.Name) {
				continue
			}
			count += l.Count
			symSet[l.Name] = struct{}{}
			if l.CubinSHA256 != "" {
				digestSet[l.CubinSHA256] = struct{}{}
			}
		}
		if count > 0 {
			hasFail = true
			syms := sortedKeys(symSet)
			digests := sortedKeys(digestSet)
			verdict.UnexpectedForbidden = append(verdict.UnexpectedForbidden, ForbiddenKernelMatch{
				Name:                forb.Name,
				Pattern:             forb.Pattern,
				Reason:              forb.Reason,
				MatchedSymbols:      syms,
				Launches:            count,
				ObservedCubinSHA256: digests,
			})
			reason := fmt.Sprintf("forbidden kernel %s executed %d time(s) (matched %s)",
				m.label(), count, strings.Join(syms, ", "))
			if forb.Reason != "" {
				reason += ": " + forb.Reason
			}
			verdict.Reasons = append(verdict.Reasons, reason)
		}
	}

	// Evaluate required kernels.
	for i, req := range expectation.Required {
		m := reqMatchers[i]
		minLaunches := req.MinLaunches
		if minLaunches <= 0 {
			minLaunches = 1
		}
		expectedDigests := normalizeDigestList(req.ExpectedCubinSHA256)
		expectedDigestSet := make(map[string]struct{}, len(expectedDigests))
		for _, d := range expectedDigests {
			expectedDigestSet[d] = struct{}{}
		}
		expectedSassDigests := normalizeDigestList(req.ExpectedSassSHA256)
		expectedModIDs := append([]uint32(nil), req.ExpectedModuleIDs...)
		slices.Sort(expectedModIDs)
		expectedModIDs = slices.Compact(expectedModIDs)

		requireCubin := len(expectedDigests) > 0 || len(expectedSassDigests) > 0 || expectation.RequireCubinProof

		symSet := make(map[string]struct{})
		obsDigestSet := make(map[string]struct{})
		mismatchDigestSet := make(map[string]struct{})
		obsSassSet := make(map[string]struct{})
		sassMismatch := false
		obsModSet := make(map[uint32]struct{})
		mismatchModSet := make(map[uint32]struct{})
		matchedLaunches := 0
		graphNodeExecs := 0
		missingCubinLaunches := 0
		missingModLaunches := 0

		for _, l := range filtered {
			if !m.match(l.Name) {
				continue
			}
			matchedLaunches += l.Count
			if l.GraphID != 0 || l.GraphNodeID != 0 {
				graphNodeExecs += l.Count
			}
			symSet[l.Name] = struct{}{}
			if l.CubinSHA256 != "" {
				obsDigestSet[l.CubinSHA256] = struct{}{}
			}
			if l.SassSHA256 != "" {
				obsSassSet[l.SassSHA256] = struct{}{}
			}
			_, cubinMatch := expectedDigestSet[l.CubinSHA256]
			sassMatch := slices.Contains(expectedSassDigests, l.SassSHA256)
			switch {
			case cubinMatch || sassMatch:
			case len(expectedSassDigests) > 0 && l.SassSHA256 != "":
				sassMismatch = true
				if l.CubinSHA256 != "" {
					mismatchDigestSet[l.CubinSHA256] = struct{}{}
				}
			case len(expectedSassDigests) > 0 || l.CubinSHA256 == "":
				missingCubinLaunches += l.Count
			case len(expectedDigestSet) > 0:
				mismatchDigestSet[l.CubinSHA256] = struct{}{}
			}
			if l.ModuleID != 0 {
				obsModSet[l.ModuleID] = struct{}{}
				if len(expectedModIDs) > 0 && !slices.Contains(expectedModIDs, l.ModuleID) {
					mismatchModSet[l.ModuleID] = struct{}{}
				}
			} else {
				missingModLaunches += l.Count
			}
		}

		res := RequiredKernelResult{
			Name:                   req.Name,
			Pattern:                req.Pattern,
			Status:                 DispatchVerdictPass,
			CubinStatus:            CubinStatusNotRequired,
			MatchedLaunches:        matchedLaunches,
			GraphNodeExecutions:    graphNodeExecs,
			MinLaunches:            minLaunches,
			MinGraphNodeExecutions: req.MinGraphNodeExecutions,
			ObservedSymbols:        sortedKeys(symSet),
			ExpectedCubinSHA256:    expectedDigests,
			ObservedCubinSHA256:    sortedKeys(obsDigestSet),
			ExpectedSassSHA256:     expectedSassDigests,
			ObservedSassSHA256:     sortedKeys(obsSassSet),
			MismatchedCubinSHA256:  sortedKeys(mismatchDigestSet),
			ExpectedModuleIDs:      expectedModIDs,
			ObservedModuleIDs:      sortedUint32Keys(obsModSet),
		}

		switch {
		case matchedLaunches == 0 && graphTraceOnly:
			res.Status = DispatchVerdictUnproven
			res.CubinStatus = CubinStatusUnprovenGraphTrace
			res.Reason = fmt.Sprintf("required kernel %s cannot be proven: graph-trace-only capture (%d opaque graph replay(s)) lacks per-node name, graph_node_id, module_id, and CUBIN SHA-256 (cubin_sha256) evidence; --graph-trace=graph records replay timing only for these graphs; recapture with --graph-trace=node",
				m.label(), opaqueReplays)
			hasUnproven = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case trace.SampledGraphNodes && (matchedLaunches < minLaunches || graphNodeExecs < req.MinGraphNodeExecutions):
			res.Status = DispatchVerdictUnproven
			res.Reason = fmt.Sprintf("required kernel %s has too few observed launches in sampled node activity", m.label())
			hasUnproven = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case matchedLaunches < minLaunches:
			res.Status = DispatchVerdictFail
			if requireCubin {
				res.CubinStatus = CubinStatusUnprovenMissingCubin
			}
			verdict.MissingRequired = append(verdict.MissingRequired, m.label())
			res.Reason = fmt.Sprintf("required kernel %s observed %d launch(es), need at least %d",
				m.label(), matchedLaunches, minLaunches)
			hasFail = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case req.MinGraphNodeExecutions > 0 && graphNodeExecs < req.MinGraphNodeExecutions:
			res.Status = DispatchVerdictFail
			res.Reason = fmt.Sprintf("required kernel %s observed %d graph-node execution(s), need at least %d",
				m.label(), graphNodeExecs, req.MinGraphNodeExecutions)
			hasFail = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case len(mismatchDigestSet) > 0 || sassMismatch:
			res.Status = DispatchVerdictFail
			res.CubinStatus = CubinStatusMismatch
			res.Reason = fmt.Sprintf("required kernel %s ran with wrong/stale CUBIN digest: expected %s, observed %s",
				m.label(), strings.Join(expectedDigests, "|"), strings.Join(res.ObservedCubinSHA256, ", "))
			if len(expectedSassDigests) > 0 {
				res.Reason += fmt.Sprintf("; expected SASS %v, observed %v", expectedSassDigests, res.ObservedSassSHA256)
			}
			hasFail = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case len(mismatchModSet) > 0:
			res.Status = DispatchVerdictFail
			if requireCubin && missingCubinLaunches == 0 {
				res.CubinStatus = CubinStatusVerified
			}
			res.Reason = fmt.Sprintf("required kernel %s ran with wrong module ID: expected %v, observed %v",
				m.label(), expectedModIDs, res.ObservedModuleIDs)
			hasFail = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case requireCubin && missingCubinLaunches > 0:
			res.Status = DispatchVerdictUnproven
			if graphTraceOnly {
				res.CubinStatus = CubinStatusUnprovenGraphTrace
				res.Reason = fmt.Sprintf("required kernel %s matched %d launch(es) but graph-trace-only capture lacks CUBIN SHA-256 identity",
					m.label(), matchedLaunches)
			} else {
				res.CubinStatus = CubinStatusUnprovenMissingCubin
				res.Reason = fmt.Sprintf("required kernel %s matched %d launch(es) but %d launch(es) lack CUBIN SHA-256 metadata",
					m.label(), matchedLaunches, missingCubinLaunches)
				if len(expectedSassDigests) > 0 {
					res.Reason += " sufficient to prove an accepted image or SASS section"
				}
			}
			hasUnproven = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		case len(expectedModIDs) > 0 && missingModLaunches > 0:
			res.Status = DispatchVerdictUnproven
			if requireCubin {
				res.CubinStatus = CubinStatusVerified
			}
			res.Reason = fmt.Sprintf("required kernel %s matched %d launch(es) but %d launch(es) lack module ID metadata",
				m.label(), matchedLaunches, missingModLaunches)
			hasUnproven = true
			verdict.Reasons = append(verdict.Reasons, res.Reason)

		default:
			if requireCubin {
				res.CubinStatus = CubinStatusVerified
			}
		}

		verdict.RequiredResults = append(verdict.RequiredResults, res)
	}

	if trace.SampledGraphNodes && !hasFail {
		hasUnproven = true
		verdict.Reasons = append(verdict.Reasons, "sampled node activity leaves dispatches unobserved; recapture with --graph-trace=node and sampling disabled")
	}
	switch {
	case hasFail:
		verdict.Status = DispatchVerdictFail
		verdict.Summary = fmt.Sprintf("FAIL: %s", strings.Join(verdict.Reasons, "; "))
	case hasUnproven:
		verdict.Status = DispatchVerdictUnproven
		verdict.Summary = fmt.Sprintf("UNPROVEN: %s", strings.Join(verdict.Reasons, "; "))
	default:
		verdict.Status = DispatchVerdictPass
		verdict.Summary = fmt.Sprintf("PASS: verified %d required kernel rule(s) across %d launch(es) with 0 forbidden kernels",
			len(expectation.Required), totalLaunches)
	}

	return verdict, nil
}

type kernelMatcher struct {
	name    string
	pattern string
	re      *regexp.Regexp
}

func compileKernelMatcher(name, pattern string) (kernelMatcher, error) {
	if name == "" && pattern == "" {
		return kernelMatcher{}, errors.New("rule must specify name or pattern")
	}
	var re *regexp.Regexp
	if pattern != "" {
		var err error
		re, err = regexp.Compile(pattern)
		if err != nil {
			return kernelMatcher{}, fmt.Errorf("compile pattern %q: %w", pattern, err)
		}
	}
	return kernelMatcher{name: name, pattern: pattern, re: re}, nil
}

func (m kernelMatcher) match(symbol string) bool {
	if m.name != "" && symbol != m.name {
		return false
	}
	if m.re != nil && !m.re.MatchString(symbol) {
		return false
	}
	return true
}

func (m kernelMatcher) label() string {
	switch {
	case m.name != "" && m.pattern != "":
		return fmt.Sprintf("%q (~/%s/)", m.name, m.pattern)
	case m.name != "":
		return fmt.Sprintf("%q", m.name)
	default:
		return fmt.Sprintf("/%s/", m.pattern)
	}
}

func normalizeDigest(s string) string {
	s = strings.TrimSpace(strings.ToLower(s))
	s = strings.TrimPrefix(s, "sha256:")
	return s
}

func normalizeDigestList(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(in))
	for _, s := range in {
		if d := normalizeDigest(s); d != "" {
			seen[d] = struct{}{}
		}
	}
	return sortedKeys(seen)
}

func sortedKeys(m map[string]struct{}) []string {
	if len(m) == 0 {
		return nil
	}
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func sortedUint32Keys(m map[uint32]struct{}) []uint32 {
	if len(m) == 0 {
		return nil
	}
	out := make([]uint32, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

func summarizeObservedKernels(launches []DispatchLaunch) []ObservedKernel {
	type acc struct {
		launches   int
		graphNodes int
		streams    map[uint32]struct{}
		graphs     map[uint32]struct{}
		modules    map[uint32]struct{}
		digests    map[string]struct{}
	}
	byName := make(map[string]*acc)
	for _, l := range launches {
		a, ok := byName[l.Name]
		if !ok {
			a = &acc{
				streams: make(map[uint32]struct{}),
				graphs:  make(map[uint32]struct{}),
				modules: make(map[uint32]struct{}),
				digests: make(map[string]struct{}),
			}
			byName[l.Name] = a
		}
		a.launches += l.Count
		if l.GraphID != 0 || l.GraphNodeID != 0 {
			a.graphNodes += l.Count
		}
		a.streams[l.Stream] = struct{}{}
		if l.GraphID != 0 {
			a.graphs[l.GraphID] = struct{}{}
		}
		if l.ModuleID != 0 {
			a.modules[l.ModuleID] = struct{}{}
		}
		if l.CubinSHA256 != "" {
			a.digests[l.CubinSHA256] = struct{}{}
		}
	}
	names := make([]string, 0, len(byName))
	for name := range byName {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]ObservedKernel, 0, len(names))
	for _, name := range names {
		a := byName[name]
		out = append(out, ObservedKernel{
			Name:                name,
			Launches:            a.launches,
			GraphNodeExecutions: a.graphNodes,
			Streams:             sortedUint32Keys(a.streams),
			GraphIDs:            sortedUint32Keys(a.graphs),
			ModuleIDs:           sortedUint32Keys(a.modules),
			CubinSHA256:         sortedKeys(a.digests),
		})
	}
	return out
}
