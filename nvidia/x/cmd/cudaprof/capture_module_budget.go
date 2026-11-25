package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/host/elf"
)

var cubinDriverIDRe = regexp.MustCompile(`(?:^|-)module-\d+-id(\d+)\.cubin$`)

// parseByteSize parses a positive byte count, accepting either plain decimal
// bytes (e.g. "134217728") or a decimal integer with a binary unit suffix
// (K/KiB/KB, M/MiB/MB, G/GiB/GB, T/TiB/TB, case-insensitive).
func parseByteSize(raw string) (int64, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, fmt.Errorf("empty byte size")
	}
	upper := strings.ToUpper(s)
	var mult int64 = 1
	for _, unit := range []struct {
		suffix string
		scale  int64
	}{
		{"TIB", 1 << 40},
		{"TB", 1 << 40},
		{"T", 1 << 40},
		{"GIB", 1 << 30},
		{"GB", 1 << 30},
		{"G", 1 << 30},
		{"MIB", 1 << 20},
		{"MB", 1 << 20},
		{"M", 1 << 20},
		{"KIB", 1 << 10},
		{"KB", 1 << 10},
		{"K", 1 << 10},
		{"B", 1},
	} {
		if strings.HasSuffix(upper, unit.suffix) {
			s = strings.TrimSpace(s[:len(s)-len(unit.suffix)])
			mult = unit.scale
			break
		}
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("invalid byte size %q", raw)
	}
	if n > math.MaxInt64/mult {
		return 0, fmt.Errorf("byte size %q overflows int64", raw)
	}
	return n * mult, nil
}

type moduleHotness struct {
	nanos    uint64
	launches int
	kernels  map[string]bool
}

type moduleCandidate struct {
	att         captureAttachment
	modIdx      int // index in result.Modules, or -1 if unmatched
	driverID    uint32
	censusFile  string
	active      bool
	hotNanos    uint64
	hotLaunches int
	filterMatch bool
}

// selectModuleAttachments filters and prioritizes module .cubin attachments
// under budget's per-module entry cap, optional regex/active-module filters,
// and total module code budget. It updates a copy of result.Modules for any
// module skipped during finalization and returns exact transparent accounting.
func selectModuleAttachments(rawAttachments []captureAttachment, result *captureResult, budget captureArtifactBudget, explicitPolicy bool) (
	nonCubins []captureAttachment,
	selectedCubins []captureAttachment,
	activeCubins map[string]bool,
	accounting *capturefiles.ModuleCodeAccounting,
	err error,
) {
	var filterRe *regexp.Regexp
	if budget.ModuleFilter != "" {
		filterRe, err = regexp.Compile(budget.ModuleFilter)
		if err != nil {
			return nil, nil, nil, nil, fmt.Errorf("invalid module filter %q: %w", budget.ModuleFilter, err)
		}
	}

	var rawCubins []captureAttachment
	for _, a := range rawAttachments {
		if strings.HasSuffix(a.name, ".cubin") {
			rawCubins = append(rawCubins, a)
		} else {
			nonCubins = append(nonCubins, a)
		}
	}

	// Copy result.Modules so callers sharing a captureResult slice across
	// writeCapture calls are never mutated.
	if len(result.Modules) > 0 {
		result.Modules = append([]captureModule(nil), result.Modules...)
	}

	if len(rawCubins) == 0 && len(result.Modules) == 0 && !explicitPolicy {
		return nonCubins, nil, nil, nil, nil
	}

	// Build hotness tables from captured kernel launches.
	byModuleID := make(map[uint32]*moduleHotness)
	unnamedKernels := make(map[string]*moduleHotness)
	for _, a := range result.Activities {
		if a.Subtype != "kernel" {
			continue
		}
		var dur uint64
		if a.Valid && a.End > a.Start {
			dur = a.End - a.Start
		}
		if a.ModuleID != 0 {
			h := byModuleID[a.ModuleID]
			if h == nil {
				h = &moduleHotness{kernels: make(map[string]bool)}
				byModuleID[a.ModuleID] = h
			}
			h.nanos += dur
			h.launches++
			if a.Name != "" {
				h.kernels[a.Name] = true
			}
			continue
		}
		if a.Name != "" {
			h := unnamedKernels[a.Name]
			if h == nil {
				h = &moduleHotness{}
				unnamedKernels[a.Name] = h
			}
			h.nanos += dur
			h.launches++
		}
	}

	// Match each raw .cubin to its result.Modules census entry, if any.
	usedModIdx := make(map[int]bool)
	matchCensus := func(a captureAttachment) (int, uint32, string) {
		var matches []int
		for i, m := range result.Modules {
			if usedModIdx[i] || m.File == "" {
				continue
			}
			if a.name == m.File || strings.HasSuffix(a.name, "-"+m.File) {
				matches = append(matches, i)
			}
		}
		if len(matches) == 1 {
			idx := matches[0]
			usedModIdx[idx] = true
			return idx, result.Modules[idx].ID, result.Modules[idx].File
		}
		if len(matches) > 1 {
			if sum, err := fileSHA256(a.path); err == nil {
				for _, idx := range matches {
					if result.Modules[idx].SHA256 == sum {
						usedModIdx[idx] = true
						return idx, result.Modules[idx].ID, result.Modules[idx].File
					}
				}
			}
			idx := matches[0]
			usedModIdx[idx] = true
			return idx, result.Modules[idx].ID, result.Modules[idx].File
		}
		// Fallback: parse driver id from module-NNNN-id<ID>.cubin when no
		// census record was supplied (e.g. synthetic scratch directories).
		if m := cubinDriverIDRe.FindStringSubmatch(a.name); len(m) == 2 {
			if id, err := strconv.ParseUint(m[1], 10, 32); err == nil {
				return -1, uint32(id), a.name
			}
		}
		return -1, 0, a.name
	}

	skipCandidate := func(c *moduleCandidate, reason string) {
		if c.modIdx >= 0 {
			result.Modules[c.modIdx].Stored = false
			result.Modules[c.modIdx].File = ""
			result.Modules[c.modIdx].Reason = reason
			return
		}
		var sum string
		if c.att.path != "" {
			if s, err := fileSHA256(c.att.path); err == nil {
				sum = s
			}
		}
		result.Modules = append(result.Modules, captureModule{
			ID:     c.driverID,
			Size:   uint64(c.att.size),
			Stored: false,
			Reason: reason,
			SHA256: sum,
		})
	}

	// Evaluate every .cubin candidate for hotness, filter match, and entry cap.
	var surviving []*moduleCandidate
	var overCaptureFileBudget []captureAttachment
	unmatchedRetained := make(map[string]int64)

	for _, a := range rawCubins {
		// Attachments larger than the overall capture file budget still go
		// through the standard file-budget omission path in writeCapture.
		if a.size > budget.FileBytes {
			overCaptureFileBudget = append(overCaptureFileBudget, a)
			continue
		}
		idx, driverID, censusFile := matchCensus(a)
		c := &moduleCandidate{
			att:        a,
			modIdx:     idx,
			driverID:   driverID,
			censusFile: censusFile,
		}
		if driverID != 0 {
			if h := byModuleID[driverID]; h != nil {
				c.active = true
				c.hotNanos += h.nanos
				c.hotLaunches += h.launches
				if filterRe != nil {
					for k := range h.kernels {
						if filterRe.MatchString(k) {
							c.filterMatch = true
							break
						}
					}
				}
			}
		}
		if filterRe != nil && !c.filterMatch {
			if filterRe.MatchString(a.name) || (censusFile != "" && filterRe.MatchString(censusFile)) {
				c.filterMatch = true
			}
		}
		// Inspect ELF .text.<kernel> section names lazily only when needed to
		// match unnamed CUDA-graph launches or evaluate --module-filter.
		needELF := (len(unnamedKernels) > 0) || (filterRe != nil && !c.filterMatch)
		if needELF && a.path != "" {
			if syms := cubinTextSymbols(a.path); len(syms) > 0 {
				for _, sym := range syms {
					if h := unnamedKernels[sym]; h != nil {
						c.active = true
						c.hotNanos += h.nanos
						c.hotLaunches += h.launches
					}
					if filterRe != nil && !c.filterMatch && filterRe.MatchString(sym) {
						c.filterMatch = true
					}
				}
			}
		}

		// 1. Per-module entry cap (--module-code-max-entry).
		if a.size > budget.ModuleCodeMaxEntry {
			skipCandidate(c, "over per-module budget")
			continue
		}
		// 2. Active-module filter (--capture-active-modules-only).
		if budget.CaptureActiveModules && !c.active {
			skipCandidate(c, "skipped by active-module filter")
			continue
		}
		// 3. Explicit regex filter (--module-filter / --code-kernel-filter).
		if filterRe != nil && !c.filterMatch {
			skipCandidate(c, "skipped by module filter")
			continue
		}
		surviving = append(surviving, c)
	}

	// Prioritize hot/active modules before cold modules under the total module
	// code budget so cold modules loaded early never evict launched kernels.
	slices.SortStableFunc(surviving, func(a, b *moduleCandidate) int {
		if a.active != b.active {
			if a.active {
				return -1
			}
			return 1
		}
		if c := cmp.Compare(b.hotNanos, a.hotNanos); c != 0 {
			return c
		}
		if c := cmp.Compare(b.hotLaunches, a.hotLaunches); c != 0 {
			return c
		}
		return cmp.Compare(a.att.name, b.att.name)
	})

	activeCubins = make(map[string]bool)
	var usedModuleBytes int64
	for _, c := range surviving {
		if c.att.size > budget.ModuleCodeBudget-usedModuleBytes {
			skipCandidate(c, "over total module budget")
			continue
		}
		usedModuleBytes += c.att.size
		selectedCubins = append(selectedCubins, c.att)
		if c.active {
			activeCubins[c.att.name] = true
		}
		if c.modIdx < 0 {
			unmatchedRetained[c.att.name] = c.att.size
		}
	}

	// Include oversized cubins (over capture FileBytes) back into the list so
	// writeCapture records their standard file-budget omission in OmittedFiles.
	selectedCubins = append(selectedCubins, overCaptureFileBudget...)
	slices.SortFunc(selectedCubins, func(a, b captureAttachment) int {
		return cmp.Compare(a.name, b.name)
	})

	// Build exact transparent accounting across all known modules (agent census
	// entries + any unmatched scratch cubins). Reconcile MaxEntryBytes with the
	// agent's reported module_file_bytes when lower so capture-status.json never
	// claims 1 GiB while the C agent dropped entries over 16 MiB.
	effectiveMaxEntry := budget.ModuleCodeMaxEntry
	if agentLimit := capabilityModuleFileBytes(result.Capability); agentLimit > 0 && (effectiveMaxEntry <= 0 || agentLimit < effectiveMaxEntry) {
		effectiveMaxEntry = agentLimit
	}
	acc := &capturefiles.ModuleCodeAccounting{
		BudgetBytes:       budget.ModuleCodeBudget,
		MaxEntryBytes:     effectiveMaxEntry,
		Filter:            budget.ModuleFilter,
		ActiveModulesOnly: budget.CaptureActiveModules,
	}
	for _, m := range result.Modules {
		sz := int64(m.Size)
		acc.TotalModules++
		acc.TotalBytes += sz
		if m.Stored {
			acc.StoredModules++
			acc.StoredBytes += sz
			continue
		}
		switch {
		case strings.Contains(m.Reason, "filter"):
			acc.SkippedByFilterModules++
			acc.SkippedByFilterBytes += sz
		case strings.Contains(m.Reason, "budget"):
			acc.SkippedByBudgetModules++
			acc.SkippedByBudgetBytes += sz
		default:
			acc.SkippedOtherModules++
			acc.SkippedOtherBytes += sz
		}
	}
	for _, sz := range unmatchedRetained {
		acc.TotalModules++
		acc.TotalBytes += sz
		acc.StoredModules++
		acc.StoredBytes += sz
	}
	for _, a := range overCaptureFileBudget {
		// If this oversized cubin had a census entry still marked Stored: true,
		// avoid double counting: flip it from stored to skipped-by-budget while
		// keeping m.File so MissingModuleCode deduplicates against OmittedFiles.
		matched := false
		for i := range result.Modules {
			m := &result.Modules[i]
			if m.Stored && m.File != "" && (a.name == m.File || strings.HasSuffix(a.name, "-"+m.File)) {
				m.Stored = false
				m.Reason = fmt.Sprintf("exceeds capture file budget of %d bytes", budget.FileBytes)
				acc.StoredModules--
				acc.StoredBytes -= int64(m.Size)
				acc.SkippedByBudgetModules++
				acc.SkippedByBudgetBytes += int64(m.Size)
				matched = true
				break
			}
		}
		if !matched {
			acc.TotalModules++
			acc.TotalBytes += a.size
			acc.SkippedByBudgetModules++
			acc.SkippedByBudgetBytes += a.size
		}
	}

	return nonCubins, selectedCubins, activeCubins, acc, nil
}

// capabilityModuleFileBytes returns the agent's reported module_file_bytes
// from a capability JSON payload, or 0 when absent.
func capabilityModuleFileBytes(capability json.RawMessage) int64 {
	if len(capability) == 0 {
		return 0
	}
	var c struct {
		ModuleFileBytes int64 `json:"module_file_bytes"`
	}
	if json.Unmarshal(capability, &c) != nil || c.ModuleFileBytes <= 0 {
		return 0
	}
	return c.ModuleFileBytes
}

// noteTotalBudgetOmittedCubin adjusts accounting when the outer artifact
// TotalBytes loop evicts a previously selected .cubin attachment.
func noteTotalBudgetOmittedCubin(acc *capturefiles.ModuleCodeAccounting, a captureAttachment) {
	if acc == nil || !strings.HasSuffix(a.name, ".cubin") {
		return
	}
	if acc.StoredModules > 0 {
		acc.StoredModules--
		acc.StoredBytes = max(0, acc.StoredBytes-a.size)
		acc.SkippedByBudgetModules++
		acc.SkippedByBudgetBytes += a.size
	}
}

// cubinTextSymbols extracts kernel symbol names from ".text.<name>" sections
// of an ELF CUBIN file on disk. Non-ELF files return nil silently.
func cubinTextSymbols(path string) []string {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	ef, err := elf.OpenCubin(f)
	if err != nil {
		return nil
	}
	defer ef.Close()
	var syms []string
	for _, sec := range ef.Sections {
		if name, ok := strings.CutPrefix(sec.Name, ".text."); ok && name != "" {
			syms = append(syms, name)
		}
	}
	return syms
}
