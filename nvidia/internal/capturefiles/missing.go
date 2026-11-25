package capturefiles

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// MissingCode is a module image a capture recorded loading and did not keep
// because it did not fit a budget (or was excluded by a filter).
type MissingCode struct {
	Name   string // the image's file name, when it had one
	Module uint32 // the driver's id of the module, or 0
	Bytes  int64
	Reason string
}

// ModuleCodeAccounting records the effective module code capture policy and
// exact counts/bytes of loaded, stored, skipped-by-filter, and skipped-by-budget
// module images so downstream views (top, kernels, advise) report exact coverage
// with zero silent drops.
type ModuleCodeAccounting struct {
	BudgetBytes            int64  `json:"budget_bytes"`
	MaxEntryBytes          int64  `json:"max_entry_bytes"`
	Filter                 string `json:"filter,omitempty"`
	ActiveModulesOnly      bool   `json:"active_modules_only,omitempty"`
	TotalModules           int    `json:"total_modules"`
	TotalBytes             int64  `json:"total_bytes"`
	StoredModules          int    `json:"stored_modules"`
	StoredBytes            int64  `json:"stored_bytes"`
	SkippedByFilterModules int    `json:"skipped_by_filter_modules,omitempty"`
	SkippedByFilterBytes   int64  `json:"skipped_by_filter_bytes,omitempty"`
	SkippedByBudgetModules int    `json:"skipped_by_budget_modules,omitempty"`
	SkippedByBudgetBytes   int64  `json:"skipped_by_budget_bytes,omitempty"`
	SkippedOtherModules    int    `json:"skipped_other_modules,omitempty"`
	SkippedOtherBytes      int64  `json:"skipped_other_bytes,omitempty"`
}

func unwrapCaptureStatus(cap *cudaprof.Capture) []byte {
	if cap == nil {
		return nil
	}
	data := cap.Files["capture-status.json"]
	if len(data) == 0 {
		return nil
	}
	var wrapped struct {
		Status *json.RawMessage `json:"status"`
	}
	if json.Unmarshal(data, &wrapped) == nil && wrapped.Status != nil {
		return *wrapped.Status
	}
	return data
}

// ReadModuleCodeAccounting returns the module_code accounting recorded in
// cap's capture-status.json, or nil when absent.
func ReadModuleCodeAccounting(cap *cudaprof.Capture) *ModuleCodeAccounting {
	data := unwrapCaptureStatus(cap)
	if len(data) == 0 {
		return nil
	}
	var status struct {
		ModuleCode *ModuleCodeAccounting `json:"module_code"`
	}
	if json.Unmarshal(data, &status) != nil {
		return nil
	}
	return status.ModuleCode
}

// DescribeModuleCodeAccounting formats a concise single-line summary of
// module code coverage (stored vs total, effective budget, filter/active mode,
// and exact skipped-by-filter / skipped-by-budget counts and bytes).
func DescribeModuleCodeAccounting(a *ModuleCodeAccounting) string {
	if a == nil || a.TotalModules == 0 {
		return ""
	}
	var parts []string
	header := fmt.Sprintf("stored %d/%d modules (%s", a.StoredModules, a.TotalModules, megabytes(a.StoredBytes))
	if a.BudgetBytes > 0 {
		header += fmt.Sprintf(", budget %s", megabytes(a.BudgetBytes))
	}
	header += ")"
	parts = append(parts, header)

	var skips []string
	if a.SkippedByFilterModules > 0 {
		var quals []string
		if a.ActiveModulesOnly {
			quals = append(quals, "active modules only")
		}
		if a.Filter != "" {
			quals = append(quals, fmt.Sprintf("filter /%s/", a.Filter))
		}
		qual := ""
		if len(quals) > 0 {
			qual = ", " + strings.Join(quals, ", ")
		}
		skips = append(skips, fmt.Sprintf("skipped %d by filter (%s%s)", a.SkippedByFilterModules, megabytes(a.SkippedByFilterBytes), qual))
	}
	if a.SkippedByBudgetModules > 0 {
		skips = append(skips, fmt.Sprintf("skipped %d by budget (%s)", a.SkippedByBudgetModules, megabytes(a.SkippedByBudgetBytes)))
	}
	if a.SkippedOtherModules > 0 {
		skips = append(skips, fmt.Sprintf("skipped %d other (%s)", a.SkippedOtherModules, megabytes(a.SkippedOtherBytes)))
	}
	if len(skips) > 0 {
		return parts[0] + "; " + strings.Join(skips, ", ")
	}
	return parts[0]
}

// FilteredModuleCode returns the module images cap skipped because of an
// explicit module filter or active-module filter.
func FilteredModuleCode(cap *cudaprof.Capture) []MissingCode {
	data := unwrapCaptureStatus(cap)
	if len(data) == 0 {
		return nil
	}
	var status struct {
		Modules []struct {
			ID     uint32 `json:"module_id"`
			Size   int64  `json:"size"`
			File   string `json:"file"`
			Stored bool   `json:"stored"`
			Reason string `json:"reason"`
		} `json:"modules"`
	}
	if json.Unmarshal(data, &status) != nil {
		return nil
	}
	var skipped []MissingCode
	for _, m := range status.Modules {
		if !m.Stored && strings.Contains(m.Reason, "filter") {
			skipped = append(skipped, MissingCode{Name: m.File, Module: m.ID, Bytes: m.Size, Reason: m.Reason})
		}
	}
	return skipped
}

// MissingModuleCode returns the module images cap did not keep for a budget.
// The agent drops an image over its per-module limit or past its total, and
// records it in the status's modules list with stored false; the capture drops
// a CUBIN over its own file or total budget, and records it in omitted_files.
func MissingModuleCode(cap *cudaprof.Capture) []MissingCode {
	data := unwrapCaptureStatus(cap)
	if len(data) == 0 {
		return nil
	}
	var status struct {
		Modules []struct {
			ID     uint32 `json:"module_id"`
			Size   int64  `json:"size"`
			File   string `json:"file"`
			Stored bool   `json:"stored"`
			Reason string `json:"reason"`
		} `json:"modules"`
		OmittedFiles []struct {
			Name   string `json:"name"`
			Bytes  int64  `json:"bytes"`
			Reason string `json:"reason"`
		} `json:"omitted_files"`
	}
	if json.Unmarshal(data, &status) != nil {
		return nil
	}
	var missing []MissingCode
	for _, m := range status.Modules {
		if !m.Stored && strings.Contains(m.Reason, "budget") {
			missing = append(missing, MissingCode{Name: m.File, Module: m.ID, Bytes: m.Size, Reason: m.Reason})
		}
	}
	matched := make([]bool, len(missing))
	for _, f := range status.OmittedFiles {
		if !strings.EqualFold(filepath.Ext(f.Name), ".cubin") || !strings.Contains(f.Reason, "budget") {
			continue
		}
		if idx := matchMissingModule(missing, matched, f.Name, f.Bytes, f.Reason); idx >= 0 {
			matched[idx] = true
			if missing[idx].Name == "" {
				missing[idx].Name = f.Name
			}
			continue
		}
		missing = append(missing, MissingCode{Name: f.Name, Bytes: f.Bytes, Reason: f.Reason})
	}
	return missing
}

// matchMissingModule finds an unmatched status.Modules entry that corresponds
// to the same cubin omitted in status.OmittedFiles, avoiding double-counting.
func matchMissingModule(missing []MissingCode, matched []bool, name string, size int64, reason string) int {
	// 1. Exact or worker-prefixed filename match (e.g. worker-process-1-module-0000-id1.cubin vs module-0000-id1.cubin).
	for i, m := range missing {
		if matched[i] || m.Name == "" {
			continue
		}
		if name == m.Name || strings.HasSuffix(name, "-"+m.Name) {
			return i
		}
	}
	// 2. Fallback for older statuses where m.File was cleared: match driver id + size + reason.
	if id, ok := cubinDriverID(name); ok {
		for i, m := range missing {
			if matched[i] || m.Module != id {
				continue
			}
			if m.Bytes == size && m.Reason == reason {
				return i
			}
		}
	}
	return -1
}

// cubinDriverID extracts the numeric module ID from a "...-id<ID>.cubin" name.
func cubinDriverID(name string) (uint32, bool) {
	base, ok := strings.CutSuffix(name, ".cubin")
	if !ok {
		return 0, false
	}
	idx := strings.LastIndex(base, "-id")
	if idx < 0 {
		return 0, false
	}
	id, err := strconv.ParseUint(base[idx+3:], 10, 32)
	if err != nil || id == 0 {
		return 0, false
	}
	return uint32(id), true
}

// DescribeMissingCode summarizes missing by reason, largest group first:
// "2419 loaded modules, 321.6 MB: 2418 over total module budget (200.7 MB),
// 1 over per-module budget (121.0 MB)". It is "" when missing is empty.
//
// A loaded module is not a used one: a PyTorch process loads a module per
// compiled Triton kernel and per autotuning candidate, and most never run.
// [DescribeMissingLaunches] says which of them ran.
func DescribeMissingCode(missing []MissingCode) string {
	if len(missing) == 0 {
		return ""
	}
	type group struct {
		reason string
		n      int
		bytes  int64
	}
	byReason := make(map[string]*group)
	var groups []*group
	var total int64
	for _, m := range missing {
		g := byReason[m.Reason]
		if g == nil {
			g = &group{reason: m.Reason}
			byReason[m.Reason] = g
			groups = append(groups, g)
		}
		g.n++
		g.bytes += m.Bytes
		total += m.Bytes
	}
	sort.SliceStable(groups, func(i, j int) bool { return groups[i].n > groups[j].n })
	var parts []string
	for _, g := range groups {
		parts = append(parts, fmt.Sprintf("%d %s (%s)", g.n, g.reason, megabytes(g.bytes)))
	}
	noun := "loaded modules"
	if len(missing) == 1 {
		noun = "loaded module"
	}
	return fmt.Sprintf("%d %s, %s: %s", len(missing), noun, megabytes(total), strings.Join(parts, ", "))
}

func megabytes(n int64) string {
	return fmt.Sprintf("%.1f MB", float64(n)/1e6)
}

// ModuleLaunches counts a capture's kernel launch records by the module each
// names.
type ModuleLaunches struct {
	Total    int
	ByModule map[uint32]int

	// Unnamed counts launches whose record names no module, and Graph those
	// of them that ran as CUDA graph nodes. Such a launch may have run from
	// any module, stored or not.
	Unnamed, Graph int
}

// CountModuleLaunches decodes cap's journals and counts its kernel launches
// by module.
func CountModuleLaunches(cap *cudaprof.Capture) (*ModuleLaunches, error) {
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, err
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes)
	if err != nil {
		return nil, err
	}
	l := &ModuleLaunches{ByModule: make(map[uint32]int)}
	for _, a := range records.Activities {
		if a.Subtype != "kernel" {
			continue
		}
		l.Total++
		if a.Module != 0 {
			l.ByModule[a.Module]++
			continue
		}
		l.Unnamed++
		if a.GraphID != 0 {
			l.Graph++
		}
	}
	return l, nil
}

// DescribeMissingLaunches says which of the missing modules ran captured
// kernel launches: "3 of those modules (23.3 MB) ran captured kernel
// launches; 3739 of 3904 launches (3495 in CUDA graphs) name no module and
// may have run from the others". It is "" when missing is empty or launches
// is nil.
func DescribeMissingLaunches(missing []MissingCode, launches *ModuleLaunches) string {
	if len(missing) == 0 || launches == nil || launches.Total == 0 {
		return ""
	}
	var ran int
	var bytes int64
	for _, m := range missing {
		if m.Module != 0 && launches.ByModule[m.Module] > 0 {
			ran++
			bytes += m.Bytes
		}
	}
	var s string
	switch {
	case len(missing) == 1 && ran == 0:
		s = "no launch names it"
	case len(missing) == 1:
		s = "it ran captured kernel launches"
	case ran == 0:
		s = "no launch names any of those modules"
	default:
		s = fmt.Sprintf("%d of those modules (%s) ran captured kernel launches", ran, megabytes(bytes))
	}
	if launches.Unnamed == 0 {
		return s
	}
	graph := ""
	if launches.Graph > 0 {
		graph = fmt.Sprintf(" (%d in CUDA graphs)", launches.Graph)
	}
	which := "the others"
	switch {
	case len(missing) == 1:
		which = "it"
	case ran == 0:
		which = "any of them"
	}
	return fmt.Sprintf("%s; %d of %d launches%s name no module and may have run from %s", s, launches.Unnamed, launches.Total, graph, which)
}
