package kernelfuzz

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"path"
	"strconv"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

type steeringSite struct {
	File string `json:"file"`
	Line int    `json:"line"`
}

type registerSteering struct {
	BaselinePTX   string `json:"baseline_ptx_sha256"`
	BaselineCubin string `json:"baseline_cubin_sha256"`
	KernelReport  string `json:"kernel_report_sha256"`
	StallMap      string `json:"stall_map_sha256"`
	Budgets       []struct {
		steeringSite
		MaxRegisters int `json:"max_registers"`
	} `json:"register_budgets"`
}

func selectSteeredRegisterBudget(plan *OptimizerPlan, m *stallmap.Map, ast *ptxast.Module, fn *ptxast.Func, cubin, raw []byte) (int, error) {
	var s registerSteering
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	if err := d.Decode(&s); err != nil {
		return 0, fmt.Errorf("decode register steering: %w", err)
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return 0, fmt.Errorf("unexpected data after register steering")
	}
	if plan.StallMapSHA256 == "" || plan.HotLine == nil || m.Arch != ast.Target() ||
		s.BaselinePTX != plan.BaselinePTXSHA256 || s.BaselineCubin != plan.BaselineCubinSHA256 ||
		s.StallMap != plan.StallMapSHA256 || s.KernelReport != plan.KernelReportSHA256 {
		return 0, fmt.Errorf("register steering does not bind the PTX, cubin, report and stall map")
	}
	arch, err := sass.ReadTarget(bytes.NewReader(cubin))
	if err != nil || arch.String() != ast.Target() {
		return 0, fmt.Errorf("register steering requires a retained cubin for the exact PTX target")
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("read steered cubin: %w", err)
	}
	defer f.Close()
	text := f.Section(".text." + fn.Name)
	if text == nil || text.Size == 0 {
		return 0, fmt.Errorf("register steering cubin has no executable bytes for %q", fn.Name)
	}
	line, err := validateSteeringHotspot(m, text.Size)
	if err != nil {
		return 0, err
	}
	hot := steeringSite{line.File, line.Line}
	if !entryHasSourceSite(ast, fn, hot) {
		return 0, fmt.Errorf("stall hotspot %s:%d does not name an unambiguous source site in the PTX entry", hot.File, hot.Line)
	}
	budgets := make(map[steeringSite]int, len(s.Budgets))
	for _, b := range s.Budgets {
		if b.File == "" || b.File != path.Base(b.File) || b.Line <= 0 || b.MaxRegisters < 1 || b.MaxRegisters > 255 ||
			budgets[b.steeringSite] != 0 {
			return 0, fmt.Errorf("register steering contains an invalid or duplicate source-site budget")
		}
		budgets[b.steeringSite] = b.MaxRegisters
	}
	selected := budgets[hot]
	if selected == 0 {
		return 0, fmt.Errorf("no authorized register budget for stall hotspot %s:%d", hot.File, hot.Line)
	}
	resources, err := sass.InspectCubin(cubin)
	if err != nil {
		return 0, fmt.Errorf("read steered cubin resources: %w", err)
	}
	for _, r := range resources {
		if r.Name == fn.Name && r.RegisterAllocation == sass.RegisterAllocationPresent && r.Registers > selected {
			plan.HotLine = line
			return selected, nil
		}
	}
	return 0, fmt.Errorf("stall hotspot budget does not lower the compiled register allocation")
}

func validateSteeringHotspot(m *stallmap.Map, size uint64) (*stallmap.Line, error) {
	type samples struct {
		count    uint64
		stalls   uint64
		pcs      map[uint64]bool
		byReason map[string]uint64
	}
	sites := map[steeringSite]samples{}
	offsets := map[uint64]bool{}
	var total, unlocated, unlocatedStalls uint64
	for _, pc := range m.PCs {
		if offsets[pc.Offset] || pc.Offset >= size || pc.Offset%16 != 0 || pc.Opcode == "" || pc.Samples > math.MaxUint64-total {
			return nil, fmt.Errorf("invalid stall-map PC at %#x for executable entry", pc.Offset)
		}
		var reasons uint64
		for _, count := range pc.Stalls {
			if count > pc.Samples-reasons {
				return nil, fmt.Errorf("stall-map reasons exceed PC sample count")
			}
			reasons += count
		}
		if reasons != pc.Samples {
			return nil, fmt.Errorf("stall-map reasons do not cover PC samples")
		}
		stalls := pc.Samples - pc.Stalls["selected"]
		offsets[pc.Offset] = true
		total += pc.Samples
		if pc.File == "" || pc.Line <= 0 {
			unlocated += pc.Samples
			unlocatedStalls += stalls
			continue
		}
		key := steeringSite{pc.File, pc.Line}
		v := sites[key]
		if v.pcs == nil {
			v.pcs = map[uint64]bool{}
			v.byReason = map[string]uint64{}
		}
		for reason, count := range pc.Stalls {
			v.byReason[reason] += count
		}
		v.pcs[pc.Offset] = true
		v.count += pc.Samples
		v.stalls += stalls
		sites[key] = v
	}
	if total == 0 || total != m.TotalSamples || unlocated != m.UnlocatedSamples || len(sites) == 0 {
		return nil, fmt.Errorf("stall-map totals do not attest a sampled source site")
	}
	var hot *stallmap.Line
	var peak, runnerUp uint64
	for _, l := range m.Lines {
		key := steeringSite{l.File, l.Line}
		v, ok := sites[key]
		if !ok || v.count != l.Samples {
			return nil, fmt.Errorf("stall-map line totals disagree with PC samples")
		}
		if !maps.Equal(l.Stalls, v.byReason) {
			return nil, fmt.Errorf("stall-map line reasons disagree with PC samples")
		}
		l.Top = ""
		var topCount uint64
		for reason, count := range v.byReason {
			if reason != "selected" && count > 0 && (count > topCount || count == topCount && reason < l.Top) {
				l.Top, topCount = reason, count
			}
		}
		for _, pc := range l.PCs {
			if !v.pcs[pc] {
				return nil, fmt.Errorf("stall-map line has an unknown or duplicate PC")
			}
			delete(v.pcs, pc)
		}
		if len(v.pcs) != 0 {
			return nil, fmt.Errorf("stall-map line omits sampled PCs")
		}
		delete(sites, key)
		switch {
		case v.stalls > peak:
			hot, peak, runnerUp = &l, v.stalls, peak
		default:
			runnerUp = max(runnerUp, v.stalls)
		}
	}
	if len(sites) != 0 || peak-runnerUp <= unlocatedStalls {
		return nil, fmt.Errorf("stall-map hotspot is incomplete, tied or obscured by unlocated samples")
	}
	return hot, nil
}

func entryHasSourceSite(ast *ptxast.Module, fn *ptxast.Func, site steeringSite) bool {
	var index int
	var seen bool
	indices := map[int]bool{}
	for _, decl := range ast.Decls {
		file, ok := decl.(*ptxast.File)
		if !ok {
			continue
		}
		if indices[file.Index] {
			return false
		}
		indices[file.Index] = true
		if path.Base(file.Name) == site.File {
			if seen {
				return false
			}
			index, seen = file.Index, true
		}
	}
	var matching bool
	return seen && blockHasSourceSite(fn.Body, index, site.Line, &matching)
}

func blockHasSourceSite(body *ptxast.Block, file, line int, matching *bool) bool {
	for _, stmt := range body.Stmts {
		switch stmt := stmt.(type) {
		case *ptxast.Instr:
			if *matching {
				return true
			}
		case *ptxast.Block:
			if blockHasSourceSite(stmt, file, line, matching) {
				return true
			}
		case *ptxast.Directive:
			if stmt.Name != ".loc" {
				continue
			}
			fields := strings.Fields(stmt.Args)
			*matching = len(fields) >= 3 && fields[0] == strconv.Itoa(file) && fields[1] == strconv.Itoa(line)
		}
	}
	return false
}
