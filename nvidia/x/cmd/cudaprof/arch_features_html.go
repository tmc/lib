package main

import (
	"bytes"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
)

// kernelFeatureRow summarizes per-SM hardware feature usage for one kernel in
// HTML reports (`cudaprof report -share` and `cudaprof overview -html`).
type kernelFeatureRow struct {
	Kernel    string   `json:"kernel"`
	SM        string   `json:"sm"`
	Used      []string `json:"used,omitempty"`
	Available []string `json:"available,omitempty"`
	Unused    []string `json:"unused,omitempty"`
	Evidence  string   `json:"evidence,omitempty"`
}

func buildKernelFeatureRows(cap *cudaprof.Capture) []kernelFeatureRow {
	if cap == nil {
		return nil
	}
	disasm, arch := captureFeatureDisassembly(cap)
	if disasm == nil || len(disasm.Functions) == 0 || arch == "" {
		return nil
	}
	smemByKernel := make(map[string]int)
	for _, m := range cap.Modules {
		if m.Code.CUBIN == "" {
			continue
		}
		if data := cap.Files[m.Code.CUBIN]; len(data) > 0 {
			if infos, err := sass.ReadKernelInfoBytes(data); err == nil {
				for _, info := range infos {
					if info.SharedMemBytes > smemByKernel[info.Name] {
						smemByKernel[info.Name] = info.SharedMemBytes
					}
				}
			}
		}
	}

	rows := make([]kernelFeatureRow, 0, len(disasm.Functions))
	for _, fn := range disasm.Functions {
		rep := sass.AuditFeatures(arch, fn, sass.FeatureAuditOptions{
			SharedMemBytes: smemByKernel[fn.Name],
		})
		if len(rep.Features) == 0 {
			continue
		}
		row := kernelFeatureRow{
			Kernel: iteration.KernelName(fn.Name),
			SM:     rep.SM,
		}
		var evParts []string
		for _, e := range rep.Used {
			row.Used = append(row.Used, e.Feature.Name)
		}
		for _, e := range rep.Available {
			row.Available = append(row.Available, e.Feature.Name)
		}
		for _, e := range rep.Unused {
			row.Unused = append(row.Unused, e.Feature.Name)
			if e.Evidence != "" {
				evParts = append(evParts, fmt.Sprintf("%s: %s", e.Feature.Name, e.Evidence))
			}
		}
		row.Evidence = strings.Join(evParts, "; ")
		rows = append(rows, row)
	}
	sort.Slice(rows, func(i, j int) bool {
		if len(rows[i].Unused) != len(rows[j].Unused) {
			return len(rows[i].Unused) > len(rows[j].Unused)
		}
		return rows[i].Kernel < rows[j].Kernel
	})
	return rows
}

func captureFeatureDisassembly(cap *cudaprof.Capture) (*sass.Disassembly, string) {
	arch := ""
	if cap.SystemInfo != nil && cap.SystemInfo.SMArch != "" {
		arch = cap.SystemInfo.SMArch
	}
	if data, ok := capturefiles.SASS(cap); ok && len(data) > 0 {
		if disasm, err := sass.ParseString(string(data)); err == nil && len(disasm.Functions) > 0 {
			if arch == "" {
				arch = disasm.Target
			}
			return disasm, arch
		}
	}
	// Fall back to cubin-level native decoding if a cubin is attached.
	var cubinData []byte
	if cap.Code.CUBIN != "" {
		cubinData = cap.Files[cap.Code.CUBIN]
	}
	if len(cubinData) == 0 {
		for _, m := range cap.Modules {
			if m.Code.CUBIN != "" && len(cap.Files[m.Code.CUBIN]) > 0 {
				cubinData = cap.Files[m.Code.CUBIN]
				break
			}
		}
	}
	if len(cubinData) > 0 {
		if arch == "" {
			if sm, err := elfinspect.Arch(bytes.NewReader(cubinData)); err == nil && sm > 0 {
				arch = fmt.Sprintf("sm_%d", sm)
			}
		}
		if infos, err := sass.ReadKernelInfoBytes(cubinData); err == nil {
			disasm := &sass.Disassembly{Target: arch}
			for _, info := range infos {
				if dec, err := sass.DecodeCUBINFunction(cubinData, info.Name); err == nil && dec != nil {
					disasm.Functions = append(disasm.Functions, dec.Functions...)
				}
			}
			if len(disasm.Functions) > 0 {
				return disasm, arch
			}
		}
	}
	return nil, arch
}
