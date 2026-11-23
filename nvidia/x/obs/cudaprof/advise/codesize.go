package advise

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// AnalyzeWithCodeSize runs Analyze and reports timed kernels whose retained
// ELF text section exceeds maxTextBytes. Zero disables the size check.
func AnalyzeWithCodeSize(cap *obsprofcore.Capture, maxTextBytes uint64) (*Report, error) {
	return analyzeWithCodeSize(cap, nil, readPTX(cap), maxTextBytes)
}

func auditCodeSize(report *Report, images []kernelImage, times map[string]int64, unread map[string]string, maxTextBytes uint64) {
	if maxTextBytes == 0 {
		return
	}
	for _, img := range images {
		if img.readErr != nil {
			continue
		}
		f, err := elf.OpenCubin(bytes.NewReader(img.cubin))
		if err != nil {
			continue
		}
		ks, err := elf.Kernels(f)
		if err == nil {
			for _, k := range ks {
				loc := Location{Kernel: k.Name, Module: img.module(k.Name)}
				if !img.answers(k.Name) || times[loc.kernelKey()] <= 0 || unread[k.Name] != "" {
					continue
				}
				s := f.Section(".text." + k.Name)
				if s == nil || s.Size <= maxTextBytes {
					continue
				}
				report.Items = append(report.Items, Item{
					Rule: "code-size", Severity: SeverityCost, Category: CategoryArchitecture, EvidenceLevel: EvidenceObserved, Location: loc,
					Finding:                  fmt.Sprintf("Kernel %q has %d bytes of ELF text, above the %d-byte screening threshold.", k.Name, s.Size, maxTextBytes),
					ActionableRecommendation: "Inspect hot instruction regions before reducing code size.",
					NextMeasurement:          "Compare matched kernel timings and instruction fetch stalls before and after a size reduction.",
				})
			}
		}
		f.Close()
	}
}
