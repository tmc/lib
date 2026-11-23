package advise

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAdvice_CUBINResourceOccupancyAndTargetDisambiguation(t *testing.T) {

	var nv1, nv2, nv3 bytes.Buffer

	// spilling_kernel
	nv1.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
	binary.Write(&nv1, binary.LittleEndian, uint32(48))
	nv1.Write([]byte{0x04, sass.EIATTR_FRAME_SIZE, 0x04, 0x00})
	binary.Write(&nv1, binary.LittleEndian, uint32(256))

	// reg_limited_kernel
	nv2.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
	binary.Write(&nv2, binary.LittleEndian, uint32(80))
	nv2.Write([]byte{0x04, sass.EIATTR_REQ_NTID, 0x0c, 0x00})
	binary.Write(&nv2, binary.LittleEndian, uint32(128))
	binary.Write(&nv2, binary.LittleEndian, uint32(1))
	binary.Write(&nv2, binary.LittleEndian, uint32(1))

	// smem_limited_kernel
	nv3.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
	binary.Write(&nv3, binary.LittleEndian, uint32(24))
	nv3.Write([]byte{0x04, sass.EIATTR_REQ_NTID, 0x0c, 0x00})
	binary.Write(&nv3, binary.LittleEndian, uint32(256))
	binary.Write(&nv3, binary.LittleEndian, uint32(1))
	binary.Write(&nv3, binary.LittleEndian, uint32(1))
	nv3.Write([]byte{0x04, sass.EIATTR_SHARED_SIZE_SYSMEM, 0x04, 0x00})
	binary.Write(&nv3, binary.LittleEndian, uint32(65536))

	sections := map[string][]byte{
		".text.spilling_kernel":        make([]byte, 32),
		".nv.info.spilling_kernel":     nv1.Bytes(),
		".text.reg_limited_kernel":     make([]byte, 32),
		".nv.info.reg_limited_kernel":  nv2.Bytes(),
		".text.smem_limited_kernel":    make([]byte, 32),
		".nv.info.smem_limited_kernel": nv3.Bytes(),
	}

	cubinBytes := synthesizeTestELFForAdvise(sections)

	tests := []struct {
		name         string
		targetArch   string
		wantKernel   string
		wantFinding  string
		wantRec      string
		wantSeverity Severity
		wantEvidence EvidenceLevel
		wantCaveat   bool // recommendation is derived from an occupancy figure
	}{
		{
			name:         "observed_frame_allocation",
			targetArch:   "sm_121a",
			wantKernel:   "spilling_kernel",
			wantFinding:  "allocates 256 bytes of local stack frame per thread in CUBIN ELF (EIATTR_FRAME_SIZE)",
			wantRec:      "Measure dynamic local reads and writes",
			wantSeverity: SeverityContext,
			wantEvidence: EvidenceObserved,
			wantCaveat:   false, // observed allocation is not a measured cost or residency figure
		},
		{
			name:         "blackwell_sm121_reg_cliff",
			targetArch:   "sm_121a",
			wantKernel:   "reg_limited_kernel",
			wantFinding:  "Microarchitecture theoretical occupancy on sm_121 for kernel \"reg_limited_kernel\"",
			wantRec:      "Register file capacity (65536 regs/SM) limits residency",
			wantSeverity: SeverityContext,
			wantEvidence: EvidenceSuspected,
			wantCaveat:   true,
		},
		{
			name:         "hopper_sm90_target_disambiguation",
			targetArch:   "sm_90a",
			wantKernel:   "reg_limited_kernel",
			wantFinding:  "Microarchitecture theoretical occupancy on sm_90 for kernel \"reg_limited_kernel\"",
			wantRec:      "Register file capacity (65536 regs/SM) limits residency",
			wantSeverity: SeverityContext,
			wantEvidence: EvidenceSuspected,
			wantCaveat:   true,
		},
		{
			name:         "smem_capacity_limit",
			targetArch:   "sm_121a",
			wantKernel:   "smem_limited_kernel",
			wantFinding:  "constrained by shared_memory",
			wantRec:      "Static shared memory (65536 bytes/block) limits residency",
			wantSeverity: SeverityContext,
			wantEvidence: EvidenceSuspected,
			wantCaveat:   true,
		},
	}

	for _, arch := range []string{"", "sm_61", "unrecognized"} {
		t.Run("unsupported/"+arch, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(`{"architecture":"` + arch + `"}`),
				Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
				Files:    map[string][]byte{"kernels.cubin": cubinBytes},
			}
			var report Report
			resources, _ := kernelResources([]kernelImage{{cubin: cubinBytes}})
			auditCUBINResourceOccupancy(cap, &report, resources, nil, nil, nil)
			var frameFound bool
			for _, item := range report.Items {
				if strings.Contains(item.Finding, "Microarchitecture theoretical occupancy") {
					t.Errorf("unknown architecture produced occupancy advice: %s", item.Finding)
				}
				if strings.Contains(item.Finding, "allocates 256 bytes of local stack frame") {
					frameFound = true
				}
			}
			if !frameFound {
				t.Error("unknown architecture suppressed the observed stack frame")
			}
		})
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(`{"architecture":"` + tt.targetArch + `"}`),
				Code: obsprofcore.CodeFiles{
					CUBIN: "kernels.cubin",
				},
				Files: map[string][]byte{
					"kernels.cubin": cubinBytes,
				},
			}

			report, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze failed: %v", err)
			}

			var found bool
			for _, item := range findings(report) {
				if item.Location.Kernel == tt.wantKernel &&
					item.Severity == tt.wantSeverity &&
					strings.Contains(item.Finding, tt.wantFinding) {
					found = true
					if tt.wantEvidence != "" && item.EvidenceLevel != tt.wantEvidence {
						t.Errorf("evidence = %q, want %q", item.EvidenceLevel, tt.wantEvidence)
					}
					if !strings.Contains(item.ActionableRecommendation, tt.wantRec) {
						t.Errorf("recommendation = %q, want containing %q", item.ActionableRecommendation, tt.wantRec)
					}
					if got := strings.Contains(item.ActionableRecommendation, occupancyCaveat); got != tt.wantCaveat {
						t.Errorf("occupancyCaveat present = %v, want %v in %q", got, tt.wantCaveat, item.ActionableRecommendation)
					}
					break
				}
			}
			if !found {
				t.Errorf("did not find expected item for kernel %q with finding containing %q, severity %s; got report: %+v",
					tt.wantKernel, tt.wantFinding, tt.wantSeverity, report.Items)
			}
		})
	}
}

// These are CPU model controls, not admitted hardware measurements.
func TestOccupancyJointLimitsAndUnknownInputs(t *testing.T) {
	tests := []struct {
		name                                              string
		registers, shared, requiredThreads, launchThreads int
		want                                              []string
		absent                                            []string
	}{
		{
			name: "joint register and shared limits", registers: 128, shared: 112656, requiredThreads: 256,
			want:   []string{"<=80 GPRs still models 2 blocks/SM", "other known resource limits prevent 3 blocks/SM", "Register reduction alone is insufficient", "dynamic shared memory is unknown and excluded", "CUBIN required dimensions"},
			absent: []string{"would allow 3 blocks/SM", "could model 3 blocks/SM", "<=85 GPRs"},
		},
		{
			name: "register-only static counterfactual is conditional", registers: 128, requiredThreads: 256,
			want:   []string{"<=80 GPRs could model 3 blocks/SM", "same known static inputs", "dynamic shared memory is unknown and excluded", "sufficient grid work"},
			absent: []string{"would allow 3 blocks/SM", "Register reduction alone is insufficient"},
		},
		{
			name: "allocation granularity", registers: 85, shared: 77824, requiredThreads: 256,
			want:   []string{"from 85 to <=80 GPRs could model 3 blocks/SM"},
			absent: []string{"to <=85 GPRs"},
		},
		{
			name: "recorded block overrides required metadata", registers: 128, requiredThreads: 128, launchThreads: 256,
			want:   []string{"256 threads/block (recorded launch)", "<=80 GPRs could model 3 blocks/SM"},
			absent: []string{"128 threads/block", "assumed default"},
		},
		{
			name: "missing block metadata", registers: 128,
			want: []string{"128 threads/block (assumed default; actual block geometry unknown)", "Conditional static-resource model", "dynamic shared memory is unknown and excluded", "not achieved or complete launch residency"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			k := kernelResource{KernelResourceInfo: sass.KernelResourceInfo{Name: "cpu_model", Registers: tt.registers, SharedMemBytes: tt.shared}}
			if tt.requiredThreads > 0 {
				k.ReqNTID = [3]int{tt.requiredThreads, 1, 1}
			}
			var launches map[string]launchRecord
			if tt.launchThreads > 0 {
				launches = map[string]launchRecord{"cpu_model": {BlockThreads: tt.launchThreads}}
			}
			var report Report
			auditCUBINResourceOccupancy(&obsprofcore.Capture{Metadata: []byte(`{"architecture":"sm_90"}`)}, &report, []kernelResource{k}, launches, nil, nil)
			var item *Item
			for i := range report.Items {
				if report.Items[i].Rule == "occupancy" {
					item = &report.Items[i]
				}
			}
			if item == nil {
				t.Fatal("missing conditional occupancy finding")
			}
			text := item.Finding + " " + item.ActionableRecommendation
			for _, want := range tt.want {
				if !strings.Contains(text, want) {
					t.Errorf("missing %q in %s", want, text)
				}
			}
			for _, absent := range tt.absent {
				if strings.Contains(text, absent) {
					t.Errorf("unqualified claim %q in %s", absent, text)
				}
			}
			if !strings.Contains(item.NextMeasurement, "dynamic shared bytes") {
				t.Errorf("next measurement omits missing dynamic input: %s", item.NextMeasurement)
			}
			if item.EvidenceLevel != EvidenceSuspected {
				t.Errorf("evidence %s, want suspected", item.EvidenceLevel)
			}
		})
	}
}

func TestFrameAllocationIsNotDynamicSpillEvidence(t *testing.T) {
	for _, tt := range []struct {
		name  string
		frame int
	}{
		{"no allocation", 0},
		{"observed allocation", 256},
		{"small observed allocation", 32},
	} {
		t.Run(tt.name, func(t *testing.T) {
			info := kernelResource{KernelResourceInfo: sass.KernelResourceInfo{Name: "cpu_frame", FrameSizeBytes: tt.frame}}
			var report Report
			auditCUBINResourceOccupancy(&obsprofcore.Capture{}, &report, []kernelResource{info}, nil, nil, nil)
			if tt.frame == 0 {
				if len(report.Items) != 0 {
					t.Fatalf("zero allocation produced finding: %+v", report.Items)
				}
				return
			}
			if len(report.Items) != 1 {
				t.Fatalf("got %d allocation findings, want 1", len(report.Items))
			}
			item := report.Items[0]
			if item.EvidenceLevel != EvidenceObserved || item.Severity != SeverityContext || !item.NoRuntimeAttribution {
				t.Fatalf("static allocation misclassified: %+v", item)
			}
			if !strings.Contains(item.Finding, "does not establish register spilling") {
				t.Errorf("allocation limit missing: %s", item.Finding)
			}
			for _, claim := range []string{"causing spills", "eliminate local memory stack frame spills", fastMathLead} {
				if strings.Contains(item.Finding+item.ActionableRecommendation, claim) {
					t.Errorf("unsupported allocation claim %q", claim)
				}
			}
			for _, measurement := range []string{"spill-load/store diagnostics", "dynamic local-load and local-store traffic", "matched-case timing"} {
				if !strings.Contains(item.NextMeasurement, measurement) {
					t.Errorf("missing concrete measurement %q: %s", measurement, item.NextMeasurement)
				}
			}
		})
	}
}

func TestFrameAllocationReportDoesNotAcquireMeasuredCost(t *testing.T) {
	// Supplied CPU records exercise the consumer, not native hardware evidence.
	cap, source := consumerCapture(1_000_000)
	var nv bytes.Buffer
	nv.Write([]byte{0x04, sass.EIATTR_FRAME_SIZE, 0x04, 0x00})
	binary.Write(&nv, binary.LittleEndian, uint32(256))
	cap.Code.CUBIN = "frame.cubin"
	cap.Files["frame.cubin"] = synthesizeTestELFForAdvise(map[string][]byte{
		".text.kernel": make([]byte, 32), ".nv.info.kernel": nv.Bytes(),
	})
	source.Identity.ArtifactDigest = fmt.Sprintf("%x", sha256.Sum256(cap.Files["frame.cubin"]))
	report, err := AnalyzeWithEvidence(cap, source)
	if err != nil {
		t.Fatal(err)
	}
	check := func(r *Report) {
		t.Helper()
		count := 0
		for _, item := range findings(r) {
			if !strings.Contains(item.Finding, "EIATTR_FRAME_SIZE") {
				continue
			}
			count++
			assertNoRuntimeAttribution(t, item)
			if !strings.Contains(item.Finding, "allocates 256 bytes of local stack frame per thread") || item.EvidenceLevel != EvidenceObserved {
				t.Fatalf("observed quantity lost: %+v", item)
			}
			if item.Severity != SeverityContext || gapSection(item) != gapNoTerm {
				t.Fatalf("allocation acquired ranked cost: %+v", item)
			}
		}
		if count != 1 {
			t.Fatalf("got %d allocation findings, want 1", count)
		}
	}
	check(report)
	report.RankAgainst(testBaseline{})
	check(report)
	raw, err := report.JSON()
	if err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		Items []Item `json:"items"`
	}
	if err := json.Unmarshal([]byte(raw), &decoded); err != nil {
		t.Fatal(err)
	}
	round := &Report{Items: decoded.Items}
	round.RankAgainst(testBaseline{})
	check(round)
	// A distinct normal finding on the same timed input still retains evidence.
	normal := consumerFinding(t, cap, &source)
	if normal.NoRuntimeAttribution || normal.DeviceTimeNanos == 0 || normal.ClassifiedShare.Record().Class != obsevidence.Derived {
		t.Fatalf("normal measured control lost: %+v", normal)
	}
}

// TestAdvice_LegacyCUBINResources checks that a CUBIN as nvcc 12.9 writes
// it, with the toolkit version 129 in e_version, still yields .nv.info
// findings, and that an image whose resources cannot be read is named in the
// report rather than skipped.
func TestAdvice_LegacyCUBINResources(t *testing.T) {
	var nv bytes.Buffer
	nv.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
	binary.Write(&nv, binary.LittleEndian, uint32(48))
	nv.Write([]byte{0x04, sass.EIATTR_FRAME_SIZE, 0x04, 0x00})
	binary.Write(&nv, binary.LittleEndian, uint32(256))
	cubin := synthesizeTestELFForAdvise(map[string][]byte{
		".text.spilling_kernel":    make([]byte, 32),
		".nv.info.spilling_kernel": nv.Bytes(),
	})
	cubin[7] = 0x33                                  // EI_OSABI
	cubin[8] = 7                                     // EI_ABIVERSION
	binary.LittleEndian.PutUint32(cubin[20:24], 129) // nvcc 12.9

	tests := []struct {
		name       string
		cubin      []byte
		wantFrame  bool
		wantUnread bool
	}{
		{"legacy e_version", cubin, true, false},
		{"truncated", cubin[:64], false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(`{"architecture":"sm_89"}`),
				Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
				Files:    map[string][]byte{"kernels.cubin": tt.cubin},
			}
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var frame bool
			for _, item := range report.Items {
				if item.Location.Kernel == "spilling_kernel" && strings.Contains(item.Finding, "allocates 256 bytes of local stack frame") {
					frame = true
				}
			}
			if frame != tt.wantFrame {
				t.Errorf("stack frame finding = %v, want %v; items: %+v", frame, tt.wantFrame, report.Items)
			}
			if got := len(report.ResourcesUnread) > 0; got != tt.wantUnread {
				t.Errorf("ResourcesUnread = %q, want unread %v", report.ResourcesUnread, tt.wantUnread)
			}
			if got := strings.Contains(report.Markdown(), "Kernel resources unread"); got != tt.wantUnread {
				t.Errorf("Markdown names unread resources = %v, want %v", got, tt.wantUnread)
			}
		})
	}
}

// TestAdvice_PressureUnread checks that when nvdisasm cannot produce live
// register counts for an image, the report says the register-pressure audits
// were skipped rather than reporting nothing for them.
func TestAdvice_PressureUnread(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX subprocess fixture")
	}
	// The fake logs each call so the test can tell that pass 2 reached it.
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	calls := filepath.Join(dir, "calls")
	script := `#!/bin/sh
echo "$*" >> '` + calls + `'
for arg do
    if [ "$arg" = "--print-life-ranges" ]; then
        printf 'nvdisasm fatal : Std Elf' >&2
        exit 1
    fi
done
printf '.section .text.k,"ax",@progbits\nk:\n/*0000*/ STL [R1], R2 ;\n/*0010*/ EXIT ;\n'
`
	if err := os.Mkdir(bin, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nvdisasm"), []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	// A toolkit root named by the environment is searched before the
	// installed toolkits, which are searched before PATH. Naming the fixture
	// both ways selects it whether or not the host has a real nvdisasm.
	t.Setenv("CUDA_HOME", dir)
	t.Setenv("CUDA_PATH", "")
	t.Setenv("CUDA_ROOT", "")
	t.Setenv("PATH", bin)
	cubin := synthesizeTestELFForAdvise(map[string][]byte{".text.k": make([]byte, 32)})
	cap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_89"}`),
		Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
		Files:    map[string][]byte{"kernels.cubin": cubin},
	}
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	if len(report.PressureUnread) != 1 || !strings.Contains(report.PressureUnread[0], "pass 2") {
		t.Errorf("PressureUnread = %q, want the pass 2 failure", report.PressureUnread)
	}
	if !strings.Contains(report.Markdown(), "gpr-cliff, gpr-limit and ugpr were skipped") {
		t.Error("Markdown does not say the register-pressure audits were skipped")
	}
	log, err := os.ReadFile(calls)
	if err != nil {
		t.Fatalf("fake nvdisasm was not run: %v", err)
	}
	if !strings.Contains(string(log), "--print-life-ranges") {
		t.Errorf("fake nvdisasm calls:\n%s\nwant a pass 2 call with --print-life-ranges", log)
	}
}

func TestTheoreticalOccupancyHasNoRuntimeAttribution(t *testing.T) {
	const measuredNanos = 7 * ms
	const totalNanos = 42 * ms
	cap := &obsprofcore.Capture{Metadata: []byte(`{"architecture":"sm_121"}`)}
	report := &Report{Items: []Item{{
		Rule: "timing-control", Severity: SeverityCost, Category: CategoryKernel,
		EvidenceLevel: EvidenceObserved, Location: Location{Kernel: "gemm_measured"},
		DeviceTimeNanos: measuredNanos,
	}}}
	infos := []kernelResource{
		{KernelResourceInfo: sass.KernelResourceInfo{Name: "gemm_w13", Registers: 61}},
		{KernelResourceInfo: sass.KernelResourceInfo{Name: "gemm_w2", Registers: 54}},
	}
	launches := map[string]launchRecord{
		"gemm_w13": {BlockThreads: 32},
		"gemm_w2":  {BlockThreads: 32},
	}
	auditCUBINResourceOccupancy(cap, report, infos, launches, nil, nil)
	finalizeAndRankFindings(report, map[string]int64{
		"gemm_w13": 24 * ms, "gemm_w2": 11 * ms, "gemm_measured": measuredNanos,
	}, totalNanos)
	check := func(wantGap bool) {
		t.Helper()
		first := report.Items[0]
		if first.Rule != "timing-control" || first.DeviceTimeNanos != measuredNanos ||
			first.ShareOfProfile != float64(measuredNanos)/float64(totalNanos)*100 ||
			(first.Gap != nil) != wantGap || wantGap && first.Gap.BoundNanos != measuredNanos {
			t.Fatalf("measured control changed: %+v", first)
		}
		var n int
		for _, item := range findings(report) {
			if item.Rule != "occupancy" {
				continue
			}
			n++
			assertNoRuntimeAttribution(t, item)
			if item.Severity != SeverityContext || item.EvidenceLevel != EvidenceSuspected ||
				!strings.Contains(item.Finding, "50.0% (24/48 active warps") ||
				!strings.Contains(item.NextMeasurement, "A/B wall-clock timing") {
				t.Errorf("theoretical residency model or scope changed: %+v", item)
			}
		}
		if n != len(infos) {
			t.Fatalf("non-attributed occupancy findings = %d, want %d", n, len(infos))
		}
	}
	check(false)
	report.RankAgainst(testBaseline{})
	check(true)
}
