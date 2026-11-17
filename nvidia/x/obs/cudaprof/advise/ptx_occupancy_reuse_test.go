package advise

import (
	"encoding/binary"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	isa_ptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	isa_sass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func resourcePTXCapture(t *testing.T) *obsprofcore.Capture {
	t.Helper()
	attr := []byte{4, isa_sass.EIATTR_REGCOUNT, 4, 0, 0, 0, 0, 0}
	binary.LittleEndian.PutUint32(attr[4:], 119)
	image := synthesizeTestELFForAdvise(map[string][]byte{".text.work": make([]byte, 32), ".nv.info.work": attr})
	cap := &obsprofcore.Capture{Code: obsprofcore.CodeFiles{CUBIN: "work.cubin", PTX: "work.ptx", SASS: "work.sass"}, Files: map[string][]byte{
		"work.cubin": image,
		"work.ptx":   []byte(".version 8.0\n.target sm_90a\n.address_size 64\n.visible .entry work() .maxntid 128, 1, 1 { ret; }\n"),
		// CPU parser fixture with retained pressure avoids all external disassembly.
		"work.sass": []byte("Function : work\n/*0000*/ MOV R1, R2; // | 2 | 0 | 0 | 0 |\n/*0010*/ EXIT; // | 0 | 0 | 0 | 0 |\n"),
	}}
	if _, err := capturefiles.Pressure(cap); err != nil {
		t.Fatal(err)
	}
	images, _ := kernelImages(cap)
	resources, unread := kernelResources(images)
	if len(unread) != 0 || len(resources) != 1 || resources[0].Registers != 119 || resources[0].RegisterAllocation != isa_sass.RegisterAllocationPresent {
		t.Fatalf("resource path not populated: resources=%+v unread=%v", resources, unread)
	}
	return cap
}

func TestAnalyzeCUBINOccupancyUsesCompletedPTX(t *testing.T) {
	cap := resourcePTXCapture(t)
	for _, target := range []string{"sm_80", ""} {
		t.Run(target, func(t *testing.T) {
			parsed := parsedPTX{}
			if target != "" {
				parsed.module = &isa_ptx.Module{Target: target}
			}
			report, err := analyzeWithPTX(cap, nil, parsed)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, item := range report.Items {
				if item.Rule != "occupancy" {
					continue
				}
				found = true
				if target == "" || !strings.Contains(item.Finding, "on "+target+" ") || strings.Contains(item.Finding, "on sm_90a ") {
					t.Fatalf("occupancy reparsed capture target: %+v", item)
				}
			}
			if found != (target != "") {
				t.Fatalf("occupancy found=%v, target=%q", found, target)
			}
		})
	}
}

func TestCUBINOccupancyStandaloneAndSharedParseMatch(t *testing.T) {
	for _, tc := range []struct{ name, ptx, metadata, sass string }{
		{name: "PTX", ptx: ".version 8.0\n.target sm_90a\n.address_size 64\n"},
		{name: "metadata", metadata: `{"architecture":"sm_80"}`},
		{name: "SASS", sass: "code for sm_90a\n"},
		{name: "failed parse", ptx: ".version 8.0\n.target sm_90a\n" + strings.Repeat("x", (1<<20)+1), metadata: `{"architecture":"sm_80"}`},
		{name: "unknown"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{Files: map[string][]byte{"work.ptx": []byte(tc.ptx), "work.sass": []byte(tc.sass)}, Metadata: json.RawMessage(tc.metadata)}
			info := []kernelResource{{KernelResourceInfo: isa_sass.KernelResourceInfo{Name: "work", Registers: 119, RegisterAllocation: isa_sass.RegisterAllocationPresent}}}
			left, right := &Report{}, &Report{}
			auditCUBINResourceOccupancy(cap, left, info, nil, nil, nil)
			auditCUBINResourceOccupancyWithPTX(cap, right, info, nil, nil, nil, readPTX(cap))
			if !reflect.DeepEqual(left, right) {
				t.Fatal("standalone semantics changed")
			}
		})
	}
}
