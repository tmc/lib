package advise

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"reflect"
	"strings"
	"testing"
)

func TestParsedPTXHelpers(t *testing.T) {
	tests := []struct {
		name string
		cap  *obsprofcore.Capture
	}{
		{"nil", nil},
		{"missing", &obsprofcore.Capture{}},
		{"metadata", &obsprofcore.Capture{Metadata: json.RawMessage(`{"architecture":"sm_90a","sm_count":132}`)}},
		{"ptx precedence", &obsprofcore.Capture{Files: map[string][]byte{"kernels.ptx": []byte(".version 8.0\n.target sm_90a\n.address_size 64\n.visible .entry work() .maxntid 32, 1, 1 { ret; }\n")}, Metadata: json.RawMessage(`{"architecture":"sm_80"}`)}},
		{"failed PTX metadata fallback", &obsprofcore.Capture{Files: map[string][]byte{"kernels.ptx": []byte(".version 8.0\n.target sm_90a\n" + strings.Repeat("x", (1<<20)+1))}, Metadata: json.RawMessage(`{"architecture":"sm_80"}`)}},
		{"sass fallback", &obsprofcore.Capture{Files: map[string][]byte{"kernels.sass": []byte("code for sm_90a\nFunction : work\n/*0000*/ EXIT;\n")}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parsed := readPTX(tt.cap)
			if got, want := archFromParsedPTX(tt.cap, parsed), parseArchFromCapture(tt.cap); got != want {
				t.Fatalf("architecture %q, want %q", got, want)
			}
			if got, want := extractLaunchesWithPTX(tt.cap, parsed), extractLaunches(tt.cap); !reflect.DeepEqual(got, want) {
				t.Fatalf("launches differ: %+v, %+v", got, want)
			}
			a, b := determineSMCountWithPTX(tt.cap, parsed)
			c, d := determineSMCount(tt.cap)
			if a != c || b != d {
				t.Fatalf("SM count differs")
			}
			w, n, ok := determineDeviceLimitsWithPTX(tt.cap, parsed)
			x, y, other := determineDeviceLimits(tt.cap)
			if w != x || n != y || ok != other {
				t.Fatalf("device limits differ")
			}
			left, right := &Report{}, &Report{}
			auditLaunchGeometryWithPTX(tt.cap, left, parsed)
			auditLaunchGeometry(tt.cap, right)
			if !reflect.DeepEqual(left, right) {
				t.Fatalf("geometry output differs")
			}
		})
	}
}

func TestParsedPTXIsPerAnalysis(t *testing.T) {
	cap := &obsprofcore.Capture{Files: map[string][]byte{"kernels.ptx": []byte(".version 8.0\n.target sm_90a\n.address_size 64\n")}}
	first := readPTX(cap)
	if first.module == nil || first.module.Target != "sm_90a" {
		t.Fatal("first target not parsed")
	}
	cap.Files["kernels.ptx"] = []byte(".version 7.0\n.target sm_80\n.address_size 64\n")
	second := readPTX(cap)
	if second.module == nil || second.module.Target != "sm_80" || first.module.Target != "sm_90a" {
		t.Fatal("parse state leaked between analyses")
	}
	// An absent/failed parse is a completed result. Helpers must not retry it
	// against the valid attachment and invent different target/launch facts.
	empty := parsedPTX{}
	if got := archFromParsedPTX(cap, empty); got != "" {
		t.Fatalf("reparsed target %q", got)
	}
	if got := extractLaunchesWithPTX(cap, empty); len(got) != 0 {
		t.Fatalf("reparsed launches: %+v", got)
	}
}

func TestAnalyzePTXReuseKeepsIndependentInputs(t *testing.T) {
	makeCap := func(target string) *obsprofcore.Capture {
		return &obsprofcore.Capture{Files: map[string][]byte{"kernels.ptx": []byte(".version 8.0\n.target " + target + "\n.address_size 64\n.visible .entry work() .maxntid 32, 1, 1 { ret; }\n")}}
	}
	first, err := Analyze(makeCap("sm_90a"))
	if err != nil {
		t.Fatal(err)
	}
	second, err := Analyze(makeCap("sm_80"))
	if err != nil {
		t.Fatal(err)
	}
	if first == second {
		t.Fatal("report identity reused")
	}
	for _, r := range []*Report{first, second} {
		data, err := r.JSON()
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(data, `"time_share"`) {
			t.Fatal("static input acquired a time share")
		}
	}
}
