package egservecmd

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/attn"
)

func TestMultiArchComparisonBuild(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	if len(iters) == 0 {
		t.Fatal("expected non-empty simple iterations")
	}

	promoted := iters[len(iters)-1]
	rep, err := BuildMultiArchComparison(promoted)
	if err != nil {
		t.Fatalf("BuildMultiArchComparison: %v", err)
	}
	if rep.SourceIteration != promoted.Iteration {
		t.Errorf("SourceIteration = %d, want %d", rep.SourceIteration, promoted.Iteration)
	}
	if rep.SourcePhase != promoted.Phase {
		t.Errorf("SourcePhase = %q, want %q", rep.SourcePhase, promoted.Phase)
	}
	if rep.KernelName != promoted.KernelName {
		t.Errorf("KernelName = %q, want %q", rep.KernelName, promoted.KernelName)
	}

	wantArchs := []string{"sm_90a", "sm_100a", "sm_121a", "sm_130a"}
	if len(rep.Targets) != len(wantArchs) {
		t.Fatalf("len(Targets) = %d, want %d", len(rep.Targets), len(wantArchs))
	}
	for i, tgt := range rep.Targets {
		if tgt.Arch != wantArchs[i] {
			t.Errorf("Targets[%d].Arch = %q, want %q", i, tgt.Arch, wantArchs[i])
		}
		if !slices.Equal(tgt.CUDALines, promoted.CUDALines) {
			t.Errorf("%s: CUDALines differ from the iteration's", tgt.Arch)
		}
		if tgt.Arch == "sm_130a" {
			if !strings.Contains(tgt.Unavailable, "no toolkit for this target") || tgt.PTXSnippet != "" || len(tgt.SASSInsts) != 0 || tgt.RegistersPerThread != 0 {
				t.Errorf("sm_130a = %+v; want no listing and a no-toolkit reason", tgt)
			}
			continue
		}
		if tgt.Unavailable != "" {
			t.Errorf("%s: Unavailable = %q", tgt.Arch, tgt.Unavailable)
		}
		if !strings.Contains(tgt.Toolkit, "release 13.4") {
			t.Errorf("%s: Toolkit = %q, want the recorded CUDA 13.4", tgt.Arch, tgt.Toolkit)
		}
		if tgt.RegistersPerThread <= 0 || tgt.PTXSnippet == "" || len(tgt.SASSInsts) == 0 {
			t.Errorf("%s: regs %d, %d PTX bytes, %d SASS instructions; want all recorded", tgt.Arch, tgt.RegistersPerThread, len(tgt.PTXSnippet), len(tgt.SASSInsts))
		}
	}

	// An edited candidate was not the source compiled.
	edited := promoted
	edited.CUDALines = append(slices.Clone(promoted.CUDALines), "// edited")
	r, err := BuildMultiArchComparison(edited)
	if err != nil {
		t.Fatal(err)
	}
	for _, tgt := range r.Targets {
		if tgt.Unavailable == "" || len(tgt.SASSInsts) != 0 {
			t.Errorf("edited %s: Unavailable = %q, %d SASS instructions; want no listing", tgt.Arch, tgt.Unavailable, len(tgt.SASSInsts))
		}
	}
}

// TestMultiArchRecordCurrent checks that testdata/multiarch.txtar was
// compiled from the current kernelstream source. If it fails, run go
// generate on a host with CUDA 13.4.
func TestMultiArchRecordCurrent(t *testing.T) {
	rec, err := loadMultiarch()
	if err != nil {
		t.Fatal(err)
	}
	sum := fmt.Sprintf("%x", sha256.Sum256([]byte(attn.KernelStreamTU(attn.KernelStreamCandidates()))))
	if rec.sourceSum != sum {
		t.Errorf("recorded source sha256 %s, current %s", rec.sourceSum, sum)
	}
}

// TestParseRecordedSASS checks the nvdisasm -c line parser on lines from
// testdata/multiarch.txtar.
func TestParseRecordedSASS(t *testing.T) {
	got := parseRecordedSASS("/*0010*/                   S2R R2, SR_TID.X ;\n/*00a0*/              @!P0 LEA.HI R13, R2, UR6, RZ, 0x1d ;\n")
	want := []AnnotatedSASSInst{
		{PC: 0x10, Mnemonic: "S2R", Operands: "R2, SR_TID.X"},
		{PC: 0xa0, Mnemonic: "@!P0 LEA.HI", Operands: "R13, R2, UR6, RZ, 0x1d"},
	}
	if !slices.Equal(got, want) {
		t.Errorf("parseRecordedSASS = %+v, want %+v", got, want)
	}
}

func TestMultiArchHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v1/kernels/multiarch?iter=23", nil)
	rec := httptest.NewRecorder()
	srv.handleKernelsMultiArch(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("handleKernelsMultiArch status = %d, want 200 (body: %s)", rec.Code, rec.Body.String())
	}

	var rep MultiArchComparisonReport
	if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if rep.SourceIteration != 23 {
		t.Errorf("SourceIteration = %d, want 23", rep.SourceIteration)
	}
	if len(rep.Targets) != 4 {
		t.Fatalf("len(Targets) = %d, want 4", len(rep.Targets))
	}

	// Verify POST is rejected with 405 Method Not Allowed.
	postReq := httptest.NewRequest(http.MethodPost, "/v1/kernels/multiarch", nil)
	postRec := httptest.NewRecorder()
	srv.handleKernelsMultiArch(postRec, postReq)
	if postRec.Code != http.StatusMethodNotAllowed {
		t.Errorf("POST handleKernelsMultiArch status = %d, want %d", postRec.Code, http.StatusMethodNotAllowed)
	}
}
