package traysup

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

func TestApplyPatchCubinVetRejectsBeforeBookingTray(t *testing.T) {
	trayBookings := 0
	var gotChecks []string

	sup := newTestSupervisor(t, Config{
		Tier: TierKernel,
		PatchHook: func(context.Context, int64, PatchRequest) error {
			trayBookings++
			return nil
		},
		CubinVetter: CubinVetFunc(func(_ context.Context, path string, checks []string) (*CubinVetReceipt, error) {
			gotChecks = slices.Clone(checks)
			rec := &CubinVetReceipt{
				Status: "failed",
				Checks: slices.Clone(checks),
				File:   filepath.Base(path),
				SM:     121,
				Target: "sm_121a",
				Findings: []CubinVetFinding{{
					Posn:     "bad.cubin:k",
					Check:    "headroom",
					Severity: "error",
					Kernel:   "k",
					Message:  "shared memory exceeds hardware limit",
				}},
			}
			return rec, &CubinVetError{Receipt: rec, Err: errors.New("blocking headroom error")}
		}),
	})

	rcpt, code, err := sup.ApplyPatch(context.Background(), PatchRequest{
		Who:        "tester",
		KernelPath: "/tmp/bad.cubin",
	})
	if err == nil {
		t.Fatal("ApplyPatch admitted failing cubin")
	}
	if code != http.StatusUnprocessableEntity {
		t.Fatalf("status code = %d, want %d", code, http.StatusUnprocessableEntity)
	}
	if trayBookings != 0 {
		t.Fatalf("PatchHook (tray booking) called %d times on failing cubin, want 0", trayBookings)
	}
	if !slices.Equal(gotChecks, DefaultCubinVetChecks) {
		t.Fatalf("checks = %v, want %v", gotChecks, DefaultCubinVetChecks)
	}
	if rcpt.Result != "rejected" {
		t.Fatalf("receipt result = %q, want rejected", rcpt.Result)
	}
	if rcpt.CubinVet == nil || rcpt.CubinVet.Status != "failed" {
		t.Fatalf("receipt cubin_vet = %+v, want failed receipt", rcpt.CubinVet)
	}
	if !slices.Equal(rcpt.CubinVet.Checks, []string{"features", "headroom", "resources"}) {
		t.Fatalf("receipt cubin_vet checks = %v, want [features headroom resources]", rcpt.CubinVet.Checks)
	}
	if len(rcpt.CubinVet.BlockingFindings()) != 1 {
		t.Fatalf("blocking findings = %d, want 1", len(rcpt.CubinVet.BlockingFindings()))
	}
	if st := sup.Status(); st.ServingGenerationID != 0 {
		t.Fatalf("serving_generation_id = %d, want 0", st.ServingGenerationID)
	}
}

func TestApplyPatchCubinVetPassesAndProceedsToTray(t *testing.T) {
	trayBookings := 0

	sup := newTestSupervisor(t, Config{
		Tier: TierKernel,
		PatchHook: func(context.Context, int64, PatchRequest) error {
			trayBookings++
			return nil
		},
		CubinVetter: CubinVetFunc(func(_ context.Context, path string, checks []string) (*CubinVetReceipt, error) {
			return &CubinVetReceipt{
				Status: "passed",
				Checks: slices.Clone(checks),
				File:   filepath.Base(path),
				SM:     121,
				Target: "sm_121a",
			}, nil
		}),
	})

	rcpt, code, err := sup.ApplyPatch(context.Background(), PatchRequest{
		Who:        "tester",
		KernelPath: "/tmp/good.cubin",
	})
	if err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	if code != http.StatusOK {
		t.Fatalf("status code = %d, want %d", code, http.StatusOK)
	}
	if trayBookings != 1 {
		t.Fatalf("PatchHook (tray booking) called %d times, want 1", trayBookings)
	}
	if rcpt.Result != "ok" {
		t.Fatalf("receipt result = %q, want ok", rcpt.Result)
	}
	if rcpt.CubinVet == nil || rcpt.CubinVet.Status != "passed" {
		t.Fatalf("receipt cubin_vet = %+v, want passed", rcpt.CubinVet)
	}
	if !slices.Equal(rcpt.CubinVet.Checks, []string{"features", "headroom", "resources"}) {
		t.Fatalf("receipt cubin_vet checks = %v, want [features headroom resources]", rcpt.CubinVet.Checks)
	}
	if st := sup.Status(); st.ServingGenerationID != 1 {
		t.Fatalf("serving_generation_id = %d, want 1", st.ServingGenerationID)
	}
}

func TestExecCubinVetter(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell test helper")
	}
	dir := t.TempDir()
	cubin := filepath.Join(dir, "k.cubin")
	if err := os.WriteFile(cubin, []byte("\x7fELF"), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "cudavet")
	script := `#!/bin/sh
echo '{"file":"k.cubin","cubin_sha256":"1234","sm":121,"target":"sm_121a","ok":false,"findings":[{"posn":"k.cubin:fn","check":"resources","severity":"error","kernel":"fn","message":"R64 exceeds regcount"}]}'
exit 1
`
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	rec, err := (ExecCubinVetter{Binary: bin}).VetCubin(context.Background(), cubin, nil)
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("err = %v, want *CubinVetError", err)
	}
	if rec == nil || rec.Status != "failed" || len(rec.BlockingFindings()) != 1 {
		t.Fatalf("receipt = %+v", rec)
	}
}

func TestApplyPatchRejectsMissingKernelBeforeMutation(t *testing.T) {
	sup := newTestSupervisor(t, Config{
		Tier: TierCode,
		PatchHook: func(context.Context, int64, PatchRequest) error {
			t.Fatal("rejected patch reached the mutating hook")
			return nil
		},
	})
	for _, req := range []PatchRequest{
		{},
		{Kind: "kernel", KernelPath: "  "},
		{Kind: "generation", OverlayDir: "/overlay"},
	} {
		_, code, err := sup.ApplyPatch(context.Background(), req)
		if err == nil || code != http.StatusBadRequest {
			t.Fatalf("ApplyPatch(%+v) = %d, %v; want bad request", req, code, err)
		}
	}
	if gen := sup.Status().GenerationID; gen != 0 {
		t.Fatalf("generation = %d, want 0", gen)
	}
}
