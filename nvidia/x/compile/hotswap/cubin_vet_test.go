package hotswap

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestServicePushCubinVetRejectsBeforeBookingTray(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, leases := testService(t, l)
	registerService(t, s)
	if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
		t.Fatal(err)
	}

	var gotChecks []string
	vetCalls := 0
	ConfigureCubinVet(s, CubinVetConfig{Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
		vetCalls++
		gotChecks = slices.Clone(checks)
		rec := &CubinVetReceipt{
			Status: "failed",
			Checks: slices.Clone(checks),
			File:   "candidate.cubin",
			SM:     121,
			Target: "sm_121a",
			Findings: []CubinVetFinding{{
				Posn:     "candidate.cubin:entry",
				Check:    "headroom",
				Severity: "error",
				Kernel:   "entry",
				Message:  "kernel entry: static shared memory needs at least 102400 bytes per block, over the sm_121 limit of 101376",
			}},
		}
		return rec, &CubinVetError{Receipt: rec, Err: errors.New("blocking headroom finding")}
	})})

	// Track tray/GPU lease bookings and module loads during Push.
	acquireBefore := len(*leases)
	trayBooks := 0
	origAcquire := s.acquire
	s.acquire = func(ctx context.Context, name string) (io.Closer, error) {
		trayBooks++
		return origAcquire(ctx, name)
	}
	loadsBefore := l.loads
	l.kernel = &serviceKernel{raw: 2}

	result, err := s.Push(context.Background(), "kernel", Source{Code: "candidate", Entry: "entry"}, "bad-cubin")
	if err == nil {
		t.Fatal("Push admitted a cubin with blocking vet findings")
	}
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("err = %T (%v), want *CubinVetError", err, err)
	}
	if vetCalls != 1 {
		t.Fatalf("vetCalls = %d, want 1", vetCalls)
	}
	if !slices.Equal(gotChecks, DefaultCubinVetChecks) {
		t.Fatalf("checks = %v, want %v", gotChecks, DefaultCubinVetChecks)
	}
	if trayBooks != 0 {
		t.Fatalf("tray booking (acquire) called %d times on failing cubin, want 0", trayBooks)
	}
	if len(*leases) != acquireBefore {
		t.Fatalf("leases grew from %d to %d on failing cubin", acquireBefore, len(*leases))
	}
	if l.loads != loadsBefore {
		t.Fatalf("loader.Load called %d times on failing cubin, want 0", l.loads-loadsBefore)
	}
	if result == nil {
		t.Fatal("Push returned nil result")
	}
	if result.Published {
		t.Fatal("failing cubin was published")
	}
	if result.Report.Outcome != OutcomeContractViolation {
		t.Fatalf("outcome = %q, want %q", result.Report.Outcome, OutcomeContractViolation)
	}
	if result.Report.CubinVet == nil {
		t.Fatal("result.Report.CubinVet is nil")
	}
	if result.Report.CubinVet.Status != "failed" {
		t.Fatalf("vet status = %q, want failed", result.Report.CubinVet.Status)
	}
	if !slices.Equal(result.Report.CubinVet.Checks, []string{"features", "headroom", "resources"}) {
		t.Fatalf("receipt checks = %v, want [features headroom resources]", result.Report.CubinVet.Checks)
	}
	if len(result.Report.CubinVet.BlockingFindings()) != 1 {
		t.Fatalf("blocking findings = %d, want 1", len(result.Report.CubinVet.BlockingFindings()))
	}
}

func TestServicePushCubinVetPassesAndBooksTray(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, _ := testService(t, l)
	registerService(t, s)
	if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
		t.Fatal(err)
	}

	ConfigureCubinVet(s, CubinVetConfig{Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
		return &CubinVetReceipt{
			Status: "passed",
			Checks: slices.Clone(checks),
			File:   "candidate.cubin",
			SM:     121,
			Target: "sm_121a",
			Findings: []CubinVetFinding{{
				Posn:     "candidate.cubin:entry",
				Check:    "features",
				Severity: "warning",
				Kernel:   "entry",
				Message:  "advisory feature hint",
			}},
		}, nil
	})})

	trayBooks := 0
	origAcquire := s.acquire
	s.acquire = func(ctx context.Context, name string) (io.Closer, error) {
		trayBooks++
		return origAcquire(ctx, name)
	}
	loadsBefore := l.loads
	l.kernel = &serviceKernel{raw: 2}

	result, err := s.Push(context.Background(), "kernel", Source{Code: "candidate", Entry: "entry"}, "clean-cubin")
	if err != nil {
		t.Fatalf("Push: %v", err)
	}
	if !result.Published {
		t.Fatal("clean cubin was not published")
	}
	if trayBooks != 1 {
		t.Fatalf("tray booking (acquire) called %d times, want 1", trayBooks)
	}
	if l.loads != loadsBefore+1 {
		t.Fatalf("loader.Load called %d times, want 1", l.loads-loadsBefore)
	}
	if result.Report.CubinVet == nil {
		t.Fatal("result.Report.CubinVet is nil")
	}
	if result.Report.CubinVet.Status != "passed" {
		t.Fatalf("vet status = %q, want passed", result.Report.CubinVet.Status)
	}
	if !slices.Equal(result.Report.CubinVet.Checks, []string{"features", "headroom", "resources"}) {
		t.Fatalf("receipt checks = %v, want [features headroom resources]", result.Report.CubinVet.Checks)
	}
	if len(result.Report.CubinVet.Findings) != 1 || result.Report.CubinVet.Findings[0].Severity != "warning" {
		t.Fatalf("findings = %+v, want 1 advisory warning", result.Report.CubinVet.Findings)
	}
	if !strings.Contains(result.Report.Text(), "cubin_vet passed") {
		t.Fatalf("Report.Text() missing cubin_vet summary:\n%s", result.Report.Text())
	}
}

func TestServiceRegisterCubinVetRejectsBeforeBookingTray(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, _ := testService(t, l)
	ConfigureCubinVet(s, CubinVetConfig{Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
		rec := &CubinVetReceipt{
			Status: "failed",
			Checks: slices.Clone(checks),
			Findings: []CubinVetFinding{{
				Posn:     "register.cubin:entry",
				Check:    "resources",
				Severity: "error",
				Kernel:   "entry",
				Message:  "kernel entry: instructions name R64 but the cubin records 64 registers per thread",
			}},
		}
		return rec, &CubinVetError{Receipt: rec, Err: errors.New("register count exceeded")}
	})})

	trayBooks := 0
	origAcquire := s.acquire
	s.acquire = func(ctx context.Context, name string) (io.Closer, error) {
		trayBooks++
		return origAcquire(ctx, name)
	}

	_, err := s.Register(context.Background(), "kernel", Source{Code: "original", Entry: "entry"}, "original")
	if err == nil {
		t.Fatal("Register admitted failing cubin")
	}
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("err = %T (%v), want *CubinVetError", err, err)
	}
	if trayBooks != 0 {
		t.Fatalf("tray booking (acquire) called %d times on failing Register, want 0", trayBooks)
	}
	if l.loads != 0 {
		t.Fatalf("loader.Load called %d times on failing Register, want 0", l.loads)
	}
}

func TestServiceSkipCubinVetOptOut(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, _ := testService(t, l)
	vetCalls := 0
	ConfigureCubinVet(s, CubinVetConfig{
		Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
			vetCalls++
			return nil, errors.New("must not run when skipped")
		}),
		Skip: true,
	})

	if _, err := s.Register(context.Background(), "kernel", Source{Code: "original", Entry: "entry"}, "original"); err != nil {
		t.Fatalf("Register with SkipCubinVet: %v", err)
	}
	if vetCalls != 0 {
		t.Fatalf("vetCalls = %d, want 0", vetCalls)
	}
}

func TestExecCubinVetterParsesJSONAndFailsClosed(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell test helper")
	}
	dir := t.TempDir()

	writeScript := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	passBin := writeScript("cudavet-pass", `
echo '{"file":"test.cubin","cubin_sha256":"abc","sm":121,"target":"sm_121a","ok":true,"findings":[{"posn":"test.cubin:k","check":"features","severity":"warning","kernel":"k","message":"unused TMA"}]}'
exit 0
`)
	failBin := writeScript("cudavet-fail", `
echo '{"file":"test.cubin","cubin_sha256":"def","sm":121,"target":"sm_121a","ok":false,"findings":[{"posn":"test.cubin:k","check":"headroom","severity":"error","kernel":"k","message":"over smem limit"}]}'
exit 1
`)
	crashBin := writeScript("cudavet-crash", `
echo 'bad cubin' >&2
exit 2
`)

	rec, err := (ExecCubinVetter{Binary: passBin}).VetCubin(context.Background(), []byte("\x7fELF"), nil)
	if err != nil {
		t.Fatalf("passBin: %v", err)
	}
	if rec.Status != "passed" || !slices.Equal(rec.Checks, DefaultCubinVetChecks) || len(rec.Findings) != 1 {
		t.Fatalf("unexpected pass receipt: %+v", rec)
	}

	rec, err = (ExecCubinVetter{Binary: failBin}).VetCubin(context.Background(), []byte("\x7fELF"), nil)
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("failBin err = %v, want *CubinVetError", err)
	}
	if rec == nil || rec.Status != "failed" || len(rec.BlockingFindings()) != 1 {
		t.Fatalf("unexpected fail receipt: %+v", rec)
	}

	rec, err = (ExecCubinVetter{Binary: crashBin}).VetCubin(context.Background(), []byte("not-elf"), nil)
	if err == nil || !errors.As(err, &vetErr) {
		t.Fatalf("crashBin err = %v, want fail-closed *CubinVetError", err)
	}
	if rec == nil || rec.Status != "failed" {
		t.Fatalf("crashBin receipt = %+v, want failed", rec)
	}
}

func TestDefaultCubinVetRejectsInvalidImage(t *testing.T) {
	for _, tt := range []struct {
		name  string
		image []byte
	}{
		{"empty", nil},
		{"corrupt", []byte("invalid ELF")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := NewCompilationWithCUBIN("PTX", "key", "entry", tt.image)
			rec, err := new(Service).vetCompilation(context.Background(), c)
			var vetErr *CubinVetError
			if !errors.As(err, &vetErr) || rec == nil || rec.Status != "failed" {
				t.Fatalf("vetCompilation = %+v, %v, want a failed receipt", rec, err)
			}
		})
	}
}

func ExampleNewPTXCompilation() {
	c := NewPTXCompilation("PTX", "key", "entry")
	fmt.Println(c.Entry)
	// Output: entry
}
