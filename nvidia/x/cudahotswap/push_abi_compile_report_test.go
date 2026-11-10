package cudahotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestPushABIRefusalCompileReport(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, leases := testService(t, l)
	registerService(t, s)
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatal(err)
		}
	}()
	checks := 0
	if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error {
		checks++
		return nil
	}}, "check"); err != nil {
		t.Fatal(err)
	}
	ptx := ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry entry(.param .u32 incompatible) { ret; }"
	compiled := 0
	l.compile = func(context.Context, Source) (*Compilation, error) {
		compiled++
		return &Compilation{Entry: "entry", PTX: ptx}, nil
	}
	source := Source{Code: "actual CPU compiler fixture input", Entry: "entry"}
	result, err := s.Push(context.Background(), "kernel", source, "ABI candidate")
	if err == nil || result == nil || result.Report.Outcome != OutcomeABIMismatch || result.Published || result.RolledBack {
		t.Fatalf("ABI refusal: result=%+v err=%v", result, err)
	}
	c := result.Report.Compile
	if c == nil || c.SourceSHA256 != fmt.Sprintf("%x", sha256.Sum256([]byte(source.Code))) || c.SourceBytes != len(source.Code) || c.PTXSHA256 != "" || c.PTXBytes != 0 {
		t.Fatalf("preparation refused after compilation: %+v", c)
	}
	if compiled != 1 || l.loads != 1 || len(*leases) != 1 || checks != 0 || result.Report.Replay != nil {
		t.Fatalf("ABI refusal reached lease/load/check: compiles=%d loads=%d leases=%d checks=%d", compiled, l.loads, len(*leases), checks)
	}
}

func TestPushCompileFailureLargeLogPublishes(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	s, _ := testService(t, l)
	registerService(t, s)
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatal(err)
		}
	}()
	sub, err := s.Subscribe(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer sub.Close()
	log := "error: first diagnostic\n" + strings.Repeat("note: é expanded from macro\n", 2000)
	l.compile = func(context.Context, Source) (*Compilation, error) {
		return nil, errors.New(log)
	}
	result, err := s.Push(context.Background(), "kernel", Source{Code: "bad", Entry: "entry"}, "large log")
	if err == nil || result.Report.Outcome != OutcomeCompileError || result.Report.Compile.Log != log {
		t.Fatalf("push: outcome=%v err=%v", result.Report.Outcome, err)
	}
	if strings.Contains(err.Error(), "snapshot budget") {
		t.Fatalf("report event refused: %v", err.Error()[len(err.Error())-48:])
	}
	select {
	case e := <-sub.Events():
		got := e.Report.Compile.Log
		if !strings.HasPrefix(got, "error: first diagnostic\n") || !strings.Contains(got, "truncated") || len(got) >= len(log) || !utf8.ValidString(got) {
			t.Fatalf("event log: %d bytes, valid=%v, tail=%q", len(got), utf8.ValidString(got), got[max(0, len(got)-64):])
		}
		if len(e.Report.Reason) >= len(log) || !utf8.ValidString(e.Report.Reason) {
			t.Fatalf("event reason not truncated: %d bytes", len(e.Report.Reason))
		}
	default:
		t.Fatal("no report event for compile failure")
	}
}
