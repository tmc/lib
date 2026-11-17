package plan

import (
	"errors"
	"fmt"
	"testing"

	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func cacheProgram(t *testing.T, target mega.Target, scalar uint32) *mega.Program {
	t.Helper()
	g, err := taskgraph.New([]taskgraph.Task{
		{ID: "add", Bytes: 16, Scope: taskgraph.ScopeCTA},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := mega.NewProgram(g, map[string]mega.Operation{
		"add": {Kind: mega.Add, Scalar: scalar},
	}, mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 4}, target)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// cacheImage is a host-only compiler stand-in. It is never loaded or executed.
func cacheImage(target mega.Target) []byte {
	return []byte(fmt.Sprintf(".version 8.0\n.target %s\n.address_size 64\n", target))
}

func TestMegaArtifactCacheIdentity(t *testing.T) {
	p80 := cacheProgram(t, mega.SM80, 1)
	p90 := cacheProgram(t, mega.SM90, 1)
	s80, err := p80.Source()
	if err != nil {
		t.Fatal(err)
	}
	s90, err := p90.Source()
	if err != nil {
		t.Fatal(err)
	}
	if s80 != s90 {
		t.Fatal("target control requires identical emitted source")
	}
	var calls int
	e := &MegaExecutor{Compile: func(src string, target mega.Target) (cudakernel.Kind, []byte, error) {
		calls++
		return cudakernel.KindPTX, cacheImage(target), nil
	}}
	var first *cudakernel.Artifact
	for _, tt := range []struct {
		name   string
		target mega.Target
		p      *mega.Program
		calls  int
	}{
		{"sm80", mega.SM80, p80, 1},
		{"sm80_hit", mega.SM80, p80, 1},
		{"sm90", mega.SM90, p90, 2},
		{"sm90_hit", mega.SM90, p90, 2},
		{"sm80_return", mega.SM80, p80, 2},
		{"changed_source", mega.SM80, cacheProgram(t, mega.SM80, 2), 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			e.Target = tt.target
			a, err := e.artifact(tt.p)
			if err != nil {
				t.Fatal(err)
			}
			if calls != tt.calls || a.Target() != string(tt.target) || string(a.Bytes()) != string(cacheImage(tt.target)) {
				t.Fatalf("calls=%d target=%s bytes=%q, want calls=%d target=%s", calls, a.Target(), a.Bytes(), tt.calls, tt.target)
			}
			if tt.name == "sm80" {
				first = a
			}
			if (tt.name == "sm80_hit" || tt.name == "sm80_return") && a != first {
				t.Fatal("unchanged source and target did not reuse the artifact")
			}
		})
	}
}

func TestMegaArtifactTargetSnapshot(t *testing.T) {
	e := &MegaExecutor{Target: mega.SM80}
	var calls int
	e.Compile = func(src string, target mega.Target) (cudakernel.Kind, []byte, error) {
		calls++
		if target != mega.SM80 {
			t.Fatalf("compiler target=%s, want sm_80", target)
		}
		// A synchronous callback change distinguishes the captured target from
		// a later field read. This does not exercise concurrent field access.
		e.Target = mega.SM90
		return cudakernel.KindPTX, cacheImage(target), nil
	}
	p := cacheProgram(t, mega.SM80, 1)
	a, err := e.artifact(p)
	if err != nil {
		t.Fatal(err)
	}
	if a.Target() != "sm_80" {
		t.Fatalf("artifact target=%s, want captured sm_80", a.Target())
	}
	e.Target = mega.SM80
	b, err := e.artifact(p)
	if err != nil || b != a || calls != 1 {
		t.Fatalf("captured key lookup: same=%v calls=%d err=%v", b == a, calls, err)
	}
}

func TestMegaArtifactCompilerFailure(t *testing.T) {
	want := errors.New("compiler failed")
	e := &MegaExecutor{Target: mega.SM80}
	var calls int
	e.Compile = func(src string, target mega.Target) (cudakernel.Kind, []byte, error) {
		calls++
		if calls == 1 {
			return cudakernel.KindPTX, cacheImage(target), want
		}
		return cudakernel.KindPTX, cacheImage(target), nil
	}
	p := cacheProgram(t, mega.SM80, 1)
	if a, err := e.artifact(p); a != nil || !errors.Is(err, want) || len(e.compiled) != 0 {
		t.Fatalf("failed compile: artifact=%v err=%v cache size=%d", a, err, len(e.compiled))
	}
	if a, err := e.artifact(p); err != nil || a == nil || calls != 2 || len(e.compiled) != 1 {
		t.Fatalf("successful compile after failure: artifact=%v err=%v calls=%d cache size=%d", a, err, calls, len(e.compiled))
	}
}
