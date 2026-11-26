package hotswap

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
)

func TestQualifiedStagePreservesRequestsAcrossPublication(t *testing.T) {
	s, builder, _ := newHostStageService(t)
	ctx := t.Context()
	spec := StageSpec{HostOnly: true}
	flags := []string{"-DBUILD_ID=1", "-g0"}
	if runtime.GOOS == "darwin" {
		flags = append(flags, "-Wl,-install_name,@rpath/qualification.so")
	}
	loadMarker := filepath.Join(t.TempDir(), "loaded")
	code := fmt.Sprintf(`#include <stdio.h>
#if BUILD_ID == 2
__attribute__((constructor)) static void mark_load(void) {
    FILE *f = fopen(%q, "w");
    if (f) fclose(f);
}
#endif
int stage(struct stage_ctx *ctx) { return ctx && BUILD_ID > 0 ? 0 : 72; }`, loadMarker)
	assertNotLoaded := func() {
		t.Helper()
		if _, err := os.Stat(loadMarker); !os.IsNotExist(err) {
			t.Fatalf("rejected artifact load marker: %v", err)
		}
	}
	source := stage.Source{Code: code, Flags: flags}
	build := func(source stage.Source) string {
		t.Helper()
		a, err := builder.Build(ctx, source)
		if err != nil {
			t.Fatal(err)
		}
		return a.SHA256()
	}
	pinned := build(source)
	other := stage.Source{Code: source.Code, Flags: append([]string(nil), source.Flags...)}
	other.Flags[0] = "-DBUILD_ID=2"
	otherSHA := build(other)
	if pinned == otherSHA {
		t.Fatal("test compiler did not produce distinct artifacts")
	}
	if _, err := s.RegisterQualifiedStage(ctx, "qualified", builder, other, spec, "wrong", pinned); err == nil ||
		!strings.Contains(err.Error(), "artifact digest mismatch") {
		t.Fatalf("register accepted substituted rebuild: %v", err)
	}
	if _, err := s.Status("qualified"); err == nil {
		t.Fatal("rejected register published a stage")
	}
	assertNotLoaded()
	original, err := s.RegisterQualifiedStage(ctx, "qualified", builder, source, spec, "first", pinned)
	if err != nil || original.ArtifactSHA256 != pinned {
		t.Fatalf("register: %+v %v", original, err)
	}
	var checks atomic.Int32
	if _, err := s.SetCheck("qualified", CheckConfig{Checker: func(ctx context.Context, state State) error {
		checks.Add(1)
		return hostStageCheck(s)(ctx, state)
	}}, "checker"); err != nil {
		t.Fatal(err)
	}
	// The service can override the HTTP-approved source flags internally.
	before, err := s.SetCompileFlags("qualified", other.Flags, "effective override")
	if err != nil {
		t.Fatal(err)
	}
	held, err := s.RunStage(ctx, "qualified", StageLaunch{})
	if err != nil {
		t.Fatal(err)
	}
	bad, err := s.PushQualifiedStage(ctx, "qualified", source, spec, "rejected", pinned)
	if err == nil || !strings.Contains(err.Error(), "artifact digest mismatch") || bad == nil || bad.Published || checks.Load() != 0 {
		t.Fatalf("mismatched push: %+v %v, checker calls %d", bad, err, checks.Load())
	}
	if after, err := s.Status("qualified"); err != nil || after != before {
		t.Fatalf("rejection changed selection: %+v, %v", after, err)
	}
	assertNotLoaded()
	good, err := s.PushQualifiedStage(ctx, "qualified", other, spec, "second", otherSHA)
	if err != nil || good == nil || !good.Published || good.Selected.Version == original.Version ||
		good.Selected.ArtifactSHA256 != otherSHA || checks.Load() != 1 {
		t.Fatalf("qualified push: %+v %v, checker calls %d", good, err, checks.Load())
	}
	if _, err := os.Stat(loadMarker); err != nil {
		t.Fatalf("registered constructor did not run: %v", err)
	}
	if held.call.version.state.Version != original.Version {
		t.Fatal("pending request lost its original generation")
	}
	if err := held.Wait(ctx); err != nil {
		t.Fatalf("drain old request after publication: %v", err)
	}
	next, err := s.RunStage(ctx, "qualified", StageLaunch{})
	if err != nil {
		t.Fatal(err)
	}
	if next.call.version.state.Version != good.Selected.Version {
		t.Fatal("new request did not acquire the selected generation")
	}
	if err := next.Wait(ctx); err != nil {
		t.Fatalf("new request after publication: %v", err)
	}
}
