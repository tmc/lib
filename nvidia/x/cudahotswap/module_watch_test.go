package cudahotswap

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestModuleWatchFollowsEveryFileAndHeader(t *testing.T) {
	dir := t.TempDir()
	header := filepath.Join(dir, "include", "ops.h")
	if err := os.Mkdir(filepath.Dir(header), 0700); err != nil {
		t.Fatal(err)
	}
	shared, kernels := filepath.Join(dir, "shared.cuh"), filepath.Join(dir, "kernels.cu")
	const body = "kernel scale u32\nkernel axpy u32 u32"
	watchWrite(t, header, "tag 1")
	watchWrite(t, shared, "#include <"+header+">")
	watchWrite(t, kernels, body)
	read := func() ModuleSource {
		var src ModuleSource
		for _, path := range []string{shared, kernels} {
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			src.Files = append(src.Files, ModuleFile{Name: path, Code: string(data)})
		}
		return src
	}
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	src := read()
	src.Entries = []string{"scale", "axpy"}
	m, err := RegisterModule(context.Background(), s, "unit", src, "original")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.SetCheck(ModuleCheck{Step: func(context.Context, *Step) error { return nil }}, "pass"); err != nil {
		t.Fatal(err)
	}
	if _, err := m.SetWatchFiles([]string{shared}, "short"); err == nil {
		t.Fatal("SetWatchFiles admitted one path for a unit of two files")
	}
	if _, err := s.SetWatchPaths("unit", &WatchPaths{SourceFile: shared}, "kernel watch"); err == nil {
		t.Fatal("Service.SetWatchPaths admitted a module")
	}
	if state, err := m.SetWatchFiles([]string{shared, kernels}, "watch"); err != nil || state.ConfigRevision != 2 {
		t.Fatalf("SetWatchFiles = %+v, %v", state, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	type event struct {
		result *PushResult
		err    error
	}
	events := make(chan event, 8)
	done := make(chan error, 1)
	go func() {
		done <- s.Watch(ctx, WatchConfig{Poll: true, Interval: 2 * time.Millisecond, Debounce: 5 * time.Millisecond}, func(name string, result *PushResult, err error) error {
			if name != "unit" {
				return fmt.Errorf("watch pushed %q", name)
			}
			events <- event{result, err}
			return nil
		})
	}()
	tag := func() uint64 {
		t.Helper()
		step, err := m.Begin()
		if err != nil {
			t.Fatal(err)
		}
		defer step.End(context.Background())
		h, _ := m.Handle("axpy")
		return uint64(step.Function(h)) >> 16
	}
	steps := []struct {
		name      string
		path      string
		code      string
		published bool
		tag       uint64
		version   uint64
	}{
		{"second file", kernels, body + "\n", true, 1, 2},
		{"header of the first file", header, "tag 2", true, 2, 3},
		{"first file", shared, "#include <" + header + ">\n", true, 2, 4},
		{"signature change in the second file", kernels, "kernel scale u32\nkernel axpy u32", false, 2, 4},
		{"repair", kernels, body + "\n\n", true, 2, 5},
	}
	for _, step := range steps {
		compiles := l.compiles.Load()
		watchWrite(t, step.path, step.code)
		ev := watchWait(t, events)
		if ev.result.Published != step.published || (ev.err == nil) != step.published || l.compiles.Load() != compiles+1 {
			t.Fatalf("%s: published %t, err %v, %d compiles", step.name, ev.result.Published, ev.err, l.compiles.Load()-compiles)
		}
		if ev.result.Report.Candidate != "watch: "+shared {
			t.Fatalf("%s: candidate label %q", step.name, ev.result.Report.Candidate)
		}
		if got := tag(); got != step.tag || m.State().Version != step.version {
			t.Fatalf("%s: steps run image %d of version %d, want %d of %d", step.name, got, m.State().Version, step.tag, step.version)
		}
	}
	// A save that leaves every byte in place compiles nothing.
	compiles := l.compiles.Load()
	watchWrite(t, kernels, body+"\n\n")
	time.Sleep(60 * time.Millisecond)
	if l.compiles.Load() != compiles || len(events) != 0 {
		t.Fatal("unchanged bytes triggered a Push")
	}
	if _, err := m.SetWatchFiles(nil, "off"); err != nil {
		t.Fatal(err)
	}
	if paths, err := s.WatchPaths("unit"); err != nil || paths != nil {
		t.Fatalf("WatchPaths after disable = %v, %v", paths, err)
	}
	cancel()
	if err := watchWait(t, done); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	moduleTestClose(t, s, l, active)
}

// The watcher snapshots its configuration under the service mutex while a
// push publishes under the module registry lock. Neither may wait for the
// other's lock while holding its own.
func TestModuleWatchSnapshotDuringPush(t *testing.T) {
	dir := t.TempDir()
	shared, kernels := filepath.Join(dir, "shared.cuh"), filepath.Join(dir, "kernels.cu")
	watchWrite(t, shared, "tag 1")
	watchWrite(t, kernels, "kernel scale u32")
	source := func(tag int) ModuleSource {
		return ModuleSource{Files: []ModuleFile{{shared, fmt.Sprintf("tag %d", tag)}, {kernels, "kernel scale u32"}}, Entries: []string{"scale"}}
	}
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	m, err := RegisterModule(context.Background(), s, "unit", source(1), "original")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.SetCheck(ModuleCheck{Step: func(context.Context, *Step) error { return nil }}, "pass"); err != nil {
		t.Fatal(err)
	}
	if _, err := m.SetWatchFiles([]string{shared, kernels}, "watch"); err != nil {
		t.Fatal(err)
	}
	stop, done := make(chan struct{}), make(chan error, 2)
	go func() {
		for {
			select {
			case <-stop:
				done <- nil
				return
			default:
			}
			kernels, _, _, err := s.watchSnapshot()
			if err != nil || len(kernels) != 1 || len(kernels[0].files) != 2 {
				done <- fmt.Errorf("snapshot = %+v, %v", kernels, err)
				return
			}
		}
	}()
	const pushes = 2000
	go func() {
		for i := 0; i < pushes; i++ {
			if r, err := m.Push(context.Background(), source(i+2), "push"); err != nil || !r.Published {
				done <- fmt.Errorf("push %d: %v", i, err)
				return
			}
		}
		close(stop)
		done <- nil
	}()
	for i := 0; i < 2; i++ {
		select {
		case err := <-done:
			if err != nil {
				t.Fatal(err)
			}
		case <-time.After(30 * time.Second):
			t.Fatalf("%d pushes and concurrent watch snapshots did not finish: lock order", pushes)
		}
	}
	moduleTestClose(t, s, l, active)
}
