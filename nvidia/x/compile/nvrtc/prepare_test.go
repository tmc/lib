package nvrtc

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func hostCompiler() (CompilerIdentity, error) {
	return CompilerIdentity{Major: 13, Path: "host-fixture", Image: "fixture-image", Qualified: true}, nil
}

func TestPreparedIdentityInputs(t *testing.T) {
	const src = "extern \"C\" __global__ void f() {}"
	base, err := prepare(src, hostCompiler, WithNoToolkitIncludes())
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name, source string
		opts         []Option
	}{
		{"source", src + "\n", nil},
		{"name", src, []Option{WithName("other.cu")}},
		{"target", src, []Option{WithFlag("--gpu-architecture=sm_121a")}},
		{"header", src, []Option{WithHeader("a.h", "int a;")}},
		{"expression", src, []Option{WithNameExpressions("f")}},
		{"jit-zero", src, []Option{WithJITOptions(kernel.JITOptions{OptLevelSet: true})}},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			opts := append([]Option{WithNoToolkitIncludes()}, tt.opts...)
			p, err := prepare(tt.source, hostCompiler, opts...)
			if err != nil {
				t.Fatal(err)
			}
			if p.Identity().Key == base.Identity().Key {
				t.Fatal("input did not change key")
			}
		})
	}
	// The factored algorithm must retain the original key construction exactly.
	flags := base.cfg.flags
	key := computeCacheKey(src, base.cfg.name, flags, base.cfg.headers)
	key = jitCacheKey(key, base.cfg.jitOptions)
	key = computeCacheKey(key, "name-expressions-v1", base.cfg.expressions, nil)
	identity := fmt.Sprintf("nvrtc 13.0 host-fixture fixture-image output=0 cache=%q", cacheMagic)
	if want := compilerCacheKey(key, identity); base.Identity().Key != want {
		t.Fatalf("key compatibility: got %s want %s", base.Identity().Key, want)
	}
	id := base.Identity()
	id.Options[0] = "mutated"
	if base.Identity().Options[0] == "mutated" {
		t.Fatal("identity aliases options")
	}
	if err := base.Revalidate(); err != nil {
		t.Fatal(err)
	}
}

func TestPreparedRevalidation(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "first")
	second := filepath.Join(dir, "second")
	for _, d := range []string{first, second} {
		if err := os.Mkdir(d, 0700); err != nil {
			t.Fatal(err)
		}
	}
	write := func(path, body string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(second, "a.h"), "#include \"b.h\"\n")
	write(filepath.Join(second, "b.h"), "int b;")
	p, err := prepare("#include <a.h>\n", hostCompiler, WithNoToolkitIncludes(), WithIncludePaths(first, second))
	if err != nil {
		t.Fatal(err)
	}
	if !p.Identity().Reusable {
		t.Fatal(p.Identity().Reason)
	}
	write(filepath.Join(second, "b.h"), "int changed;")
	if p.Revalidate() == nil {
		t.Fatal("transitive change accepted")
	}
	p, err = prepare("#include <a.h>\n", hostCompiler, WithNoToolkitIncludes(), WithIncludePaths(first, second))
	if err != nil {
		t.Fatal(err)
	}
	write(filepath.Join(first, "a.h"), "int newWinner;")
	if p.Revalidate() == nil {
		t.Fatal("higher priority header accepted")
	}
	if err := os.Remove(filepath.Join(first, "a.h")); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(second, "a.h")); err != nil {
		t.Fatal(err)
	}
	if p.Revalidate() == nil {
		t.Fatal("missing header accepted")
	}
}

func TestPreparedUnqualified(t *testing.T) {
	for _, src := range []string{"int x;", "#include HEADER\n"} {
		p, err := prepare(src, func() (CompilerIdentity, error) { return CompilerIdentity{Major: 13}, nil }, WithNoToolkitIncludes())
		if err != nil {
			t.Fatal(err)
		}
		if p.Identity().Reusable || p.Identity().Reason == "" || p.Identity().Key == "" {
			t.Fatalf("bad qualification: %+v", p.Identity())
		}
	}
	compiler := hostCompiler
	p, err := prepare("int x;", func() (CompilerIdentity, error) { return compiler() }, WithNoToolkitIncludes())
	if err != nil {
		t.Fatal(err)
	}
	compiler = func() (CompilerIdentity, error) { id, _ := hostCompiler(); id.Image = "changed"; return id, nil }
	if p.Revalidate() == nil {
		t.Fatal("compiler change accepted")
	}
}

func TestPreparedCopiesAndQualification(t *testing.T) {
	headers := map[string]string{"a.h": "int x;"}
	flags := []string{"-DA=1", "-DB=2"}
	p, err := prepare("#include <a.h>\n", hostCompiler, WithNoToolkitIncludes(), func(o *options) { o.headers = headers; o.flags = flags })
	if err != nil {
		t.Fatal(err)
	}
	headers["a.h"] = "changed"
	flags[0] = "-DCHANGED"
	if p.cfg.headers["a.h"] != "int x;" || p.cfg.flags[0] != "-DA=1" {
		t.Fatal("preparation aliases caller input")
	}
	// Mutation after resolution cannot change the prepared snapshot, but original
	// user closures are never replayed by Revalidate.
	if err := p.Revalidate(); err != nil {
		t.Fatal(err)
	}
	a, err := prepare("int x;", hostCompiler, WithNoToolkitIncludes(), WithFlag("-DA=1"), WithFlag("-DB=2"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := prepare("int x;", hostCompiler, WithNoToolkitIncludes(), WithFlag("-DB=2"), WithFlag("-DA=1"))
	if err != nil {
		t.Fatal(err)
	}
	if a.Identity().Key == b.Identity().Key {
		t.Fatal("option order lost")
	}
	unknown, err := prepare("#include HEADER\n", hostCompiler, WithNoToolkitIncludes())
	if err != nil {
		t.Fatal(err)
	}
	if unknown.Identity().Reusable || unknown.Identity().Reason != "dependency scan incomplete" {
		t.Fatal(unknown.Identity())
	}
}

// This exercises the real cache path with a textual fixture, not a native image.
func TestPreparedCacheRevalidation(t *testing.T) {
	useTestCache(t)
	calls := 0
	compiler := func() (CompilerIdentity, error) { calls++; return hostCompiler() }
	p, err := prepare("cache fixture", compiler, WithNoToolkitIncludes())
	if err != nil {
		t.Fatal(err)
	}
	if err := storeCache(p.Identity().Key, &CompiledModule{ptx: "host cache fixture", key: p.Identity().Key, compilerOptionsKnown: true}); err != nil {
		t.Fatal(err)
	}
	m, err := p.compile()
	if err != nil {
		t.Fatal(err)
	}
	if m.Key() != p.Identity().Key {
		t.Fatalf("cache key parity: %q != %q", m.Key(), p.Identity().Key)
	}
	if calls != 2 {
		t.Fatalf("fresh compile cache checks=%d want 2", calls)
	}
	calls = 0
	if _, err := p.Compile(); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Fatalf("saved preparation cache checks=%d want 2", calls)
	}
}

func TestPreparedFlightFollowerRevalidation(t *testing.T) {
	for _, cancelled := range []bool{false, true} {
		t.Run(fmt.Sprint("cancelled=", cancelled), func(t *testing.T) {
			dir := t.TempDir()
			header := filepath.Join(dir, "a.h")
			if err := os.WriteFile(header, []byte("int x;"), 0600); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			p, err := prepare("#include <a.h>\n", hostCompiler, WithNoToolkitIncludes(), WithIncludePaths(dir), WithNoCache(), WithContext(ctx))
			if err != nil {
				t.Fatal(err)
			}
			// Seed an owned, blocked flight without invoking a native compiler. Retain
			// its map entry until the caller returns so scheduling cannot turn this
			// test into a new compilation owner.
			c := &flightCall{val: &CompiledModule{ptx: "host flight fixture", key: p.Identity().Key}}
			c.wg.Add(1)
			flightMu.Lock()
			flightCalls[p.Identity().Key] = c
			flightMu.Unlock()
			defer func() { flightMu.Lock(); delete(flightCalls, p.Identity().Key); flightMu.Unlock() }()
			done := make(chan error, 1)
			go func() { _, err := p.compile(); done <- err }()
			if cancelled {
				cancel()
			} else if err := os.WriteFile(header, []byte("int changed;"), 0600); err != nil {
				t.Fatal(err)
			}
			c.wg.Done()
			err = <-done
			if err == nil {
				t.Fatal("follower accepted changed inputs/context")
			}
			if cancelled && !errors.Is(err, context.Canceled) {
				t.Fatalf("cancellation lost: %v", err)
			}
		})
	}
}

// TestPrepareToolkitCCCL checks that a discovered toolkit's include/cccl,
// where CUDA 13 keeps libcu++ for cooperative_groups, is searched too.
func TestPrepareToolkitCCCL(t *testing.T) {
	for _, cccl := range []bool{true, false} {
		root := t.TempDir()
		inc := filepath.Join(root, "include")
		if err := os.MkdirAll(inc, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(inc, "cuda.h"), nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if cccl {
			if err := os.Mkdir(filepath.Join(inc, "cccl"), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		t.Setenv("CUDA_HOME", root)
		t.Setenv("CUDA_PATH", "")
		saved := toolkitSearchRoots
		toolkitSearchRoots = nil
		p, err := prepare("#include <cuda.h>\n", hostCompiler)
		toolkitSearchRoots = saved
		if err != nil {
			t.Fatal(err)
		}
		if !hasFlag(p.cfg.flags, "--include-path="+inc) {
			t.Errorf("cccl=%v: flags %q lack the toolkit include directory", cccl, p.cfg.flags)
		}
		if got := hasFlag(p.cfg.flags, "--include-path="+filepath.Join(inc, "cccl")); got != cccl {
			t.Errorf("cccl=%v: cccl include path present = %v; flags %q", cccl, got, p.cfg.flags)
		}
	}
}

func TestPreparedUncachedOwnerLateCancellation(t *testing.T) {
	if err := rawnvrtc.Load(""); err != nil {
		t.Skipf("no NVRTC: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	compiler := func() (CompilerIdentity, error) {
		id, err := currentCompilerIdentity()
		calls++
		if calls == 2 {
			// The uncached owner began its final verification before
			// cancellation, and is about to return a valid identity.
			cancel()
		}
		return id, err
	}
	p, err := prepare(`extern "C" __global__ void k(float* p) { p[0] = 1; }`,
		compiler, WithFlag("--gpu-architecture=compute_80"), WithNoCache(), WithContext(ctx))
	if err != nil {
		t.Fatal(err)
	}
	result, err := p.compile()
	if calls != 2 || result != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("compiler checks=%d returned module=%t err=%v, want two checks and cancellation",
			calls, result != nil, err)
	}
}
