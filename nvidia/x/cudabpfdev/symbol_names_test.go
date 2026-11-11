package cudabpfdev

import (
	"bytes"
	"context"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/nvjitlinkx"
)

// ptxGlobal is a module-scope .global variable declaration.
type ptxGlobal struct {
	align, size uint
}

// ptxGlobals returns the module-scope .global variable declarations in text.
// It accepts the scalar and one-dimensional array forms the injector emits.
func ptxGlobals(text string) (map[string]ptxGlobal, error) {
	globals := map[string]ptxGlobal{}
	depth := 0
	for line := range strings.Lines(text) {
		f := strings.Fields(strings.TrimSuffix(strings.TrimSpace(line), ";"))
		if depth == 0 && slices.Contains(f, ".global") {
			var g ptxGlobal
			var elem uint
			for n := 0; n < len(f); n++ {
				switch {
				case f[n] == ".align" && n+1 < len(f):
					a, err := strconv.ParseUint(f[n+1], 10, 32)
					if err != nil {
						return nil, fmt.Errorf("parse %q: %w", line, err)
					}
					g.align = uint(a)
					n++
				case len(f[n]) > 2 && strings.ContainsRune("bsuf", rune(f[n][1])) && f[n][0] == '.':
					bits, err := strconv.ParseUint(f[n][2:], 10, 32)
					if err == nil {
						elem = uint(bits) / 8
					}
				}
			}
			name := f[len(f)-1]
			count := uint(1)
			if open := strings.IndexByte(name, '['); open >= 0 {
				c, err := strconv.ParseUint(strings.TrimSuffix(name[open+1:], "]"), 10, 32)
				if err != nil {
					return nil, fmt.Errorf("parse %q: %w", line, err)
				}
				name, count = name[:open], uint(c)
			}
			if elem == 0 {
				return nil, fmt.Errorf("no element type in %q", line)
			}
			g.size = elem * count
			globals[name] = g
		}
		depth += strings.Count(line, "{") - strings.Count(line, "}")
	}
	return globals, nil
}

// ptxEntries returns the names of the .entry kernels defined in text.
func ptxEntries(text string) ([]string, error) {
	m, err := cudaptx.ParseBytes([]byte(text))
	if err != nil {
		return nil, err
	}
	var names []string
	for _, k := range m.Kernels {
		if k.Entry && k.Body {
			names = append(names, k.Name)
		}
	}
	return names, nil
}

// symbolModules resolves symbol lookups against the bytes passed to load,
// as the driver does, instead of against a list of expected names. Only
// declared symbols resolve; every lookup is recorded.
type symbolModules struct {
	images    map[driver.Module]string
	functions []string // "module:name"
	globals   []string // "module:name"
}

func (s *symbolModules) load(image []byte) driver.Module {
	if s.images == nil {
		s.images = map[driver.Module]string{}
	}
	m := driver.Module(len(s.images) + 1)
	s.images[m] = string(bytes.TrimRight(image, "\x00"))
	return m
}

func (s *symbolModules) function(m driver.Module, name string) (driver.Function, error) {
	s.functions = append(s.functions, fmt.Sprintf("%d:%s", m, name))
	entries, err := ptxEntries(s.images[m])
	if err != nil {
		return 0, err
	}
	if !slices.Contains(entries, name) {
		return 0, fmt.Errorf("module %d declares no .entry %s (entries %q)", m, name, entries)
	}
	return driver.Function(m), nil
}

func (s *symbolModules) global(m driver.Module, name string) (driver.DevicePtr, uint, error) {
	s.globals = append(s.globals, fmt.Sprintf("%d:%s", m, name))
	globals, err := ptxGlobals(s.images[m])
	if err != nil {
		return 0, 0, err
	}
	g, ok := globals[name]
	if !ok {
		return 0, 0, fmt.Errorf("module %d declares no .global %s", m, name)
	}
	// Distinct, aligned, non-overlapping addresses per symbol.
	n := slices.Index(slices.Sorted(maps.Keys(globals)), name)
	return driver.DevicePtr(n+1) << 20, g.size, nil
}

func (s *symbolModules) injectionOps() injectionLoadOps {
	res := compiledResources{registers: 8, maxThreads: 1024}
	return injectionLoadOps{
		run: func(f func() error) error { return f() },
		load: func(image []byte, _ cudakernel.JITOptions) (driver.Module, error) {
			return s.load(image), nil
		},
		function:  s.function,
		resources: func(driver.Function) (compiledResources, error) { return res, nil },
		// Host stand-in for nvJitLink: the candidate module is the emitted PTX.
		// Whether linking preserves these symbols in CUBIN is a native question.
		compile: func(a *cudakernel.Artifact) (*cudakernel.Artifact, *nvjitlinkx.Result, error) {
			return cloneArtifact(a), &nvjitlinkx.Result{}, nil
		},
		global: s.global,
		unload: func(driver.Module) error { return nil },
	}
}

// TestInjectionLoaderSymbolsDeclared loads emitted injection candidates through
// the production Load path and checks that every symbol it looks up is declared
// in the PTX image it loaded, and that every instrumentation global the
// injector emits is looked up. Names are observed from the loader and the
// emitted PTX; the test lists none of its own.
func TestInjectionLoaderSymbolsDeclared(t *testing.T) {
	affine := func(t *testing.T) *Injection {
		s, policy, p, b := injectionFixture(t, injectionPTX)
		i, err := PrepareInjection(s, p, b, policy)
		if err != nil {
			t.Fatal(err)
		}
		return i
	}
	native := func(fixture func(string, uint32) (*ArtifactSource, Program, Budget, InjectionPolicy, error), target string, block uint32) func(*testing.T) *Injection {
		return func(t *testing.T) *Injection {
			s, p, b, policy, err := fixture(target, block)
			if err != nil {
				t.Fatal(err)
			}
			i, err := PrepareInjection(s, p, b, policy)
			if err != nil {
				t.Fatal(err)
			}
			return i
		}
	}
	for _, tt := range []struct {
		name    string
		prepare func(*testing.T) *Injection
	}{
		{"affine", affine},
		{"native sm_100a", native(nativeInjectionFixture, "sm_100a", 32)},
		{"native sm_121a partial warp", native(nativeInjectionFixture, "sm_121a", 17)},
		{"native stub sm_121a", native(nativeStubInjectionFixture, "sm_121a", 32)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			i := tt.prepare(t)
			candidate, reason := i.Candidate()
			if candidate == nil {
				t.Fatalf("no candidate: %s", reason)
			}
			emitted := string(candidate.Bytes())
			var s symbolModules
			l, err := i.load(s.injectionOps())
			if err != nil {
				t.Fatal(err)
			}
			defer l.Close()
			t.Logf("function lookups %q, global lookups %q", s.functions, s.globals)

			// Module 2 must hold the emitted candidate, or lookups prove nothing.
			if s.images[2] != strings.TrimRight(emitted, "\x00") {
				t.Fatal("candidate module is not the emitted PTX")
			}
			if len(s.functions) != 2 || len(s.globals) == 0 {
				t.Fatalf("loader made %d function and %d global lookups", len(s.functions), len(s.globals))
			}
			sel, err := l.Selection()
			if err != nil {
				t.Fatal(err)
			}
			if !sel.Candidate {
				t.Fatalf("loader rejected emitted candidate: %s", sel.Reason)
			}

			original, err := ptxGlobals(s.images[1])
			if err != nil {
				t.Fatal(err)
			}
			declared, err := ptxGlobals(emitted)
			if err != nil {
				t.Fatal(err)
			}
			var added []string
			for name := range declared {
				if _, ok := original[name]; !ok {
					added = append(added, "2:"+name)
				}
			}
			slices.Sort(added)
			looked := slices.Sorted(slices.Values(s.globals))
			if !slices.Equal(looked, added) {
				t.Errorf("loader looks up globals %q; injector emits %q", looked, added)
			}
		})
	}
}

// TestExecuteLoaderEntryDeclared runs the production Execute load path on the
// translated oracle kernel and checks that the entry it looks up is the .entry
// the emitted PTX defines.
func TestExecuteLoaderEntryDeclared(t *testing.T) {
	p := program(Instruction{Op: Const, Dst: 1, Imm: 1}, Instruction{Op: MapAdd, B: 1}, Instruction{Op: Exit})
	tr, err := Translate(p, budget(), "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	// Execute names the linked CUBIN by the translation's entry point; the
	// host stand-in loads the emitted PTX under that same name.
	source, err := NewArtifactSource(tr.Artifact, Geometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	f := &fakeRun{t: t}
	ops := f.ops()
	var s symbolModules
	ops.load = func(image []byte, _ cudakernel.JITOptions) (driver.Module, error) { return s.load(image), nil }
	ops.function = func(m driver.Module, name string) (driver.Function, error) {
		if _, err := s.function(m, name); err != nil {
			return 0, err
		}
		return 20, nil
	}
	e := &Execution{ops: ops, limits: tr.limits}
	if err := e.execute(context.Background(), source, tr.slots, 5); err != nil {
		t.Fatalf("execute: %v (function lookups %q)", err, s.functions)
	}
	defer e.Close()
	t.Logf("function lookups %q", s.functions)
	if want := []string{"1:" + tr.Artifact.EntryPoint()}; !slices.Equal(s.functions, want) {
		t.Errorf("function lookups %q, want %q", s.functions, want)
	}
	if s.images[1] != strings.TrimRight(string(tr.Artifact.Bytes()), "\x00") {
		t.Fatal("loaded module is not the emitted PTX")
	}
}
