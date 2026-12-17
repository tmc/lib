package main

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestRequiredInputs(t *testing.T) {
	for _, c := range []config{{}, {Ref: "tag", Artifacts: t.TempDir(), Profile: "bad"}, {Ref: "tag", Artifacts: t.TempDir(), Profile: "linux-amd64"}} {
		if e := run(c); e == nil {
			t.Fatal("missing input accepted")
		}
	}
}
func TestRetainedBundle(t *testing.T) {
	d := t.TempDir()
	os.Mkdir(filepath.Join(d, "exports"), 0755)
	p := module + "/driver"
	path := exportPath(filepath.Join(d, "exports"), p)
	os.WriteFile(path, []byte("export"), 0644)
	h, _ := fileSHA(path)
	b := bundle{1, "nvidia/v0.1.0", "commit", "tree", "linux-amd64", "go1.27.0", "tool", map[string]string{p: h}}
	if e := validateBundle(b, b, d); e != nil {
		t.Fatal(e)
	}
	for _, name := range []string{"profile", "tool", "hash", "empty"} {
		t.Run(name, func(t *testing.T) {
			bad := b
			bad.Exports = map[string]string{p: h}
			switch name {
			case "profile":
				bad.Profile = "windows-amd64"
			case "tool":
				bad.ToolSHA = "different"
			case "hash":
				bad.Exports[p] = "changed"
			case "empty":
				bad.Exports = nil
			}
			if e := validateBundle(bad, b, d); e == nil {
				t.Fatal("invalid bundle accepted")
			}
		})
	}
}
func bindingFixture(t *testing.T, body, freeze string) string {
	t.Helper()
	d := t.TempDir()
	os.WriteFile(filepath.Join(d, "upstream.json"), []byte(`{"packages":{"driver":{}}}`), 0644)
	os.Mkdir(filepath.Join(d, "driver"), 0755)
	if e := os.WriteFile(filepath.Join(d, "driver", "frozennames.txt"), []byte(freeze), 0644); e != nil {
		t.Fatal(e)
	}
	if e := os.WriteFile(filepath.Join(d, "driver", "init.gen.go"), []byte("package driver\n"+body), 0644); e != nil {
		t.Fatal(e)
	}
	return d
}

const simple = `var symFoo uintptr
func load(){symFoo = registerSym("cuFoo")}
func Foo(){helper()}
func helper(){call(symFoo)}
`

func TestBindingChanges(t *testing.T) {
	a := bindingFixture(t, simple, "Foo cuFoo\n")
	for _, tt := range []struct {
		name, body, freeze string
		bad                bool
	}{
		{"same", simple, "Foo cuFoo\n", false},
		{"newfrozen", simple + "\nvar symBar uintptr\nfunc loadBar(){symBar=registerSym(\"cuBar\")}\nfunc Bar(){call(symBar)}\n", "Foo cuFoo\nBar cuBar\n", false},
		{"removed", simple, "", true},
		{"movedmap", simple, "Foo cuBar\n", true},
		{"movedbinding", strings.Replace(simple, "cuFoo", "cuBar", 1), "Foo cuFoo\n", true},
		{"chain", `var chain = symbolChain{symbols: []string{"cuFoo_v2", "cuFoo"}}
var symFoo uintptr
func load(){symFoo = registerSymChain(&chain)}
func Foo(){call(symFoo)}`, "Foo cuFoo\n", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := bindingFixture(t, tt.body, tt.freeze)
			_, _, e := compareBindings(a, b)
			if (e != nil) != tt.bad {
				t.Fatalf("error=%v", e)
			}
		})
	}
}
func TestAvailabilityCoverage(t *testing.T) {
	for _, tt := range []struct {
		name, manifest string
		file, good     bool
	}{
		{"none", `{"packages":{"driver":{}}}`, false, true},
		{"complete", `{"packages":{"driver":{}}}`, true, true},
		{"partial", `{"packages":{"driver":{},"nvml":{}}}`, true, false},
		{"empty", `{"packages":{}}`, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d := t.TempDir()
			os.WriteFile(filepath.Join(d, "upstream.json"), []byte(tt.manifest), 0644)
			if tt.file {
				os.Mkdir(filepath.Join(d, "driver"), 0755)
				os.WriteFile(filepath.Join(d, "driver", "api.gen.txt"), nil, 0644)
			}
			_, e := availabilityPresent(d)
			if (e == nil) != tt.good {
				t.Fatalf("error=%v", e)
			}
		})
	}
}
func TestAdvisory(t *testing.T) {
	if !isX(module+"/x/nvrtcx") || isX(module+"/nvrtc") || isX(module+"/xyz") {
		t.Fatal("wrong advisory classification")
	}
}

func TestGateControls(t *testing.T) {
	target := "linux-amd64"
	if target == runtime.GOOS+"-"+runtime.GOARCH {
		target = "linux-arm64"
	}
	for _, tt := range []struct {
		name                                                      string
		incompatible, advisory, dirty, accepted, first, bootstrap bool
		bad                                                       bool
	}{
		{name: "compatible"}, {name: "incompatible", incompatible: true, bad: true}, {name: "advisory", advisory: true}, {name: "dirty", dirty: true, bad: true}, {name: "reviewed", incompatible: true, accepted: true},
		{name: "bootstrap-missing", first: true, bad: true},
		{name: "bootstrap-approved", first: true, bootstrap: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			task := t.TempDir()
			oldRoot := filepath.Join(task, "old", "nvidia")
			newRoot := filepath.Join(task, "new", "nvidia")
			for _, dir := range []string{oldRoot, newRoot} {
				os.MkdirAll(filepath.Join(dir, "driver"), 0755)
				os.WriteFile(filepath.Join(dir, "upstream.json"), []byte(`{"packages":{"driver":{}}}`), 0644)
				os.WriteFile(filepath.Join(dir, "driver", "api.gen.txt"), []byte("fixture command supplies availability validation"), 0644)
				os.WriteFile(filepath.Join(dir, "driver", "frozennames.txt"), nil, 0644)
			}
			if tt.first {
				os.Remove(filepath.Join(oldRoot, "driver", "api.gen.txt"))
			}
			ref := "nvidia/v0.1.0"
			oldcommit := "oldcommit"
			if tt.first {
				ref = publishedReference
				oldcommit = publishedReference
			}
			tool := filepath.Join(task, "apidiff")
			os.WriteFile(tool, []byte("tool"), 0755)
			saved := command
			defer func() { command = saved }()
			command = func(dir string, env []string, name string, args ...string) ([]byte, error) {
				if name == "git" {
					switch strings.Join(args, " ") {
					case "rev-parse --show-toplevel":
						return []byte(filepath.Dir(dir)), nil
					case "rev-parse HEAD":
						if dir == oldRoot {
							return []byte(oldcommit), nil
						}
						return []byte("newcommit"), nil
					case "status --porcelain --untracked-files=all":
						if tt.dirty && dir == newRoot {
							return []byte(" M dirty"), nil
						}
						return nil, nil
					case "rev-parse refs/tags/nvidia/v0.1.0^{commit}", "rev-parse " + publishedReference + "^{commit}":
						return []byte(oldcommit), nil
					case "rev-parse HEAD:nvidia":
						return []byte("tree"), nil
					}
					t.Fatalf("unexpected git %v", args)
				}
				if name == "go" {
					switch args[0] {
					case "version":
						return []byte("go version go1.27.0 test"), nil
					case "list":
						goos, arch, _ := strings.Cut(target, "-")
						if !slices.Contains(env, "GOOS="+goos) || !slices.Contains(env, "GOARCH="+arch) {
							t.Errorf("package list does not use target %s: %v", target, env)
						}
						return []byte(`{"ImportPath":"` + module + `/driver","Name":"driver"}` + "\n" + `{"ImportPath":"` + module + `/x/helper","Name":"helper"}`), nil
					case "run":
						if !slices.Contains(env, "GOOS="+runtime.GOOS) || !slices.Contains(env, "GOARCH="+runtime.GOARCH) {
							t.Errorf("cudachangelog must run on the host: %v", env)
						}
						return nil, nil
					}
				}
				if name == tool {
					if args[0] == "-w" {
						return nil, os.WriteFile(args[1], []byte(dir+args[2]), 0644)
					}
					pkg := strings.Contains(strings.Join(args, " "), "x__helper")
					changed := tt.incompatible && !pkg || tt.advisory && pkg
					if changed {
						return []byte("Incompatible changes:\n- Foo: removed\n"), nil
					}
					return nil, nil
				}
				t.Fatalf("unexpected command %s %v", name, args)
				return nil, nil
			}
			retained := filepath.Join(task, "retained")
			if e := run(config{Root: oldRoot, Ref: ref, Artifacts: retained, Profile: target, Tool: tool, Retain: true, FirstRelease: tt.first}); e != nil {
				t.Fatal(e)
			}
			c := config{Root: newRoot, Baseline: oldRoot, Ref: ref, Exports: retained, Artifacts: filepath.Join(task, "current"), Profile: target, Tool: tool, FirstRelease: tt.first}
			if tt.accepted || tt.bootstrap {
				p := filepath.Join(task, "decision.json")
				save(p, decision{BaselineCommit: oldcommit, CurrentCommit: "newcommit", Profile: target, AvailabilityBootstrap: tt.bootstrap, Incompatible: map[string]string{module + "/driver": sum([]byte("Incompatible changes:\n- Foo: removed\n"))}})
				if tt.bootstrap {
					save(p, decision{BaselineCommit: oldcommit, CurrentCommit: "newcommit", Profile: target, AvailabilityBootstrap: true})
				}
				c.Decision = p
			}
			e := run(c)
			if (e != nil) != tt.bad {
				t.Fatalf("run error=%v want bad=%v", e, tt.bad)
			}
			if !tt.dirty {
				var r report
				if e := readJSON(filepath.Join(c.Artifacts, "report.json"), &r); e != nil {
					t.Fatal(e)
				}
				if len(r.API) != 2 {
					t.Fatal("API halves not captured")
				}
				if _, e := os.Stat(exportPath(filepath.Join(c.Artifacts, "exports"), module+"/driver")); e != nil {
					t.Fatal(e)
				}
			}
		})
	}
}

func TestNextTag(t *testing.T) {
	for _, tt := range []struct {
		ref   string
		first bool
		want  string
	}{{"nvidia/v0.1.0", false, "nvidia/v0.1.1"}, {"refs/tags/nvidia/v2.3.4", false, "nvidia/v2.3.5"}, {publishedReference, true, "nvidia/v0.1.0"}} {
		got, e := nextTag(tt.ref, tt.first)
		if e != nil || got != tt.want {
			t.Fatalf("tag %q %v", got, e)
		}
	}
	if _, e := nextTag("other/v1.0.0", false); e == nil {
		t.Fatal("foreign tag accepted")
	}
}
func TestCompatibleHalf(t *testing.T) {
	full := []byte("Incompatible changes:\n- Foo: removed\nCompatible changes:\n- Bar: added\n")
	got := string(compatibleHalf(full))
	if got != "Compatible changes:\n- Bar: added\n" {
		t.Fatal(got)
	}
}

func TestChainOrderReported(t *testing.T) {
	body := `var chain = symbolChain{symbols: []string{"cuFoo_v2", "cuFoo"}}
var symFoo uintptr
func load(){symFoo = registerSymChain(&chain)}
func Foo(){call(symFoo)}`
	a := bindingFixture(t, body, "Foo cuFoo\n")
	b := bindingFixture(t, strings.Replace(body, `"cuFoo_v2", "cuFoo"`, `"cuFoo", "cuFoo_v2"`, 1), "Foo cuFoo\n")
	_, moves, e := compareBindings(a, b)
	if e != nil {
		t.Fatal(e)
	}
	if len(moves) == 0 {
		t.Fatal("chain priority change omitted")
	}
}

func TestPrivateRawNameFrozenBinding(t *testing.T) {
	a := bindingFixture(t, `var symgraphInstantiate uintptr
func load(){symgraphInstantiate=registerSym("cuGraphInstantiateWithFlags")}
func graphInstantiate(){call(symgraphInstantiate)}
type Graph int
func (g Graph) Instantiate(){graphInstantiate()}`, "GraphInstantiate cuGraphInstantiateWithFlags\n")
	b := bindingFixture(t, `var symgraphInstantiate uintptr
func load(){symgraphInstantiate=registerSym("cuWrongFamily")}
func graphInstantiate(){call(symgraphInstantiate)}
type Graph int
func (g Graph) Instantiate(){graphInstantiate()}`, "GraphInstantiate cuGraphInstantiateWithFlags\n")
	if _, _, e := compareBindings(a, b); e == nil {
		t.Fatal("raw generated Go name binding drift missed")
	}
}

func TestLoaderDoesNotMaskBindingDrift(t *testing.T) {
	a := bindingFixture(t, `var symFoo, symOther uintptr
func load(){symFoo=registerSym("cuFoo");symOther=registerSym("cuOther")}
func checkLib(){load()}
func Foo(){checkLib();call(symFoo)}`, "Foo cuFoo\n")
	b := bindingFixture(t, `var symFoo, symOther uintptr
func load(){symFoo=registerSym("cuWrong");symOther=registerSym("cuFoo")}
func checkLib(){load()}
func Foo(){checkLib();call(symFoo)}`, "Foo cuFoo\n")
	if _, _, e := compareBindings(a, b); e == nil {
		t.Fatal("loader's other symbol masked moved frozen binding")
	}
}

func TestWrapperRedirectDecision(t *testing.T) {
	body := `var symFoo,symOther uintptr
func load(){symFoo=registerSym("cuFoo");symOther=registerSym("cuOther")}
func Foo(){call(symFoo)}`
	a := bindingFixture(t, body, "Foo cuFoo\n")
	b := bindingFixture(t, strings.Replace(body, "call(symFoo)", "call(symOther)", 1), "Foo cuFoo\n")
	if _, _, e := compareBindings(a, b); e == nil {
		t.Fatal("wrapper's changed family masked by unused old registration")
	}
	before, _ := symbols(a)
	after, _ := symbols(b)
	key := "driver.Foo"
	proof := redirectProof(key, actualBinding(key, before), actualBinding(key, after))
	if _, _, e := compareBindingsWithDecisions(a, b, map[string]redirectDecision{key: {SHA256: proof, OldWrapperSignature: wrapperSignature(key, before), NewWrapperSignature: wrapperSignature(key, after)}}); e != nil {
		t.Fatal(e)
	}
	if _, _, e := compareBindingsWithDecisions(a, b, map[string]redirectDecision{key: {SHA256: "wronghash"}}); e == nil {
		t.Fatal("unreviewed redirect accepted")
	}
}

func TestRedirectSignatureControls(t *testing.T) {
	body := `var symFoo,symOther uintptr
func load(){symFoo=registerSym("cuFoo");symOther=registerSym("cuOther")}
func Foo(value int) (result int){call(symFoo);return 0}`
	a := bindingFixture(t, body, "Foo cuFoo\n")
	b := bindingFixture(t, strings.Replace(body, "call(symFoo)", "call(symOther)", 1), "Foo cuFoo\n")
	before, _ := symbols(a)
	after, _ := symbols(b)
	key := "driver.Foo"
	d := redirectDecision{SHA256: redirectProof(key, actualBinding(key, before), actualBinding(key, after)), OldWrapperSignature: wrapperSignature(key, before), NewWrapperSignature: wrapperSignature(key, after)}
	if strings.Contains(d.OldWrapperSignature, "value") || strings.Contains(d.OldWrapperSignature, "result") {
		t.Fatal("parameter names leaked into normalized signature")
	}
	if _, _, e := compareBindingsWithDecisions(a, b, map[string]redirectDecision{key: d}); e != nil {
		t.Fatal(e)
	}
	d.NewWrapperSignature = "Other func(string)"
	if _, _, e := compareBindingsWithDecisions(a, b, map[string]redirectDecision{key: d}); e == nil {
		t.Fatal("bad Go wrapper signature accepted")
	}
	if _, _, e := compareBindingsWithDecisions(a, b, map[string]redirectDecision{"driver.Stale": d}); e == nil {
		t.Fatal("stale method identity accepted")
	}
}
func TestRedirectEvidence(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "decision.json")
	proof := filepath.Join(dir, "dispatch-proof.md")
	os.WriteFile(proof, []byte("reviewed FFI4/5 source/header proof"), 0644)
	h, _ := fileSHA(proof)
	d := redirectDecision{SHA256: "redirecthash", Policy: "versioning-macro-floor-shim", OldWrapperSignature: "Foo func()", NewWrapperSignature: "Foo func()", OldSymbolSignature: "cuOld(void)", NewSymbolSignature: "cuNew(void)", Evidence: []redirectEvidence{{Path: "dispatch-proof.md", SHA256: h}}}
	if e := verifyRedirectEvidence(file, map[string]redirectDecision{"driver.Foo": d}); e != nil {
		t.Fatal(e)
	}
	os.WriteFile(proof, []byte("changed proof"), 0644)
	if e := verifyRedirectEvidence(file, map[string]redirectDecision{"driver.Foo": d}); e == nil {
		t.Fatal("changed dispatch proof accepted")
	}
}
