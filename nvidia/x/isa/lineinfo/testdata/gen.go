//go:build ignore

// Gen regenerates the fixtures of this directory. The fused_gate and
// fused_layered units come from testdata/wiring, a program that builds them
// with cudatensor and lowers them with cudafuse; taking them from that path
// rather than writing them by hand is what makes the fixtures carry the
// function and callers of every line as the compiler recorded them. The
// forward fixture is compiled from forward.cu, the hand-written CUDA the
// package's tests embed.
//
// Usage:
//
//	go run testdata/gen.go [-arch sm_121]
//
// It needs a GPU with NVRTC and an nvdisasm that understands the target. The
// program records absolute paths, so each unit's files are rewritten relative
// to the module root before anything is compiled: the checked-in artifacts
// then name the same files on every machine.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	isasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// moduleRoot is the directory the rewritten paths are relative to, as seen
// from this program's working directory, which is the package directory.
const moduleRoot = "../../.."

func main() {
	log.SetFlags(0)
	log.SetPrefix("gen: ")
	arch := flag.String("arch", "sm_121", "physical architecture to compile for")
	flag.Parse()
	if err := run(context.Background(), *arch); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, arch string) error {
	dir, err := os.MkdirTemp("", "cudalineinfo-fixtures")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	absModRoot, err := filepath.Abs(moduleRoot)
	if err != nil {
		return err
	}
	if realModRoot, err := filepath.EvalSymlinks(absModRoot); err == nil {
		absModRoot = realModRoot
	}
	gowork := "off"
	repoRoot := filepath.Dir(absModRoot)
	if _, err := os.Stat(filepath.Join(repoRoot, "egraphcore", "go.mod")); err == nil {
		workFile := filepath.Join(dir, "go.work")
		workBody := fmt.Sprintf("go 1.27.0\n\nuse (\n\t%q\n\t%q\n\t%q\n\t%q\n)\n\n"+
			"replace (\n\tgithub.com/tmc/lib/ebpfhost v0.1.0 => %q\n"+
			"\tgithub.com/tmc/lib/egraphcore v0.1.0 => %q\n"+
			"\tgithub.com/tmc/lib/gguf v0.1.0 => %q\n)\n",
			filepath.Join(repoRoot, "ebpfhost"),
			filepath.Join(repoRoot, "egraphcore"),
			filepath.Join(repoRoot, "gguf"),
			absModRoot,
			filepath.Join(repoRoot, "ebpfhost"),
			filepath.Join(repoRoot, "egraphcore"),
			filepath.Join(repoRoot, "gguf"),
		)
		if err := os.WriteFile(workFile, []byte(workBody), 0o600); err != nil {
			return err
		}
		gowork = workFile
	}
	cmd := exec.CommandContext(ctx, "go", "run", "./x/isa/lineinfo/testdata/wiring", dir)
	cmd.Dir = absModRoot
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "GOWORK=") && !strings.HasPrefix(kv, "PWD=") {
			env = append(env, kv)
		}
	}
	cmd.Env = append(env, "GOWORK="+gowork)
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("run wiring: %w", err)
	}
	for _, name := range []string{"fused_gate", "fused_layered"} {
		unit, err := readUnit(filepath.Join(dir, name+".json"))
		if err != nil {
			return err
		}
		data, err := json.MarshalIndent(unit, "", "\t")
		if err != nil {
			return err
		}
		if err := os.WriteFile("testdata/"+name+".json", append(data, '\n'), 0o644); err != nil {
			return err
		}
		if err := os.WriteFile("testdata/"+name+".cu", []byte(unit.SourceWithLineDirectives()), 0o644); err != nil {
			return err
		}
		if err := write(ctx, unit, arch, "testdata/"+name, nil); err != nil {
			return err
		}
	}
	// The fast-math build of the first kernel is the other side of the diff
	// the package reports.
	unit, err := readUnit(filepath.Join(dir, "fused_gate.json"))
	if err != nil {
		return err
	}
	if err := write(ctx, unit, arch, "testdata/fused_gate-fast", []nvrtc.Option{nvrtc.WithFastMath()}); err != nil {
		return err
	}
	return forward(ctx, arch)
}

// forward compiles testdata/forward.cu, which is hand-written CUDA rather
// than a lowered unit: it has no line map, so its own lines are the program.
// The package's tests embed the same file, and disassembling it is what tells
// them the spellings a compiler really emits. Its kernels have C++ linkage,
// and matching a caller's geglu against the _Z5gegluPKfPfi that comes back is
// the case a hand-authored fixture is free to leave out.
func forward(ctx context.Context, arch string) error {
	src, err := os.ReadFile("testdata/forward.cu")
	if err != nil {
		return err
	}
	unit := lineinfo.Unit{Name: "forward", Source: string(src), Kernels: []string{"geglu", "rmsnorm"}}
	return write(ctx, unit, arch, "testdata/forward", nil)
}

// write compiles the unit and writes its PTX and disassembly under prefix.
//
// NVRTC resolves the relative names of the #line directives against the
// working directory, so the artifacts come back naming absolute paths of the
// machine that built them. Stripping that prefix again leaves the names the
// unit uses, which is what makes the fixtures readable anywhere.
func write(ctx context.Context, unit lineinfo.Unit, arch, prefix string, extra []nvrtc.Option) error {
	a, err := lineinfo.Compile(ctx, unit, lineinfo.Options{Arch: arch, NVRTC: extra})
	if err != nil {
		return err
	}
	sass, err := isasass.Disassembler{}.Disassemble(ctx, a.Module.CUBIN(), isasass.Options{PrintCode: true, SourceLines: true})
	if err != nil {
		return fmt.Errorf("disassemble %s: %w", unit.Name, err)
	}
	cwd, err := os.Getwd()
	if err != nil {
		return err
	}
	strip := func(text []byte) []byte {
		return bytes.ReplaceAll(text, []byte(cwd+string(filepath.Separator)), nil)
	}
	for suffix, data := range map[string][]byte{
		".ptx":  []byte(a.PTX),
		".sass": sass.Stdout,
	} {
		if err := os.WriteFile(prefix+suffix, strip(data), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// readUnit reads an exported unit and rewrites every path it names relative
// to the module root.
func readUnit(path string) (lineinfo.Unit, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return lineinfo.Unit{}, err
	}
	var u lineinfo.Unit
	if err := json.Unmarshal(data, &u); err != nil {
		return u, fmt.Errorf("decode %s: %w", path, err)
	}
	root, err := filepath.Abs(moduleRoot)
	if err != nil {
		return u, err
	}
	rel := func(file string) string {
		if r, err := filepath.Rel(root, file); err == nil && !strings.HasPrefix(r, "..") {
			return r
		}
		return file
	}
	for n, loc := range u.LineMap {
		loc.File = rel(loc.File)
		callers := make([]graph.Frame, len(loc.Callers))
		for i, c := range loc.Callers {
			c.File = rel(c.File)
			callers[i] = c
		}
		loc.Callers = callers
		u.LineMap[n] = loc
	}
	return u, nil
}
