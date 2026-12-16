package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"go/ast"
	goformat "go/format"
	"go/parser"
	"go/token"
	"math"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
)

const imps = `import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)
`

// A gen accumulates Go source.
type gen struct {
	bytes.Buffer
}

func (g *gen) p(format string, args ...any) {
	fmt.Fprintf(g, format, args...)
	g.WriteByte('\n')
}

// doc writes text as a doc comment.
func (g *gen) doc(text string) {
	for line := range strings.Lines(text) {
		g.p("//%s", strings.TrimRight(" "+line, " \n"))
	}
}

// generate returns the Go source of the binding of m and of its test.
func generate(cfg *config, m *module) (src, test []byte, err error) {
	outKind, err := resolveOutputKind(cfg, m)
	if err != nil {
		return nil, nil, err
	}
	if err := validateWitnessSchemas(m); err != nil {
		return nil, nil, err
	}
	sum, err := sumFiles(cfg.dir, m.files)
	if err != nil {
		return nil, nil, err
	}
	prov, err := computeProvenance(cfg, m, outKind, sum)
	if err != nil {
		return nil, nil, err
	}
	mixed := outKind == "ptx-tileir"
	var hasSIMT, hasTile, hasSharedSIMT, hasCXXGlobal bool
	for _, k := range m.kernels {
		if k.tile {
			hasTile = true
		} else {
			hasSIMT = true
			if k.shared {
				hasSharedSIMT = true
			}
		}
	}
	for _, gl := range m.globals {
		if gl.cxx {
			hasCXXGlobal = true
			break
		}
	}
	t := cfg.typeName
	T := upperFirst(t) // for the names of functions about t
	loadName, compileName, newName := "load"+T, "compile"+T, "new"+T
	if isUpper(t) {
		loadName = "Load" + T
	}

	var g gen
	g.header(cfg)
	g.p("//go:embed %s", strings.Join(m.files, " "))
	g.p("var %sFiles embed.FS", t)
	g.p("")
	g.p("// %sSum is the SHA-256 of the files %s was generated from.", t, cfg.output)
	g.p("const %sSum = %q", t, sum)
	if m.synthesized != "" {
		g.p("")
		g.p("const %sSynthesized = %q", t, m.synthesized)
	}
	g.provenance(cfg, prov)
	g.p("")
	g.p("// %s is %s, compiled with NVRTC and loaded on a device.", t, cfg.file)
	g.p("type %s struct {", t)
	g.p("dev *cuda.Device")
	g.p("mod *cuda.Module")
	g.p("raw driver.Module")
	if mixed {
		g.p("tileMod *cuda.Module")
		g.p("tileRaw driver.Module")
	}
	g.p("unchecked atomic.Bool")
	if hasSharedSIMT {
		g.p("smemMu sync.Mutex")
		g.p("dynSmem [%d]atomic.Uint32", len(m.kernels))
	}
	if hasCXXGlobal {
		g.p("globalSyms [%d]string", len(m.globals))
	}
	g.p("kernels [%d]*cuda.Kernel", len(m.kernels))
	g.p("}")
	g.p("")
	if len(m.consts) > 0 {
		g.p("// The enum constants and numeric macros of %s.", cfg.file)
		g.p("const (")
		for _, c := range m.consts {
			g.p("%s = %s // %s", c.goName, c.value, c.cName)
		}
		g.p(")")
		g.p("")
	}
	g.p("// %sKernels are the names of the kernels of %s; those with C++ linkage are NVRTC name expressions.", t, t)
	g.p("var %sKernels = [...]struct {", t)
	g.p("name string")
	g.p("cxx bool")
	if mixed {
		g.p("tile bool")
	}
	g.p("}{")
	for _, k := range m.kernels {
		if mixed {
			g.p("{%q, %v, %v},", k.name, k.cxx, k.tile)
		} else {
			g.p("{%q, %v},", k.name, k.cxx)
		}
	}
	g.p("}")
	g.p("")
	if hasCXXGlobal {
		g.p("var %sGlobals = [...]struct { name string; cxx bool }{", t)
		for _, gl := range m.globals {
			g.p("{%q, %v},", gl.name, gl.cxx)
		}
		g.p("}")
		g.p("")
	}
	if cfg.deviceOnly {
		g.p("const %sDeviceOnlyPreamble = \"#ifdef __cplusplus\\n#include <type_traits>\\n#endif\\n#if defined(__CUDACC_RTC__) && !defined(CUDART_VERSION) && defined(__CUDACC_VER_MAJOR__)\\n#define CUDART_VERSION (__CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10)\\n#endif\\n#if defined(__CUDACC_RTC__) && !defined(__extension__)\\n#define __extension__\\n#endif\\n#line 1\\n\"", t)
		g.p("func %sHasPragmaOnce(s string) bool {", t)
		g.p("for line := range strings.Lines(s) {")
		g.p("trimmed := strings.TrimSpace(line)")
		g.p("if strings.HasPrefix(trimmed, \"#\") {")
		g.p("if fs := strings.Fields(trimmed[1:]); len(fs) >= 2 && fs[0] == \"pragma\" && fs[1] == \"once\" { return true }")
		g.p("}")
		g.p("}")
		g.p("return false")
		g.p("}")
		g.p("func %sDeviceOnlyHeaders(fsys fs.FS) ([]nvrtc.Option, error) {", t)
		g.p("var opts []nvrtc.Option")
		g.p("err := fs.WalkDir(fsys, \".\", func(p string, d fs.DirEntry, err error) error {")
		g.p("if err != nil || d.IsDir() { return err }")
		g.p("b, err := fs.ReadFile(fsys, p)")
		g.p("if err != nil { return err }")
		g.p("filtered := %sDeviceOnly(string(b))", t)
		g.p("if %sHasPragmaOnce(filtered) {", t)
		g.p("sum := sha256.Sum256(b)")
		g.p("guard := fmt.Sprintf(\"__CUDABIND_ONCE_%%x__\", sum[:8])")
		g.p("filtered = \"#ifndef \" + guard + \"\\n#define \" + guard + \"\\n#line 1\\n\" + filtered + \"\\n#endif\\n\"")
		g.p("}")
		g.p("opts = append(opts, nvrtc.WithHeader(p, filtered))")
		g.p("return nil")
		g.p("})")
		g.p("return opts, err")
		g.p("}")
		g.emitDeviceOnlyRuntime(t)
		g.p("")
	}

	g.p("// %s compiles %s for dev with the options cudabind was run with, then opts.", compileName, cfg.file)
	g.p("// It appends extra to the source.")
	g.p("func %s(dev *cuda.Device, extra string, opts ...nvrtc.Option) (*nvrtc.CompiledModule, error) {", compileName)
	g.p("h := sha256.New()")
	g.p("for _, name := range [...]string{%s} {", quoteList(m.files))
	g.p("b, err := %sFiles.ReadFile(name)", t)
	g.p("if err != nil { return nil, err }")
	g.p(`fmt.Fprintf(h, "%%s\x00%%d\x00", name, len(b))`)
	g.p("h.Write(b)")
	g.p("}")
	g.p("if fmt.Sprintf(\"%%x\", h.Sum(nil)) != %sSum {", t)
	g.p("return nil, fmt.Errorf(\"%s or a file it includes has changed since %s was generated; run go generate\")", cfg.file, cfg.output)
	g.p("}")
	g.p("src, err := %sFiles.ReadFile(%q)", t, cfg.file)
	g.p("if err != nil { return nil, err }")
	g.p("var exprs []string")
	g.p("for _, k := range %sKernels {", t)
	g.p("if k.cxx { exprs = append(exprs, k.name) }")
	g.p("}")
	if hasCXXGlobal {
		g.p("for _, gl := range %sGlobals {", t)
		g.p("if gl.cxx { exprs = append(exprs, gl.name) }")
		g.p("}")
	}
	useVirtualArch := outKind == "ptx" || outKind == "tileir" || outKind == "ptx-tileir"
	if useVirtualArch {
		g.p("if dev == nil { return nil, fmt.Errorf(\"nil device\") }")
		g.p("major, minor, err := dev.ComputeCapability()")
		g.p("if err != nil { return nil, err }")
	}
	g.p("o := []nvrtc.Option{")
	g.p("nvrtc.WithName(%q),", cfg.file)
	if !cfg.deviceOnly {
		g.p("nvrtc.WithHeadersFS(%sFiles),", t)
	}
	g.p("nvrtc.WithNameExpressions(exprs...),")
	if useVirtualArch {
		g.p("nvrtc.WithArch(major, minor),")
	} else {
		g.p("nvrtc.WithDeviceArch(dev),")
	}
	switch outKind {
	case "ptx":
		g.p("nvrtc.WithOutput(nvrtc.OutputPTX),")
	case "cubin":
		g.p("nvrtc.WithOutput(nvrtc.OutputCUBIN),")
	case "tileir":
		g.p("nvrtc.WithOutput(nvrtc.OutputTileIR), // --tile-only")
	case "ptx-tileir":
		g.p("nvrtc.WithOutput(nvrtc.OutputPTXTileIR), // --enable-tile")
	}
	if len(cfg.defines) > 0 {
		g.p("nvrtc.WithDefines(%s),", quoteList(cfg.defines))
	}
	if cfg.std != "" {
		g.p("nvrtc.WithStandard(%q),", cfg.std)
	}
	if cfg.defaultDevice {
		g.p("nvrtc.WithDefaultDevice(),")
	}
	for _, f := range cfg.nvrtcFlags {
		g.p("nvrtc.WithFlag(%q),", f)
	}
	g.p("}")
	if cfg.deviceOnly {
		g.p("hdrs, err := %sDeviceOnlyHeaders(%sFiles)", t, t)
		g.p("if err != nil { return nil, err }")
		g.p("o = append(o, hdrs...)")
	}
	for i, dir := range cfg.includes {
		if dir == "." {
			continue
		}
		g.p("dir%d, err := fs.Sub(%sFiles, %q)", i, t, dir)
		g.p("if err != nil { return nil, err }")
		if cfg.deviceOnly {
			g.p("hdrs%d, err := %sDeviceOnlyHeaders(dir%d)", i, t, i)
			g.p("if err != nil { return nil, err }")
			g.p("o = append(o, hdrs%d...)", i)
		} else {
			g.p("o = append(o, nvrtc.WithHeadersFS(dir%d))", i)
		}
	}
	srcExpr := "string(src)"
	if cfg.deviceOnly {
		srcExpr = t + "DeviceOnlyPreamble+" + t + "DeviceOnly(string(src))"
	}
	if m.synthesized != "" {
		g.p("return nvrtc.Compile(%s+%sSynthesized+extra, append(o, opts...)...)", srcExpr, t)
	} else {
		g.p("return nvrtc.Compile(%s+extra, append(o, opts...)...)", srcExpr)
	}
	g.p("}")
	g.p("")

	g.p("// %s compiles %s for dev and loads it. The options follow those", loadName, cfg.file)
	g.p("// cudabind was run with.")
	g.p("// Failed cleanup is retained by an error implementing io.Closer, reachable")
	g.p("// with errors.As. Retry Close on that error before closing dev.")
	g.p("func %s(dev *cuda.Device, opts ...nvrtc.Option) (*%s, error) {", loadName, t)
	g.p("cm, err := %s(dev, \"\", opts...)", compileName)
	g.p("if err != nil { return nil, fmt.Errorf(\"%s: %%w\", err) }", cfg.file)
	g.p("return %s(dev, cm)", newName)
	g.p("}")
	g.p("")
	g.p("func %s(dev *cuda.Device, cm *nvrtc.CompiledModule) (*%s, error) {", newName, t)
	switch outKind {
	case "auto":
		g.p("raw, err := cm.Load(dev)")
	case "ptx-tileir":
		g.p("raw, err := cm.LoadOutput(dev, nvrtc.OutputPTX)")
	default:
		g.p("raw, err := cm.LoadOutput(dev, %s)", nvrtcOutputExpr(outKind))
	}
	g.p("if err != nil { return nil, fmt.Errorf(\"%s: %%w\", err) }", cfg.file)
	g.p("mod, err := cuda.OwnModule(dev, raw)")
	g.p("if err != nil {")
	g.p("unloaded := false")
	g.p("return nil, %sCleanup(err, func() error {", t)
	g.p("if unloaded { return nil }")
	g.p("return dev.WithContext(func() error {")
	g.p("if err := raw.Close(); err != nil { return err }")
	g.p("unloaded = true; return nil")
	g.p("})")
	g.p("})")
	g.p("}")
	if mixed {
		g.p("tileRaw, err := cm.LoadOutput(dev, nvrtc.OutputTileIR)")
		g.p("if err != nil {")
		g.p("return nil, %sCleanup(err, mod.Close)", t)
		g.p("}")
		g.p("tileMod, err := cuda.OwnModule(dev, tileRaw)")
		g.p("if err != nil {")
		g.p("tileUnloaded := false")
		g.p("modClosed := false")
		g.p("return nil, %sCleanup(err, func() error {", t)
		g.p("var cerr error")
		g.p("if !tileUnloaded {")
		g.p("cerr = dev.WithContext(func() error {")
		g.p("if err := tileRaw.Close(); err != nil { return err }")
		g.p("tileUnloaded = true; return nil")
		g.p("})")
		g.p("}")
		g.p("if !modClosed {")
		g.p("if merr := mod.Close(); merr != nil { cerr = errors.Join(cerr, merr) } else { modClosed = true }")
		g.p("}")
		g.p("return cerr")
		g.p("})")
		g.p("}")
		g.p("m := &%s{dev: dev, mod: mod, raw: raw, tileMod: tileMod, tileRaw: tileRaw}", t)
		g.p("for i, k := range %sKernels {", t)
		g.p("name := k.name")
		g.p("if k.cxx { name, _ = cm.LoweredName(k.name) }")
		g.p("target := mod")
		g.p("if k.tile { target = tileMod }")
		g.p("if m.kernels[i], err = target.Function(name); err != nil {")
		g.p("return nil, %sCleanup(err, m.Close)", t)
		g.p("}")
		g.p("}")
	} else {
		g.p("m := &%s{dev: dev, mod: mod, raw: raw}", t)
		g.p("for i, k := range %sKernels {", t)
		g.p("name := k.name")
		g.p("if k.cxx { name, _ = cm.LoweredName(k.name) }")
		g.p("if m.kernels[i], err = mod.Function(name); err != nil {")
		g.p("return nil, %sCleanup(err, mod.Close)", t)
		g.p("}")
		g.p("}")
	}
	if hasCXXGlobal {
		g.p("for i, gl := range %sGlobals {", t)
		g.p("name := gl.name")
		g.p("if gl.cxx { if lowered, _ := cm.LoweredName(gl.name); lowered != \"\" { name = lowered } }")
		g.p("m.globalSyms[i] = name")
		g.p("}")
	}
	g.p("return m, nil")
	g.p("}")
	g.p("")
	g.p("// %sCleanupError retains failed cleanup for retry through errors.As and io.Closer.", t)
	g.p("type %sCleanupError struct { mu sync.Mutex; err error; close func() error }", t)
	g.p("func (e *%sCleanupError) Error() string { return e.err.Error() }", t)
	g.p("func (e *%sCleanupError) Unwrap() error { return e.err }", t)
	g.p("func (e *%sCleanupError) Close() error {", t)
	g.p("e.mu.Lock(); defer e.mu.Unlock()")
	g.p("if e.close == nil { return nil }")
	g.p("if err := e.close(); err != nil { return fmt.Errorf(\"%s: cleanup module: %%w\", err) }", cfg.file)
	g.p("e.close = nil; return nil")
	g.p("}")
	g.p("func %sCleanup(err error, close func() error) error {", t)
	g.p("err = fmt.Errorf(\"%s: %%w\", err)", cfg.file)
	g.p("if cleanupErr := close(); cleanupErr != nil {")
	g.p("return &%sCleanupError{err: errors.Join(err, fmt.Errorf(\"%s: cleanup module: %%w\", cleanupErr)), close: close}", t, cfg.file)
	g.p("}")
	g.p("return err")
	g.p("}")
	g.p("")
	g.p("// Close unloads the module. Work that uses it must be complete.")
	g.p("func (m *%s) Close() error {", t)
	g.p("if m == nil { return nil }")
	if mixed {
		g.p("var err error")
		g.p("if m.tileMod != nil { err = errors.Join(err, m.tileMod.Close()) }")
		g.p("if m.mod != nil { err = errors.Join(err, m.mod.Close()) }")
		g.p("return err")
	} else {
		g.p("return m.mod.Close()")
	}
	g.p("}")
	g.p("")
	g.p("func (m *%s) launch(k int, stream *cuda.Stream, grid, block [3]uint32, sharedBytes uint32, args ...unsafe.Pointer) error {", t)
	g.p("if m == nil || m.kernels[k] == nil || stream == nil { return fmt.Errorf(\"closed module or nil stream\") }")
	g.p("err := stream.WithHandle(func(h driver.Stream) error {")
	g.p("return m.kernels[k].LaunchRaw(grid, block, sharedBytes, h, args)")
	g.p("})")
	g.p("if err != nil { return fmt.Errorf(\"%%s: %%w\", %sKernels[k].name, err) }", t)
	g.p("return nil")
	g.p("}")
	g.launchHelpers(t, hasSIMT, hasTile, hasSharedSIMT)

	for i, k := range m.kernels {
		g.p("")
		g.p("// %s launches %s:", k.method, k.name)
		g.p("//")
		g.p("//\t%s", k.decl)
		if k.doc != "" {
			g.p("//")
			g.doc(k.doc)
		}
		var params, args, ptrs []string
		for _, p := range k.params {
			params = append(params, p.name+" "+p.typ)
			if p.slice {
				args = append(args, fmt.Sprintf("unsafe.Pointer(&ptrs[%d])", len(ptrs)))
				ptrs = append(ptrs, p.name+".Ptr()")
			} else {
				args = append(args, "unsafe.Pointer(&"+p.name+")")
			}
		}
		shared := "0"
		if k.shared {
			params = append([]string{"sharedBytes uint32"}, params...)
			shared = "sharedBytes"
		}
		paramList := ""
		if len(params) > 0 {
			paramList = ", " + strings.Join(params, ", ")
		}
		argList := ""
		if len(args) > 0 {
			argList = ", " + strings.Join(args, ", ")
		}
		if k.tile {
			g.p("func (m *%s) %s(stream *cuda.Stream, grid [3]uint32%s) error {", t, k.method, paramList)
		} else {
			g.p("func (m *%s) %s(stream *cuda.Stream, grid, block [3]uint32%s) error {", t, k.method, paramList)
		}
		g.kernelChecks(t, k, i, shared)
		if len(ptrs) > 0 {
			g.p("ptrs := [...]driver.DevicePtr{%s}", strings.Join(ptrs, ", "))
		}
		if k.tile {
			g.p("return m.launch(%d, stream, grid, [3]uint32{1, 1, 1}, %s%s)", i, shared, argList)
		} else {
			g.p("return m.launch(%d, stream, grid, block, %s%s)", i, shared, argList)
		}
		g.p("}")
	}

	if len(m.globals) > 0 {
		g.p("")
		g.p("func (m *%s) copyGlobal(name string, p unsafe.Pointer, size uintptr, toDevice bool) error {", t)
		g.p("return m.dev.WithContext(func() error {")
		g.p("d, n, err := m.raw.Global(name)")
		g.p("if err != nil { return fmt.Errorf(\"%%s: %%w\", name, err) }")
		g.p("if n != uint(size) { return fmt.Errorf(\"%%s is %%d bytes, want %%d\", name, n, size) }")
		g.p("if toDevice { return d.CopyFromHostPtr(p, n) }")
		g.p("return d.CopyToHostPtr(p, n)")
		g.p("})")
		g.p("}")
	}
	for i, gl := range m.globals {
		symExpr := fmt.Sprintf("%q", gl.name)
		if hasCXXGlobal {
			symExpr = fmt.Sprintf("m.globalSym(%d)", i)
		}
		g.p("")
		g.p("// %s returns the value of %s:", gl.getter, gl.name)
		g.p("//")
		g.p("//\t%s", gl.decl)
		if gl.doc != "" {
			g.p("//")
			g.doc(gl.doc)
		}
		g.p("func (m *%s) %s() (%s, error) {", t, gl.getter, gl.typ.expr)
		g.p("var v %s", gl.typ.expr)
		g.p("err := m.copyGlobal(%s, unsafe.Pointer(&v), unsafe.Sizeof(v), false)", symExpr)
		g.p("return v, err")
		g.p("}")
		g.p("")
		g.p("// %s sets %s to v.", gl.setter, gl.name)
		g.p("func (m *%s) %s(v %s) error {", t, gl.setter, gl.typ.expr)
		g.p("return m.copyGlobal(%s, unsafe.Pointer(&v), unsafe.Sizeof(v), true)", symExpr)
		g.p("}")
	}
	if hasCXXGlobal {
		g.p("")
		g.p("func (m *%s) globalSym(i int) string {", t)
		g.p("if m != nil && m.globalSyms[i] != \"\" { return m.globalSyms[i] }")
		g.p("return %sGlobals[i].name", t)
		g.p("}")
	}

	for _, r := range m.records {
		g.p("")
		g.p("// %s is the C type %s, declared at %s.", r.goName, r.cName, r.decl)
		if r.opaque {
			g.p("type %s [%d]byte", r.goName, r.size)
			continue
		}
		g.p("type %s struct {", r.goName)
		for _, f := range r.fields {
			name := f.goName
			if name == "" {
				name = "_"
			}
			g.p("%s %s", name, f.typ)
		}
		g.p("}")
	}

	// Assert at compile time that each Go type has the size and field
	// offsets clang gave its C type: a difference is a constant overflow
	// or an index out of range.
	if len(m.records) > 0 {
		g.p("")
		g.p("// The sizes and offsets of the C types, as clang lays them out.")
		for _, r := range m.records {
			g.p("var _ = [1]struct{}{}[unsafe.Sizeof(%s{})-%d]", r.goName, r.size)
			for _, f := range r.fields {
				if f.cName != "" {
					g.p("var _ = [1]struct{}{}[unsafe.Offsetof(%s{}.%s)-%d]", r.goName, f.goName, f.off)
				}
			}
		}
	}

	if src, err = format(cfg.output, g.Bytes()); err != nil {
		return nil, nil, err
	}
	test, err = generateTest(cfg, m, compileName, newName)
	return src, test, err
}

func nvrtcOutputExpr(kind string) string {
	switch kind {
	case "ptx":
		return "nvrtc.OutputPTX"
	case "cubin":
		return "nvrtc.OutputCUBIN"
	case "tileir":
		return "nvrtc.OutputTileIR"
	case "ptx-tileir":
		return "nvrtc.OutputPTXTileIR"
	default:
		return "nvrtc.OutputAuto"
	}
}

// generateTest returns a test that checks the layouts against NVRTC's.
func generateTest(cfg *config, m *module, compileName, newName string) ([]byte, error) {
	outKind, err := resolveOutputKind(cfg, m)
	if err != nil {
		return nil, err
	}
	if outKind == "tileir" {
		return generateTileIRTest(cfg, m, compileName)
	}
	outputExpr := nvrtcOutputExpr(outKind)
	T := upperFirst(cfg.typeName)
	// A check compares the value of the C expression cExpr, described by
	// name, with that of goExpr.
	type check struct{ name, cExpr, goExpr string }
	var checks []check
	// NVRTC 13.0 has no __builtin_offsetof. Measure addresses in a
	// trivial record object instead; no field value is read.
	offsetObjects := make(map[*record]string)
	for _, r := range m.records {
		for _, f := range r.fields {
			if f.cName != "" {
				offsetObjects[r] = fmt.Sprintf("cudabind_layout_object_%d", len(offsetObjects))
				break
			}
		}
	}
	c := func(cExpr, goExpr string) check { return check{cExpr, cExpr, goExpr} }
	for _, r := range m.records {
		for _, f := range r.fields {
			if f.cName != "" {
				checks = append(checks, check{
					fmt.Sprintf("offsetof(%s, %s)", r.cName, f.cName),
					fmt.Sprintf("(reinterpret_cast<unsigned long long>(&%s.%s) - reinterpret_cast<unsigned long long>(&%s))", offsetObjects[r], f.cName, offsetObjects[r]),
					fmt.Sprintf("int64(unsafe.Offsetof(%s{}.%s))", r.goName, f.goName),
				})
				checks = append(checks, check{fmt.Sprintf("sizeof(%s.%s)", r.cName, f.cName), fmt.Sprintf("sizeof(((%s*)0)->%s)", r.cName, f.cName), fmt.Sprintf("int64(unsafe.Sizeof(%s{}.%s))", r.goName, f.goName)})
			}
		}
		checks = append(checks, c("sizeof("+r.cName+")", fmt.Sprintf("int64(unsafe.Sizeof(%s{}))", r.goName)))
		checks = append(checks, c("alignof("+r.cName+")", fmt.Sprintf("int64(abiAlignment%d.Params[0].Alignment)", len(checks))))
	}
	for _, mt := range m.mapped {
		checks = append(checks, c("sizeof("+mt.cName+")", fmt.Sprintf("int64(unsafe.Sizeof(*new(%s)))", mt.typ.expr)))
		checks = append(checks, c("alignof("+mt.cName+")", fmt.Sprintf("int64(abiAlignment%d.Params[0].Alignment)", len(checks))))
	}
	for _, k := range m.kernels {
		for _, p := range k.params {
			typ := p.typ
			if p.slice {
				typ = "driver.DevicePtr"
			}
			checks = append(checks, check{fmt.Sprintf("sizeof(%s argument %s)", k.name, p.cName), "sizeof(" + p.cType + ")", fmt.Sprintf("int64(unsafe.Sizeof(*new(%s)))", typ)})
			checks = append(checks, check{fmt.Sprintf("alignof(%s argument %s)", k.name, p.cName), "alignof(" + p.cType + ")", fmt.Sprintf("int64(abiAlignment%d.Params[0].Alignment)", len(checks))})
		}
	}
	for _, k := range m.consts {
		switch {
		case !k.check:
		case k.float:
			checks = append(checks, c(fmt.Sprintf("__double_as_longlong((double)(%s))", k.cName), fmt.Sprintf("int64(math.Float64bits(%s))", k.goName)))
		case k.unsigned:
			if v, err := strconv.ParseUint(k.value, 10, 64); err == nil && v <= math.MaxInt64 {
				checks = append(checks, c(k.cName, k.goName))
			}
		default:
			checks = append(checks, c(k.cName, k.goName))
		}
	}

	var g gen
	g.header(cfg)
	g.p("var %sWitnessCompilationObserver func(*testing.T, *cuda.Device, driver.Function, string, []string, *nvrtc.CompiledModule, nvrtc.OutputKind)", cfg.typeName)
	g.p("var %sWitnessModuleLoader func(*testing.T, *cuda.Device, *nvrtc.CompiledModule) (*%s, nvrtc.OutputKind, error)", cfg.typeName, cfg.typeName)
	g.p("func %sLoadWitnessModule(t *testing.T, dev *cuda.Device, cm *nvrtc.CompiledModule) (*%s, nvrtc.OutputKind, error) {", cfg.typeName, cfg.typeName)
	g.p("t.Helper(); if loader := %sWitnessModuleLoader; loader != nil { return loader(t, dev, cm) }", cfg.typeName)
	g.p("if %sWitnessCompilationObserver != nil { return nil, %s, fmt.Errorf(\"witness observer requires explicit module loader\") }", cfg.typeName, outputExpr)
	g.p("m, err := %s(dev, cm); return m, %s, err", newName, outputExpr)
	g.p("}")
	if len(checks) == 0 {
		if err := g.parameterWitness(cfg, m, compileName, newName); err != nil {
			return nil, err
		}
		g.provenanceTest(cfg)
		g.cubinAndSASSTests(cfg, m, outKind, compileName)
		return format(testName(cfg.output), g.Bytes())
	}
	g.p("type %sLayoutValue struct { c string; v int64 }", cfg.typeName)
	g.p("func %sLayoutExpected() ([]%sLayoutValue, error) {", cfg.typeName, cfg.typeName)
	for i, c := range checks {
		if !strings.HasPrefix(c.cExpr, "alignof(") {
			continue
		}
		var align int64
		var width int64
		var typeName string
		for _, r := range m.records {
			if c.cExpr == "alignof("+r.cName+")" {
				align = r.align
				width, typeName = r.size, r.cName
			}
		}
		for _, mt := range m.mapped {
			if c.cExpr == "alignof("+mt.cName+")" {
				align = mt.align
				width, typeName = mt.typ.size, mt.cName
			}
		}
		for _, k := range m.kernels {
			for _, p := range k.params {
				if c.name == "alignof("+k.name+" argument "+p.cName+")" {
					align = p.abiAlignment
					width = p.width
					typeName = p.cType
				}
			}
		}
		g.p("abiAlignment%d, err := kernel.NewSchema(kernel.Param{Name:%q,Type:%q,ByteWidth:%d,Alignment:%d}); if err != nil { return nil, err }", i, c.name, typeName, width, align)
	}
	g.p("want := []%sLayoutValue{", cfg.typeName)
	for _, c := range checks {
		g.p("{%q, %s},", c.name, c.goExpr)
	}
	g.p("}")
	g.p("return want, nil")
	g.p("}")
	g.p("// %sCheckLayout compares device readback, not the generator's own layout constants.", cfg.typeName)
	g.p("func %sCheckLayout(got []int64) error {", cfg.typeName)
	g.p("want, err := %sLayoutExpected(); if err != nil { return err }", cfg.typeName)
	g.p("if len(got) != len(want) { return fmt.Errorf(\"ABI witness has %%d values; requires %%d\", len(got), len(want)) }")
	g.p("for i, w := range want { if got[i] != w.v { return fmt.Errorf(\"%%s = %%d; Go schema has %%d\", w.c, got[i], w.v) } }; return nil")
	g.p("}")
	g.p("func %sLogLayout(t *testing.T, kind string, got []int64, want []%sLayoutValue) {", cfg.typeName, cfg.typeName)
	g.p("t.Helper(); labels := make([]string,len(want)); expected := make([]int64,len(want)); for i,w := range want { labels[i],expected[i] = w.c,w.v }")
	g.p("receipt,err := json.Marshal(struct { Kind string; Labels []string; Observed,Expected []int64 }{kind,labels,got,expected}); if err != nil { t.Fatal(err) }; t.Logf(\"native-readback %%s\",receipt)")
	g.p("}")
	g.p("func %sLayoutSource() string { return `", cfg.typeName)
	g.p(`extern "C" __global__ void cudabind_layout(long long* out) {`)
	for _, r := range m.records {
		if object, ok := offsetObjects[r]; ok {
			g.p("static_assert(__is_trivially_constructible(%s) && __is_trivially_copyable(%s) && __is_standard_layout(%s), %q);", r.cName, r.cName, r.cName, "cudabind layout requires trivial default construction and standard layout")
			g.p("%s %s{};", r.cName, object)
		}
	}
	for i, c := range checks {
		g.p("out[%d] = (long long)(%s);", i, c.cExpr)
	}
	g.p("}")
	g.p("` }")
	g.p("func %sSentinelPointer(t *testing.T,dev *cuda.Device) driver.DevicePtr {", cfg.typeName)
	g.p("t.Helper();lease,err:=lock.Ensure(t.Context());if err!=nil{t.Fatal(err)};t.Cleanup(func(){if err:=lease.Close();err!=nil{t.Error(err)}})")
	g.p("buffer,err:=cuda.Alloc[byte](dev,1);t.Cleanup(func(){if err:=buffer.Close();err!=nil{t.Error(err)}});if err!=nil{t.Fatal(err)};return buffer.Ptr()")
	g.p("}")
	g.p("func %sReadLayout(t *testing.T, dev *cuda.Device, m *%s) []int64 {", cfg.typeName, cfg.typeName)
	g.p("t.Helper(); lease,err:=lock.Ensure(t.Context()); if err!=nil {t.Fatal(err)}; t.Cleanup(func(){if err:=lease.Close();err!=nil{t.Error(err)}})")
	g.p("want,err:=%sLayoutExpected();if err!=nil{t.Fatal(err)}", cfg.typeName)
	g.p("kernel,err:=m.mod.Function(\"cudabind_layout\");if err!=nil{t.Fatal(err)}")
	g.p("out,err:=cuda.Alloc[int64](dev,len(want));defer func(){if err:=out.Close();err!=nil{t.Error(err)}}();if err!=nil{t.Fatal(err)}")
	g.p("pointer:=out.Ptr();stream:=dev.DefaultStream()")
	g.p("err=stream.WithHandle(func(h driver.Stream)error{return kernel.LaunchRaw([3]uint32{1,1,1},[3]uint32{1,1,1},0,h,[]unsafe.Pointer{unsafe.Pointer(&pointer)})});if err!=nil{t.Fatal(err)}")
	g.p("if err:=stream.Synchronize(t.Context());err!=nil{t.Fatal(err)}")
	g.p("got:=make([]int64,len(want));if err:=out.CopyToHost(got);err!=nil{t.Fatal(err)}")
	g.p("%sLogLayout(t,\"generated-layout-prerequisite\",got,want);return got", cfg.typeName)
	g.p("}")
	g.p("// Test%sLayout checks that the Go types and constants of %s have the", T, cfg.output)
	g.p("// sizes, field offsets and values NVRTC gives the C ones.")
	g.p("func Test%sLayout(t *testing.T) {", T)
	g.nativeGuard()
	g.p("dev := cudatest.Require(t)")
	g.p("t.Cleanup(func() { if err := dev.Close(); err != nil { t.Error(err) } })")
	g.p("want, err := %sLayoutExpected(); if err != nil { t.Fatal(err) }", cfg.typeName)
	g.p("cm, err := %s(dev, %sLayoutSource())", compileName, cfg.typeName)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("m, output, err := %sLoadWitnessModule(t, dev, cm)", cfg.typeName)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("defer func() { if err := m.Close(); err != nil { t.Error(err) } }()")
	g.p("k, err := m.mod.Function(\"cudabind_layout\")")
	g.p("if err != nil { t.Fatal(err) }")
	g.p("if observer := %sWitnessCompilationObserver; observer != nil { observer(t, dev, k.Raw(), %sLayoutSource(), nil, cm, output) }", cfg.typeName, cfg.typeName)
	g.p("out, err := cuda.Alloc[int64](dev, len(want))")
	g.p("defer func() { if err := out.Close(); err != nil { t.Error(err) } }()")
	g.p("if err != nil { t.Fatal(err) }")
	g.p("p := out.Ptr()")
	g.p("stream := dev.DefaultStream()")
	g.p("err = stream.WithHandle(func(h driver.Stream) error {")
	g.p("return k.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, h, []unsafe.Pointer{unsafe.Pointer(&p)})")
	g.p("})")
	g.p("if err != nil { t.Fatal(err) }")
	g.p("if err := stream.Synchronize(t.Context()); err != nil { t.Fatal(err) }")
	g.p("got := make([]int64, len(want))")
	g.p("if err := out.CopyToHost(got); err != nil { t.Fatal(err) }")
	g.p("%sLogLayout(t,\"generated-layout\",got,want)", cfg.typeName)
	g.p("if err := %sCheckLayout(got); err != nil { t.Fatal(err) }", cfg.typeName)
	g.p("}")
	if err := g.parameterWitness(cfg, m, compileName, newName); err != nil {
		return nil, err
	}
	g.provenanceTest(cfg)
	g.cubinAndSASSTests(cfg, m, outKind, compileName)
	return format(testName(cfg.output), g.Bytes())
}

func (g *gen) header(cfg *config) {
	g.p("// Code generated by cudabind %s; DO NOT EDIT.", strings.Join(cfg.args, " "))
	g.p("")
	g.p("package %s", cfg.pkg)
	g.p("")
	g.WriteString(imps)
	g.p("")
}

func (g *gen) nativeGuard() {
	g.p("if os.Getenv(\"CUDABIND_NATIVE\") != \"1\" { t.Skip(\"set CUDABIND_NATIVE=1 under gpu-lock for ABI witness execution\") }")
	g.p("lease,err := lock.Ensure(t.Context()); if err != nil { t.Fatal(err) }; t.Cleanup(func() { if err := lease.Close(); err != nil { t.Error(err) } })")
}

// format removes unused imports from src and formats it without scanning GOPATH.
func format(name string, src []byte) ([]byte, error) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, name, src, 0)
	if err != nil {
		return nil, fmt.Errorf("format %s: %w\n%s", name, err, src)
	}
	usedPkg := make(map[string]bool)
	for _, decl := range f.Decls {
		if gd, ok := decl.(*ast.GenDecl); ok && gd.Tok == token.IMPORT {
			continue
		}
		ast.Inspect(decl, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				if id, ok := sel.X.(*ast.Ident); ok && id.Obj == nil {
					usedPkg[id.Name] = true
				}
			}
			return true
		})
	}
	var importDecl *ast.GenDecl
	for _, decl := range f.Decls {
		if gd, ok := decl.(*ast.GenDecl); ok && gd.Tok == token.IMPORT {
			importDecl = gd
			break
		}
	}
	pruned := src
	if importDecl != nil && importDecl.Lparen.IsValid() {
		startLine := fset.Position(importDecl.Pos()).Line
		endLine := fset.Position(importDecl.Rparen).Line
		dropLine := make(map[int]bool)
		kept := 0
		for _, spec := range f.Imports {
			var local string
			if spec.Name != nil {
				local = spec.Name.Name
			} else {
				p, uerr := strconv.Unquote(spec.Path.Value)
				if uerr != nil {
					continue
				}
				local = path.Base(p)
			}
			if local == "_" || local == "." || usedPkg[local] {
				kept++
			} else {
				dropLine[fset.Position(spec.Pos()).Line] = true
			}
		}
		lines := strings.Split(string(src), "\n")
		var outLines []string
		if kept == 0 {
			outLines = append(outLines, lines[:startLine-1]...)
			after := endLine
			if after < len(lines) && strings.TrimSpace(lines[after]) == "" {
				after++
			}
			outLines = append(outLines, lines[after:]...)
		} else {
			outLines = append(outLines, lines[:startLine]...)
			var body []string
			for ln := startLine + 1; ln <= endLine-1; ln++ {
				if dropLine[ln] {
					continue
				}
				if strings.TrimSpace(lines[ln-1]) == "" {
					if len(body) == 0 || strings.TrimSpace(body[len(body)-1]) == "" {
						continue
					}
				}
				body = append(body, lines[ln-1])
			}
			for len(body) > 0 && strings.TrimSpace(body[len(body)-1]) == "" {
				body = body[:len(body)-1]
			}
			outLines = append(outLines, body...)
			outLines = append(outLines, lines[endLine-1:]...)
		}
		pruned = []byte(strings.Join(outLines, "\n"))
	}
	out, err := goformat.Source(pruned)
	if err != nil {
		return nil, fmt.Errorf("format %s: %w\n%s", name, err, pruned)
	}
	return out, nil
}

// sumFiles returns the hash the generated code checks the embedded files
// against.
func sumFiles(dir string, files []string) (string, error) {
	h := sha256.New()
	for _, name := range files {
		b, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(name)))
		if err != nil {
			return "", err
		}
		fmt.Fprintf(h, "%s\x00%d\x00", name, len(b))
		h.Write(b)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func quoteList(s []string) string {
	q := make([]string, len(s))
	for i, v := range s {
		q[i] = fmt.Sprintf("%q", v)
	}
	return strings.Join(q, ", ")
}
