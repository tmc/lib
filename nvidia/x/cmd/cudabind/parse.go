package main

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/internal/libclang"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"go/token"
	"go/types"

	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

const (
	// annotateAttr matches CXCursor_AnnotateAttr in libclang's Index.h.
	annotateAttr   libclang.CursorKind = 406
	tileGlobalAttr                     = "cudabind_tile_global"
)

// A module is what cudabind binds: the kernels and variables of a
// translation unit and the C types they use.
type module struct {
	parseArch   string // effective clang architecture after fallback
	inventory   []listing
	projected   map[string]projection
	files       []string // files to embed, relative to the package directory
	synthesized string   // synthesized extern "C" __global__ wrappers, if any
	kernels     []*kernel
	globals     []*global
	consts      []*constant
	records     []*record // Go structs, each after the records it contains
	mapped      []mapped  // toolkit types mapped by shape
}

type kernel struct {
	name          string // C name, qualified for C++ linkage (or NVRTC name expression)
	alias         string // explicit or derived instantiation alias, if instantiated
	templateBase  string // qualified template base name, if instantiated
	mangled       string // mangled symbol name from libclang
	method        string
	cxx           bool // has C++ linkage, so is found by name expression
	tile          bool // declared with CUDA 13.5 __tile_global__
	decl          string
	doc           string
	rawComment    string
	params        []param
	shared        bool
	allowFPAtomic bool
	contracts     []launchContract
}

type param struct {
	name         string
	cName        string
	cType        string
	alignment    int64
	width        int64
	abiAlignment int64
	typ          string
	slice        bool // a pointer, passed as a cudamem.Slice
}

type global struct {
	name   string
	cxx    bool
	getter string
	setter string
	decl   string
	doc    string
	typ    goType
}

// A constant is an enum constant or a macro whose value is a number.
type constant struct {
	cName    string // qualified
	goName   string
	value    string // a Go literal
	float    bool
	unsigned bool
	check    bool // the generated test can check it
}

// A record is a Go type generated for a C struct.
type record struct {
	cName  string // as C source spells it
	goName string
	size   int64
	align  int64
	opaque bool   // an array of size bytes
	union  string // selected union view, Type.member
	fields []field
	decl   string // where C declares it
}

type field struct {
	cName  string // "" for padding
	goName string
	typ    string
	off    int64
	size   int64
}

// A goType is a Go type with the size and alignment Go gives it.
type goType struct {
	expr        string
	size, align int64
}

// A mapped type is a toolkit type mapped by its shape.
type mapped struct {
	cName string
	typ   goType
	align int64
}

func validateWitnessSchemas(m *module) error {
	for _, r := range m.records {
		if _, err := cudakernel.NewSchema(cudakernel.Param{Name: r.cName, Type: r.cName, ByteWidth: int(r.size), Alignment: int(r.align)}); err != nil {
			return fmt.Errorf("ABI witness type %s: %w", r.cName, err)
		}
	}
	for _, r := range m.mapped {
		if _, err := cudakernel.NewSchema(cudakernel.Param{Name: r.cName, Type: r.cName, ByteWidth: int(r.typ.size), Alignment: int(r.align)}); err != nil {
			return fmt.Errorf("ABI witness type %s: %w", r.cName, err)
		}
	}
	return nil
}

// parse parses cfg.file with libclang.
func parse(cfg *config) (*module, error) {
	lib, err := libclang.Open(cfg.libclang)
	if err != nil {
		return nil, err
	}
	res := lib.ResourceDir()
	if _, err := os.Stat(filepath.Join(res, "include", "__clang_cuda_runtime_wrapper.h")); res == "" || err != nil {
		return nil, fmt.Errorf("%s (%s) has no CUDA headers in its resource directory; "+
			"install clang's (such as libclang-common-N-dev) or set -libclang or $CUDABIND_LIBCLANG to a libclang that has them",
			lib.Path(), lib.Version())
	}
	args := []string{
		"-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=" + cfg.arch, "-nocudalib",
		"-fparse-all-comments", "-Wno-unknown-cuda-version", "-resource-dir", res,
	}
	hasLocalToolkit := nvrtc.ToolkitIncludeDir() != ""
	if p := os.Getenv("CUDA_PATH"); p != "" {
		args = append(args, "--cuda-path="+p)
	}
	stubDir, err := writeParseStubs(!hasLocalToolkit)
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(stubDir)
	if !hasLocalToolkit {
		args = append(args, "-nocudainc", "-include", filepath.Join(stubDir, "cudabind_cuda_stubs.h"))
	}
	if !hasDefine(cfg.defines, "__APPLE__") {
		args = append(args, "-U__APPLE__", "-U__MACH__")
	}
	if !hasDefine(cfg.defines, "__tile_global__") {
		args = append(args, `-D__tile_global__=__attribute__((annotate("`+tileGlobalAttr+`"))) __global__`)
	}
	args = append(args, lib.DeviceParseArgs()...)
	// NVRTC compiles device code without the generator host's Apple SDK.
	if cfg.deviceOnly {
		args = append(args, "-U__APPLE__")
	}
	if cfg.std != "" {
		args = append(args, "-std="+cfg.std)
	}
	for _, d := range cfg.defines {
		args = append(args, "-D"+d)
	}
	for _, dir := range cfg.includes {
		args = append(args, "-idirafter", filepath.Join(cfg.dir, dir))
	}
	args = append(args, "-idirafter", stubDir)

	mainPath := filepath.Join(cfg.dir, cfg.file)
	origBytes, err := os.ReadFile(mainPath)
	if err != nil {
		return nil, err
	}
	instSpecs, err := collectInstantiations(string(origBytes), cfg.instantiates)
	if err != nil {
		return nil, err
	}
	var unsaved []libclang.UnsavedFile
	mainContents := string(origBytes)
	var projected map[string]projection
	if cfg.deviceOnly {
		projected, err = discoverDevice(lib, cfg, args, mainPath, mainContents)
		if err != nil {
			return nil, err
		}
		mainContents = projected[cfg.file].text
		for name, file := range projected {
			if name != cfg.file {
				unsaved = append(unsaved, libclang.UnsavedFile{Name: filepath.Join(cfg.dir, name), Contents: file.text})
			}
		}
	}
	if len(instSpecs) > 0 {
		var probe strings.Builder
		probe.WriteString(mainContents)
		if len(mainContents) > 0 && mainContents[len(mainContents)-1] != '\n' {
			probe.WriteByte('\n')
		}
		probe.WriteString("\n// ---- cudabind template instantiation probes ----\n")
		for i, spec := range instSpecs {
			fmt.Fprintf(&probe, "decltype(%s) __cudabind_inst_sig_%d;\n", spec.expr, i)
			fmt.Fprintf(&probe, "__device__ auto __cudabind_inst_ref_%d = &(%s);\n", i, spec.expr)
		}
		mainContents = probe.String()
	}
	if cfg.deviceOnly || len(instSpecs) > 0 {
		unsaved = append(unsaved, libclang.UnsavedFile{Name: mainPath, Contents: mainContents})
	}

	tu, args, err := parseWithArchFallback(lib, mainPath, args, cfg.arch, unsaved)
	if err != nil {
		return nil, err
	}
	defer tu.Close()
	var errs []string
	for _, d := range tu.Diagnostics() {
		if d.Severity >= libclang.Error {
			errs = append(errs, d.Text)
		}
	}
	if len(errs) > 0 {
		return nil, fmt.Errorf("%s with %s:\n%s", cfg.file, lib.Version(), strings.Join(errs, "\n"))
	}

	var parseArch string
	for _, arg := range args {
		if arch, ok := strings.CutPrefix(arg, "--cuda-gpu-arch="); ok {
			parseArch = arch
		}
	}
	if parseArch != cfg.arch {
		fmt.Fprintf(os.Stderr, "cudabind: %s: clang parsed for %s because it does not support %s\n", cfg.file, parseArch, cfg.arch)
	}
	b := &binder{
		cfg:       cfg,
		m:         &module{projected: projected, parseArch: parseArch},
		mainPath:  mainPath,
		instSpecs: instSpecs,
		instSigs:  make([]*libclang.Cursor, len(instSpecs)),
		instRefs:  make([]libclang.Cursor, len(instSpecs)),
		templates: make(map[string][]decl),
		typedefs:  make(map[string]string),
		types:     make(map[string]goType),
		names:     make(map[string]string),
		consts:    make(map[string]bool),
	}
	files := tu.Files()
	if cfg.deviceOnly {
		for _, path := range files {
			name, err := relative(cfg.dir, path)
			if err == nil {
				if _, ok := projected[name]; !ok {
					return nil, fmt.Errorf("device-only projection introduced a new include %q", name)
				}
			}
		}
	}
	var decls []decl
	b.walk(tu.Cursor(), "", &decls)
	if cfg.list {
		return b.m, b.listDeclarations(decls)
	}
	if b.m.files, err = b.files(files); err != nil {
		return nil, err
	}
	b.errs = append(b.errs, b.bind(decls), b.evalMacros(lib, args, unsaved))
	if err := errors.Join(b.errs...); err != nil {
		return nil, err
	}
	return b.m, nil
}

type binder struct {
	cfg       *config
	m         *module
	mainPath  string
	instSpecs []instantiationSpec
	instSigs  []*libclang.Cursor
	instRefs  []libclang.Cursor
	templates map[string][]decl // spelling → template declarations
	typedefs  map[string]string // location of an unnamed record → its typedef name
	types     map[string]goType // location of a record → its Go type
	names     map[string]string // Go name → the C name it came from
	consts    map[string]bool   // enum constants and macros bound
	macros    []string          // macros to evaluate
	errs      []error           // from walk
}

// A decl is a kernel or variable declared in the package directory.
type decl struct {
	c     libclang.Cursor
	name  string // qualified
	isVar bool
}

// walk collects the kernels and variables under c, which is in namespace
// ns, and the typedef names of unnamed records.
func (b *binder) walk(c libclang.Cursor, ns string, decls *[]decl) {
	for _, k := range c.Children() {
		switch k.Kind() {
		case libclang.Namespace:
			if s := k.Spelling(); s != "" {
				b.walk(k, ns+s+"::", decls)
			} else {
				b.walk(k, ns, decls)
			}
		case libclang.LinkageSpec:
			b.walk(k, ns, decls)
		case libclang.TypedefDecl, libclang.TypeAliasDecl:
			d := k.TypedefUnderlyingType().Canonical().Declaration()
			if !d.IsNull() && unnamed(d.Spelling()) {
				b.typedefs[location(d)] = ns + k.Spelling()
			}
		case libclang.EnumDecl:
			if b.user(k) {
				scope := ns
				if k.IsScoped() {
					scope += k.Spelling() + "::"
				}
				b.enum(k, scope)
			}
		case libclang.MacroDefinition:
			name := k.Spelling()
			if !b.macrosNone() && b.user(k) && !k.IsMacroFunctionLike() && !b.consts[name] &&
				(len(b.cfg.macros) == 0 || slices.Contains(b.cfg.macros, name)) {
				b.consts[name] = true
				b.macros = append(b.macros, name)
			}
		case libclang.FunctionTemplate:
			name := k.Spelling()
			qname := ns + name
			b.templates[name] = append(b.templates[name], decl{c: k, name: qname})
			if b.cfg.list {
				if b.user(k) && (hasAttr(k, libclang.CUDAGlobalAttr) || hasAttr(k, libclang.CUDADeviceAttr)) {
					*decls = append(*decls, decl{k, qname, false})
				}
				continue
			}
			if b.user(k) && hasAttr(k, libclang.CUDAGlobalAttr) && !b.hasInstantiationFor(qname) && len(b.cfg.kernels) == 0 {
				fmt.Fprintf(os.Stderr, "cudabind: %s: template kernel %s is not bound; use -instantiate or call it from an extern \"C\" kernel\n", location(k), qname)
			}
		case libclang.FunctionDecl:
			if idx, ok := b.probeIndex(k, "__cudabind_inst_sig_"); ok {
				cur := k
				b.instSigs[idx] = &cur
				continue
			}
			if b.user(k) && hasAttr(k, libclang.CUDAGlobalAttr) {
				*decls = append(*decls, decl{k, ns + k.Spelling(), false})
			}
		case libclang.VarDecl:
			if idx, ok := b.probeIndex(k, "__cudabind_inst_ref_"); ok {
				b.instRefs[idx] = k
				continue
			}
			if b.user(k) && !hasAttr(k, libclang.CUDASharedAttr) &&
				(hasAttr(k, libclang.CUDAConstantAttr) || hasAttr(k, libclang.CUDADeviceAttr)) {
				*decls = append(*decls, decl{k, ns + k.Spelling(), true})
			}
		}
	}
}

// enum binds the constants of the enum c, whose constants are in scope.
func (b *binder) enum(c libclang.Cursor, scope string) {
	for _, k := range c.Children() {
		if k.Kind() != libclang.EnumConstantDecl {
			continue
		}
		name := scope + k.Spelling()
		if b.consts[name] {
			continue
		}
		b.consts[name] = true
		goName := b.typeName(name)
		if err := b.claim(goName, name); err != nil {
			b.errs = append(b.errs, err)
			continue
		}
		b.m.consts = append(b.m.consts, &constant{cName: name, goName: goName, value: fmt.Sprint(k.EnumValue()), check: true})
	}
}

// evalMacros binds the macros that are numbers. Clang evaluates each as the
// initializer of a variable declared at the end of cfg.file, so it has the
// value the source has there.
func (b *binder) evalMacros(lib *libclang.Library, args []string, baseUnsaved []libclang.UnsavedFile) error {
	if b.macrosNone() || len(b.macros) == 0 {
		return nil
	}
	var src strings.Builder
	fmt.Fprintf(&src, "#include %q\n", filepath.Join(b.cfg.dir, b.cfg.file))
	for i, name := range b.macros {
		fmt.Fprintf(&src, "constexpr auto cudabind_macro_%d = (%s);\n", i, name)
	}
	file := filepath.Join(b.cfg.dir, "cudabind_macros.cu")
	allUnsaved := append(append([]libclang.UnsavedFile(nil), baseUnsaved...), libclang.UnsavedFile{Name: file, Contents: src.String()})
	tu, err := lib.Parse(file, args, allUnsaved...)
	if err != nil {
		return err
	}
	defer tu.Close()
	values := make([]any, len(b.macros))
	for _, c := range tu.Cursor().Children() {
		// Only declarations in our unsaved helper file belong to this table.
		// The included source may itself declare names with the same prefix.
		declFile, _, _ := c.Location()
		if n, ok := macroValueIndex(c.Spelling(), declFile, file, len(values)); ok && c.Kind() == libclang.VarDecl {
			values[n], _ = c.Evaluate()
		}
	}
	var errs []error
	for i, name := range b.macros {
		v := values[i]
		if v == nil {
			if len(b.cfg.macros) > 0 {
				errs = append(errs, fmt.Errorf("macro %s is not a number", name))
			}
			continue
		}
		c := &constant{cName: name, goName: b.typeName(name), check: true}
		switch v := v.(type) {
		case int64:
			c.value = fmt.Sprint(v)
		case uint64:
			c.value = fmt.Sprint(v)
			c.unsigned = true
			c.check = true
		case float64:
			c.value = strconv.FormatFloat(v, 'g', -1, 64)
			c.float = true
			c.check = !math.IsInf(v, 0) && !math.IsNaN(v)
		}
		if err := b.claim(c.goName, name); err != nil {
			errs = append(errs, err)
			continue
		}
		b.m.consts = append(b.m.consts, c)
	}
	for _, name := range b.cfg.macros {
		if !slices.Contains(b.macros, name) {
			errs = append(errs, fmt.Errorf("no macro %s", name))
		}
	}
	return errors.Join(errs...)
}

func macroValueIndex(name, declFile, helperFile string, count int) (int, bool) {
	if filepath.Clean(declFile) != filepath.Clean(helperFile) {
		return 0, false
	}
	index, ok := strings.CutPrefix(name, "cudabind_macro_")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(index)
	if err != nil || n < 0 || n >= count || strconv.Itoa(n) != index {
		return 0, false
	}
	return n, true
}

// bind binds the kernels and variables the flags select.
func (b *binder) bind(decls []decl) error {
	// A later annotated definition must not disappear behind a prototype.
	// Distinct contract sets on redeclarations are refused, not guessed.
	var err error
	if decls, err = coalesceKernelDecls(decls); err != nil {
		return err
	}
	seen := make(map[string]string) // name → mangled name
	ambientCSymbols := make(map[string]bool)
	for _, d := range decls {
		ambientCSymbols[d.name] = true
	}
	kernels, globals := make(map[string]bool), make(map[string]bool)
	var errs []error
	skipAmbientKernels := b.kernelsNone() && len(b.instSpecs) > 0
	for _, d := range decls {
		// With function bodies skipped, clang knows no definition of a
		// kernel, only of a variable.
		def := d.c.Definition()
		if def.IsNull() {
			def = d.c
		}
		if !d.isVar && hasLaunchContract(d.c.RawComment()) {
			def = d.c
		}
		if m, ok := seen[d.name]; ok {
			if m != d.c.Mangling() {
				errs = append(errs, fmt.Errorf("kernel %s is overloaded, which cudabind does not support", d.name))
			}
			continue
		}
		seen[d.name] = d.c.Mangling()
		if d.isVar {
			if b.globalsNone() {
				continue
			}
			if len(b.cfg.globals) > 0 && !slices.Contains(b.cfg.globals, d.name) {
				continue
			}
			globals[d.name] = true
			errs = append(errs, b.global(def, d.name))
		} else {
			if skipAmbientKernels {
				continue
			}
			if len(b.cfg.kernels) > 0 && !slices.Contains(b.cfg.kernels, d.name) {
				continue
			}
			kernels[d.name] = true
			errs = append(errs, b.kernel(def, d.name))
		}
	}

	var synth strings.Builder
	for i, spec := range b.instSpecs {
		kernels[spec.alias] = true
		kernels[spec.expr] = true
		errs = append(errs, b.instantiatedKernel(i, spec, ambientCSymbols, &synth))
	}
	b.m.synthesized = synth.String()

	if !skipAmbientKernels {
		for _, name := range b.cfg.kernels {
			if !kernels[name] {
				errs = append(errs, fmt.Errorf("no kernel %s", name))
			}
		}
	}
	if !b.globalsNone() {
		for _, name := range b.cfg.globals {
			if !globals[name] {
				errs = append(errs, fmt.Errorf("no __device__ or __constant__ variable %s", name))
			}
		}
	}
	for _, view := range b.cfg.unions {
		if view == "" || !slices.ContainsFunc(b.m.records, func(r *record) bool { return r.union == view }) {
			errs = append(errs, fmt.Errorf("-union: no matching union member %q", view))
		}
	}
	errs = append(errs, b.resolveSharedKernels(), b.resolveAllowFPAtomic())
	return errors.Join(errs...)
}

func coalesceKernelDecls(decls []decl) ([]decl, error) {
	indices := make(map[string]int)
	var out []decl
	for _, d := range decls {
		if d.isVar {
			out = append(out, d)
			continue
		}
		i, ok := indices[d.name]
		if !ok {
			indices[d.name] = len(out)
			out = append(out, d)
			continue
		}
		old := out[i]
		if old.c.Mangling() != d.c.Mangling() {
			return nil, fmt.Errorf("kernel %s is overloaded, which cudabind does not support", d.name)
		}
		a, b := old.c.RawComment(), d.c.RawComment()
		if hasLaunchContract(a) && hasLaunchContract(b) && a != b {
			return nil, fmt.Errorf("kernel %s has different contracts on multiple declarations", d.name)
		}
		if !hasLaunchContract(a) && hasLaunchContract(b) {
			out[i] = d
		}
	}
	return out, nil
}

func isReservedMethod(name string) bool {
	switch name {
	case "Close", "SetLaunchChecks", "ModuleHash", "Provenance", "launch", "checkLaunch", "copyGlobal":
		return true
	}
	return false
}

func (b *binder) kernel(c libclang.Cursor, name string) error {
	rawComment := c.RawComment()
	k := &kernel{
		name:       name,
		mangled:    c.Mangling(),
		method:     b.funcName(c.Spelling()),
		cxx:        c.Mangling() != c.Spelling(),
		tile:       isTileGlobal(c),
		doc:        docComment(rawComment, c.Spelling()),
		rawComment: rawComment,
	}
	if isReservedMethod(k.method) {
		return fmt.Errorf("kernel %s conflicts with generated method %s", name, k.method)
	}
	if err := b.claim(k.method, name); err != nil {
		return err
	}
	cparams, err := b.bindParams(k, name, c.Arguments(), nil)
	if err != nil {
		return err
	}
	qualifier := "__global__"
	if k.tile {
		qualifier = "__tile_global__"
	}
	k.decl = fmt.Sprintf("%s void %s(%s)", qualifier, c.Spelling(), strings.Join(cparams, ", "))
	if k.contracts, err = parseKernelLaunchContracts(rawComment, k.params, k.tile); err != nil {
		return fmt.Errorf("kernel %s: %w", name, err)
	}
	b.m.kernels = append(b.m.kernels, k)
	return nil
}

func (b *binder) bindParams(k *kernel, kernelLabel string, typeArgs []libclang.Cursor, nameArgs []libclang.Cursor) ([]string, error) {
	used := make(map[string]bool)
	for _, name := range []string{"m", "ptrs", "stream", "grid", "block", "sharedBytes", "err",
		"bytes", "sha256", "embed", "json", "errors", "fmt", "fs", "math", "os", "strings", "sync", "atomic", "testing", "unsafe",
		"cuda", "cudatest", "driver", "kernel", "lock", "nvrtc", "elfinspect", "cudasass"} {
		used[name] = true
	}
	for _, suffix := range []string{"Required", "Count", "Arithmetic", "Extent", "Geometry", "TileGeometry", "DynamicShared", "Provenance", "FileDigest", "ModuleHash"} {
		used[b.cfg.typeName+suffix] = true
	}
	used["cudabind"+b.cfg.typeName+"Arg"] = true
	var cparams []string
	for i, a := range typeArgs {
		t := a.Type()
		argName := a.Spelling()
		if argName == "" && i < len(nameArgs) {
			argName = nameArgs[i].Spelling()
		}
		cparams = append(cparams, strings.TrimSpace(t.Spelling()+" "+argName))
		var p param
		p.cName, p.cType = argName, t.Spelling()
		p.width, p.alignment = t.Canonical().Size(), t.Canonical().Align()
		p.abiAlignment = p.alignment
		if t.Canonical().Kind() == libclang.Pointer {
			elem := t.Canonical().Pointee().Canonical()
			p.alignment = elem.Align()
			if elem.Kind() == libclang.Void || elem.Size() < 0 {
				p.alignment = 1
			}
		}
		var err error
		if p.typ, p.slice, err = b.paramType(t); err != nil {
			return nil, fmt.Errorf("kernel %s: parameter %s: %w", kernelLabel, argName, err)
		}
		if _, err := cudakernel.NewSchema(cudakernel.Param{Name: "element", Type: "u8", ByteWidth: 1, Alignment: int(p.alignment)}); err != nil {
			return nil, fmt.Errorf("kernel %s: parameter %s element alignment: %w", kernelLabel, argName, err)
		}
		k.params = append(k.params, p)
	}
	// Name the parameters once their types are known, so that no name
	// hides a Go type the signature uses.
	for i := range typeArgs {
		p := &k.params[i]
		p.name = lowerFirst(camel(p.cName))
		if p.name == "" {
			p.name = fmt.Sprintf("arg%d", i)
		}
		for used[p.name] || token.IsKeyword(p.name) || types.Universe.Lookup(p.name) != nil || b.names[p.name] != "" {
			p.name += "_"
		}
		used[p.name] = true
		if p.cName == "" {
			p.cName = p.name
		}
	}
	return cparams, nil
}

func (b *binder) instantiatedKernel(idx int, spec instantiationSpec, ambientCSymbols map[string]bool, synth *strings.Builder) error {
	sigPtr := b.instSigs[idx]
	if sigPtr == nil {
		return fmt.Errorf("instantiate %s: resolved signature declaration not found", spec.expr)
	}
	sig := *sigPtr
	if sig.ResultType().Canonical().Kind() != libclang.Void {
		return fmt.Errorf("instantiate %s: return type %s is not void", spec.expr, sig.ResultType().Spelling())
	}
	tmpl, tmplName, err := b.findTemplate(b.instRefs[idx])
	if err != nil {
		return fmt.Errorf("instantiate %s: %w", spec.expr, err)
	}
	isGlobal := hasAttr(tmpl, libclang.CUDAGlobalAttr)
	isDevice := hasAttr(tmpl, libclang.CUDADeviceAttr)
	if !isGlobal && !isDevice {
		return fmt.Errorf("instantiate %s: %s is neither a __global__ nor a __device__ function template", spec.expr, tmplName)
	}
	rawComment := joinComments(tmpl.RawComment(), spec.rawComment)
	doc := docComment(spec.rawComment, spec.alias)
	if doc == "" {
		doc = docComment(tmpl.RawComment(), tmpl.Spelling())
	}
	k := &kernel{
		alias:        spec.alias,
		templateBase: tmplName,
		method:       b.funcName(spec.alias),
		doc:          doc,
		rawComment:   rawComment,
	}
	if isGlobal {
		k.name = spec.expr
		k.cxx = true
		k.tile = isTileGlobal(tmpl)
	} else {
		if ambientCSymbols[spec.alias] {
			return fmt.Errorf("instantiate %s: wrapper symbol %s conflicts with an existing declaration", spec.expr, spec.alias)
		}
		ambientCSymbols[spec.alias] = true
		k.name = spec.alias
		k.cxx = false
		k.tile = false
	}
	if isReservedMethod(k.method) {
		return fmt.Errorf("instantiate %s: method %s conflicts with generated method %s", spec.expr, k.method, k.method)
	}
	if err := b.claim(k.method, spec.expr); err != nil {
		return err
	}
	cparams, err := b.bindParams(k, spec.expr, sig.Arguments(), parmDeclsOf(tmpl))
	if err != nil {
		return err
	}
	if isGlobal {
		qualifier := "__global__"
		if k.tile {
			qualifier = "__tile_global__"
		}
		k.decl = fmt.Sprintf("%s void %s(%s)", qualifier, spec.expr, strings.Join(cparams, ", "))
	} else {
		k.decl = fmt.Sprintf("extern \"C\" __global__ void %s(%s)", spec.alias, strings.Join(cparams, ", "))
		var wrapperParams, callArgs []string
		for i, p := range k.params {
			arg := fmt.Sprintf("__cb_a%d", i)
			wrapperParams = append(wrapperParams, fmt.Sprintf("%s %s", p.cType, arg))
			callArgs = append(callArgs, arg)
		}
		if synth.Len() == 0 {
			synth.WriteString("\n// ---- cudabind synthesized extern \"C\" __global__ wrappers ----\n")
		}
		fmt.Fprintf(synth, "extern \"C\" __global__ void %s(%s) {\n\t%s(%s);\n}\n",
			spec.alias, strings.Join(wrapperParams, ", "), spec.expr, strings.Join(callArgs, ", "))
	}
	if k.contracts, err = parseKernelLaunchContracts(rawComment, k.params, k.tile); err != nil {
		return fmt.Errorf("kernel %s: %w", spec.expr, err)
	}
	b.m.kernels = append(b.m.kernels, k)
	return nil
}

func (b *binder) global(c libclang.Cursor, name string) error {
	t, err := b.valueType(c.Type())
	if err != nil {
		return fmt.Errorf("variable %s: %w", name, err)
	}
	space := "__device__"
	if hasAttr(c, libclang.CUDAConstantAttr) {
		space = "__constant__"
	}
	getter := b.funcName(c.Spelling())
	setter := b.funcName("set") + camel(c.Spelling())
	for _, n := range []string{getter, setter} {
		if isReservedMethod(n) {
			return fmt.Errorf("variable %s conflicts with generated method %s", name, n)
		}
		if err := b.claim(n, name); err != nil {
			return err
		}
	}
	b.m.globals = append(b.m.globals, &global{
		name:   name,
		cxx:    c.Mangling() != c.Spelling(),
		getter: getter,
		setter: setter,
		decl:   fmt.Sprintf("%s %s %s", space, c.Type().Spelling(), c.Spelling()),
		doc:    docComment(c.RawComment(), c.Spelling()),
		typ:    t,
	})
	return nil
}

// paramType returns the Go type of a kernel parameter of type t.
func (b *binder) paramType(t libclang.Type) (typ string, slice bool, err error) {
	c := t.Canonical()
	if c.Kind() != libclang.Pointer {
		g, err := b.valueType(t)
		return g.expr, false, err
	}
	p := c.Pointee()
	switch pc := p.Canonical(); {
	case pc.Kind() == libclang.Void, pc.Kind() == libclang.Record && pc.Size() < 0:
		return "cuda.Slice[byte]", true, nil
	case pc.Kind() == libclang.Pointer:
		return "cuda.Slice[driver.DevicePtr]", true, nil
	case pc.Kind() == libclang.FunctionProto:
		return "", false, fmt.Errorf("function pointer %s", t.Spelling())
	}
	g, err := b.valueType(p)
	return "cuda.Slice[" + g.expr + "]", true, err
}

var scalars = map[libclang.TypeKind]string{
	libclang.Bool:      "bool",
	libclang.CharS:     "int8",
	libclang.SChar:     "int8",
	libclang.CharU:     "uint8",
	libclang.UChar:     "uint8",
	libclang.Short:     "int16",
	libclang.UShort:    "uint16",
	libclang.Int:       "int32",
	libclang.UInt:      "uint32",
	libclang.Long:      "int",
	libclang.ULong:     "uint",
	libclang.LongLong:  "int",
	libclang.ULongLong: "uint",
	libclang.Float:     "float32",
	libclang.Double:    "float64",
	libclang.Half:      "uint16",
	libclang.Float16:   "uint16",
	libclang.BFloat16:  "uint16",
	libclang.Enum:      "int",
}

// valueType returns the Go type of a value of C type t.
func (b *binder) valueType(t libclang.Type) (goType, error) {
	c := t.Canonical()
	size, align := c.Size(), c.Align()
	switch k := c.Kind(); k {
	case libclang.Pointer:
		return goType{"driver.DevicePtr", 8, 8}, nil
	case libclang.ConstantArray:
		e, err := b.valueType(c.Elem())
		if err != nil {
			return goType{}, err
		}
		return goType{fmt.Sprintf("[%d]%s", c.Len(), e.expr), c.Len() * e.size, e.align}, nil
	case libclang.Record:
		return b.recordType(c)
	default:
		name, ok := scalars[k]
		if !ok || size <= 0 {
			return goType{}, fmt.Errorf("unsupported type %s", t.Spelling())
		}
		switch name {
		case "int", "uint":
			// long is 8 bytes on the 64-bit platforms CUDA runs on, but
			// an enum's size depends on its values.
			name = fmt.Sprintf("%s%d", name, 8*size)
		}
		return goType{name, size, align}, nil
	}
}

// recordType returns the Go type of the C struct or union t.
func (b *binder) recordType(t libclang.Type) (goType, error) {
	def := t.Declaration().Definition()
	if def.IsNull() || t.Size() < 0 {
		return goType{}, fmt.Errorf("incomplete type %s", t.Spelling())
	}
	loc := location(def)
	if g, ok := b.types[loc]; ok {
		return g, nil
	}
	var g goType
	var err error
	if b.user(def) {
		g, err = b.mirror(t, def)
	} else {
		g, err = b.shape(t, def)
	}
	if err != nil {
		return goType{}, err
	}
	b.types[loc] = g
	return g, nil
}

// shape maps a toolkit struct to Go by its shape: a struct of one field to
// the type of that field, of n fields of one type to an array of them, and
// anything else to an array of bytes.
func (b *binder) shape(t libclang.Type, def libclang.Cursor) (goType, error) {
	size := t.Size()
	g := goType{fmt.Sprintf("[%d]byte", size), size, 1}
	fields := fieldsOf(def)
	if def.Kind() == libclang.StructDecl || def.Kind() == libclang.ClassDecl {
		var elem goType
		ok := len(fields) > 0
		for i, f := range fields {
			e, err := b.valueType(f.Type())
			if err != nil || f.IsBitField() || i > 0 && e != elem || f.OffsetOfField() != int64(i)*e.size*8 {
				ok = false
				break
			}
			elem = e
		}
		if ok && int64(len(fields))*elem.size == size {
			g = elem
			if len(fields) > 1 {
				g = goType{fmt.Sprintf("[%d]%s", len(fields), elem.expr), size, elem.align}
			}
		}
	}
	b.m.mapped = append(b.m.mapped, mapped{cName: stripCVQualifiers(t.Spelling()), typ: g, align: t.Align()})
	return g, nil
}

func stripCVQualifiers(s string) string {
	s = strings.TrimSpace(s)
	for {
		changed := false
		for _, pfx := range []string{"const ", "volatile "} {
			if after, ok := strings.CutPrefix(s, pfx); ok {
				s = strings.TrimSpace(after)
				changed = true
			}
		}
		for _, sfx := range []string{" const", " volatile"} {
			if before, ok := strings.CutSuffix(s, sfx); ok {
				s = strings.TrimSpace(before)
				changed = true
			}
		}
		if !changed {
			return s
		}
	}
}

// mirror generates a Go struct with the layout of a struct declared in the
// package directory, or an array of its bytes for a union or a struct with
// bit-fields.
func (b *binder) mirror(t libclang.Type, def libclang.Cursor) (goType, error) {
	cName := stripCVQualifiers(t.Spelling())
	cName = strings.ReplaceAll(cName, "(anonymous namespace)::", "")
	if name, ok := b.typedefs[location(def)]; ok {
		cName = name
	} else if unnamed(def.Spelling()) {
		return goType{}, fmt.Errorf("unnamed type %s", cName)
	}
	short := cName
	for _, kw := range []string{"struct ", "class ", "union "} {
		short = strings.TrimPrefix(short, kw)
	}
	short = short[strings.LastIndex(short, ":")+1:]
	r := &record{cName: cName, goName: b.typeName(short), size: t.Size(), align: t.Align()}
	file, line, _ := def.Location()
	if rel, err := relative(b.cfg.dir, file); err == nil {
		file = rel
	}
	r.decl = fmt.Sprintf("%s:%d", file, line)
	if err := b.claim(r.goName, cName); err != nil {
		return goType{}, err
	}
	fields := fieldsOf(def)
	r.opaque = def.Kind() == libclang.UnionDecl || hasUnionOrAnonRecord(def, fields) || slices.ContainsFunc(fields, func(f libclang.Cursor) bool {
		return f.IsBitField() || f.Spelling() == ""
	})
	if def.Kind() == libclang.UnionDecl {
		for _, f := range fields {
			view := strings.TrimPrefix(cName, "union ") + "." + f.Spelling()
			if !slices.Contains(b.cfg.unions, view) {
				continue
			}
			a := f.Type().Canonical()
			if f.Spelling() == "" || a.Kind() != libclang.ConstantArray || a.Size() != r.size || f.OffsetOfField() != 0 {
				return goType{}, fmt.Errorf("-union %s: need an array covering the entire union", view)
			}
			switch a.Elem().Canonical().Kind() {
			case libclang.UChar, libclang.UShort, libclang.UInt, libclang.ULong, libclang.ULongLong:
			default:
				return goType{}, fmt.Errorf("-union %s: need unsigned integer elements", view)
			}
			r.opaque = false
			r.union = view
			fields = []libclang.Cursor{f}
			break
		}
	}
	var off, align int64 = 0, 1
	if !r.opaque {
		names := make(map[string]bool)
		for _, f := range fields {
			ft, err := b.valueType(f.Type())
			if err != nil {
				return goType{}, fmt.Errorf("%s.%s: %w", cName, f.Spelling(), err)
			}
			coff := f.OffsetOfField() / 8
			if roundUp(off, ft.align) != coff {
				if coff < off {
					return goType{}, fmt.Errorf("%s.%s is at offset %d, before Go can place it at %d", cName, f.Spelling(), coff, roundUp(off, ft.align))
				}
				r.fields = append(r.fields, field{typ: fmt.Sprintf("[%d]byte", coff-off), off: off})
			}
			name := camel(f.Spelling())
			if names[name] {
				return goType{}, fmt.Errorf("%s: two fields named %s in Go", cName, name)
			}
			names[name] = true
			r.fields = append(r.fields, field{cName: f.Spelling(), goName: name, typ: ft.expr, off: coff, size: ft.size})
			off, align = coff+ft.size, max(align, ft.align)
		}
		if off < r.size {
			r.fields = append(r.fields, field{typ: fmt.Sprintf("[%d]byte", r.size-off), off: off})
			off = r.size
		}
		if roundUp(off, align) != r.size {
			return goType{}, fmt.Errorf("%s is %d bytes, but %d in Go", cName, r.size, roundUp(off, align))
		}
	}
	b.m.records = append(b.m.records, r)
	return goType{r.goName, r.size, align}, nil
}

// files returns the files to embed: those of names in the package
// directory, and every file in the include directories, which NVRTC may
// need where clang used the toolkit's.
func (b *binder) files(names []string) ([]string, error) {
	var files []string
	for _, name := range names {
		if rel, err := relative(b.cfg.dir, name); err == nil {
			files = append(files, rel)
		}
	}
	for _, dir := range b.cfg.includes {
		entries, err := os.ReadDir(filepath.Join(b.cfg.dir, dir))
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if e.Type().IsRegular() && !strings.HasSuffix(e.Name(), ".go") {
				files = append(files, path.Join(dir, e.Name()))
			}
		}
	}
	slices.Sort(files)
	return slices.Compact(files), nil
}

// user reports whether c is declared in the package directory.
func (b *binder) user(c libclang.Cursor) bool {
	file, _, _ := c.Location()
	if file == "" {
		return false
	}
	_, err := relative(b.cfg.dir, file)
	return err == nil
}

// claim records that the generated Go name comes from the C name, or fails
// if another C name produced it.
func (b *binder) claim(goName, cName string) error {
	if prev, ok := b.names[goName]; ok && prev != cName {
		return fmt.Errorf("%s and %s are both %s in Go", prev, cName, goName)
	}
	b.names[goName] = cName
	return nil
}

func (b *binder) exported() bool {
	return isUpper(b.cfg.typeName)
}

// typeName returns the Go name of the C type name.
func (b *binder) typeName(name string) string {
	if b.cfg.prefix != "" {
		return b.cfg.prefix + camel(name)
	}
	return b.funcName(name)
}

// funcName returns the Go name of a kernel or variable.
func (b *binder) funcName(name string) string {
	if b.exported() {
		return camel(name)
	}
	return lowerFirst(camel(name))
}

func fieldsOf(c libclang.Cursor) []libclang.Cursor {
	var fields []libclang.Cursor
	for _, k := range c.Children() {
		if k.Kind() == libclang.FieldDecl {
			fields = append(fields, k)
		}
	}
	return fields
}

func hasUnionOrAnonRecord(def libclang.Cursor, fields []libclang.Cursor) bool {
	namedDecls := make(map[string]bool, len(fields))
	for _, f := range fields {
		if ft := f.Type().Canonical(); ft.Kind() == libclang.Record {
			d := ft.Declaration()
			if d.Kind() == libclang.UnionDecl {
				return true
			}
			if !d.IsNull() {
				namedDecls[location(d)] = true
			}
		}
	}
	for _, k := range def.Children() {
		switch k.Kind() {
		case libclang.UnionDecl:
			if unnamed(k.Spelling()) || !namedDecls[location(k)] {
				return true
			}
		case libclang.StructDecl, libclang.ClassDecl:
			if unnamed(k.Spelling()) && !namedDecls[location(k)] {
				return true
			}
		}
	}
	return false
}

func hasAttr(c libclang.Cursor, kind libclang.CursorKind) bool {
	return slices.ContainsFunc(c.Children(), func(k libclang.Cursor) bool { return k.Kind() == kind })
}

func isTileGlobal(c libclang.Cursor) bool {
	return slices.ContainsFunc(c.Children(), func(k libclang.Cursor) bool {
		return k.Kind() == annotateAttr && k.Spelling() == tileGlobalAttr
	})
}

// parseWithArchFallback parses mainPath with args, falling back to the newest
// architecture libclang supports when cfgArch (such as sm_121a) is newer than
// the loaded libclang's target table.
func parseWithArchFallback(lib *libclang.Library, mainPath string, args []string, cfgArch string, unsaved []libclang.UnsavedFile) (*libclang.TranslationUnit, []string, error) {
	tu, err := lib.Parse(mainPath, args, unsaved...)
	if err != nil {
		return nil, args, err
	}
	if !hasUnsupportedArchDiagnostic(tu) {
		return tu, args, nil
	}
	tu.Close()

	var fallbacks []string
	if trimmed := strings.TrimRight(cfgArch, "af"); trimmed != "" && trimmed != cfgArch {
		fallbacks = append(fallbacks, trimmed)
	}
	for _, cand := range []string{"sm_120", "sm_100", "sm_90", "sm_89", "sm_80"} {
		if cand != cfgArch && !slices.Contains(fallbacks, cand) {
			fallbacks = append(fallbacks, cand)
		}
	}
	for _, arch := range fallbacks {
		nextArgs := slices.Clone(args)
		for i, a := range nextArgs {
			if strings.HasPrefix(a, "--cuda-gpu-arch=") {
				nextArgs[i] = "--cuda-gpu-arch=" + arch
			}
		}
		candTU, cerr := lib.Parse(mainPath, nextArgs, unsaved...)
		if cerr != nil {
			return nil, args, cerr
		}
		if !hasUnsupportedArchDiagnostic(candTU) {
			return candTU, nextArgs, nil
		}
		candTU.Close()
	}
	tu, err = lib.Parse(mainPath, args, unsaved...)
	return tu, args, err
}

func hasUnsupportedArchDiagnostic(tu *libclang.TranslationUnit) bool {
	for _, d := range tu.Diagnostics() {
		if d.Severity >= libclang.Error && strings.Contains(d.Text, "unsupported CUDA gpu architecture") {
			return true
		}
	}
	return false
}

func hasDefine(defines []string, name string) bool {
	for _, d := range defines {
		if d == name || strings.HasPrefix(d, name+"=") {
			return true
		}
	}
	return false
}

// writeParseStubs writes minimal parse-time CUDA 13.5 TileIR (and, when
// includeBaseCUDA is true, core CUDA) header stubs into a temporary directory
// outside the package directory. Because the directory is passed via -idirafter,
// real toolkit headers and user -I shims always take precedence; because it is
// outside cfg.dir, none of these stubs are treated as user declarations or
// embedded in generated Go files.
func writeParseStubs(includeBaseCUDA bool) (string, error) {
	dir, err := os.MkdirTemp("", "cudabind-stubs-*")
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Join(dir, "cuda"), 0o700); err != nil {
		os.RemoveAll(dir)
		return "", err
	}
	if err := os.MkdirAll(filepath.Join(dir, "cub", "block"), 0o700); err != nil {
		os.RemoveAll(dir)
		return "", err
	}
	const tileHeader = `#pragma once
namespace cuda {
namespace tiles {
template <int...> struct shape {};
template <typename T, typename Shape> struct tile {};
} // namespace tiles
} // namespace cuda
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080
#ifndef __CUDABIND_STUB_FP8_E8M0__
#define __CUDABIND_STUB_FP8_E8M0__
struct __nv_fp8_e8m0 { unsigned char __x; };
#endif
#ifndef __CUDABIND_STUB_FP4_E2M1__
#define __CUDABIND_STUB_FP4_E2M1__
struct __nv_fp4_e2m1 { unsigned char __x; };
struct __nv_fp4x2_e2m1 { unsigned char __x; };
#endif
#endif
`
	files := map[string]string{
		"cuda_tile.h":                 tileHeader,
		filepath.Join("cuda", "tile"): tileHeader,
		"cuda_fp16.h": `#pragma once
struct alignas(2) __half { unsigned short __x; };
struct alignas(4) __half2 { __half x; __half y; };
typedef __half half;
typedef __half2 half2;
`,
		"cuda_bf16.h": `#pragma once
struct alignas(2) __nv_bfloat16 { unsigned short __x; };
struct alignas(4) __nv_bfloat162 { __nv_bfloat16 x; __nv_bfloat16 y; };
typedef __nv_bfloat16 nv_bfloat16;
typedef __nv_bfloat162 nv_bfloat162;
`,
		"cuda_fp8.h": `#pragma once
struct __nv_fp8_e4m3 { unsigned char __x; };
struct __nv_fp8_e5m2 { unsigned char __x; };
#ifndef __CUDABIND_STUB_FP8_E8M0__
#define __CUDABIND_STUB_FP8_E8M0__
struct __nv_fp8_e8m0 { unsigned char __x; };
#endif
`,
		"cuda_fp4.h": `#pragma once
#ifndef __CUDABIND_STUB_FP4_E2M1__
#define __CUDABIND_STUB_FP4_E2M1__
struct __nv_fp4_e2m1 { unsigned char __x; };
struct __nv_fp4x2_e2m1 { unsigned char __x; };
#endif
`,
	}
	if includeBaseCUDA {
		files["cudabind_cuda_stubs.h"] = `#pragma once
#undef __APPLE__
#undef __MACH__
#ifdef __cplusplus
#include <type_traits>
#endif
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
#define __launch_bounds__(...)
#define __grid_constant__
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) double2 { double x, y; };
struct double3 { double x, y, z; };
struct alignas(16) double4 { double x, y, z, w; };
struct dim3 { unsigned int x, y, z; };
`
		files["stdint.h"] = `#pragma once
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef long long intptr_t;
typedef unsigned long long uintptr_t;
`
		files["stddef.h"] = `#pragma once
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
`
		files["cstdint"] = `#pragma once
#include <stdint.h>
#ifndef INT8_MIN
#define INT8_MIN (-128)
#define INT8_MAX 127
#define UINT8_MAX 255U
#define INT16_MIN (-32768)
#define INT16_MAX 32767
#define UINT16_MAX 65535U
#define INT32_MIN (-2147483647 - 1)
#define INT32_MAX 2147483647
#define UINT32_MAX 4294967295U
#define INT64_MIN (-9223372036854775807LL - 1)
#define INT64_MAX 9223372036854775807LL
#define UINT64_MAX 18446744073709551615ULL
#endif
namespace std {
using ::int8_t;
using ::uint8_t;
using ::int16_t;
using ::uint16_t;
using ::int32_t;
using ::uint32_t;
using ::int64_t;
using ::uint64_t;
using ::intptr_t;
using ::uintptr_t;
}
`
		files["cstddef"] = `#pragma once
#include <stddef.h>
namespace std {
using ::size_t;
using ::ptrdiff_t;
typedef decltype(nullptr) nullptr_t;
}
`
		files["limits.h"] = `#pragma once
#define CHAR_BIT 8
#define SCHAR_MIN (-128)
#define SCHAR_MAX 127
#define UCHAR_MAX 255
#define SHRT_MIN (-32768)
#define SHRT_MAX 32767
#define USHRT_MAX 65535
#define INT_MIN (-2147483647 - 1)
#define INT_MAX 2147483647
#define UINT_MAX 4294967295U
#define LONG_MIN (-9223372036854775807L - 1L)
#define LONG_MAX 9223372036854775807L
#define ULONG_MAX 18446744073709551615UL
#define LLONG_MIN (-9223372036854775807LL - 1LL)
#define LLONG_MAX 9223372036854775807LL
#define ULLONG_MAX 18446744073709551615ULL
`
		files["climits"] = `#pragma once
#include <limits.h>
`
		files["cfloat"] = `#pragma once
#include <float.h>
`
		files["math.h"] = `#pragma once
#ifndef NAN
#define NAN __builtin_nanf("")
#endif
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif
`
		files["cmath"] = `#pragma once
#include <math.h>
`
		files["string.h"] = `#pragma once
#include <stddef.h>
`
		files["cstring"] = `#pragma once
#include <string.h>
`
		files["assert.h"] = `#pragma once
#ifndef assert
#define assert(x) ((void)0)
#endif
`
		files["cassert"] = `#pragma once
#include <assert.h>
`
		files["inttypes.h"] = `#pragma once
#include <stdint.h>
`
		files["cinttypes"] = `#pragma once
#include <inttypes.h>
`
		files["type_traits"] = `#pragma once
namespace std {
template <class T, T v> struct integral_constant { static constexpr T value = v; };
typedef integral_constant<bool, true> true_type;
typedef integral_constant<bool, false> false_type;
template <class A, class B> struct is_same : false_type {};
template <class A> struct is_same<A, A> : true_type {};
template <class A, class B> inline constexpr bool is_same_v = is_same<A, B>::value;
template <class T> struct is_integral : false_type {};
template <> struct is_integral<bool> : true_type {};
template <> struct is_integral<char> : true_type {};
template <> struct is_integral<signed char> : true_type {};
template <> struct is_integral<unsigned char> : true_type {};
template <> struct is_integral<short> : true_type {};
template <> struct is_integral<unsigned short> : true_type {};
template <> struct is_integral<int> : true_type {};
template <> struct is_integral<unsigned int> : true_type {};
template <> struct is_integral<long> : true_type {};
template <> struct is_integral<unsigned long> : true_type {};
template <> struct is_integral<long long> : true_type {};
template <> struct is_integral<unsigned long long> : true_type {};
template <class T> inline constexpr bool is_integral_v = is_integral<T>::value;
template <class T> struct is_floating_point : false_type {};
template <> struct is_floating_point<float> : true_type {};
template <> struct is_floating_point<double> : true_type {};
template <class T> inline constexpr bool is_floating_point_v = is_floating_point<T>::value;
template <bool B, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { typedef T type; };
template <bool B, class T = void> using enable_if_t = typename enable_if<B, T>::type;
template <bool B, class T, class F> struct conditional { typedef T type; };
template <class T, class F> struct conditional<false, T, F> { typedef F type; };
template <bool B, class T, class F> using conditional_t = typename conditional<B, T, F>::type;
template <class T> struct remove_cv { typedef T type; };
template <class T> struct remove_cv<const T> { typedef T type; };
template <class T> struct remove_cv<volatile T> { typedef T type; };
template <class T> struct remove_cv<const volatile T> { typedef T type; };
template <class T> using remove_cv_t = typename remove_cv<T>::type;
template <class T> struct remove_reference { typedef T type; };
template <class T> struct remove_reference<T&> { typedef T type; };
template <class T> struct remove_reference<T&&> { typedef T type; };
template <class T> using remove_reference_t = typename remove_reference<T>::type;
}
`
		files["stdarg.h"] = "#pragma once\ntypedef __builtin_va_list va_list;\n"
		files["cstdarg"] = "#pragma once\n#include \"stdarg.h\"\nnamespace std { using ::va_list; }\n"
		files["utility"] = "#pragma once\n"
		files["limits"] = "#pragma once\n"
		files["mma.h"] = "#pragma once\n"
		files["cooperative_groups.h"] = "#pragma once\n"
		files[filepath.Join("cub", "block", "block_radix_sort.cuh")] = "#pragma once\n"
	}
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			os.RemoveAll(dir)
			return "", err
		}
	}
	return dir, nil
}

func location(c libclang.Cursor) string {
	file, line, col := c.Location()
	return fmt.Sprintf("%s:%d:%d", file, line, col)
}

func unnamed(spelling string) bool {
	return spelling == "" || strings.Contains(spelling, "(unnamed") || strings.Contains(spelling, "(anonymous")
}

func roundUp(n, align int64) int64 {
	return (n + align - 1) / align * align
}

// camel returns the possibly qualified name in CamelCase. The words of a
// name in upper case, like BREAKOUT_STATE_GROUPS, are capitalized.
func camel(name string) string {
	var sb strings.Builder
	for name := range strings.SplitSeq(name, "::") {
		upper := strings.ToUpper(name) == name
		for part := range strings.SplitSeq(name, "_") {
			if part == "" {
				continue
			}
			if upper {
				part = strings.ToLower(part)
			}
			sb.WriteString(strings.ToUpper(part[:1]) + part[1:])
		}
	}
	return sb.String()
}

func lowerFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToLower(s[:1]) + s[1:]
}

func upperFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func isUpper(s string) bool {
	return s != "" && 'A' <= s[0] && s[0] <= 'Z'
}

// docComment returns the text of a C comment if it documents name, as Go
// doc comments do, by starting with it.
func docComment(raw, name string) string {
	var lines []string
	for line := range strings.Lines(raw) {
		line = strings.TrimSuffix(strings.TrimSpace(line), "*/")
		for _, p := range []string{"///", "//!", "//", "/**", "/*!", "/*", "*"} {
			if s, ok := strings.CutPrefix(line, p); ok {
				line = s
				break
			}
		}
		lines = append(lines, strings.TrimRight(strings.TrimPrefix(line, " "), " \t"))
	}
	text := strings.TrimSpace(strings.Join(lines, "\n"))
	if w, _, _ := strings.Cut(text, " "); w != name {
		return ""
	}
	return text
}
