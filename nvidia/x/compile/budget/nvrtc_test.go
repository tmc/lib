package budget

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"go/ast"
	"go/constant"
	"go/parser"
	"go/printer"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// An nvrtcProgram is how the tree compiles a unit with NVRTC at run time,
// through nvrtcx.Compile: the unit's source is the program text.
type nvrtcProgram struct {
	name    string                            // nvrtcx.WithName
	headers func() (map[string]string, error) // in-memory headers, by include name
	exprs   []string                          // nvrtcx.WithNameExpressions

	// options returns the other options the shipped code passes for a
	// target, as shippedOptions reads them from the code.
	options func(arch string) ([]nvrtc.Option, error)
}

// censusIncludeDir models the versioned CUDA root used when recording
// explicit include paths. Checking a census must not probe the local host.
func censusIncludeDir(h *header) string {
	target := "sbsa-linux"
	if strings.HasSuffix(h.Image, " linux/amd64") {
		target = "x86_64-linux"
	}
	return "/usr/local/cuda-" + toolkitRelease(h.Toolkit) + "/targets/" + target + "/include"
}

// imageIncludes are the include paths nvrtcx.Compile adds to a program
// that has an #include and names no include path: ToolkitIncludeDir in
// the census image, on linux/arm64, and its cccl directory, where CUDA 13
// keeps libcu++. On a device they are that host's toolkit.
var imageIncludes = []string{
	"--include-path=/usr/local/cuda/targets/sbsa-linux/include",
	"--include-path=/usr/local/cuda/targets/sbsa-linux/include/cccl",
}

// flagsOn returns the flags u compiles with for arch. For an NVRTC unit
// they are the options nvrtcx.Compile passes to nvrtcCompileProgram:
// nvrtcx.CompileFlags of the shipped options, which adds
// --generate-line-info unless they turn it off, and imageIncludes if src
// includes a file. The census records what nvrtcx.Compile actually
// passed, and refuses to record a unit for which the two differ.
func (u *unit) flagsOn(arch, src string) ([]string, error) {
	if u.nvrtc == nil {
		return u.flags, nil
	}
	if u.flags != nil {
		return nil, fmt.Errorf("NVRTC unit %s lists flags; its options are its flags", u.name)
	}
	opts, err := u.nvrtc.options(arch)
	if err != nil {
		return nil, err
	}
	flags, err := nvrtc.CompileFlags(opts...)
	if err != nil {
		return nil, err
	}
	include := func(f string) bool { return strings.HasPrefix(f, "-I") || strings.HasPrefix(f, "--include-path") }
	if strings.Contains(src, "#include") && !slices.ContainsFunc(flags, include) {
		flags = append(flags, imageIncludes...)
	}
	return flags, nil
}

// digest returns the sha256 of what u compiles: src, and for an NVRTC
// unit also the program name, the name expressions and each header by
// name.
func (u *unit) digest(src string) (string, error) {
	if u.nvrtc == nil {
		return sha256Hex([]byte(src)), nil
	}
	hs, err := u.nvrtc.headers()
	if err != nil {
		return "", err
	}
	h := sha256.New()
	field := func(s string) { fmt.Fprintf(h, "%d\x00%s\x00", len(s), s) }
	field(u.nvrtc.name)
	field(src)
	for _, e := range u.nvrtc.exprs {
		field(e)
	}
	for _, name := range sortedKeys(hs) {
		field(name)
		field(hs[name])
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// text returns all the text u compiles: src and, for an NVRTC unit, its
// headers.
func (u *unit) text(src string) (string, error) {
	if u.nvrtc == nil {
		return src, nil
	}
	hs, err := u.nvrtc.headers()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(src)
	for _, name := range sortedKeys(hs) {
		b.WriteString("\n")
		b.WriteString(hs[name])
	}
	return b.String(), nil
}

// compileNVRTC compiles NVRTC unit u for arch as the tree does, with the
// NVRTC that nvrtc.Load finds (census_gen.sh sets NVRTC_LIB_PATH to the
// image's), then assembles its PTX with the toolkit's ptxas -v for the
// report and disassembles the cubin, and records which entries of the
// PTX use dynamic shared memory. It refuses an NVRTC whose release is
// not the toolkit's, options other than flagsOn derives, and a cubin
// whose SASS differs from the one NVRTC itself produced. For a virtual
// target, compute_XY, NVRTC produces PTX only, and ptxas assembles it for
// arch as the driver does when it loads the PTX.
func compileNVRTC(ctx context.Context, u unit, arch string) compiled {
	c := compiled{record: record{Unit: u.name, Arch: arch, Smem: smemOf(u)}}
	fail := func(format string, args ...any) compiled {
		c.Error = fmt.Sprintf(format, args...)
		return c
	}
	src, err := u.source()
	if err != nil {
		return fail("source: %v", err)
	}
	if c.Source, err = u.digest(src); err != nil {
		return fail("source: %v", err)
	}
	if c.Flags, err = u.flagsOn(arch, src); err != nil {
		return fail("flags: %v", err)
	}
	major, minor, err := rawnvrtc.Version()
	if err != nil {
		return fail("nvrtc: %v", err)
	}
	c.NVRTC = fmt.Sprintf("%d.%d", major, minor)
	ptxas, err := cudatool.LookTool("ptxas", "")
	if err != nil {
		return fail("%v", err)
	}
	toolkit, err := toolVersion(ptxas)
	if err != nil {
		return fail("%v", err)
	}
	if rel := toolkitRelease(toolkit); rel != c.NVRTC {
		return fail("NVRTC %s loaded from %s, toolkit release %s; set NVRTC_LIB_PATH to the toolkit's libnvrtc", c.NVRTC, rawnvrtc.Path(), rel)
	}
	hs, err := u.nvrtc.headers()
	if err != nil {
		return fail("headers: %v", err)
	}
	opts := []nvrtc.Option{nvrtc.WithName(u.nvrtc.name)}
	for _, name := range sortedKeys(hs) {
		opts = append(opts, nvrtc.WithHeader(name, hs[name]))
	}
	if len(u.nvrtc.exprs) > 0 {
		opts = append(opts, nvrtc.WithNameExpressions(u.nvrtc.exprs...))
	}
	shipped, err := u.nvrtc.options(arch)
	if err != nil {
		return fail("options: %v", err)
	}
	cm, err := nvrtc.Compile(src, append(opts, shipped...)...)
	if err != nil {
		c.Error = refusal(err)
		return c
	}
	if got, ok := cm.CompilerOptions(); !ok || !slices.Equal(got, c.Flags) {
		return fail("nvrtcx.Compile passed %q, the inventory derives %q", got, c.Flags)
	}
	// A virtual target, --gpu-architecture=compute_XY, gives PTX only,
	// which the driver assembles for the device when it loads it; ptxas
	// below does what the driver does, and there is no cubin to compare.
	virtual := slices.ContainsFunc(c.Flags, func(f string) bool { return strings.HasPrefix(f, "--gpu-architecture=compute_") })
	ptx, cubin := cm.PTX(), cm.CUBIN()
	switch {
	case virtual && (ptx == "" || len(cubin) != 0):
		return fail("NVRTC produced %d bytes PTX and %d bytes cubin for a virtual target; want PTX only", len(ptx), len(cubin))
	case !virtual && (ptx == "" || len(cubin) == 0):
		return fail("NVRTC produced %d bytes PTX and %d bytes cubin; want both", len(ptx), len(cubin))
	}

	dir, err := os.MkdirTemp("", "kernelbudget")
	if err != nil {
		return fail("%v", err)
	}
	defer os.RemoveAll(dir)
	write := func(name string, data []byte) string {
		path := filepath.Join(dir, name)
		if err == nil {
			err = os.WriteFile(path, data, 0o644)
		}
		return path
	}
	ptxFile, nvrtcCubin := write("tu.ptx", []byte(ptx)), write("nvrtc.cubin", cubin)
	if err != nil {
		return fail("%v", err)
	}
	args := []string{"-arch=" + arch, "-v"}
	if slices.Contains(c.Flags, "--generate-line-info") || slices.Contains(c.Flags, "-lineinfo") {
		args = append(args, "-lineinfo")
	}
	ptxasCubin := filepath.Join(dir, "ptxas.cubin")
	out, err := testdeadline.Command(ctx, ptxas, append(args, "-o", ptxasCubin, ptxFile)...).CombinedOutput()
	if err != nil {
		return fail("ptxas %s: %v\n%s", arch, testdeadline.Err(ctx, err), out)
	}
	c.PTXAS = ptxasReport(bytes.ReplaceAll(out, []byte(dir+string(filepath.Separator)), nil))
	if len(c.PTXAS) == 0 {
		return fail("no ptxas report in ptxas output:\n%s", out)
	}
	nvdisasm := filepath.Join(filepath.Dir(ptxas), "nvdisasm")
	sass, err := testdeadline.Command(ctx, nvdisasm, "-c", ptxasCubin).Output()
	if err != nil {
		return fail("nvdisasm %s: %v", arch, testdeadline.Err(ctx, err))
	}
	// The text bytes are ptxas's cubin's, whose SASS is NVRTC's (below)
	// and which a virtual target also has.
	data, err := os.ReadFile(ptxasCubin)
	if err != nil {
		return fail("%v", err)
	}
	if c.Text, err = TextBytes(data); err != nil {
		return fail("%v", err)
	}
	if !virtual {
		nvrtcSASS, err := testdeadline.Command(ctx, nvdisasm, "-c", nvrtcCubin).Output()
		if err != nil {
			return fail("nvdisasm %s: %v", arch, testdeadline.Err(ctx, err))
		}
		if !bytes.Equal(sass, nvrtcSASS) {
			return fail("ptxas's SASS (sha256 %s) differs from NVRTC's cubin (sha256 %s)", sha256Hex(sass), sha256Hex(nvrtcSASS))
		}
	}
	if c.Extern, err = ptxDynamicShared(ptx); err != nil {
		return fail("%v", err)
	}
	c.toolkit = toolkit
	c.SASS = sha256Hex(sass)
	c.sass = sass
	c.cubin = cubin
	c.ptx = ptx
	return c
}

// archVersion returns the compute capability of a target, "sm_121" or
// "sm_121a": 12, 1.
func archVersion(arch string) (major, minor int, err error) {
	n, ok := strings.CutPrefix(strings.TrimSuffix(arch, "a"), "sm_")
	if !ok || len(n) < 2 {
		return 0, 0, fmt.Errorf("target %q is not sm_XY", arch)
	}
	major, err1 := strconv.Atoi(n[:len(n)-1])
	minor, err2 := strconv.Atoi(n[len(n)-1:])
	if err1 != nil || err2 != nil {
		return 0, 0, fmt.Errorf("target %q is not sm_XY", arch)
	}
	return major, minor, nil
}

// toolVersion returns the "release" line of tool --version.
func toolVersion(tool string) (string, error) {
	out, err := exec.Command(tool, "--version").Output()
	if err != nil {
		return "", fmt.Errorf("%s --version: %w", tool, err)
	}
	for line := range strings.SplitSeq(string(out), "\n") {
		if strings.Contains(line, "release") {
			return strings.TrimSpace(line), nil
		}
	}
	return "", fmt.Errorf("%s --version: no release line", tool)
}

var releaseRE = regexp.MustCompile(`\brelease (\d+\.\d+)\b`)

// toolkitRelease returns the major.minor release in a toolkit's version
// line, "Cuda compilation tools, release 13.5, V13.5.37", or "".
func toolkitRelease(line string) string {
	m := releaseRE.FindStringSubmatch(line)
	if m == nil {
		return ""
	}
	return m[1]
}

// shippedOptions returns the options that function fn, in file of the
// package p, passes to nvrtcx for a target: each call of an nvrtcx option
// constructor in fn's body, in source order, with its arguments
// evaluated. The target option, nvrtcx.WithDeviceArch,
// nvrtcx.WithPhysicalArchTarget or nvrtcx.WithFlag of
// fmt.Sprintf("...sm_%d%d", ...), becomes arch. nvrtcx.WithName must
// name the program name; the headers and name expressions are the unit's
// to give. A constructor it does not know is an error, so that an option
// added to the shipped code fails the test rather than going unrecorded.
func shippedOptions(p *goPackage, file, fn, name string) func(arch string) ([]nvrtc.Option, error) {
	return func(arch string) ([]nvrtc.Option, error) {
		body, err := p.funcBody(file, fn)
		if err != nil {
			return nil, err
		}
		where := p.dir + "/" + file + " " + fn
		var opts []nvrtc.Option
		var errs []string
		ast.Inspect(body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			ctor, ok := selector(call.Fun, "nvrtcx")
			if !ok {
				return true
			}
			strs := func() ([]string, bool) {
				var ss []string
				for _, a := range call.Args {
					s, ok := p.evalString(a)
					if !ok {
						return nil, false
					}
					ss = append(ss, s)
				}
				return ss, true
			}
			bad := func() {
				errs = append(errs, fmt.Sprintf("%s: nvrtcx.%s(%s): cannot evaluate its arguments", where, ctor, exprString(call)))
			}
			switch ctor {
			case "Compile", "WithHeader", "WithHeadersFS", "WithNameExpressions":
				// The program, which the unit gives.
			case "WithName":
				if s, ok := strs(); !ok || len(s) != 1 || s[0] != name {
					errs = append(errs, fmt.Sprintf("%s: nvrtcx.WithName(%s), the unit names %q", where, exprString(call), name))
				}
			case "WithFlag":
				s, ok := strs()
				if ok && len(s) == 1 {
					opts = append(opts, nvrtc.WithFlag(s[0]))
				} else if prefix, ok := p.archSprintf(call.Args[0]); ok {
					opts = append(opts, nvrtc.WithFlag(prefix+arch))
				} else {
					bad()
				}
			case "WithDeviceArch", "WithPhysicalArchTarget":
				opts = append(opts, nvrtc.WithPhysicalArchTarget(arch))
			case "WithArch":
				// The device's compute capability, as a virtual
				// target: PTX, which the driver assembles for arch.
				major, minor, err := archVersion(arch)
				if err != nil {
					errs = append(errs, fmt.Sprintf("%s: nvrtcx.WithArch: %v", where, err))
					break
				}
				opts = append(opts, nvrtc.WithArch(major, minor))
			case "WithNoCache":
				opts = append(opts, nvrtc.WithNoCache())
			case "WithStandard":
				if s, ok := strs(); ok && len(s) == 1 {
					opts = append(opts, nvrtc.WithStandard(s[0]))
				} else {
					bad()
				}
			case "WithDefines":
				if s, ok := strs(); ok {
					opts = append(opts, nvrtc.WithDefines(s...))
				} else {
					bad()
				}
			case "WithDefaultDevice":
				opts = append(opts, nvrtc.WithDefaultDevice())
			case "WithFastMath":
				opts = append(opts, nvrtc.WithFastMath())
			case "WithLineInfo":
				opts = append(opts, nvrtc.WithLineInfo())
			case "WithNoLineInfo":
				opts = append(opts, nvrtc.WithNoLineInfo())
			case "WithExtraDeviceVectorization":
				opts = append(opts, nvrtc.WithExtraDeviceVectorization())
			default:
				errs = append(errs, fmt.Sprintf("%s: nvrtcx.%s: the census does not model this option", where, ctor))
			}
			return true
		})
		if errs != nil {
			return nil, fmt.Errorf("%s", strings.Join(errs, "\n"))
		}
		return opts, nil
	}
}

// selector reports the name x.Name that e selects from package pkg.
func selector(e ast.Expr, pkg string) (string, bool) {
	sel, ok := e.(*ast.SelectorExpr)
	if !ok {
		return "", false
	}
	id, ok := sel.X.(*ast.Ident)
	if !ok || (id.Name != pkg && !(pkg == "nvrtcx" && (id.Name == "nvrtc" || id.Name == "compilenvrtc"))) {
		return "", false
	}
	return sel.Sel.Name, true
}

// exprString returns the source text of e, for messages.
func exprString(e ast.Expr) string {
	var b bytes.Buffer
	if err := printer.Fprint(&b, token.NewFileSet(), e); err != nil {
		return fmt.Sprintf("%T", e)
	}
	return b.String()
}

// funcBody returns the body of the function or method fn, "Name" or
// "Recv.Name", declared in file of p.
func (p *goPackage) funcBody(file, fn string) (*ast.BlockStmt, error) {
	f, err := p.parse(file)
	if err != nil {
		return nil, err
	}
	for _, d := range f.Decls {
		fd, ok := d.(*ast.FuncDecl)
		if ok && funcName(fd) == fn && fd.Body != nil {
			return fd.Body, nil
		}
	}
	return nil, fmt.Errorf("no function %s in %s/%s", fn, p.dir, file)
}

func funcName(fd *ast.FuncDecl) string {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}
	t := fd.Recv.List[0].Type
	if s, ok := t.(*ast.StarExpr); ok {
		t = s.X
	}
	if id, ok := t.(*ast.Ident); ok {
		return id.Name + "." + fd.Name.Name
	}
	return fd.Name.Name
}

// parse parses file of p, with comments.
func (p *goPackage) parse(file string) (*ast.File, error) {
	return parser.ParseFile(token.NewFileSet(), filepath.Join(root, p.dir, file), nil, parser.ParseComments|parser.SkipObjectResolution)
}

// evalString evaluates e as a string: a string literal, a string constant
// of p, or a sum of them.
func (p *goPackage) evalString(e ast.Expr) (string, bool) {
	switch e := e.(type) {
	case *ast.BasicLit:
		if e.Kind != token.STRING {
			return "", false
		}
		s, err := strconv.Unquote(e.Value)
		return s, err == nil
	case *ast.Ident:
		if err := p.load(); err != nil {
			return "", false
		}
		v, ok := p.consts[e.Name]
		if !ok || v.Kind() != constant.String {
			return "", false
		}
		return constant.StringVal(v), true
	case *ast.ParenExpr:
		return p.evalString(e.X)
	case *ast.BinaryExpr:
		if e.Op != token.ADD {
			return "", false
		}
		x, ok1 := p.evalString(e.X)
		y, ok2 := p.evalString(e.Y)
		return x + y, ok1 && ok2
	}
	return "", false
}

// archSprintf reports whether e is fmt.Sprintf(format, major, minor) with
// a format of a prefix and "sm_%d%d", the target spelled from a device's
// compute capability, and returns the prefix.
func (p *goPackage) archSprintf(e ast.Expr) (string, bool) {
	call, ok := e.(*ast.CallExpr)
	if !ok || len(call.Args) != 3 {
		return "", false
	}
	if name, ok := selector(call.Fun, "fmt"); !ok || name != "Sprintf" {
		return "", false
	}
	format, ok := p.evalString(call.Args[0])
	if !ok {
		return "", false
	}
	return strings.CutSuffix(format, "sm_%d%d")
}

// compiledText returns the text function fn, in file of p, passes to
// nvrtcx.Compile as its source: the first argument, a sum of string
// literals, an expression string(...) that is base, and identifiers that
// are each a parameter the callers in the tree pass as "".
func (p *goPackage) compiledText(file, fn, base string) (string, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return "", err
	}
	var arg ast.Expr
	ast.Inspect(body, func(n ast.Node) bool {
		if call, ok := n.(*ast.CallExpr); ok {
			if name, ok := selector(call.Fun, "nvrtcx"); ok && name == "Compile" && arg == nil && len(call.Args) > 0 {
				arg = call.Args[0]
			}
		}
		return arg == nil
	})
	if arg == nil {
		return "", fmt.Errorf("%s/%s %s: no nvrtcx.Compile", p.dir, file, fn)
	}
	var terms []ast.Expr
	var flatten func(ast.Expr)
	flatten = func(e ast.Expr) {
		if b, ok := e.(*ast.BinaryExpr); ok && b.Op == token.ADD {
			flatten(b.X)
			flatten(b.Y)
			return
		}
		terms = append(terms, e)
	}
	flatten(arg)
	var b strings.Builder
	for _, e := range terms {
		if s, ok := p.evalString(e); ok {
			b.WriteString(s)
			continue
		}
		switch e := e.(type) {
		case *ast.CallExpr:
			if id, ok := e.Fun.(*ast.Ident); ok && id.Name == "string" {
				b.WriteString(base)
				continue
			}
		case *ast.Ident:
			continue // a parameter the callers pass as ""
		}
		return "", fmt.Errorf("%s/%s %s: cannot evaluate %s in the compiled text", p.dir, file, fn, exprString(e))
	}
	return b.String(), nil
}

// embedFiles returns the files of the //go:embed directives on the
// package-level variable name in file of p.
func (p *goPackage) embedFiles(file, name string) ([]string, error) {
	f, err := p.parse(file)
	if err != nil {
		return nil, err
	}
	for _, d := range f.Decls {
		g, ok := d.(*ast.GenDecl)
		if !ok || g.Tok != token.VAR || len(g.Specs) != 1 || g.Doc == nil {
			continue
		}
		vs := g.Specs[0].(*ast.ValueSpec)
		if len(vs.Names) != 1 || vs.Names[0].Name != name {
			continue
		}
		var files []string
		for _, c := range g.Doc.List {
			if rest, ok := strings.CutPrefix(c.Text, "//go:embed "); ok {
				files = append(files, strings.Fields(rest)...)
			}
		}
		if files == nil {
			break
		}
		return files, nil
	}
	return nil, fmt.Errorf("no //go:embed variable %s in %s/%s", name, p.dir, file)
}
