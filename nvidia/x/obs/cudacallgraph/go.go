package cudacallgraph

import (
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
)

func toConstInt(c launchgo.ConstInt) ConstInt {
	return ConstInt{Value: c.Value, Known: c.Known}
}

func toConstDims(d [3]launchgo.ConstInt) [3]ConstInt {
	return [3]ConstInt{toConstInt(d[0]), toConstInt(d[1]), toConstInt(d[2])}
}

// ReadGo builds a call graph from the type-checked files of one Go package.
// Unresolved sites remain in Launches with a corresponding Unknown record.
func ReadGo(fset *token.FileSet, files []*ast.File, info *types.Info) (*Graph, error) {
	type artifact struct {
		graph *Graph
		err   error
	}
	g := new(Graph)
	seen := make(map[string]artifact)
	for _, site := range launchgo.Scan(fset, files, info) {
		p := fset.Position(site.Pos)
		pos := Position{File: p.Filename, Line: p.Line, Column: p.Column}
		l := &LaunchSite{
			ID:          fmt.Sprintf("go:%s:%d", p.Filename, p.Offset),
			Pos:         pos,
			Language:    "go",
			Kind:        string(site.Form),
			KernelName:  site.Target.Symbol,
			Caller:      site.Caller,
			InClosure:   site.InClosure,
			Grid:        toConstDims(site.Grid),
			Block:       toConstDims(site.Block),
			DynamicSmem: toConstInt(site.DynamicSmem),
		}
		g.Launches = append(g.Launches, l)
		reason := site.Reason
		if reason == "" {
			t := site.Target
			name := t.Path
			if name == "" {
				switch t.Kind {
				case "cuda":
					name = "nvrtc-" + t.Digest + ".cu"
				case "ptx":
					name = "module-" + t.Digest + ".ptx"
				}
			}
			a, ok := seen[name]
			if !ok {
				switch t.Kind {
				case "cuda", "ptx":
					a.graph, a.err = Read(name, strings.NewReader(t.Source))
				case "cubin":
					a.graph, a.err = ReadFile(name)
				default:
					a.err = fmt.Errorf("unsupported kernel artifact kind %q", t.Kind)
				}
				if a.err == nil {
					if err := g.Merge(a.graph); err != nil {
						return nil, err
					}
				}
				seen[name] = a
			}
			if a.err != nil {
				reason = a.err.Error()
			} else {
				k, count := uniqueEntry(a.graph, t.Symbol)
				switch count {
				case 0:
					reason = "kernel entry is absent from the resolved artifact"
				case 1:
					l.KernelID = k.ID
					g.Edges = append(g.Edges, Edge{From: l.ID, To: k.ID, Kind: "go-launch", Pos: pos, Evidence: t.Provenance})
				default:
					reason = "kernel entry is ambiguous within the resolved artifact"
				}
			}
		}
		if reason != "" {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: pos, Subject: l.ID, Reason: reason})
		}
	}
	return g, nil
}

func uniqueEntry(g *Graph, name string) (*Kernel, int) {
	var k *Kernel
	count := 0
	for _, candidate := range g.Kernels {
		if candidate.Entry && candidate.Name == name {
			k = candidate
			count++
		}
	}
	return k, count
}

func readGoPath(pattern string) (*Graph, error) {
	recursive := false
	clean := pattern
	if before, ok := strings.CutSuffix(pattern, "/..."); ok {
		recursive = true
		clean = before
		if clean == "" {
			clean = "."
		}
	} else if pattern == "..." {
		recursive = true
		clean = "."
	}
	fi, err := os.Stat(clean)
	if err != nil {
		return nil, err
	}
	if !fi.IsDir() {
		return readGoFiles([]string{clean})
	}
	var dirs []string
	if recursive {
		err := filepath.WalkDir(clean, func(path string, d os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if !d.IsDir() {
				return nil
			}
			base := d.Name()
			if path != clean && (strings.HasPrefix(base, ".") || strings.HasPrefix(base, "_") || base == "testdata" || base == "vendor") {
				return filepath.SkipDir
			}
			dirs = append(dirs, path)
			return nil
		})
		if err != nil {
			return nil, err
		}
	} else {
		dirs = []string{clean}
	}

	g := new(Graph)
	foundAny := false
	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, err
		}
		byPkg := make(map[string][]string)
		fset := token.NewFileSet()
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
				continue
			}
			full := filepath.Join(dir, e.Name())
			pf, err := parser.ParseFile(fset, full, nil, parser.PackageClauseOnly)
			if err != nil || pf.Name == nil {
				continue
			}
			byPkg[pf.Name.Name] = append(byPkg[pf.Name.Name], full)
		}
		for _, names := range byPkg {
			foundAny = true
			child, err := readGoFiles(names)
			if err != nil {
				return nil, err
			}
			if err := g.Merge(child); err != nil {
				return nil, err
			}
		}
	}
	if !foundAny {
		return nil, fmt.Errorf("no Go source files in %s", pattern)
	}
	return g, nil
}

func readGoFiles(filenames []string) (*Graph, error) {
	fset := token.NewFileSet()
	var files []*ast.File
	pkgName := "pkg"
	for _, name := range filenames {
		f, err := parser.ParseFile(fset, name, nil, parser.ParseComments)
		if err != nil {
			return nil, err
		}
		if f.Name != nil && f.Name.Name != "" {
			pkgName = f.Name.Name
		}
		files = append(files, f)
	}
	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	imp := newFallbackImporter()
	conf := types.Config{
		Importer: imp,
		Error:    func(error) {},
	}
	_, _ = conf.Check(pkgName, fset, files, info)
	return ReadGo(fset, files, info)
}

type fallbackImporter struct {
	base  types.Importer
	cache map[string]*types.Package
}

func newFallbackImporter() *fallbackImporter {
	imp := &fallbackImporter{
		base:  importer.Default(),
		cache: make(map[string]*types.Package),
	}
	imp.initStubs()
	return imp
}

func (imp *fallbackImporter) Import(path string) (*types.Package, error) {
	if pkg, ok := imp.cache[path]; ok {
		return pkg, nil
	}
	if imp.base != nil {
		if pkg, err := imp.base.Import(path); err == nil && pkg != nil {
			imp.cache[path] = pkg
			return pkg, nil
		}
	}
	pkg := types.NewPackage(path, filepath.Base(path))
	pkg.MarkComplete()
	imp.cache[path] = pkg
	return pkg, nil
}

func (imp *fallbackImporter) initStubs() {
	const prefix = "github.com/tmc/lib/nvidia/"
	stubs := []struct {
		path, name, src string
	}{
		{
			prefix + "driver", "driver", `package driver
import "unsafe"
type Function uintptr
type Module uintptr
type Stream uintptr
type DevicePtr uintptr
type Dim3 struct{ X, Y, Z uint32 }
type LaunchAttribute struct{}
type LaunchConfig struct {
	GridDim        Dim3
	BlockDim       Dim3
	SharedMemBytes uint32
	HStream        Stream
	Attrs          []LaunchAttribute
}
func Dims(x, y, z uint32) Dim3 { return Dim3{X: x, Y: y, Z: z} }
func ModuleLoad(path string) (Module, error) { return 0, nil }
func ModuleLoadData(image []byte) (Module, error) { return 0, nil }
func (m Module) Close() error { return nil }
func (m Module) Function(name string) (Function, error) { return 0, nil }
func (f Function) LaunchKernel(grid, block Dim3, sharedMem uint32, stream Stream, kernelParams []unsafe.Pointer) error { return nil }
func (f Function) LaunchKernelEx(cfg *LaunchConfig, kernelParams []unsafe.Pointer) error { return nil }
func (f Function) LaunchEx(cfg *LaunchConfig, kernelParams []unsafe.Pointer) error { return nil }
`,
		},
		{
			prefix + "x/host/shape", "shape", `package shape
type Grid3D struct{ X, Y, Z uint32 }
func NewGrid3D(x, y, z uint32) Grid3D { return Grid3D{X: x, Y: y, Z: z} }
`,
		},
		{
			prefix + "x/cuda", "cuda", `package cuda
import (
	"unsafe"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/shape"
)
type Module struct{}
type Kernel struct{}
type Stream struct{}
type Counter struct{}
type Signature struct{}
type SharedPlan interface{ DynamicBytes() int64 }
type HeadroomBudget struct{}
type Config struct {
	Grid      shape.Grid3D
	Block     driver.Dim3
	SharedMem uint32
	Stream    *Stream
}
func (m *Module) Function(name string) (*Kernel, error) { return nil, nil }
func (k *Kernel) Launch(args ...any) error { return nil }
func (k *Kernel) LaunchRaw(grid, block [3]uint32, sharedBytes uint32, stream driver.Stream, args []unsafe.Pointer) error { return nil }
func (k *Kernel) LaunchEx(cfg *driver.LaunchConfig, args []unsafe.Pointer) error { return nil }
func (k *Kernel) Grid(x, y, z uint32) *Launcher { return nil }
func (k *Kernel) Block(x, y, z uint32) *Launcher { return nil }
func (k *Kernel) SharedMem(bytes uint32) *Launcher { return nil }
func (k *Kernel) On(s *Stream) *Launcher { return nil }
func (k *Kernel) Config(cfg Config) *Launcher { return nil }
func (k *Kernel) WithAttrs(attrs ...driver.LaunchAttribute) *Launcher { return nil }
func (k *Kernel) WithCooperative(enable bool) *Launcher { return nil }
func (k *Kernel) WithClusterDim(dim driver.Dim3) *Launcher { return nil }
func (k *Kernel) WithProgrammaticStreamSerialization(enable bool) *Launcher { return nil }
func (k *Kernel) WithDeviceUpdatable(enable bool) *Launcher { return nil }
func (k *Kernel) WithSignature(sig Signature) *Launcher { return nil }
func (k *Kernel) WithCheck(fn func([]any) error) *Launcher { return nil }
func (k *Kernel) Count(c *Counter) *Launcher { return nil }
type Launcher struct{}
func RawKernel(fn driver.Function) *Launcher { return nil }
func OwnedKernel(fn *Kernel) *Launcher { return nil }
func (l *Launcher) Grid(x, y, z uint32) *Launcher { return l }
func (l *Launcher) Block(x, y, z uint32) *Launcher { return l }
func (l *Launcher) SharedMem(bytes uint32) *Launcher { return l }
func (l *Launcher) On(s *Stream) *Launcher { return l }
func (l *Launcher) Config(cfg Config) *Launcher { return l }
func (l *Launcher) Count(c *Counter) *Launcher { return l }
func (l *Launcher) WithAttrs(attrs ...driver.LaunchAttribute) *Launcher { return l }
func (l *Launcher) WithCooperative(enable bool) *Launcher { return l }
func (l *Launcher) WithClusterDim(dim driver.Dim3) *Launcher { return l }
func (l *Launcher) WithProgrammaticStreamSerialization(enable bool) *Launcher { return l }
func (l *Launcher) WithDeviceUpdatable(enable bool) *Launcher { return l }
func (l *Launcher) WithSignature(sig Signature) *Launcher { return l }
func (l *Launcher) WithCheck(fn func([]any) error) *Launcher { return l }
func (l *Launcher) PrepareSharedPlan(plan SharedPlan, otherStatic int64) (HeadroomBudget, error) { return HeadroomBudget{}, nil }
func (l *Launcher) Launch(args ...any) error { return nil }
`,
		},
		{
			prefix + "x/cuda/graph", "graph", `package graph
import "github.com/tmc/lib/nvidia/x/cuda"
type Node struct{}
type Graph struct{}
func (g *Graph) AddLauncher(l *cuda.Launcher, deps []*Node, args ...any) (*Node, error) { return nil, nil }
func (g *Graph) AddLaunch(fn any, deps ...*Node) (*Node, error) { return nil, nil }
`,
		},
		{
			prefix + "x/compile/nvrtc", "nvrtc", `package nvrtc
import "github.com/tmc/lib/nvidia/driver"
type Option int
type CompiledModule struct{}
func WithHeader(name, content string) Option { return 0 }
func Compile(src string, opts ...Option) (*CompiledModule, error) { return nil, nil }
func CompileContext(ctx any, src string, opts ...Option) (*CompiledModule, error) { return nil, nil }
func (c *CompiledModule) Load(dev int) (driver.Module, error) { return 0, nil }
func (c *CompiledModule) LoadModule(dev any) (any, error) { return nil, nil }
func (c *CompiledModule) LoadOutput(dev int) (driver.Module, error) { return 0, nil }
func (c *CompiledModule) LoadOutputModule(dev any) (any, error) { return nil, nil }
func (c *CompiledModule) LoadOwnedOutput(dev any) (any, error) { return nil, nil }
func (c *CompiledModule) LoadOutputWithLog(dev int) (driver.Module, string, error) { return 0, "", nil }
`,
		},
	}
	fset := token.NewFileSet()
	for _, s := range stubs {
		f, err := parser.ParseFile(fset, s.name+".go", s.src, 0)
		if err != nil {
			continue
		}
		conf := types.Config{Importer: imp}
		pkg, err := conf.Check(s.path, fset, []*ast.File{f}, nil)
		if err == nil && pkg != nil {
			imp.cache[s.path] = pkg
		}
	}
}
