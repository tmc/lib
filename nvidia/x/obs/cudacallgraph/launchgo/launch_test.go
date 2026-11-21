package launchgo

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"path/filepath"
	"testing"
)

type imports map[string]*types.Package

func (i imports) Import(path string) (*types.Package, error) { return i[path], nil }

func TestScan(t *testing.T) {
	fs := token.NewFileSet()
	info := &types.Info{
		Types: make(map[ast.Expr]types.TypeAndValue), Defs: make(map[*ast.Ident]types.Object),
		Uses: make(map[*ast.Ident]types.Object), Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	packages := make(imports)
	check := func(path, filename, source string) *ast.File {
		t.Helper()
		f, err := parser.ParseFile(fs, filename, source, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		conf := types.Config{Importer: packages}
		pkg, err := conf.Check(path, fs, []*ast.File{f}, info)
		if err != nil {
			t.Fatal(err)
		}
		packages[path] = pkg
		return f
	}
	check(nvidia+"driver", "driver.go", `package driver
 type Function int
 type Module int
 func (m Module) Function(string)(Function,error){return 0,nil}
 func (f Function) LaunchKernel(int,int,int,int,[]int)error{return nil}
 func ModuleLoad(string)(Module,error){return 0,nil}
 func ModuleLoadData([]byte)(Module,error){return 0,nil}
 `)
	check(nvidia+"x/cuda", "cuda.go", `package cuda
 import "github.com/tmc/lib/nvidia/driver"
 type Launcher struct{}
 func RawKernel(driver.Function)*Launcher{return nil}
 func (l *Launcher) Grid(int,int,int)*Launcher{return l}
 func (l *Launcher) Launch(...any)error{return nil}
 `)
	check(nvidia+"x/compile/nvrtc", "nvrtc.go", `package nvrtc
 import "github.com/tmc/lib/nvidia/driver"
 type CompiledModule struct{}
 type Option int
 func WithHeader(string,string)Option{return 0}
 func Compile(string,...Option)(*CompiledModule,error){return nil,nil}
 func (c *CompiledModule) Load(int)(driver.Module,error){return 0,nil}
 `)
	dir := filepath.Join(string(filepath.Separator), "fixtures")
	f := check("fixture", filepath.Join(dir, "host.go"), `package fixture
 import (
  "github.com/tmc/lib/nvidia/driver"
  "github.com/tmc/lib/nvidia/x/cuda"
  "github.com/tmc/lib/nvidia/x/compile/nvrtc"
 )
 //cuda:cubin fixture.cubin
 type tagged struct{ F driver.Function `+"\x60"+`cuda:"same"`+"\x60"+` }
 type local struct{}
 func (local) LaunchKernel(int,int,int,int,[]int)error{return nil}
 func load(path string) (driver.Module,error) { return driver.ModuleLoad(path) }
 func build(source string, options ...nvrtc.Option) (*nvrtc.CompiledModule,error) {
  options = append(options, nvrtc.WithHeader("stdint.h", "header"))
  return nvrtc.Compile("prefix "+source, options...)
 }
 func overwrite(source string) (*nvrtc.CompiledModule,error) {
  source = "different"
  return nvrtc.Compile(source)
 }
 type owner struct {
  module driver.Module
  kernel, ambiguous, address, literal, ranged driver.Function
 }
 func makeOwner() *owner {
  s := &owner{}
  s.module, _ = load("/owner.cubin")
  func() {
   s.kernel, _ = s.module.Function("run")
   s.ambiguous, _ = s.module.Function("run")
   s.address, _ = s.module.Function("run")
   s.literal, _ = s.module.Function("run")
   s.ranged, _ = s.module.Function("run")
  }()
  return s
 }
 func (s *owner) clear() { s.module = 0; s.kernel = 0 }
 func mutate(s *owner, alt driver.Function) {
  s.ambiguous = alt
  _ = &s.address
  _ = owner{literal: alt}
  for _, s.ranged = range [1]driver.Function{alt} {}
 }
 func (s *owner) run() {
  _ = cuda.RawKernel(s.kernel).Launch()
  _ = cuda.RawKernel(s.ambiguous).Launch()
  _ = cuda.RawKernel(s.address).Launch()
  _ = cuda.RawKernel(s.literal).Launch()
  _ = cuda.RawKernel(s.ranged).Launch()
 }
 func test(k tagged, fallback driver.Module, dynamic string) {
  _ = cuda.RawKernel(k.F).Grid(1,1,1).Launch()
  a,_:=load("/one.cubin")
  b,_:=load("/two.cubin")
  fa,_:=a.Function("same")
  fb,_:=b.Function("same")
  _=fa.LaunchKernel(0,0,0,0,nil)
  _=fb.LaunchKernel(0,0,0,0,nil)
  u,_:=fallback.Function("same")
  _=u.LaunchKernel(0,0,0,0,nil)
  d,_:=a.Function(dynamic)
  _=d.LaunchKernel(0,0,0,0,nil)
  c,_:=build("kernel source")
  m,_:=c.Load(0)
  fn,_:=m.Function("source")
  run:=func(){_ = cuda.RawKernel(fn).Launch()}
  run()
  _=local{}.LaunchKernel(0,0,0,0,nil)
  const ptx = ".version 8.0"
  fixedModule,_:=driver.ModuleLoadData(append([]byte(ptx), 0))
  fixedFn,_:=fixedModule.Function("fixed")
  _=fixedFn.LaunchKernel(0,0,0,0,nil)
  data:=append([]byte(ptx), 0)
  data[0]=0
  mutableModule,_:=driver.ModuleLoadData(data)
  mutableFn,_:=mutableModule.Function("fixed")
  _=mutableFn.LaunchKernel(0,0,0,0,nil)
  z:=fa
  z=fb
  _=z.LaunchKernel(0,0,0,0,nil)
  p,_:=build(dynamic)
  pm,_:=p.Load(0)
  pf,_:=pm.Function("source")
  _ = cuda.RawKernel(pf).Launch()
  q,_:=overwrite("kernel source")
  qm,_:=q.Load(0)
  qf,_:=qm.Function("source")
  _ = cuda.RawKernel(qf).Launch()
 }
 `)
	sites := Scan(fs, []*ast.File{f}, info)
	want := []struct {
		form               Form
		symbol, path, kind string
		unresolved         bool
	}{
		{Launcher, "run", "/owner.cubin", "cubin", false},
		{Launcher, "", "", "", true},
		{Launcher, "run", "", "", true},
		{Launcher, "run", "", "", true},
		{Launcher, "run", "", "", true},
		{Launcher, "same", filepath.Join(dir, "fixture.cubin"), "cubin", false},
		{DriverKernel, "same", "/one.cubin", "cubin", false},
		{DriverKernel, "same", "/two.cubin", "cubin", false},
		{DriverKernel, "same", "", "", true},
		{DriverKernel, "", "", "", true},
		{Launcher, "source", "", "cuda", false},
		{DriverKernel, "fixed", "", "ptx", false},
		{DriverKernel, "fixed", "", "", true},
		{DriverKernel, "", "", "", true},
		{Launcher, "source", "", "", true},
		{Launcher, "source", "", "", true},
	}
	if len(sites) != len(want) {
		t.Fatalf("got %d sites, want %d: %+v", len(sites), len(want), sites)
	}
	for i, w := range want {
		s := sites[i]
		if s.Form != w.form || s.Target.Symbol != w.symbol || s.Target.Path != w.path || s.Target.Kind != w.kind || (s.Reason != "") != w.unresolved {
			t.Errorf("site %d = %+v, want %+v", i, s, w)
		}
	}
	if sites[10].Target.Source != "prefix kernel source" || sites[10].Target.Digest == "" {
		t.Errorf("source provenance = %+v", sites[10].Target)
	}
}
