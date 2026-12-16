package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// meaningfulBytes excludes record padding from the sentinel oracle. Padding
// is not a value and a compiler need not preserve it across a parameter copy.
func meaningfulBytes(typ string, width int64, records []*record) ([]int, error) {
	if strings.HasSuffix(typ, "]byte") {
		return nil, fmt.Errorf("sentinel ABI witness: opaque mapped type %s passed by value is unsupported", typ)
	}
	if n, elem, ok := witnessArray(typ); ok {
		if n <= 0 || width%n != 0 {
			return nil, fmt.Errorf("unsupported witness array %s", typ)
		}
		mask, err := meaningfulBytes(elem, width/n, records)
		if err != nil {
			return nil, err
		}
		var out []int
		for i := int64(0); i < n; i++ {
			for _, j := range mask {
				out = append(out, int(i*(width/n))+j)
			}
		}
		return out, nil
	}
	for _, r := range records {
		if r.goName != typ {
			continue
		}
		if r.opaque {
			return nil, fmt.Errorf("sentinel ABI witness: opaque by-value type %s is unsupported", typ)
		}
		var out []int
		for _, f := range r.fields {
			if f.cName == "" {
				continue
			}
			bytes, err := meaningfulBytes(f.typ, f.size, records)
			if err != nil {
				return nil, err
			}
			for _, j := range bytes {
				out = append(out, int(f.off)+j)
			}
		}
		return out, nil
	}
	if width <= 0 || width > 4096 {
		return nil, fmt.Errorf("sentinel ABI witness: type %s has unsupported width %d", typ, width)
	}
	out := make([]int, width)
	for i := range out {
		out[i] = i
	}
	return out, nil
}

func witnessArray(typ string) (int64, string, bool) {
	if !strings.HasPrefix(typ, "[") {
		return 0, "", false
	}
	n, elem, ok := strings.Cut(typ[1:], "]")
	if !ok {
		return 0, "", false
	}
	count, err := strconv.ParseInt(n, 10, 64)
	return count, elem, err == nil
}

func (g *gen) sentinelSpecial(expr, typ string, records []*record, moduleName string, depth int) {
	if typ == "driver.DevicePtr" {
		g.p("%s = %sSentinelPointer(t,dev)", expr, moduleName)
		return
	}
	if typ == "bool" {
		g.p("%s = true", expr)
		return
	}
	if _, elem, ok := witnessArray(typ); ok {
		var body gen
		index := fmt.Sprintf("i%d", depth)
		body.sentinelSpecial(expr+"["+index+"]", elem, records, moduleName, depth+1)
		if body.Len() != 0 {
			g.p("for %s := range %s {", index, expr)
			g.Write(body.Bytes())
			g.p("}")
		}
		return
	}
	for _, r := range records {
		if r.goName == typ {
			for _, f := range r.fields {
				if f.cName != "" {
					g.sentinelSpecial(expr+"."+f.goName, f.typ, records, moduleName, depth)
				}
			}
			return
		}
	}
}

// parameterHelpers emits the shared host side of the parameter witnesses.
// Each argument contributes a size word followed by one word per byte.
func (g *gen) parameterHelpers(name string) {
	g.p(`func %[1]sParameterBytes[T any](arg *T, fill byte) []byte {
	b := unsafe.Slice((*byte)(unsafe.Pointer(arg)), int(unsafe.Sizeof(*arg)))
	for i := range b { b[i] = fill }
	return b
}

func %[1]sParameterValues(args [][]byte, padding []int) []uint64 {
	var want []uint64
	for _, b := range args {
		want = append(want, uint64(len(b)))
		for _, v := range b { want = append(want, uint64(v)) }
	}
	for _, i := range padding { want[i] = 0 }
	return want
}

func %[1]sCheckParameters(name string, schema kernel.Schema, got, want []uint64, padding []int) error {
	base := 0
	for _, p := range schema.Params {
		if got[base] != want[base] {
			return fmt.Errorf("%%s argument %%s size = %%d; Go has %%d", name, p.Name, got[base], want[base])
		}
		for j := 0; j < p.ByteWidth; j++ {
			i := base+1+j
			if len(padding) > 0 && i == padding[0] {
				padding = padding[1:]
				continue
			}
			if got[i] != want[i] {
				return fmt.Errorf("%%s argument %%s byte %%d = %%d; Go has %%d", name, p.Name, j, got[i], want[i])
			}
		}
		base += 1+p.ByteWidth
	}
	return nil
}
`, name)
}

func (g *gen) parameterRunner(cfg *config, compileName string) {
	g.p("func %sParameterDevice(t *testing.T) *cuda.Device {", cfg.typeName)
	g.p("t.Helper()")
	g.nativeGuard()
	g.p("dev := cudatest.Require(t)")
	g.p("t.Cleanup(func() { if err := dev.Close(); err != nil { t.Error(err) } })")
	g.p("return dev }")
	g.p("func %sRunParameterTest(t *testing.T, dev *cuda.Device, name, symbol, parameterSource string, schema kernel.Schema, total int, args [][]byte, padding []int) {", cfg.typeName)
	g.p("t.Helper()")
	g.p("cm, err := %s(dev, %sLayoutSource()+parameterSource); if err != nil { t.Fatal(err) }", compileName, cfg.typeName)
	g.p("m, output, err := %sLoadWitnessModule(t, dev, cm); if err != nil { t.Fatal(err) }; defer func() { if err := m.Close(); err != nil { t.Error(err) } }()", cfg.typeName)
	g.p("if err := %sCheckLayout(%sReadLayout(t,dev,m)); err != nil {t.Fatal(err)}", cfg.typeName, cfg.typeName)
	g.p("kernel, err := m.mod.Function(symbol); if err != nil { t.Fatal(err) }")
	g.p("if observer := %sWitnessCompilationObserver; observer != nil { observer(t, dev, kernel.Raw(), %sLayoutSource()+parameterSource, nil, cm, output) }", cfg.typeName, cfg.typeName)
	g.p("out, err := cuda.Alloc[uint64](dev, total); defer func() { if err := out.Close(); err != nil { t.Error(err) } }(); if err != nil { t.Fatal(err) }")
	g.p("want := %sParameterValues(args, padding)", cfg.typeName)
	g.p("if err := out.CopyFromHost(make([]uint64, len(want))); err != nil { t.Fatal(err) }")
	g.p("pointer := out.Ptr(); stream := dev.DefaultStream()")
	g.p("params := []unsafe.Pointer{unsafe.Pointer(&pointer)}; for _, arg := range args { params = append(params, unsafe.Pointer(unsafe.SliceData(arg))) }")
	g.p("err = stream.WithHandle(func(h driver.Stream) error { return kernel.LaunchRaw([3]uint32{1,1,1}, [3]uint32{1,1,1}, 0, h, params) }); if err != nil { t.Fatal(err) }")
	g.p("if err := stream.Synchronize(t.Context()); err != nil { t.Fatal(err) }")
	g.p("got := make([]uint64, len(want)); if err := out.CopyToHost(got); err != nil { t.Fatal(err) }")
	g.p("receipt, err := json.Marshal(struct { Kind, Kernel string; Observed, Expected []uint64; Padding []int }{%q, name, got, want, padding}); if err != nil { t.Fatal(err) }; t.Logf(\"native-readback %%s\", receipt)", "parameter-abi")
	g.p("if err := %sCheckParameters(name, schema, got, want, padding); err != nil { t.Fatal(err) }", cfg.typeName)
	g.p("}")
}

func (g *gen) parameterWitness(cfg *config, m *module, compileName, newName string) error {
	helpers := false
	for ki, k := range m.kernels {
		if len(k.params) > 64 {
			return fmt.Errorf("kernel %s exceeds 64 witness parameters", k.name)
		}
		var declarations []string
		var padding []int
		total := 0
		for i, p := range k.params {
			if p.width <= 0 || p.width > 4096 {
				return fmt.Errorf("kernel %s: parameter %s has unsupported witness width %d", k.name, p.cName, p.width)
			}
			typ := p.typ
			if p.slice {
				typ = "driver.DevicePtr"
			}
			mask, err := meaningfulBytes(typ, p.width, m.records)
			if err != nil {
				return fmt.Errorf("kernel %s: parameter %s: %w", k.name, p.cName, err)
			}
			if len(mask) == 0 {
				return fmt.Errorf("kernel %s: parameter %s has no sentinel value bytes", k.name, p.cName)
			}
			// Each argument occupies one size word followed by one word
			// per byte. Record the indices the comparison skips.
			if len(mask) != int(p.width) {
				used := make([]bool, p.width)
				for _, j := range mask {
					used[j] = true
				}
				for j, ok := range used {
					if !ok {
						padding = append(padding, total+1+j)
					}
				}
			}
			declarations = append(declarations, fmt.Sprintf("%s arg%d", p.cType, i))
			total += 1 + int(p.width)
		}
		if total > 16384 {
			return fmt.Errorf("kernel %s exceeds bounded witness output", k.name)
		}
		if total == 0 {
			continue
		}
		if !helpers {
			g.parameterHelpers(cfg.typeName)
			g.parameterRunner(cfg, compileName)
			helpers = true
		}
		g.p("func %sParameterSchema%d() (kernel.Schema,error) { return kernel.NewSchema(", cfg.typeName, ki)
		for _, p := range k.params {
			g.p("kernel.Param{Name:%q,Type:%q,ByteWidth:%d,Alignment:%d,IsPointer:%v},", p.cName, p.cType, p.width, p.abiAlignment, p.slice)
		}
		g.p(") }")
		g.p("func Test%sParameterABI%d(t *testing.T) {", upperFirst(cfg.typeName), ki)
		g.p("dev := %sParameterDevice(t)", cfg.typeName)
		g.p("schema, err := %sParameterSchema%d(); if err != nil { t.Fatal(err) }", cfg.typeName, ki)
		g.p("const parameterSource = `")
		g.p("extern \"C\" __global__ void cudabind_parameter_%d(unsigned long long* out, %s) {", ki, strings.Join(declarations, ", "))
		base := 0
		for i, p := range k.params {
			g.p("out[%d] = sizeof(arg%d);", base, i)
			if p.width > 32 {
				g.p("#pragma unroll 1")
			}
			g.p("for (unsigned int j = 0; j < sizeof(arg%d) && j < %d; ++j) out[%d+j] = ((const unsigned char*)&arg%d)[j];", i, p.width, base+1, i)
			base += 1 + int(p.width)
		}
		g.p("}")
		g.p("`")
		g.p("padding := %#v", padding)
		var special gen
		for i, p := range k.params {
			typ := p.typ
			if p.slice {
				typ = "driver.DevicePtr"
			}
			g.p("var arg%d %s", i, typ)
			if typ == "bool" {
				special.p("arg%d = %v", i, i%2 == 0)
			} else {
				special.sentinelSpecial(fmt.Sprintf("arg%d", i), typ, m.records, cfg.typeName, 0)
			}
		}
		g.p("args := [][]byte{")
		for i := range k.params {
			g.p("%sParameterBytes(&arg%d, %d),", cfg.typeName, i, 33+i%16)
		}
		g.p("}")
		g.Write(special.Bytes())
		g.p("%sRunParameterTest(t, dev, %q, %q, parameterSource, schema, %d, args, padding)", cfg.typeName, k.name, fmt.Sprintf("cudabind_parameter_%d", ki), total)
		g.p("}")
	}
	return nil
}

// generateTileIRTest emits a compile-time size/offset/alignment static-assert
// test for pure TileIR (--tile-only) modules without appending SIMT __global__
// witness kernels, which conflict with --tile-only.
func generateTileIRTest(cfg *config, m *module, compileName string) ([]byte, error) {
	t := cfg.typeName
	T := upperFirst(t)
	var g gen
	g.header(cfg)

	for ki, k := range m.kernels {
		if len(k.params) > 64 {
			return nil, fmt.Errorf("kernel %s exceeds 64 witness parameters", k.name)
		}
		for _, p := range k.params {
			if p.width <= 0 || p.width > 4096 {
				return nil, fmt.Errorf("kernel %s: parameter %s has unsupported witness width %d", k.name, p.cName, p.width)
			}
		}
		if len(k.params) == 0 {
			continue
		}
		g.p("func %sParameterSchema%d() (kernel.Schema, error) { return kernel.NewSchema(", t, ki)
		for _, p := range k.params {
			g.p("kernel.Param{Name:%q, Type:%q, ByteWidth:%d, Alignment:%d, IsPointer:%v},", p.cName, p.cType, p.width, p.abiAlignment, p.slice)
		}
		g.p(") }")
	}

	g.p("// %sStaticAssertSource returns C++ static_assert checks compatible with --tile-only.", t)
	g.p("func %sStaticAssertSource() string { return `", t)
	for _, r := range m.records {
		hasNamed := false
		for _, f := range r.fields {
			if f.cName != "" {
				hasNamed = true
				g.p("static_assert(sizeof(((%s*)0)->%s) == %d, %q);", r.cName, f.cName, f.size, fmt.Sprintf("sizeof(%s.%s)", r.cName, f.cName))
			}
		}
		if hasNamed {
			g.p("static_assert(__is_trivially_constructible(%s) && __is_trivially_copyable(%s) && __is_standard_layout(%s), %q);", r.cName, r.cName, r.cName, "cudabind layout requires trivial default construction and standard layout")
		}
		g.p("static_assert(sizeof(%s) == %d, %q);", r.cName, r.size, "sizeof("+r.cName+")")
		g.p("static_assert(alignof(%s) == %d, %q);", r.cName, r.align, "alignof("+r.cName+")")
	}
	for _, mt := range m.mapped {
		g.p("static_assert(sizeof(%s) == %d, %q);", mt.cName, mt.typ.size, "sizeof("+mt.cName+")")
		g.p("static_assert(alignof(%s) == %d, %q);", mt.cName, mt.align, "alignof("+mt.cName+")")
	}
	for _, k := range m.kernels {
		for _, p := range k.params {
			g.p("static_assert(sizeof(%s) == %d, %q);", p.cType, p.width, fmt.Sprintf("sizeof(%s argument %s)", k.name, p.cName))
			g.p("static_assert(alignof(%s) == %d, %q);", p.cType, p.abiAlignment, fmt.Sprintf("alignof(%s argument %s)", k.name, p.cName))
		}
	}
	for _, c := range m.consts {
		if c.check && !c.float {
			if isUnsignedStaticAssertConst(c) {
				g.p("static_assert((unsigned long long)(%s) == %sULL, %q);", c.cName, c.value, c.cName)
			} else if c.value == "-9223372036854775808" {
				g.p("static_assert((long long)(%s) == (-9223372036854775807LL - 1), %q);", c.cName, c.cName)
			} else {
				g.p("static_assert((long long)(%s) == %sLL, %q);", c.cName, c.value, c.cName)
			}
		}
	}
	g.p("` }")
	g.p("")

	g.p("// Test%sLayout verifies compile-time Go sizes, field offsets, parameter schemas,", T)
	g.p("// and (under CUDABIND_NATIVE=1) NVRTC --tile-only static_assert compilation")
	g.p("// without appending SIMT device witness kernels.")
	g.p("func Test%sLayout(t *testing.T) {", T)
	for _, r := range m.records {
		g.p("if got := int64(unsafe.Sizeof(%s{})); got != %d { t.Fatalf(\"sizeof(%s) = %%d; want %d\", got) }", r.goName, r.size, r.cName, r.size)
		for _, f := range r.fields {
			if f.cName != "" {
				g.p("if got := int64(unsafe.Offsetof(%s{}.%s)); got != %d { t.Fatalf(\"offsetof(%s, %s) = %%d; want %d\", got) }", r.goName, f.goName, f.off, r.cName, f.cName, f.off)
				g.p("if got := int64(unsafe.Sizeof(%s{}.%s)); got != %d { t.Fatalf(\"sizeof(%s.%s) = %%d; want %d\", got) }", r.goName, f.goName, f.size, r.cName, f.cName, f.size)
			}
		}
		g.p("if _, err := kernel.NewSchema(kernel.Param{Name:%q, Type:%q, ByteWidth:%d, Alignment:%d}); err != nil { t.Fatal(err) }", r.cName, r.cName, r.size, r.align)
	}
	for _, mt := range m.mapped {
		g.p("if got := int64(unsafe.Sizeof(*new(%s))); got != %d { t.Fatalf(\"sizeof(%s) = %%d; want %d\", got) }", mt.typ.expr, mt.typ.size, mt.cName, mt.typ.size)
		g.p("if _, err := kernel.NewSchema(kernel.Param{Name:%q, Type:%q, ByteWidth:%d, Alignment:%d}); err != nil { t.Fatal(err) }", mt.cName, mt.cName, mt.typ.size, mt.align)
	}
	for ki, k := range m.kernels {
		if len(k.params) > 0 {
			g.p("if _, err := %sParameterSchema%d(); err != nil { t.Fatal(err) }", t, ki)
		}
		for _, p := range k.params {
			typ := p.typ
			if p.slice {
				typ = "driver.DevicePtr"
			}
			g.p("if got := int64(unsafe.Sizeof(*new(%s))); got != %d { t.Fatalf(\"sizeof(%s argument %s) = %%d; want %d\", got) }", typ, p.width, k.name, p.cName, p.width)
		}
	}
	g.p("if os.Getenv(\"CUDABIND_NATIVE\") != \"1\" { return }")
	g.p("lease, err := lock.Ensure(t.Context()); if err != nil { t.Fatal(err) }; t.Cleanup(func() { if err := lease.Close(); err != nil { t.Error(err) } })")
	g.p("dev := cudatest.Require(t)")
	g.p("t.Cleanup(func() { if err := dev.Close(); err != nil { t.Error(err) } })")
	g.p("cm, err := %s(dev, %sStaticAssertSource())", compileName, t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("if len(cm.TileIR()) == 0 { t.Fatal(\"empty TileIR artifact\") }")
	g.p("}")
	g.provenanceTest(cfg)
	return format(testName(cfg.output), g.Bytes())
}

func isUnsignedStaticAssertConst(c *constant) bool {
	if c.unsigned {
		return true
	}
	if v, err := strconv.ParseUint(c.value, 10, 64); err == nil && v > math.MaxInt64 {
		return true
	}
	return false
}
