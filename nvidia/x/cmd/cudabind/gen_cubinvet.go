package main

import (
	"fmt"
	"strings"
)

func (g *gen) provenance(cfg *config, prov provenanceData) {
	t := cfg.typeName
	fileDigestType := t + "FileDigest"
	provType := t + "Provenance"
	moduleHashConst := t + "ModuleSHA256"

	g.p("")
	g.p("// %s is the deterministic SHA-256 of %s's embedded sources, headers, and compile options.", moduleHashConst, t)
	g.p("const %s = %q", moduleHashConst, prov.moduleSHA256)
	g.p("")
	g.p("// %s records the byte count and SHA-256 of one embedded CUDA source or header.", fileDigestType)
	g.p("type %s struct {", fileDigestType)
	g.p("Path string `json:\"path\"`")
	g.p("Once bool `json:\"once,omitempty\"`")
	g.p("Bytes int `json:\"bytes\"`")
	g.p("SHA256 string `json:\"sha256\"`")
	g.p("}")
	g.p("")
	g.p("// %s records the compile options and embedded file digests of %s.", provType, t)
	g.p("type %s struct {", provType)
	g.p("Source string `json:\"source\"`")
	g.p("ParseArch string `json:\"parse_arch\"`")
	g.p("OutputKind string `json:\"output_kind\"`")
	g.p("Standard string `json:\"std,omitempty\"`")
	g.p("DefaultDevice bool `json:\"default_device,omitempty\"`")
	g.p("DeviceOnly bool `json:\"device_only,omitempty\"`")
	g.p("Defines []string `json:\"defines,omitempty\"`")
	g.p("NVRTCFlags []string `json:\"nvrtc_flags,omitempty\"`")
	g.p("Includes []string `json:\"includes,omitempty\"`")
	g.p("Globals []string `json:\"globals,omitempty\"`")
	g.p("Unions []string `json:\"unions,omitempty\"`")
	g.p("Nullable []string `json:\"nullable,omitempty\"`")
	g.p("ProjectionSHA256 string `json:\"projection_sha256,omitempty\"`")
	g.p("Kernels []string `json:\"kernels,omitempty\"`")
	g.p("SynthesizedSHA256 string `json:\"synthesized_sha256,omitempty\"`")
	g.p("FilesSHA256 string `json:\"files_sha256\"`")
	g.p("Files []%s `json:\"files\"`", fileDigestType)
	g.p("ModuleSHA256 string `json:\"module_sha256\"`")
	g.p("}")
	g.p("")
	g.p("// ModuleHash returns the deterministic SHA-256 digest of %s's embedded sources,", t)
	g.p("// projected inputs, binding selections, and generation-time compiler options.")
	g.p("func (m *%s) ModuleHash() string { return %s }", t, moduleHashConst)
	g.p("")
	g.p("// Provenance returns a copy of %s's compile options and embedded file digests.", t)
	g.p("func (m *%s) Provenance() %s {", t, provType)
	g.p("return %s{", provType)
	g.p("Source: %q,", prov.source)
	g.p("ParseArch: %q,", prov.parseArch)
	g.p("OutputKind: %q,", prov.outputKind)
	g.p("Standard: %q,", prov.std)
	g.p("DefaultDevice: %v,", prov.defaultDevice)
	if prov.deviceOnly {
		g.p("DeviceOnly: true,")
	}
	if len(prov.defines) > 0 {
		g.p("Defines: []string{%s},", quoteList(prov.defines))
	}
	if len(prov.nvrtcFlags) > 0 {
		g.p("NVRTCFlags: []string{%s},", quoteList(prov.nvrtcFlags))
	}
	if len(prov.includes) > 0 {
		g.p("Includes: []string{%s},", quoteList(prov.includes))
	}
	if len(prov.globals) > 0 {
		g.p("Globals: []string{%s},", quoteList(prov.globals))
	}
	if len(prov.unions) > 0 {
		g.p("Unions: []string{%s},", quoteList(prov.unions))
	}
	if len(prov.nullable) > 0 {
		g.p("Nullable: []string{%s},", quoteList(prov.nullable))
	}
	if prov.projectionSHA256 != "" {
		g.p("ProjectionSHA256: %q,", prov.projectionSHA256)
	}
	if len(prov.kernels) > 0 {
		g.p("Kernels: []string{%s},", quoteList(prov.kernels))
	}
	if prov.synthesizedSHA256 != "" {
		g.p("SynthesizedSHA256: %q,", prov.synthesizedSHA256)
	}
	g.p("FilesSHA256: %sSum,", t)
	g.p("Files: []%s{", fileDigestType)
	for _, f := range prov.files {
		g.p("{Path: %q, Bytes: %d, SHA256: %q, Once: %t},", f.path, f.bytes, f.sha256, f.once)
	}
	g.p("},")
	g.p("ModuleSHA256: %s,", moduleHashConst)
	g.p("}")
	g.p("}")
}

func (g *gen) provenanceTest(cfg *config) {
	t := cfg.typeName
	T := upperFirst(t)
	g.p("")
	g.p("// Test%sProvenance verifies embedded file digests and deterministic ModuleHash on the host.", T)
	g.p("func Test%sProvenance(t *testing.T) {", T)
	g.p("var m *%s", t)
	g.p("p := m.Provenance()")
	g.p("gotHash := m.ModuleHash()")
	g.p("if len(gotHash) != 64 || p.ModuleSHA256 != gotHash {")
	g.p("t.Fatalf(\"ModuleHash() = %%q, Provenance().ModuleSHA256 = %%q\", gotHash, p.ModuleSHA256)")
	g.p("}")
	g.p("if p.FilesSHA256 != %sSum {", t)
	g.p("t.Fatalf(\"Provenance().FilesSHA256 = %%q, want %%q\", p.FilesSHA256, %sSum)", t)
	g.p("}")
	if cfg.deviceOnly {
		g.p("projection := sha256.New()")
		g.p(`fmt.Fprintf(projection, "%%d\x00%%s", len(%sDeviceOnlyPreamble), %sDeviceOnlyPreamble)`, t, t)
		for _, h := range deviceStdHeaders() {
			g.p(`fmt.Fprintf(projection, "%%s\x00%%d\x00%%s", %q, %d, %q)`, h[0], len(h[1]), h[1])
		}
	}
	g.p("fh := sha256.New()")
	g.p("for _, f := range p.Files {")
	g.p("b, err := %sFiles.ReadFile(f.Path)", t)
	g.p("if err != nil { t.Fatalf(\"read embedded %%s: %%v\", f.Path, err) }")
	g.p("if len(b) != f.Bytes { t.Fatalf(\"embedded %%s bytes = %%d, want %%d\", f.Path, len(b), f.Bytes) }")
	g.p("sum := fmt.Sprintf(\"%%x\", sha256.Sum256(b))")
	g.p("if sum != f.SHA256 { t.Fatalf(\"embedded %%s sha256 = %%s, want %%s\", f.Path, sum, f.SHA256) }")
	g.p(`fmt.Fprintf(fh, "%%s\x00%%d\x00", f.Path, len(b))`)
	g.p("fh.Write(b)")
	if cfg.deviceOnly {
		g.p("src, err := %sDeviceOnly(f.Path, b)", t)
		g.p("if err != nil { t.Fatal(err) }")
		g.p(`fmt.Fprintf(projection, "%%s\x00%%t\x00%%d\x00%%s", f.Path, f.Once, len(src), src)`)
	}
	g.p("}")
	g.p("if got := fmt.Sprintf(\"%%x\", fh.Sum(nil)); got != p.FilesSHA256 {")
	g.p("t.Fatalf(\"recomputed FilesSHA256 = %%s, want %%s\", got, p.FilesSHA256)")
	g.p("}")
	if cfg.deviceOnly {
		g.p(`if got := fmt.Sprintf("%%x", projection.Sum(nil)); got != p.ProjectionSHA256 { t.Fatalf("recomputed projection = %%s, want %%s", got, p.ProjectionSHA256) }`)
	}
	g.p("mh := sha256.New()")
	g.p("writeStr := func(tag, v string) { fmt.Fprintf(mh, \"%%s\\x00%%d\\x00%%s\\x00\", tag, len(v), v) }")
	g.p("writeList := func(tag string, xs []string) {")
	g.p("fmt.Fprintf(mh, \"%%s\\x00%%d\\x00\", tag, len(xs))")
	g.p("for _, x := range xs { fmt.Fprintf(mh, \"%%d\\x00%%s\\x00\", len(x), x) }")
	g.p("}")
	g.p("writeStr(\"schema\", %q)", provenanceSchema)
	g.p("writeStr(\"source\", p.Source)")
	g.p(`writeStr("parse_arch", p.ParseArch)`)
	g.p("writeStr(\"output_kind\", p.OutputKind)")
	g.p("writeStr(\"std\", p.Standard)")
	g.p("if p.DefaultDevice { writeStr(\"default_device\", \"1\") } else { writeStr(\"default_device\", \"0\") }")
	g.p("if p.DeviceOnly { writeStr(\"device_only\", \"1\") }")
	g.p("writeList(\"defines\", p.Defines)")
	g.p("writeList(\"nvrtc_flags\", p.NVRTCFlags)")
	g.p(`writeList("includes", p.Includes)`)
	g.p(`writeList("globals", p.Globals)`)
	g.p(`writeList("unions", p.Unions)`)
	g.p(`writeList("nullable", p.Nullable)`)
	g.p(`writeStr("projection_sha256", p.ProjectionSHA256)`)
	g.p("writeList(\"kernels\", p.Kernels)")
	g.p("writeStr(\"synthesized_sha256\", p.SynthesizedSHA256)")
	g.p("writeStr(\"files_sha256\", p.FilesSHA256)")
	g.p("fmt.Fprintf(mh, \"files\\x00%%d\\x00\", len(p.Files))")
	g.p("for _, f := range p.Files { fmt.Fprintf(mh, \"%%d\\x00%%s\\x00%%d\\x00%%s\\x00\", len(f.Path), f.Path, f.Bytes, f.SHA256) }")
	g.p("if got := fmt.Sprintf(\"%%x\", mh.Sum(nil)); got != gotHash {")
	g.p("t.Fatalf(\"recomputed ModuleHash = %%s, want %%s\", got, gotHash)")
	g.p("}")
	g.p("if len(p.Files) > 0 {")
	g.p("orig := p.Files[0].Path")
	g.p("p.Files[0].Path = \"mutated\"")
	g.p("if again := m.Provenance(); again.Files[0].Path != orig {")
	g.p("t.Fatalf(\"Provenance() returned aliased Files slice\")")
	g.p("}")
	g.p("}")
	g.p("}")
}

func (g *gen) cubinAndSASSTests(cfg *config, m *module, compileName string) {
	if len(m.kernels) == 0 {
		return
	}
	for _, k := range m.kernels {
		if k.tile {
			return
		}
	}
	t := cfg.typeName
	T := upperFirst(t)

	g.p("")
	g.p("var %sKernelParamSizes = [%d][]int{", t, len(m.kernels))
	for _, k := range m.kernels {
		if len(k.params) == 0 {
			g.p("nil,")
			continue
		}
		var widths []string
		for _, p := range k.params {
			widths = append(widths, fmt.Sprintf("%d", p.width))
		}
		g.p("{%s},", strings.Join(widths, ", "))
	}
	g.p("}")
	g.p("var %sKernelShared = [%d]bool{", t, len(m.kernels))
	for _, k := range m.kernels {
		g.p("%v,", k.shared)
	}
	g.p("}")
	g.p("var %sAllowFPAtomic = [%d]bool{", t, len(m.kernels))
	for _, k := range m.kernels {
		g.p("%v,", k.allowFPAtomic)
	}
	g.p("}")
	g.p("")

	g.p("func %sCompileCubin(dev *cuda.Device) (*nvrtc.CompiledModule, error) {", t)
	g.p(`return %sForTarget("", nvrtc.WithDeviceArch(dev), nvrtc.WithOutput(nvrtc.OutputCUBIN))`, compileName)
	g.p("}")
	g.p("")

	g.p("func %sResolveCubinSymbols(cm *nvrtc.CompiledModule) ([]string, error) {", t)
	g.p("if cm == nil { return nil, fmt.Errorf(\"nil compiled module\") }")
	g.p("out := make([]string, len(%sKernels))", t)
	g.p("for i, k := range %sKernels {", t)
	g.p("name := k.name")
	g.p("if k.cxx {")
	g.p("var ok bool")
	g.p("name, ok = cm.LoweredName(k.name)")
	g.p("if !ok || name == \"\" { return nil, fmt.Errorf(\"missing lowered name for %%q\", k.name) }")
	g.p("}")
	g.p("out[i] = name")
	g.p("}")
	g.p("return out, nil")
	g.p("}")
	g.p("")

	g.p("func %sCheckCubin(cubin []byte, major, minor int, symbols []string) (map[string]cubincheck.Coverage, error) {", t)
	g.p("if len(symbols) != len(%sKernels) { return nil, fmt.Errorf(\"got %%d symbols, want %%d\", len(symbols), len(%sKernels)) }", t, t)
	g.p("bindings := make([]cubincheck.Binding, len(symbols))")
	g.p("for i, sym := range symbols {")
	g.p("bindings[i] = cubincheck.Binding{Symbol: sym, ParamSizes: %sKernelParamSizes[i], DynamicShared: %sKernelShared[i]}", t, t)
	g.p("}")
	g.p("return cubincheck.Check(cubin,major,minor,bindings)")
	g.p("}")
	g.p("")

	g.p("type %sSASSReport struct {", t)
	g.p("Checked, ActiveFPAtomics, AllowlistedFPAtomics int")
	g.p("Findings []string")
	g.p("}")
	g.p("")
	g.p("func %sCheckSASSDeterminism(symbols []string, decode func(string) (*cudasass.Function, error)) (r %sSASSReport) {", t, t)
	g.p("if len(symbols) != len(%sKernels) {", t)
	g.p("r.Findings = append(r.Findings, fmt.Sprintf(\"got %%d symbols, want %%d\", len(symbols), len(%sKernels)))", t)
	g.p("return r")
	g.p("}")
	g.p("for i, sym := range symbols {")
	g.p("name := %sKernels[i].name", t)
	g.p("fn, err := decode(sym)")
	g.p("if err != nil { r.Findings = append(r.Findings, fmt.Sprintf(\"kernel %%s (%%s): %%v\", name, sym, err)); continue }")
	g.p("if fn == nil || len(fn.Instructions) == 0 { r.Findings = append(r.Findings, fmt.Sprintf(\"kernel %%s (%%s): missing SASS\", name, sym)); continue }")
	g.p("r.Checked++")
	g.p("for _, f := range cudasass.AuditDeterminism(fn).Findings {")
	g.p("if f.Kind == \"fp-atomic\" {")
	g.p("if %sAllowFPAtomic[i] { r.AllowlistedFPAtomics++; continue }", t)
	g.p("r.ActiveFPAtomics++")
	g.p("}")
	g.p("r.Findings = append(r.Findings, fmt.Sprintf(\"kernel %%s (%%s): %%s\", name, sym, f.String()))")
	g.p("}")
	g.p("}")
	g.p("return r")
	g.p("}")
	g.p("")

	g.p("// Test%sCubinVet runs both audits on one compilation of %s.", T, cfg.file)
	g.p("// Separate NVRTC compilations can have different lowered names and bytes.")
	g.p("func Test%sCubinVet(t *testing.T) {", T)
	g.nativeGuard()
	g.p("dev := cudatest.Require(t)")
	g.p("t.Cleanup(func() { if err := dev.Close(); err != nil { t.Error(err) } })")
	g.p("major, minor, err := dev.ComputeCapability()")
	g.p("if err != nil { t.Fatal(err) }")
	g.p("cm, err := %sCompileCubin(dev)", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("cubin := cm.CUBIN()")
	g.p("symbols, err := %sResolveCubinSymbols(cm)", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("type image struct { CubinSHA256, ModuleSHA256, CompileKey string; Kernels []string }")
	g.p("id := image{fmt.Sprintf(\"%%x\", sha256.Sum256(cubin)), (*%s)(nil).ModuleHash(), cm.Key(), symbols}", t)
	g.p("t.Run(\"Cudavet\", func(t *testing.T) {")
	g.p("coverage, checkErr := %sCheckCubin(cubin, major, minor, symbols)", t)
	g.p("receipt, err := json.Marshal(struct { Kind string; image; Coverage map[string]cubincheck.Coverage; Passed bool }{\"cudavet-cubin\", id, coverage, checkErr == nil})")
	g.p("if err != nil { t.Fatal(err) }")
	g.p("t.Logf(\"native-readback %%s\", receipt)")
	g.p("if checkErr != nil { t.Fatal(checkErr) }")
	g.p("})")
	g.p("t.Run(\"SASSDeterminism\", func(t *testing.T) {")
	g.p("report := %sCheckSASSDeterminism(symbols, func(sym string) (*cudasass.Function, error) {", t)
	g.p("fn, _, err := cubincheck.Decode(cubin, sym)")
	g.p("return fn, err")
	g.p("})")
	g.p("receipt, err := json.Marshal(struct { Kind string; image; %sSASSReport; Passed bool }{\"sass-determinism\", id, report, len(report.Findings) == 0})", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("t.Logf(\"native-readback %%s\", receipt)")
	g.p("for _, finding := range report.Findings { t.Error(finding) }")
	g.p("})")
	g.p("}")
}
