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
	g.p("Bytes int `json:\"bytes\"`")
	g.p("SHA256 string `json:\"sha256\"`")
	g.p("}")
	g.p("")
	g.p("// %s records the compile options and embedded file digests of %s.", provType, t)
	g.p("type %s struct {", provType)
	g.p("Source string `json:\"source\"`")
	g.p("OutputKind string `json:\"output_kind\"`")
	g.p("Standard string `json:\"std,omitempty\"`")
	g.p("DefaultDevice bool `json:\"default_device,omitempty\"`")
	g.p("DeviceOnly bool `json:\"device_only,omitempty\"`")
	g.p("Defines []string `json:\"defines,omitempty\"`")
	g.p("NVRTCFlags []string `json:\"nvrtc_flags,omitempty\"`")
	g.p("Kernels []string `json:\"kernels,omitempty\"`")
	g.p("SynthesizedSHA256 string `json:\"synthesized_sha256,omitempty\"`")
	g.p("FilesSHA256 string `json:\"files_sha256\"`")
	g.p("Files []%s `json:\"files\"`", fileDigestType)
	g.p("ModuleSHA256 string `json:\"module_sha256\"`")
	g.p("}")
	g.p("")
	g.p("// ModuleHash returns the deterministic SHA-256 digest of %s's embedded sources,", t)
	g.p("// headers, defines, C++ standard, NVRTC flags, and bound kernel expressions.")
	g.p("func (m *%s) ModuleHash() string { return %s }", t, moduleHashConst)
	g.p("")
	g.p("// Provenance returns a copy of %s's compile options and embedded file digests.", t)
	g.p("func (m *%s) Provenance() %s {", t, provType)
	g.p("return %s{", provType)
	g.p("Source: %q,", prov.source)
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
	if len(prov.kernels) > 0 {
		g.p("Kernels: []string{%s},", quoteList(prov.kernels))
	}
	if prov.synthesizedSHA256 != "" {
		g.p("SynthesizedSHA256: %q,", prov.synthesizedSHA256)
	}
	g.p("FilesSHA256: %sSum,", t)
	g.p("Files: []%s{", fileDigestType)
	for _, f := range prov.files {
		g.p("{Path: %q, Bytes: %d, SHA256: %q},", f.path, f.bytes, f.sha256)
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
	g.p("fh := sha256.New()")
	g.p("for _, f := range p.Files {")
	g.p("b, err := %sFiles.ReadFile(f.Path)", t)
	g.p("if err != nil { t.Fatalf(\"read embedded %%s: %%v\", f.Path, err) }")
	g.p("if len(b) != f.Bytes { t.Fatalf(\"embedded %%s bytes = %%d, want %%d\", f.Path, len(b), f.Bytes) }")
	g.p("sum := fmt.Sprintf(\"%%x\", sha256.Sum256(b))")
	g.p("if sum != f.SHA256 { t.Fatalf(\"embedded %%s sha256 = %%s, want %%s\", f.Path, sum, f.SHA256) }")
	g.p(`fmt.Fprintf(fh, "%%s\x00%%d\x00", f.Path, len(b))`)
	g.p("fh.Write(b)")
	g.p("}")
	g.p("if got := fmt.Sprintf(\"%%x\", fh.Sum(nil)); got != p.FilesSHA256 {")
	g.p("t.Fatalf(\"recomputed FilesSHA256 = %%s, want %%s\", got, p.FilesSHA256)")
	g.p("}")
	g.p("mh := sha256.New()")
	g.p("writeStr := func(tag, v string) { fmt.Fprintf(mh, \"%%s\\x00%%d\\x00%%s\\x00\", tag, len(v), v) }")
	g.p("writeList := func(tag string, xs []string) {")
	g.p("fmt.Fprintf(mh, \"%%s\\x00%%d\\x00\", tag, len(xs))")
	g.p("for _, x := range xs { fmt.Fprintf(mh, \"%%d\\x00%%s\\x00\", len(x), x) }")
	g.p("}")
	g.p("writeStr(\"schema\", \"cudabind-module-v1\")")
	g.p("writeStr(\"source\", p.Source)")
	g.p("writeStr(\"output_kind\", p.OutputKind)")
	g.p("writeStr(\"std\", p.Standard)")
	g.p("if p.DefaultDevice { writeStr(\"default_device\", \"1\") } else { writeStr(\"default_device\", \"0\") }")
	g.p("if p.DeviceOnly { writeStr(\"device_only\", \"1\") }")
	g.p("writeList(\"defines\", p.Defines)")
	g.p("writeList(\"nvrtc_flags\", p.NVRTCFlags)")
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

func (g *gen) cubinAndSASSTests(cfg *config, m *module, outKind, compileName string) {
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
	if outKind == "auto" || outKind == "cubin" {
		g.p("return %s(dev, \"\", nvrtc.WithOutput(nvrtc.OutputCUBIN))", compileName)
	} else {
		g.p("if dev == nil { return nil, fmt.Errorf(\"nil device\") }")
		g.p("src, err := %sFiles.ReadFile(%q)", t, cfg.file)
		g.p("if err != nil { return nil, err }")
		g.p("var exprs []string")
		g.p("for _, k := range %sKernels { if k.cxx { exprs = append(exprs, k.name) } }", t)
		g.p("o := []nvrtc.Option{")
		g.p("nvrtc.WithName(%q),", cfg.file)
		if !cfg.deviceOnly {
			g.p("nvrtc.WithHeadersFS(%sFiles),", t)
		}
		g.p("nvrtc.WithNameExpressions(exprs...),")
		g.p("nvrtc.WithDeviceArch(dev),")
		g.p("nvrtc.WithOutput(nvrtc.OutputCUBIN),")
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
			g.p("return nvrtc.Compile(%s+%sSynthesized, o...)", srcExpr, t)
		} else {
			g.p("return nvrtc.Compile(%s, o...)", srcExpr)
		}
	}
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

	g.p("func %sDisassembleCubin(cubin []byte, symbols []string) (*cudasass.Disassembly, error) {", t)
	g.p("if len(cubin) == 0 { return nil, fmt.Errorf(\"empty cubin image\") }")
	g.p("out := new(cudasass.Disassembly)")
	g.p("if target, err := cudasass.ReadTarget(bytes.NewReader(cubin)); err == nil && target.SM != 0 {")
	g.p("out.Target = target.String()")
	g.p("}")
	g.p("for _, sym := range symbols {")
	g.p("d, err := cudasass.DecodeCUBINFunction(cubin, sym)")
	g.p("if err != nil {")
	g.p("nd, nerr := (cudasass.NvdisasmSource{}).DisassembleFunction(cubin, sym)")
	g.p("if nerr != nil { return nil, fmt.Errorf(\"decode %%s: %%v; %%v\", sym, err, nerr) }")
	g.p("d = nd")
	g.p("}")
	g.p("fn := d.Function(sym)")
	g.p("if fn == nil { return nil, fmt.Errorf(\"disassembly has no function %%s\", sym) }")
	g.p("out.Functions = append(out.Functions, fn)")
	g.p("}")
	g.p("return out, nil")
	g.p("}")
	g.p("")

	g.p("// %sCheckCubin runs cudavet cubin checks (ABI .nv.info parameter layout,", t)
	g.p("// target compatibility, hardware headroom, and SASS resources, asyncwait,")
	g.p("// shared-memory bounds, and barrier checks) on cubin.")
	g.p("func %sCheckCubin(cubin []byte, major, minor int, symbols []string) (retErr error) {", t)
	g.p("if len(cubin) == 0 { return fmt.Errorf(\"empty cubin image\") }")
	g.p("if len(symbols) != len(%sKernels) { return fmt.Errorf(\"got %%d symbols, want %%d\", len(symbols), len(%sKernels)) }", t, t)
	g.p("sm, err := elfinspect.Arch(bytes.NewReader(cubin))")
	g.p("if err != nil { return fmt.Errorf(\"cubin arch: %%w\", err) }")
	g.p("ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))")
	g.p("if err != nil { return fmt.Errorf(\"open cubin: %%w\", err) }")
	g.p("defer func() { retErr = errors.Join(retErr, ef.Close()) }()")
	g.p("target, _ := cudasass.ReadTarget(bytes.NewReader(cubin))")
	g.p("if major > 0 {")
	g.p("tgt := target")
	g.p("if tgt.SM == 0 && sm > 0 { tgt = cudasass.Target{SM: sm} }")
	g.p("if tgt.SM > 0 && !tgt.RunsOn(major, minor) {")
	g.p("return fmt.Errorf(\"cubin target %%s does not run on compute capability %%d.%%d\", tgt, major, minor)")
	g.p("}")
	g.p("}")
	g.p("ks, err := elfinspect.Kernels(ef)")
	g.p("if err != nil { return fmt.Errorf(\"decode cubin .nv.info: %%w\", err) }")
	g.p("byName := make(map[string]elfinspect.Kernel, len(ks))")
	g.p("for _, ek := range ks { byName[ek.Name] = ek }")
	g.p("im, err := cudasass.OpenCubin(cubin)")
	g.p("if err != nil { return fmt.Errorf(\"open sass cubin: %%w\", err) }")
	g.p("arch := target.String()")
	g.p("if target.SM == 0 && sm > 0 { arch = fmt.Sprintf(\"sm_%%d\", sm) }")
	g.p("devProps, propErr := cudasass.LookupDevice(arch)")
	g.p("if propErr != nil && target.SM > 0 { devProps, propErr = cudasass.LookupDevice(fmt.Sprintf(\"sm_%%d\", target.SM)) }")
	g.p("hasProps := propErr == nil")
	g.p("for i, sym := range symbols {")
	g.p("kName := %sKernels[i].name", t)
	g.p("ek, ok := byName[sym]")
	g.p("if !ok { return fmt.Errorf(\"kernel %%s (symbol %%q) not found in cubin\", kName, sym) }")
	g.p("wantSizes := %sKernelParamSizes[i]", t)
	g.p("if len(wantSizes) != len(ek.Params) {")
	g.p("return fmt.Errorf(\"kernel %%s: host passes %%d params, cubin .nv.info has %%d\", kName, len(wantSizes), len(ek.Params))")
	g.p("}")
	g.p("for j, want := range wantSizes {")
	g.p("if got := ek.Params[j].Size; got != want {")
	g.p("return fmt.Errorf(\"kernel %%s param #%%d: host size %%dB != cubin EIATTR_KPARAM_INFO size %%dB (offset %%#x)\", kName, ek.Params[j].Ordinal, want, got, ek.Params[j].Offset)")
	g.p("}")
	g.p("}")
	g.p("if hasProps {")
	g.p("static := int64(ek.SharedBytes)")
	g.p("if sm >= 80 && static > 1024 { static -= 1024 } else if sm >= 80 { static = 0 }")
	g.p("if limit := int64(devProps.MaxSharedMemoryOptin); limit > 0 && static > limit {")
	g.p("return fmt.Errorf(\"kernel %%s: static shared memory %%d exceeds %%s opt-in limit %%d\", kName, static, devProps.Architecture, limit)")
	g.p("}")
	g.p("threads := int64(ek.ReqNTID[0]) * int64(ek.ReqNTID[1]) * int64(ek.ReqNTID[2])")
	g.p("if threads > 0 && ek.Registers > 0 && devProps.MaxRegistersPerSM > 0 {")
	g.p("if need := int64(ek.Registers) * threads; need > int64(devProps.MaxRegistersPerSM) {")
	g.p("return fmt.Errorf(\"kernel %%s: %%d regs * %%d threads = %%d exceeds %%s SM register file %%d\", kName, ek.Registers, threads, need, devProps.Architecture, devProps.MaxRegistersPerSM)")
	g.p("}")
	g.p("}")
	g.p("}")
	g.p("var fn *cudasass.Function")
	g.p("if d, derr := cudasass.DecodeCUBINFunction(cubin, sym); derr == nil {")
	g.p("fn = d.Function(sym)")
	g.p("} else if nd, nerr := (cudasass.NvdisasmSource{}).DisassembleFunction(cubin, sym); nerr == nil {")
	g.p("fn = nd.Function(sym)")
	g.p("}")
	g.p("if fn == nil { continue }")
	g.p("if c, cerr := im.Contract(fn, sym); cerr == nil {")
	g.p("if c.Registers > 0 && c.MaxGPR >= c.Registers {")
	g.p("return fmt.Errorf(\"kernel %%s: SASS names R%%d with EIATTR_REGCOUNT=%%d\", kName, c.MaxGPR, c.Registers)")
	g.p("}")
	g.p("var mw *cudasass.MissingWaitError")
	g.p("if errors.As(c.Err, &mw) {")
	g.p("return fmt.Errorf(\"kernel %%s asyncwait: %%w\", kName, mw)")
	g.p("}")
	g.p("}")
	g.p("if hasProps {")
	g.p("minBytes := int64(ek.SharedBytes)")
	g.p("if sm >= 90 && minBytes == 0 { minBytes = 1024 }")
	g.p("maxBytes := minBytes")
	g.p("if sm < 90 { maxBytes += 1024 }")
	g.p("if %sKernelShared[i] && devProps.MaxSharedMemoryOptin > 0 {", t)
	g.p("maxBytes = ((maxBytes + 1023) / 1024 * 1024) + int64(devProps.MaxSharedMemoryOptin)")
	g.p("}")
	g.p("exact, bound := 0, 0")
	g.p("if ek.ReqNTID[0] > 0 { exact, bound = ek.ReqNTID[0], ek.ReqNTID[0] } else if ek.MaxNTID != ([3]int{}) { bound = ek.MaxNTID[0] * max(ek.MaxNTID[1], 1) * max(ek.MaxNTID[2], 1) }")
	g.p("if acc, serr := cudasass.CheckSharedBounds(fn, cudasass.SharedLimit{Bytes: minBytes, MaxBytes: maxBytes, BlockX: exact, MaxBlockX: bound}); serr == nil {")
	g.p("for _, a := range acc {")
	g.p("if a.Verdict == cudasass.SharedOutOfBounds {")
	g.p("return fmt.Errorf(\"kernel %%s smembounds at %%#x: %%s touches %%dB at shared offset %%#x past %%#x\", kName, a.Address, a.Opcode, a.Width, a.Offset, maxBytes)")
	g.p("}")
	g.p("}")
	g.p("}")
	g.p("}")
	g.p("if issues, berr := cudasass.CheckBarriers(fn, ek.ReqNTID, ek.MaxNTID[0]*ek.MaxNTID[1]*ek.MaxNTID[2]); berr == nil {")
	g.p("for _, is := range issues {")
	g.p("if is.Proved {")
	g.p("return fmt.Errorf(\"kernel %%s barrier at %%#x: %%s %%s\", kName, is.Address, is.Opcode, is.Reason)")
	g.p("}")
	g.p("}")
	g.p("}")
	g.p("}")
	g.p("return nil")
	g.p("}")
	g.p("")

	g.p("// %sCheckSASSDeterminism audits every bound kernel with cudasass.AuditDeterminism,", t)
	g.p("// failing on any active floating-point global atomic (unless explicitly allowlisted)")
	g.p("// or grid-size-tainted floating-point reduction.")
	g.p("func %sCheckSASSDeterminism(dis *cudasass.Disassembly, symbols []string) error {", t)
	g.p("if dis == nil || len(dis.Functions) == 0 { return fmt.Errorf(\"empty SASS disassembly\") }")
	g.p("if len(symbols) != len(%sKernels) { return fmt.Errorf(\"got %%d symbols, want %%d\", len(symbols), len(%sKernels)) }", t, t)
	g.p("for i, sym := range symbols {")
	g.p("kName := %sKernels[i].name", t)
	g.p("fn := dis.Function(sym)")
	g.p("if fn == nil { return fmt.Errorf(\"SASS disassembly missing kernel %%s (symbol %%q)\", kName, sym) }")
	g.p("rep := cudasass.AuditDeterminism(fn)")
	g.p("for _, f := range rep.Findings {")
	g.p("if f.Kind == \"fp-atomic\" && %sAllowFPAtomic[i] { continue }", t)
	g.p("return fmt.Errorf(\"kernel %%s (%%s): %%s\", kName, sym, f.String())")
	g.p("}")
	g.p("}")
	g.p("return nil")
	g.p("}")
	g.p("")

	g.p("// Test%sCubinVet compiles %s to a physical CUBIN under CUDABIND_NATIVE=1", T, cfg.file)
	g.p("// and verifies 0 error findings across cudavet cubin checks.")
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
	g.p("if err := %sCheckCubin(cubin, major, minor, symbols); err != nil { t.Fatal(err) }", t)
	g.p("cubinSum := fmt.Sprintf(\"%%x\", sha256.Sum256(cubin))")
	g.p("receipt, err := json.Marshal(struct { Kind, CubinSHA256, ModuleSHA256 string; Kernels []string; ErrorCount int }{\"cudavet-cubin\", cubinSum, (*%s)(nil).ModuleHash(), symbols, 0})", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("t.Logf(\"native-readback %%s\", receipt)")
	g.p("}")
	g.p("")

	g.p("// Test%sSASSDeterminism compiles %s to a physical CUBIN under CUDABIND_NATIVE=1", T, cfg.file)
	g.p("// and verifies 0 active floating-point atomics and 0 grid-tainted reductions in SASS.")
	g.p("func Test%sSASSDeterminism(t *testing.T) {", T)
	g.nativeGuard()
	g.p("dev := cudatest.Require(t)")
	g.p("t.Cleanup(func() { if err := dev.Close(); err != nil { t.Error(err) } })")
	g.p("cm, err := %sCompileCubin(dev)", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("cubin := cm.CUBIN()")
	g.p("symbols, err := %sResolveCubinSymbols(cm)", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("dis, err := %sDisassembleCubin(cubin, symbols)", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("if err := %sCheckSASSDeterminism(dis, symbols); err != nil { t.Fatal(err) }", t)
	g.p("allowlisted := 0")
	g.p("for _, sym := range symbols {")
	g.p("rep := cudasass.AuditDeterminism(dis.Function(sym))")
	g.p("for _, f := range rep.Findings { if f.Kind == \"fp-atomic\" { allowlisted++ } }")
	g.p("}")
	g.p("cubinSum := fmt.Sprintf(\"%%x\", sha256.Sum256(cubin))")
	g.p("receipt, err := json.Marshal(struct { Kind, CubinSHA256, ModuleSHA256 string; Kernels []string; ActiveFPAtomics, AllowlistedFPAtomics int }{\"sass-determinism\", cubinSum, (*%s)(nil).ModuleHash(), symbols, 0, allowlisted})", t)
	g.p("if err != nil { t.Fatal(err) }")
	g.p("t.Logf(\"native-readback %%s\", receipt)")
	g.p("}")
}
