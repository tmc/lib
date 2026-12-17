package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/cudaviewcmd"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	isasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

const viewUsage = "usage: cudaprof view [-http addr] [-html file] [-no-browser] [-stallmap file] [-limiter file] [-diff candidate.pprof] [kernel] [capture.pprof]"

func runViewCommand(rawArgs []string) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return err
	}
	if len(args) > 0 {
		switch args[0] {
		case "view", "web", "-web", "--web":
			args = args[1:]
		}
	}

	fs := flag.NewFlagSet("view", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	httpAddr := fs.String("http", "127.0.0.1:8088", "serve the view on this address")
	htmlOut := fs.String("html", "", "write a static page to this file instead of serving")
	fs.StringVar(htmlOut, "output", "", "alias for -html")
	noBrowser := fs.Bool("no-browser", false, "do not open a browser")
	fs.BoolVar(noBrowser, "no_browser", false, "alias for -no-browser, as the pprof web view spells it")
	diffPath := fs.String("diff", "", "compare the capture with this candidate")
	var baseProfile, targetProfile viewProfilePaths
	fs.StringVar(&targetProfile.stallmap, "stallmap", "", "PC stall map for the displayed capture or diff candidate")
	fs.StringVar(&targetProfile.limiter, "limiter", "", "limiter verdict for the displayed capture or diff candidate")
	fs.StringVar(&baseProfile.stallmap, "base-stallmap", "", "PC stall map for the diff baseline")
	fs.StringVar(&baseProfile.limiter, "base-limiter", "", "limiter verdict for the diff baseline")
	// Flags may follow the capture, as in "cudaprof view x.pprof -html=x.html".
	var posArgs []string
	for {
		if err := fs.Parse(args); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				fmt.Println(viewUsage)
				fs.SetOutput(os.Stdout)
				fs.PrintDefaults()
				return nil
			}
			return fmt.Errorf("%s: %w", viewUsage, err)
		}
		if fs.NArg() == 0 {
			break
		}
		posArgs = append(posArgs, fs.Arg(0))
		args = fs.Args()[1:]
	}

	if *diffPath == "" && baseProfile != (viewProfilePaths{}) {
		return errors.New("view: -base-stallmap and -base-limiter require -diff")
	}
	if *diffPath == "" && isArtifactViewArgs(posArgs) {
		if targetProfile == (viewProfilePaths{}) {
			return cudaviewcmd.RunArtifacts(posArgs, *httpAddr, *htmlOut, os.Stdout)
		}
		data, err := cudaview.ReadArtifacts(posArgs)
		if err != nil {
			return fmt.Errorf("view: %w", err)
		}
		if err := attachViewProfile(data, nil, targetProfile); err != nil {
			return fmt.Errorf("view: %w", err)
		}
		return servePipelineView(data, *httpAddr, *htmlOut, *noBrowser)
	}

	var kernel, capturePath string
	switch len(posArgs) {
	case 0:
		if _, err := os.Stat("capture.pprof"); err != nil {
			return errors.New(viewUsage)
		}
		capturePath = "capture.pprof"
	case 1:
		capturePath = posArgs[0]
	case 2:
		kernel, capturePath = posArgs[0], posArgs[1]
	default:
		return errors.New(viewUsage)
	}

	if *diffPath != "" {
		return runDiffWeb(DiffWebOptions{
			BaseFile:      capturePath,
			TargetFile:    *diffPath,
			KernelFilter:  kernel,
			HTTPAddr:      *httpAddr,
			HTMLOut:       *htmlOut,
			NoBrowser:     *noBrowser,
			Limits:        limits,
			Writer:        os.Stdout,
			BaseProfile:   baseProfile,
			TargetProfile: targetProfile,
		})
	}

	absPath, err := filepath.Abs(capturePath)
	if err != nil {
		return fmt.Errorf("view: resolve capture path: %w", err)
	}

	cap, err := readCapturePathLimits(absPath, limits)
	if err != nil {
		return fmt.Errorf("view: read capture: %w", err)
	}

	data, err := buildPipelineViewData(cap, filepath.Base(absPath), kernel)
	if err != nil {
		return fmt.Errorf("view: build pipeline data: %w", err)
	}

	if err := attachViewProfile(data, cap, targetProfile); err != nil {
		return fmt.Errorf("view: %w", err)
	}
	data.SampleEvidence.Add(data.CaptureFile, cap)
	return servePipelineView(data, *httpAddr, *htmlOut, *noBrowser)
}

func servePipelineView(data *cudaview.PipelineViewData, httpAddr, htmlOut string, noBrowser bool) error {
	// Static HTML export mode. The NVRTC panel needs the live server to
	// compile, so the exported page does not offer it.
	if htmlOut != "" {
		data.Recompile = nil
		var buf bytes.Buffer
		if err := cudaview.Render(&buf, data); err != nil {
			return fmt.Errorf("view: render HTML: %w", err)
		}
		if err := os.WriteFile(htmlOut, buf.Bytes(), 0644); err != nil {
			return fmt.Errorf("view: write HTML output: %w", err)
		}
		fmt.Printf("Wrote %d-tier pipeline report to %s (%d bytes)\n", len(data.Tiers), htmlOut, buf.Len())
		return nil
	}

	// Interactive HTTP Server mode
	handler := newPipelineServerHandler(data)
	listener, err := net.Listen("tcp", httpAddr)
	if err != nil {
		return fmt.Errorf("view: listen on %s: %w", httpAddr, err)
	}
	defer listener.Close()

	_, port, _ := net.SplitHostPort(listener.Addr().String())
	if port == "" {
		port = listener.Addr().String()
	}
	url := fmt.Sprintf("http://127.0.0.1:%s", port)
	fmt.Printf("Serving %d-tier GPU pipeline view at %s\n", len(data.Tiers), url)
	var tiers []string
	for _, tier := range data.Tiers {
		tiers = append(tiers, tier.Name)
	}
	fmt.Printf("Tiers: %s\n", strings.Join(tiers, " -> "))
	fmt.Printf("Press Ctrl+C to stop.\n")

	if !noBrowser {
		openBrowser(url)
	}

	server := &http.Server{
		Handler:      handler,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
	}
	return server.Serve(listener)
}

type viewProfilePaths struct {
	stallmap string
	limiter  string
}

func readViewProfile(paths viewProfilePaths) (*stallmap.Map, *limiter.Verdict, error) {
	var stalls *stallmap.Map
	var verdict *limiter.Verdict
	if paths.stallmap != "" {
		f, err := os.Open(paths.stallmap)
		if err != nil {
			return nil, nil, fmt.Errorf("stallmap %q: %w", paths.stallmap, err)
		}
		defer f.Close()
		stalls, err = cudaview.ReadStallmap(f)
		if err != nil {
			return nil, nil, fmt.Errorf("stallmap %q: %w", paths.stallmap, err)
		}
	}
	if paths.limiter != "" {
		f, err := os.Open(paths.limiter)
		if err != nil {
			return nil, nil, fmt.Errorf("limiter %q: %w", paths.limiter, err)
		}
		defer f.Close()
		verdict, err = cudaview.ReadLimiter(f)
		if err != nil {
			return nil, nil, fmt.Errorf("limiter %q: %w", paths.limiter, err)
		}
	}
	if stalls != nil && verdict != nil && stalls.Kernel != verdict.Kernel {
		return nil, nil, fmt.Errorf("stallmap kernel %q differs from limiter kernel %q", stalls.Kernel, verdict.Kernel)
	}
	return stalls, verdict, nil
}

func cubinDigest(cap *cudaprof.Capture, name, fallback string) string {
	if data := cap.Files[name]; len(data) > 0 {
		sum := sha256.Sum256(data)
		return hex.EncodeToString(sum[:])
	}
	return fallback
}

// verifyStallmapCubin checks a sidecar's image digest against the capture
// when it has enough information to identify the retained image. The result
// is false when the digest or relevant capture identity was unavailable.
func verifyStallmapCubin(cap *cudaprof.Capture, m *stallmap.Map) (bool, error) {
	if cap == nil || m == nil || m.CubinSHA256 == "" {
		return false, nil
	}
	if len(cap.Modules) == 0 {
		actual := cubinDigest(cap, cap.Code.CUBIN, "")
		if actual == "" {
			return false, nil
		}
		if !strings.EqualFold(actual, m.CubinSHA256) {
			return false, fmt.Errorf("stallmap CUBIN digest differs from capture CUBIN for %q", m.Kernel)
		}
		return true, nil
	}
	known, missing := false, false
	for _, mod := range cap.Modules {
		names := cubinFunctions(cap.Files[mod.Code.CUBIN])
		if len(names) != 0 && !slices.Contains(names, m.Kernel) {
			continue
		}
		actual := cubinDigest(cap, mod.Code.CUBIN, mod.ImageSHA256)
		if strings.EqualFold(actual, m.CubinSHA256) {
			return true, nil
		}
		if actual == "" {
			missing = true
		} else {
			known = true
		}
	}
	if known && !missing {
		return false, fmt.Errorf("stallmap CUBIN digest differs from capture modules for %q", m.Kernel)
	}
	return false, nil
}

func attachViewProfile(data *cudaview.PipelineViewData, cap *cudaprof.Capture, paths viewProfilePaths) error {
	stalls, verdict, err := readViewProfile(paths)
	if err != nil {
		return err
	}
	if stalls == nil && verdict == nil {
		return nil
	}
	kernel := ""
	if verdict != nil {
		kernel = verdict.Kernel
	}
	if stalls != nil {
		kernel = stalls.Kernel
	}
	root := data
	var moduleIndex int
	if len(root.Modules) > 0 {
		var matching, unverified []int
		for i, mod := range root.Modules {
			if !slices.Contains(mod.Data.Kernels, kernel) {
				continue
			}
			cm := cap.Modules[i]
			if stalls != nil && stalls.CubinSHA256 != "" {
				if actual := cubinDigest(cap, cm.Code.CUBIN, cm.ImageSHA256); actual != "" {
					if strings.EqualFold(actual, stalls.CubinSHA256) {
						matching = append(matching, i)
					}
					continue
				}
			}
			unverified = append(unverified, i)
		}
		if len(matching) == 0 {
			matching = unverified
		}
		switch len(matching) {
		case 0:
			return fmt.Errorf("profile kernel %q matches no capture module with the specified CUBIN", kernel)
		case 1:
			moduleIndex = matching[0]
			data = root.Modules[moduleIndex].Data
		default:
			return fmt.Errorf("profile kernel %q is ambiguous across capture modules", kernel)
		}
	} else if _, err := verifyStallmapCubin(cap, stalls); err != nil {
		return err
	}
	if len(data.Kernels) > 0 && !slices.Contains(data.Kernels, kernel) {
		return fmt.Errorf("profile kernel %q is absent from the listing", kernel)
	}
	if stalls != nil {
		if err := cudaview.BindStallmap(data.Tiers, stalls); err != nil {
			return fmt.Errorf("bind stallmap %q: %w", paths.stallmap, err)
		}
		// The selected Go rows are copies, unlike contiguous machine tiers.
		for i, tier := range data.KernelTiers[kernel] {
			if tier.Language == "go" {
				for j, l := range tier.Lines {
					tier.Lines[j] = data.Tiers[i].Lines[l.Num-1]
				}
			}
		}
	}
	data.Limiter = verdict
	if data.ActiveKernel == "" || data.ActiveKernel == kernel {
		data.ActiveKernel = kernel
		if data != root {
			// The first module is rendered at page load. Move the profiled
			// module there and keep the remaining modules in their order.
			modules := root.Modules
			first := *root
			first.Modules = nil
			modules[0].Data = &first
			selected := modules[moduleIndex]
			copy(modules[1:moduleIndex+1], modules[:moduleIndex])
			selected.Data = root
			modules[0] = selected
			*root = *data
			root.Modules = modules
			root.Recompile = first.Recompile
		}
	}
	return nil
}

func buildSinglePipelineViewData(cap *cudaprof.Capture, capName, activeKernel string) (*cudaview.PipelineViewData, error) {
	data := &cudaview.PipelineViewData{
		Title:        "5-Tier GPU Compilation Pipeline: Go -> CUDA C++ -> Tile IR -> PTX -> SASS",
		CaptureFile:  capName,
		KernelTiers:  make(map[string][]cudaview.PipelineTier),
		ActiveKernel: activeKernel,
	}

	// 1. Extract metadata (device, arch, compile options)
	var nvrtcOptions map[string][]string
	if len(cap.Metadata) > 0 {
		var meta struct {
			Device string `json:"device"`
			Arch   string `json:"architecture"`
			// NVRTCOptions records the options each module was compiled
			// with, keyed by module ID or name. A program compiles its
			// modules separately and need not pass NVRTC the same options
			// for each, so there is no single list to record.
			NVRTCOptions map[string][]string `json:"nvrtc_options"`
		}
		if json.Unmarshal(cap.Metadata, &meta) == nil {
			data.Device = meta.Device
			data.Architecture = meta.Arch
			nvrtcOptions = meta.NVRTCOptions
		}
	}

	// 2. Discover full tier contents
	// Tier 1: CUDA C++ Source
	cuFileName := cap.Code.Source
	if cuFileName == "" || strings.HasSuffix(cuFileName, ".go") {
		cuFileName = "kernels.cu"
	}
	cuContent := string(cap.Files[cuFileName])

	// Tier 2: Tile IR
	tileFileName := cap.Code.TileIR
	if tileFileName == "" {
		tileFileName = "kernels.tileir"
	}
	rawMLIR, cleanMLIR := cudaview.MLIRFiles(cap.Files, tileFileName)
	tileContent := ""
	if tileBytes, ok := cap.Files[tileFileName]; ok && tileFileName != rawMLIR {
		if tileir.IsTileIRBytecode(tileBytes) {
			if bm, err := tileir.DecodeBytecodeBytes(tileBytes); err == nil && bm != nil {
				tileContent = bm.ToModule().String()
			} else {
				tileContent = string(tileBytes)
			}
		} else {
			tileContent = string(tileBytes)
		}
	}

	// Tier 3: PTX
	ptxFileName := cap.Code.PTX
	if ptxFileName == "" {
		ptxFileName = "kernels.ptx"
	}
	ptxContent := string(cap.Files[ptxFileName])

	// Tier 4: SASS
	sassFileName := cap.Code.SASS
	if sassFileName == "" && len(cap.Modules) == 0 {
		sassFileName = "kernels.sass"
	}
	sassContent := string(cap.Files[sassFileName])
	var table *cudaprof.InstructionTable
	if sassContent == "" && len(cap.Modules) == 1 {
		var err error
		table, err = cudaprof.ModuleInstructions(cap, cap.Modules[0])
		if err != nil {
			return nil, err
		}
	}

	data.Recompile = recompileSources(cap, data.Architecture, nvrtcOptions)

	// Remarks & CFG if present
	var remarksList []tileir.Remark
	if rmkBytes, ok := cap.Files["tileiras-remarks.yaml"]; ok {
		data.Remarks = string(rmkBytes)
		if rList, err := tileir.ParseRemarksYAML(rmkBytes); err == nil {
			remarksList = rList
			data.RemarksCount = len(remarksList)
		}
	}
	if dotBytes, ok := cap.Files[cap.Code.CFG]; ok && len(dotBytes) > 0 {
		data.CFGDot = string(dotBytes)
	} else if dotBytes, ok := cap.Files["kernels.cfg.dot"]; ok {
		data.CFGDot = string(dotBytes)
	}

	// Analyze Tile IR module for verification & audit
	if tileContent != "" {
		if mod, err := tileir.ParseString(tileContent); err == nil && mod != nil {
			if len(remarksList) > 0 {
				mod.AttachRemarks(remarksList)
			}
			summary := mod.Summary()
			data.TileIROpcodes = summary.Counts
			hazards, shapeErrs := mod.Verify()
			status := "Verified"
			if len(hazards) > 0 || len(shapeErrs) > 0 {
				status = fmt.Sprintf("%d hazard(s)", len(hazards)+len(shapeErrs))
			}
			data.TileIRAudit = fmt.Sprintf("Tile IR: %s (%d ops • %d TMA, %d MMA)",
				status, summary.Total,
				summary.CategoryCount(tileir.CatTileMemory),
				summary.CategoryCount(tileir.CatComputeMMA),
			)
		}
	}

	// 3. Discover kernels across PTX, SASS, CUDA C++, and Tile IR
	kernelNames := discoverKernelNames(ptxContent, sassContent, cuContent, tileContent)
	if table != nil {
		for _, fn := range table.Functions {
			if !slices.Contains(kernelNames, fn.Name) {
				kernelNames = append(kernelNames, fn.Name)
			}
		}
	}
	data.Kernels = kernelNames
	hierarchy, diags := captureHierarchies(cap, data.Architecture, sassContent, kernelNames)
	data.Hierarchy = hierarchy
	data.Diagnostics = append(data.Diagnostics, diags...)

	// 4. Extract stall metrics from PC sampling data in profile (gpu.pprof)
	stallMap, fusion := extractModuleSamples(cap, kernelNames, table)
	if fusion != nil {
		data.Diagnostics = append(data.Diagnostics, sourceFusionCaveat(fusion))
	}

	// 5. Extract live register pressure if available
	var pressureMap map[string]map[uint64]isasass.RegisterPressure
	if disasmWithPressure, err := capturefiles.Pressure(cap); err == nil && disasmWithPressure != nil {
		pressureMap = extractPressureMap(disasmWithPressure)
	}

	// Build the machine listing before selecting the Go source: a
	// capture may contain a host launcher as well as the kernel.
	sassTier := buildTier("SASS", sassFileName, "sass", sassContent, stallMap, activeKernel, nil, kernelNames, pressureMap)
	if table != nil {
		sassTier = instructionListing(cap.Modules[0], table)
		for i := range sassTier.Lines {
			l := &sassTier.Lines[i]
			if pc, err := strconv.ParseUint(l.Offset, 16, 64); err == nil {
				info, total := stallMap.lookup(l.Kernel, pc)
				setLineStalls(l, info, total)
			}
		}
	}
	if fusion == nil && stallMap != nil {
		stallMap.bindSource(sassTier)
	}
	goFileName, diag := goSource(cap, sassTier)
	if diag != "" {
		data.Diagnostics = append(data.Diagnostics, diag)
	}
	goContent := string(cap.Files[goFileName])
	data.Tiers = []cudaview.PipelineTier{
		buildTier("Go", goFileName, "go", goContent, nil, "", nil, kernelNames, nil),
		buildTier("CUDA C++", cuFileName, "cuda", cuContent, nil, "", nil, kernelNames, nil),
		buildTier("Tile IR", tileFileName, "mlir", tileContent, nil, "", remarksList, kernelNames, nil),
		buildTier("PTX", ptxFileName, "ptx", ptxContent, nil, "", nil, kernelNames, nil),
		sassTier,
	}
	if rawMLIR != "" {
		raw, clean := cudaview.MLIRListings(rawMLIR, string(cap.Files[rawMLIR]), cleanMLIR, string(cap.Files[cleanMLIR]))
		tiers := append([]cudaview.PipelineTier(nil), data.Tiers[:2]...)
		if tileContent != "" {
			tiers = append(tiers, data.Tiers[2])
		}
		tiers = append(tiers, raw, clean)
		data.Tiers = append(tiers, data.Tiers[3:]...)
		data.Tiers = slices.DeleteFunc(data.Tiers, func(t cudaview.PipelineTier) bool { return len(t.Lines) == 0 })
	}
	if fusion != nil {
		// The disassembly's line table is the binding that was refused, so
		// the listing must not show it, as the diagnostic says it does not.
		for _, tier := range data.Tiers {
			if tier.Language != "sass" {
				continue
			}
			for i := range tier.Lines {
				line := &tier.Lines[i]
				line.SourceFile, line.SourceLine, line.PTXLine, line.Locations = "", 0, 0, nil
			}
		}
	}
	cudaview.BindTraceLinks(data.Tiers)
	if rawMLIR == "" && goContent == "" && cuContent == "" && tileContent == "" && ptxContent == "" && len(sassTier.Lines) == 0 {
		data.Diagnostics = append(data.Diagnostics, "this module holds no source, Tile IR, PTX or SASS listing. See Sample evidence for retained frames and instruction tables.")
	}

	// Kernel listings select existing annotated lines; source and annotations
	// are built once per module. A kernel a machine tier does not define gets
	// an empty listing there, not the whole module: showing every other
	// kernel's code under its name would say it was compiled to all of it.
	for _, kName := range kernelNames {
		tiers := make([]cudaview.PipelineTier, len(data.Tiers))
		for i, full := range data.Tiers {
			tiers[i] = full
			if full.Language == "go" {
				tiers[i].Lines = kernelGoLines(full, sassTier, kName, stallMap)
				continue
			}
			start, end, ok := kernelSpan(full.Lines, kName, full.Language)
			switch {
			case ok:
				tiers[i].Lines = full.Lines[start:end]
			case full.Language != "cuda" && full.Language != "mlir-raw" && full.Language != "mlir-clean":
				tiers[i].Lines = nil
			}
		}
		data.KernelTiers[kName] = tiers
	}

	return data, nil
}

type sassStallMap struct {
	hasStalls    bool
	source       map[pcResolveKey]sampledSource
	byKernelPC   map[string]map[uint64]*pcStallInfo
	kernelTotals map[string]int64
	totalStalls  int64
}

type pcStallInfo struct {
	totalStalls int64
	breakdown   map[string]int64
}

// extractSASSStallMap returns the per-PC stall map and the source-fusion
// failure the capture's code was loaded through, if any. The failure travels
// with the map because the tiers this view renders beside it -- CUDA C++, Tile
// IR, PTX -- are the ones it invalidates, and an unannotated view of them is
// indistinguishable from a compilation that carried no line information.
func extractSASSStallMap(cap *cudaprof.Capture, knownKernels []string) (*sassStallMap, *cudaprof.SourceFusionError) {
	return extractModuleSamples(cap, knownKernels, nil)
}

func extractModuleSamples(cap *cudaprof.Capture, knownKernels []string, table *cudaprof.InstructionTable) (*sassStallMap, *cudaprof.SourceFusionError) {
	if cap == nil {
		return nil, nil
	}
	// Loaded before the early returns below, so a capture with no samples still
	// reports the failure: an empty stall map is not a reason to stop saying
	// that the source binding was refused.
	code, fusion, _ := capturefiles.LoadCode(cap)
	prof := cap.Profile
	if prof == nil && cap.Files != nil && len(cap.Files["gpu.pprof"]) > 0 {
		if p, err := profile.ParseData(cap.Files["gpu.pprof"]); err == nil {
			prof = p
		}
	}
	if prof == nil || len(prof.Sample) == 0 {
		return nil, fusion
	}

	var stallIndices []int
	for i, st := range prof.SampleType {
		if strings.HasPrefix(st.Type, "stall_") {
			stallIndices = append(stallIndices, i)
		}
	}

	var disasm *isasass.Disassembly
	if table != nil {
		disasm = table.Disassembly()
	} else if sassBytes, ok := cap.Files[cap.Code.SASS]; ok && len(sassBytes) > 0 {
		disasm, _ = isasass.Parse(bytes.NewReader(sassBytes))
	} else if sassBytes, ok := cap.Files["kernels.sass"]; len(cap.Modules) == 0 && ok && len(sassBytes) > 0 {
		disasm, _ = isasass.Parse(bytes.NewReader(sassBytes))
	}

	observed := &moduleCode{dis: disasm}
	m := &sassStallMap{
		source:       make(map[pcResolveKey]sampledSource),
		byKernelPC:   make(map[string]map[uint64]*pcStallInfo),
		kernelTotals: make(map[string]int64),
	}

	for _, s := range prof.Sample {
		if len(s.Location) == 0 {
			continue
		}
		loc := s.Location[0]
		kName, pc := capturefiles.LocationPC(loc, s, code, disasm)
		if kName == "" {
			if disasm != nil && len(disasm.Functions) == 1 {
				kName = disasm.Functions[0].Name
			} else if len(knownKernels) == 1 {
				kName = knownKernels[0]
			}
		}

		f := deviceFrames(s)
		offset, present, bound := sampleOffset(s)
		if present {
			pc = offset
		} else {
			// Zero is also the address on an unresolved SASS frame.
			bound = !f.sass || loc.Address != 0 || f.sassLine > 0 && disasm != nil
		}
		if bound && disasm != nil && (present || f.sass) {
			_, bound = observed.sampleSite(f, pc)
		}
		if bound && f.sass && (f.ptxLine > 0 || f.tile.File != "") {
			src := sampledSource{ptx: f.ptxLine}
			if f.tile.File != "" {
				src.tile = fmt.Sprintf("Tile IR %s:%d", f.tile.File, f.tile.Line)
				if text := s.Label[tileSourceLabel]; len(text) == 1 {
					src.tile += "\n" + text[0]
				}
			}
			key := pcResolveKey{kName, pc}
			if prev, ok := m.source[key]; ok && prev != src {
				src = sampledSource{}
			}
			m.source[key] = src
		}

		sampleStalls := make(map[string]int64)
		var sampleTotal int64

		if len(stallIndices) > 0 {
			for _, idx := range stallIndices {
				if idx >= len(s.Value) {
					continue
				}
				val := s.Value[idx]
				if val > 0 {
					metricName := prof.SampleType[idx].Type
					sampleStalls[metricName] += val
					sampleTotal += val
				}
			}
		}

		if sampleTotal == 0 && s.Label != nil {
			var reason string
			if len(s.Label["sass.stall"]) > 0 {
				reason = s.Label["sass.stall"][0]
			} else if len(s.Label["stall"]) > 0 {
				reason = s.Label["stall"][0]
			}
			if reason != "" {
				if !strings.HasPrefix(reason, "stall_") {
					reason = "stall_" + reason
				}
				// A reason label does not turn duration or activity into samples.
				idx := findSampleIndex(prof)
				if idx < 0 || idx >= len(s.Value) {
					continue
				}
				val := s.Value[idx]
				if val > 0 {
					sampleStalls[reason] += val
					sampleTotal += val
				}
			}
		}

		if sampleTotal == 0 {
			continue
		}

		m.hasStalls = true
		m.totalStalls += sampleTotal
		m.kernelTotals[kName] += sampleTotal
		if !bound {
			continue
		}

		if m.byKernelPC[kName] == nil {
			m.byKernelPC[kName] = make(map[uint64]*pcStallInfo)
		}
		info := m.byKernelPC[kName][pc]
		if info == nil {
			info = &pcStallInfo{breakdown: make(map[string]int64)}
			m.byKernelPC[kName][pc] = info
		}
		info.totalStalls += sampleTotal
		for r, v := range sampleStalls {
			info.breakdown[r] += v
		}
	}

	return m, fusion
}

func (m *sassStallMap) lookup(kernel string, pc uint64) (*pcStallInfo, int64) {
	if m == nil || !m.hasStalls || kernel == "" {
		return nil, 0
	}
	return m.byKernelPC[kernel][pc], m.kernelTotals[kernel]
}

func formatStallTooltip(pct float64, breakdown map[string]float64, totalCount int64) string {
	type kv struct {
		reason string
		pct    float64
	}
	var list []kv
	for k, v := range breakdown {
		list = append(list, kv{reason: k, pct: v})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].pct != list[j].pct {
			return list[i].pct > list[j].pct
		}
		return list[i].reason < list[j].reason
	})

	var parts []string
	for _, item := range list {
		parts = append(parts, fmt.Sprintf("%s: %.1f%%", item.reason, item.pct))
	}
	if len(parts) > 0 {
		return fmt.Sprintf("Stall: %.1f%% (%s)", pct, strings.Join(parts, ", "))
	}
	return fmt.Sprintf("Stall: %.1f%%", pct)
}

func extractTileIROpcode(line string) string {
	trimmed := strings.TrimSpace(line)
	if strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, "#") {
		return ""
	}
	if idx := strings.Index(trimmed, "cuda_tile."); idx >= 0 {
		rest := trimmed[idx+len("cuda_tile."):]
		end := len(rest)
		for i, r := range rest {
			if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_') {
				end = i
				break
			}
		}
		if end > 0 {
			return "cuda_tile." + rest[:end]
		}
	}
	return ""
}

func extractPressureMap(disasm *isasass.Disassembly) map[string]map[uint64]isasass.RegisterPressure {
	if disasm == nil {
		return nil
	}
	res := make(map[string]map[uint64]isasass.RegisterPressure)
	for _, fn := range disasm.Functions {
		res[fn.Name] = make(map[uint64]isasass.RegisterPressure)
		for _, inst := range fn.Instructions {
			if inst.LiveGPR > 0 || inst.LivePred > 0 || inst.LiveUGPR > 0 || inst.LiveUPred > 0 {
				res[fn.Name][inst.Address] = isasass.RegisterPressure{
					GPR:   inst.LiveGPR,
					Pred:  inst.LivePred,
					UGPR:  inst.LiveUGPR,
					UPred: inst.LiveUPred,
				}
			}
		}
	}
	return res
}

func buildTier(name, fileName, lang, content string, stallMap *sassStallMap, activeKernel string, remarks []tileir.Remark, knownKernels []string, pressureMap map[string]map[uint64]isasass.RegisterPressure) cudaview.PipelineTier {
	if content == "" {
		// A tier the capture does not carry is listed as absent, not as
		// one empty line of a file that does not exist.
		return cudaview.PipelineTier{Name: name, Language: lang}
	}
	rawLines := strings.Split(content, "\n")
	lines := make([]cudaview.PipelineLine, len(rawLines))

	currentKernel := activeKernel
	currentSourceLine := 0

	for i, text := range rawLines {
		line := cudaview.PipelineLine{
			Num:  i + 1,
			Text: text,
		}

		trimmed := strings.TrimSpace(text)

		switch lang {
		case "go":
			// Detect kernel launch calls in Go
			for _, k := range knownKernels {
				if k == "" {
					continue
				}
				if strings.Contains(trimmed, `"`+k+`"`) ||
					strings.Contains(trimmed, k+`(`) ||
					strings.Contains(strings.ToLower(trimmed), "launch"+strings.ToLower(k)) {
					line.LaunchKernel = k
					line.SemanticTag = "entry"
					break
				}
			}
			if strings.Contains(trimmed, "trace.WithRegion") || strings.Contains(trimmed, "trace.NewTask") || strings.Contains(trimmed, "cudaprof.Labels") {
				line.Category = "Trace"
			}

		case "cuda":
			line.SourceLine = line.Num
			if strings.Contains(trimmed, "__global__ void") {
				line.Category = "Global Kernel"
				line.SemanticTag = "entry"
				for _, k := range knownKernels {
					if strings.Contains(trimmed, k) {
						currentKernel = k
						break
					}
				}
			} else if strings.Contains(trimmed, "__device__") {
				line.Category = "Device Helper"
			} else if strings.Contains(trimmed, "extern __shared__") || strings.Contains(trimmed, "__shared__") {
				line.Category = "Shared Memory"
				line.SemanticTag = "memory"
			} else if strings.Contains(trimmed, "__launch_bounds__") {
				line.Category = "Launch Bounds"
			}

			if strings.Contains(trimmed, "__dp4a") {
				line.SemanticTag = "simd"
				line.HoverDoc = "SIMD: 4-way 8-bit dot product with 32-bit accumulator (__dp4a)"
			} else if strings.Contains(trimmed, "__shfl_down_sync") {
				line.SemanticTag = "barrier"
				line.HoverDoc = "Warp Shuffle: Downward intra-warp exchange (__shfl_down_sync)"
			} else if strings.Contains(trimmed, "__syncthreads") {
				line.SemanticTag = "barrier"
				line.HoverDoc = "Block Barrier: Synchronizes all threads in CTA (__syncthreads)"
			}

		case "mlir", "tileir":
			if strings.Contains(trimmed, "cuda_tile.entry @") || strings.Contains(trimmed, "cuda_tile.func @") {
				idx := strings.Index(trimmed, "@")
				if idx >= 0 {
					rest := trimmed[idx+1:]
					if end := strings.IndexAny(rest, "( \t{"); end >= 0 {
						currentKernel = rest[:end]
					} else {
						currentKernel = rest
					}
				}
				line.SemanticTag = "entry"
			}

			// Check for source loc references: e.g. loc("kernels.cu":45:10) or "kernels.cu":45
			if locIdx := strings.Index(trimmed, `loc("`); locIdx >= 0 {
				locStr := trimmed[locIdx+len(`loc("`):]
				if colon := strings.Index(locStr, `":`); colon >= 0 {
					numStr := locStr[colon+2:]
					if end := strings.IndexAny(numStr, ":)\""); end > 0 {
						numStr = numStr[:end]
					}
					if lNum, err := strconv.Atoi(numStr); err == nil {
						line.SourceLine = lNum
					}
				}
			} else if idx := strings.Index(trimmed, "kernels.cu"); idx >= 0 {
				sub := strings.TrimPrefix(trimmed[idx+len("kernels.cu"):], `"`)
				sub = strings.TrimPrefix(sub, ":")
				if end := strings.IndexAny(sub, ":)\" \t"); end > 0 {
					sub = sub[:end]
				}
				if lNum, err := strconv.Atoi(sub); err == nil {
					line.SourceLine = lNum
				}
			}

			if op := extractTileIROpcode(trimmed); op != "" {
				line.Opcode = op
				if doc := tileir.LookupDoc(op); doc != nil {
					line.Category = doc.Category.String()
					if doc.HardwareLowering != "" {
						line.HoverDoc = fmt.Sprintf("[%s] %s | Lowering: %s", doc.Category, doc.Summary, doc.HardwareLowering)
					} else {
						line.HoverDoc = fmt.Sprintf("[%s] %s", doc.Category, doc.Summary)
					}

					switch doc.Category {
					case tileir.CatTileMemory:
						line.SemanticTag = "tma"
					case tileir.CatComputeMMA:
						line.SemanticTag = "mma"
					case tileir.CatSyncToken:
						line.SemanticTag = "barrier"
					case tileir.CatComputeElement:
						line.SemanticTag = "simd"
					case tileir.CatControlFlow:
						if strings.Contains(op, "entry") {
							line.SemanticTag = "entry"
						} else if strings.Contains(op, "return") {
							line.SemanticTag = "return"
						}
					}
				}
			}

			// Correlate compiler remarks with Tile IR operations
			for _, r := range remarks {
				if r.Function != "" && currentKernel != "" {
					if !strings.EqualFold(r.Function, currentKernel) &&
						!strings.Contains(currentKernel, r.Function) &&
						!strings.Contains(r.Function, currentKernel) {
						continue
					}
				}

				match := false
				if r.Line > 0 && r.Line == line.Num {
					match = true
				} else if line.Opcode != "" {
					opLower := strings.ToLower(line.Opcode)
					if r.IsTMAFailure() || strings.Contains(r.Name, "TMA") {
						if strings.Contains(opLower, "load_view_tko") || strings.Contains(opLower, "store_view_tko") {
							match = true
						}
					} else if r.IsTensorCoreMMA() || strings.Contains(r.Name, "TensorCore") || strings.Contains(r.Name, "MMA") {
						if strings.Contains(opLower, "mma") {
							match = true
						}
					} else if strings.Contains(r.Name, "IDP4A") || strings.Contains(r.Name, "SIMD") {
						if strings.Contains(opLower, "mma") || strings.Contains(opLower, "mul") {
							match = true
						}
					} else if strings.Contains(r.Name, "SharedMemory") || strings.Contains(r.Name, "Staging") {
						if strings.Contains(opLower, "load_view_tko") {
							match = true
						}
					} else if strings.Contains(r.Name, "MoE") {
						if strings.Contains(opLower, "load_view_tko") || strings.Contains(opLower, "offset") {
							match = true
						}
					}
				}

				if match {
					line.RemarkBadge = r.Name
					desc := r.Remark
					if desc == "" && len(r.Args) > 0 {
						if s, ok := r.Args["String"]; ok {
							desc = s
						}
					}
					if desc != "" {
						line.RemarkTooltip = fmt.Sprintf("✓ %s: %s", r.Name, desc)
					} else {
						line.RemarkTooltip = fmt.Sprintf("✓ %s (Pass: %s)", r.Name, r.Pass)
					}
					break
				}
			}

		case "ptx":
			// Check for .loc directive: .loc <file_id> <line_num> <col_num>
			if strings.HasPrefix(trimmed, ".loc") {
				fields := strings.Fields(trimmed)
				if len(fields) >= 3 {
					if lNum, err := strconv.Atoi(fields[2]); err == nil {
						currentSourceLine = lNum
					}
				}
				line.Category = "Source Loc"
				line.SourceLine = currentSourceLine
			} else if currentSourceLine > 0 && !strings.HasPrefix(trimmed, "//") && !strings.HasPrefix(trimmed, ".") {
				line.SourceLine = currentSourceLine
			}

			fields := strings.Fields(trimmed)
			if len(fields) > 0 {
				rawOp := strings.TrimSuffix(fields[0], ";")
				line.Opcode = rawOp
				if doc := ptx.LookupDoc(rawOp); doc != nil {
					line.HoverDoc = doc.Summary
				}
				if strings.HasPrefix(rawOp, "cp.async.bulk") {
					line.SemanticTag = "tma"
				} else if strings.HasPrefix(rawOp, "mma.") || strings.HasPrefix(rawOp, "wgmma.") || strings.HasPrefix(rawOp, "tcgen05.") {
					line.SemanticTag = "mma"
				} else if strings.HasPrefix(rawOp, "mbarrier.") || strings.HasPrefix(rawOp, "bar.") {
					line.SemanticTag = "barrier"
				} else if strings.HasPrefix(rawOp, "vadd4") || strings.HasPrefix(rawOp, "dp4a") || strings.HasPrefix(rawOp, "hfma2") {
					line.SemanticTag = "simd"
				} else if strings.HasPrefix(rawOp, ".entry") {
					line.SemanticTag = "entry"
				} else if rawOp == "ret" {
					line.SemanticTag = "return"
				} else if strings.HasPrefix(rawOp, "ld.global") || strings.HasPrefix(rawOp, "st.global") || strings.HasPrefix(rawOp, "ld.shared") || strings.HasPrefix(rawOp, "st.shared") {
					line.SemanticTag = "memory"
				}
			}

		case "sass":
			if name, ok := sassSection(trimmed); ok {
				currentKernel = name
				if name != "" && !strings.HasPrefix(name, ".") {
					line.SemanticTag = "entry"
				}
			}

			// Parse SASS DWARF line info: ## File "kernels.cu", line 47
			if strings.HasPrefix(trimmed, "## File") {
				if idx := strings.Index(trimmed, "line "); idx >= 0 {
					lStr := strings.TrimSpace(trimmed[idx+len("line "):])
					if end := strings.IndexAny(lStr, ", \t"); end >= 0 {
						lStr = lStr[:end]
					}
					if lNum, err := strconv.Atoi(lStr); err == nil {
						currentSourceLine = lNum
					}
				}
			}

			// Extract hex offset if present (/*0010*/ or /* 0010 */)
			if strings.HasPrefix(trimmed, "/*") {
				if currentSourceLine > 0 {
					line.SourceLine = currentSourceLine
				}
				if endIdx := strings.Index(trimmed, "*/"); endIdx != -1 {
					offsetStr := strings.TrimSpace(trimmed[2:endIdx])
					line.Offset = offsetStr

					if pc, err := strconv.ParseUint(strings.TrimPrefix(offsetStr, "0x"), 16, 64); err == nil {
						info, total := stallMap.lookup(currentKernel, pc)
						setLineStalls(&line, info, total)

						// Register pressure
						if pressureMap != nil {
							var pres *isasass.RegisterPressure
							if pKernel, ok := pressureMap[currentKernel]; ok {
								if p, ok := pKernel[pc]; ok {
									pres = &p
								}
							}
							if pres == nil && len(pressureMap) == 1 {
								for _, pKernel := range pressureMap {
									if p, ok := pKernel[pc]; ok {
										pres = &p
										break
									}
								}
							}
							if pres != nil {
								line.Pressure = fmt.Sprintf("R:%d", pres.GPR)
								if pres.UGPR > 0 {
									line.Pressure += fmt.Sprintf(" UR:%d", pres.UGPR)
								}
								line.PressureTooltip = fmt.Sprintf("Live Registers: %d GPR, %d PRED, %d UGPR, %d UPRED",
									pres.GPR, pres.Pred, pres.UGPR, pres.UPred)
							}
						}
					}
				}

				// Semantic tagging for SASS instructions
				fields := strings.Fields(trimmed)
				for _, f := range fields {
					if strings.HasPrefix(f, "/*") || strings.HasPrefix(f, "@") || strings.HasPrefix(f, "[") || strings.HasPrefix(f, "0x") {
						continue
					}
					op := strings.TrimSuffix(f, ";")
					opBase := strings.ToUpper(strings.Split(op, ".")[0])
					line.Opcode = op
					switch opBase {
					case "UTMA", "TMA":
						line.SemanticTag = "tma"
					case "HMMA", "HGMMA", "MMA":
						line.SemanticTag = "mma"
					case "BAR", "DEPBAR":
						line.SemanticTag = "barrier"
					case "IDP4A", "HFMA2":
						line.SemanticTag = "simd"
					case "EXIT", "RET":
						line.SemanticTag = "return"
					case "LDG", "STG", "LDS", "STS", "LDC":
						line.SemanticTag = "memory"
					}
					break
				}
			}
		}

		lines[i] = line
	}

	tier := cudaview.PipelineTier{
		Name:     name,
		FileName: fileName,
		Language: lang,
		Lines:    lines,
	}
	cudaview.Annotate(&tier)
	return tier
}

func discoverKernelNames(ptxText, sassText, cuText, tileText string) []string {
	seen := make(map[string]bool)
	var names []string

	add := func(name string) {
		name = strings.TrimSpace(name)
		if name != "" && !seen[name] {
			seen[name] = true
			names = append(names, name)
		}
	}

	// Both cuobjdump function headers and nvdisasm .text sections.
	for line := range strings.Lines(sassText) {
		if name, ok := sassSection(strings.TrimSpace(line)); ok && !strings.HasPrefix(name, ".") {
			add(name)
		}
	}

	// PTX entry: .visible .entry <name> or .entry <name>
	rePtx := regexp.MustCompile(`\.entry\s+([a-zA-Z0-9_]+)`)
	for _, m := range rePtx.FindAllStringSubmatch(ptxText, -1) {
		if len(m) > 1 {
			add(m[1])
		}
	}

	// CUDA C++: __global__ void <name>
	reCu := regexp.MustCompile(`__global__\s+void\s+([a-zA-Z0-9_]+)`)
	for _, m := range reCu.FindAllStringSubmatch(cuText, -1) {
		if len(m) > 1 {
			add(m[1])
		}
	}

	// Tile IR: cuda_tile.entry @<name> or cuda_tile.func @<name>
	reTile := regexp.MustCompile(`cuda_tile\.(?:entry|func)\s+@([a-zA-Z0-9_]+)`)
	for _, m := range reTile.FindAllStringSubmatch(tileText, -1) {
		if len(m) > 1 {
			add(m[1])
		}
	}

	return names
}

// kernelSpan returns the lines [start, end) of a listing in the given language
// that define kernel, and false if the listing does not define it.
func kernelSpan(lines []cudaview.PipelineLine, kernel, lang string) (start, end int, ok bool) {
	if lang == "cuda" {
		return cudaKernelSpan(lines, kernel)
	}
	start = -1
	for i, l := range lines {
		name, isDecl := definedFunction(strings.TrimSpace(l.Text), lang)
		if !isDecl {
			continue
		}
		if start >= 0 {
			if lang == "sass" && name == kernel {
				continue
			}
			return start, i, true
		}
		if name == kernel {
			start = i
		}
	}
	if start < 0 {
		return 0, 0, false
	}
	return start, len(lines), true
}

// definedFunction reports whether line begins a function or, in SASS, any
// section of the disassembly, and the function's name if it begins one.
func definedFunction(line, lang string) (name string, ok bool) {
	switch lang {
	case "sass":
		return sassSection(line)
	case "ptx":
		fields := strings.Fields(line)
		for len(fields) > 0 && (fields[0] == ".visible" || fields[0] == ".weak" || fields[0] == ".extern") {
			fields = fields[1:]
		}
		if len(fields) < 2 || (fields[0] != ".entry" && fields[0] != ".func") {
			return "", false
		}
		if fields[0] == ".func" {
			return "", true
		}
		name, _, _ = strings.Cut(fields[1], "(")
		return name, true
	case "mlir-raw", "mlir-clean":
		return cudaview.MLIRFunctionName(line)
	case "mlir", "tileir":
		for _, prefix := range []string{"cuda_tile.entry @", "cuda_tile.func @"} {
			if _, rest, found := strings.Cut(line, prefix); found {
				if end := strings.IndexAny(rest, "( \t{"); end >= 0 {
					rest = rest[:end]
				}
				return rest, true
			}
		}
	}
	return "", false
}

// sassSection reports whether line begins a section of a disassembly, and the
// function's name if it begins one. It reads both cuobjdump's "Function : name"
// and nvdisasm's "//----- .text.name -----" headers.
func sassSection(line string) (name string, ok bool) {
	if rest, found := strings.CutPrefix(line, ".section"); found {
		if text, ok := strings.CutPrefix(strings.TrimSpace(rest), ".text."); ok {
			if end := strings.IndexAny(text, ", \t"); end >= 0 {
				text = text[:end]
			}
			return text, text != ""
		}
	}
	if rest, found := strings.CutPrefix(line, "Function"); found {
		fields := strings.Fields(strings.TrimPrefix(strings.TrimSpace(rest), ":"))
		if len(fields) == 0 {
			return "", false
		}
		return fields[0], true
	}
	rest, found := strings.CutPrefix(line, "//--")
	if !found {
		return "", false
	}
	fields := strings.Fields(strings.Trim(rest, "-"))
	if len(fields) == 0 {
		return "", false
	}
	return strings.TrimPrefix(fields[0], ".text."), strings.HasPrefix(fields[0], ".")
}

// cudaKernelSpan returns the lines of the definition of kernel in CUDA C++:
// from the line naming it to the brace that closes its body. A declaration,
// which ends before any body opens, is skipped.
func cudaKernelSpan(lines []cudaview.PipelineLine, kernel string) (start, end int, ok bool) {
	start, depth, opened := -1, 0, false
	for i, l := range lines {
		if start < 0 {
			if !namesKernel(l.Text, kernel) {
				continue
			}
			start = i
		}
		depth += strings.Count(l.Text, "{") - strings.Count(l.Text, "}")
		opened = opened || strings.Contains(l.Text, "{")
		switch {
		case opened && depth <= 0:
			return start, i + 1, true
		case !opened && strings.HasSuffix(strings.TrimSpace(l.Text), ";"):
			start, depth = -1, 0
		}
	}
	return 0, 0, false
}

// namesKernel reports whether line holds "void kernel" followed by something
// other than more of an identifier.
func namesKernel(line, kernel string) bool {
	for rest := line; ; {
		_, after, found := strings.Cut(rest, "void "+kernel)
		if !found {
			return false
		}
		if after == "" || !isIdentByte(after[0]) {
			return true
		}
		rest = after
	}
}

func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		cmd = exec.Command("open", url)
	case "windows":
		cmd = exec.Command("cmd", "/c", "start", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	_ = cmd.Start()
}

func isArtifactViewArgs(args []string) bool {
	if len(args) == 0 {
		return false
	}
	for _, a := range args {
		switch strings.ToLower(filepath.Ext(a)) {
		case ".go", ".cu", ".cuh", ".ptx", ".sass", ".tileir", ".mlir":
		default:
			return false
		}
	}
	return true
}
