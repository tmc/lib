package hubcheckcmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/compile/kernelhub"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// Run executes the hubcheck subcommand and returns an exit status.
func Run(args []string) int {
	return run(args, os.Stdout, os.Stderr)
}

// Report is the hubcheck output for one repository version.
type Report struct {
	Repo             string          `json:"repo"`
	Version          int             `json:"version"`
	Commit           string          `json:"commit"`
	TrustedPublisher bool            `json:"trusted_publisher"`
	Variants         []VariantReport `json:"variants"`
}

// VariantReport is the check result for one build variant.
type VariantReport struct {
	Name          string        `json:"name"`
	Backend       string        `json:"backend,omitempty"`
	DigestOK      bool          `json:"digest_ok"`
	TrustedOK     bool          `json:"trusted_ok"`
	DeclaredArchs []string      `json:"declared_archs,omitempty"`
	FatbinCubins  []string      `json:"fatbin_cubins,omitempty"`
	FatbinPTX     []string      `json:"fatbin_ptx,omitempty"`
	MissingArchs  []string      `json:"missing_archs,omitempty"`
	ExtraArchs    []string      `json:"extra_archs,omitempty"`
	ArchsMatch    bool          `json:"archs_match,omitempty"`
	Cubins        []CubinReport `json:"cubins,omitempty"`
	Note          string        `json:"note,omitempty"`
	Error         string        `json:"error,omitempty"`
}

// CubinReport is the inspection result for one cubin in .nv_fatbin.
type CubinReport struct {
	Arch        string         `json:"arch"`
	Compressed  bool           `json:"compressed,omitempty"`
	Kernels     []KernelReport `json:"kernels,omitempty"`
	DisasmError string         `json:"disasm_error,omitempty"`
	Error       string         `json:"error,omitempty"`
}

// KernelReport summarizes one kernel entry point in a cubin.
type KernelReport struct {
	Name            string                   `json:"name"`
	Demangled       string                   `json:"demangled,omitempty"`
	Registers       int                      `json:"registers"`
	SharedBytes     int                      `json:"shared_bytes"`
	SpillStores     int                      `json:"spill_stores"`
	SpillLoads      int                      `json:"spill_loads"`
	AlignedAccesses []cudasass.AlignedAccess `json:"aligned_accesses,omitempty"`
	AlignedError    string                   `json:"aligned_error,omitempty"`
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("hubcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	variant := fs.String("variant", "", "check only the named build variant")
	all := fs.Bool("all", false, "check all build variants")
	asJSON := fs.Bool("json", false, "print JSON")
	hubURL := fs.String("hub", kernelhub.DefaultBaseURL, "kernel hub base URL")
	nvdisasm := fs.String("nvdisasm", os.Getenv("NVDISASM"), "path to nvdisasm (default: search PATH)")
	cacheDir := fs.String("cache", "", "cache directory for downloaded variants")
	trust := fs.String("trust", "", "comma-separated repositories to trust even if not marked trustedPublisher")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: hubcheck <repo> <version> [-variant name|-all] [-json]")
		fs.PrintDefaults()
	}
	pos, err := parseFlagsAnywhere(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 2 {
		fs.Usage()
		return 2
	}
	if *variant != "" && *all {
		fmt.Fprintln(stderr, "hubcheck: -variant and -all are mutually exclusive")
		return 2
	}
	repo := pos[0]
	verStr := strings.TrimPrefix(pos[1], "v")
	version, err := strconv.Atoi(verStr)
	if err != nil || version <= 0 {
		fmt.Fprintf(stderr, "hubcheck: invalid version %q\n", pos[1])
		return 2
	}

	tempDir, err := os.MkdirTemp("", "cudabin-hubcheck-")
	if err != nil {
		fmt.Fprintf(stderr, "hubcheck: %v\n", err)
		return 2
	}
	defer os.RemoveAll(tempDir)

	cDir := *cacheDir
	if cDir == "" {
		cDir = tempDir
	}
	var trustList []string
	for _, s := range strings.Split(*trust, ",") {
		if s = strings.TrimSpace(s); s != "" {
			trustList = append(trustList, s)
		}
	}
	client := &kernelhub.Client{
		BaseURL:  *hubURL,
		CacheDir: cDir,
		Trust:    trustList,
	}

	ctx := context.Background()
	repoInfo, err := client.Repo(ctx, repo)
	if err != nil {
		fmt.Fprintf(stderr, "hubcheck: %v\n", err)
		return 2
	}
	commit, err := client.Commit(ctx, repo, version)
	if err != nil {
		fmt.Fprintf(stderr, "hubcheck: %v\n", err)
		return 2
	}

	variants, err := pickVariants(ctx, client, repo, commit, *variant, *all)
	if err != nil {
		fmt.Fprintf(stderr, "hubcheck: %v\n", err)
		return 2
	}

	rep := Report{
		Repo:             repo,
		Version:          version,
		Commit:           commit,
		TrustedPublisher: repoInfo.TrustedPublisher,
	}
	failed := false
	for _, vName := range variants {
		vr := checkVariant(ctx, client, repoInfo, repo, version, vName, *nvdisasm, tempDir)
		if vr.hasFailure() {
			failed = true
		}
		rep.Variants = append(rep.Variants, vr)
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		enc.Encode(rep)
	} else {
		printText(stdout, rep)
	}
	if failed {
		return 1
	}
	return 0
}

// parseFlagsAnywhere parses flags even when they appear after positional args.
func parseFlagsAnywhere(fs *flag.FlagSet, args []string) ([]string, error) {
	var pos []string
	for len(args) > 0 {
		if args[0] == "--" {
			pos = append(pos, args[1:]...)
			break
		}
		if strings.HasPrefix(args[0], "-") && args[0] != "-" {
			if err := fs.Parse(args); err != nil {
				return nil, err
			}
			args = fs.Args()
			continue
		}
		pos = append(pos, args[0])
		args = args[1:]
	}
	return pos, nil
}

func pickVariants(ctx context.Context, c *kernelhub.Client, repo, commit, variant string, all bool) ([]string, error) {
	if variant != "" {
		return []string{variant}, nil
	}
	vs, err := c.Variants(ctx, repo, commit)
	if err != nil {
		return nil, err
	}
	if len(vs) == 0 {
		return nil, fmt.Errorf("%s@%s has no build variants", repo, commit)
	}
	slices.Sort(vs)
	if all {
		return vs, nil
	}
	for _, arch := range []string{"aarch64", "x86_64"} {
		if v, err := kernelhub.SelectVariant(vs, arch, "linux", 99, 9); err == nil {
			return []string{v.Name}, nil
		}
	}
	return vs[:1], nil
}

func (vr VariantReport) hasFailure() bool {
	if vr.Error != "" || !vr.TrustedOK || !vr.DigestOK {
		return true
	}
	if vr.Backend == "cuda" && !vr.ArchsMatch {
		return true
	}
	for _, cr := range vr.Cubins {
		if cr.Error != "" || cr.DisasmError != "" {
			return true
		}
	}
	return false
}

func checkVariant(ctx context.Context, c *kernelhub.Client, repoInfo *kernelhub.Repo, repo string, version int, vName, nvdisasmPath, tempDir string) VariantReport {
	vr := VariantReport{
		Name:      vName,
		TrustedOK: repoInfo.TrustedPublisher || slices.Contains(c.Trust, repo),
	}
	f, err := c.Fetch(ctx, repo, version, vName)
	if err != nil {
		if errors.Is(err, kernelhub.ErrUntrusted) {
			vr.TrustedOK = false
		}
		vr.Error = err.Error()
		return vr
	}
	vr.DigestOK = true
	vr.Backend = f.Metadata.Backend.Type
	vr.DeclaredArchs = slices.Clone(f.Metadata.Backend.Archs)

	if f.Metadata.Backend.Type != "cuda" {
		vr.Note = fmt.Sprintf("%s backend; skipped fatbin inspection", f.Metadata.Backend.Type)
		vr.ArchsMatch = true
		return vr
	}

	modPath, err := f.Module()
	if err != nil {
		vr.Error = err.Error()
		return vr
	}
	modBytes, err := os.ReadFile(modPath)
	if err != nil {
		vr.Error = err.Error()
		return vr
	}
	imgs, err := kernelhub.Images(modBytes)
	if err != nil {
		vr.Error = err.Error()
		return vr
	}

	vr.FatbinCubins, vr.FatbinPTX, vr.MissingArchs, vr.ExtraArchs = compareArchs(vr.DeclaredArchs, imgs)
	vr.ArchsMatch = len(vr.MissingArchs) == 0 && len(vr.ExtraArchs) == 0

	disasm := cudasass.Disassembler{Path: nvdisasmPath, TempDir: tempDir}
	for _, im := range imgs {
		if im.PTX {
			continue
		}
		cr := inspectCubin(ctx, disasm, im)
		vr.Cubins = append(vr.Cubins, cr)
	}
	return vr
}

func inspectCubin(ctx context.Context, disasm cudasass.Disassembler, im kernelhub.Image) CubinReport {
	cr := CubinReport{
		Arch:       formatSM(im.SM, im.ArchSpecific),
		Compressed: im.Compressed,
	}
	if im.Compressed {
		return cr
	}
	ks, err := kernelhub.Kernels(im.Data)
	if err != nil {
		cr.Error = err.Error()
		return cr
	}

	var dis *cudasass.Disassembly
	audits := make(map[string]cudasass.CubinAuditReport)
	out, err := disasm.Disassemble(ctx, im.Data, cudasass.Options{})
	if err != nil {
		cr.DisasmError = err.Error()
	} else if dis, err = cudasass.ParseString(string(out.Stdout)); err != nil {
		cr.DisasmError = err.Error()
	} else {
		reps, _ := cudasass.ProveDisassembly(dis, nil, cudasass.CubinConstraint{MaxRedundantWaits: -1})
		for _, r := range reps {
			audits[r.Kernel] = r
		}
	}

	for _, k := range ks {
		kr := KernelReport{
			Name:        k.Name,
			Demangled:   k.Demangled,
			Registers:   k.Registers,
			SharedBytes: k.SharedBytes,
			SpillStores: -1,
			SpillLoads:  -1,
		}
		if dis != nil {
			fn := dis.Function(k.Name)
			if fn == nil && k.Demangled != "" {
				fn = dis.Function(k.Demangled)
			}
			if r, ok := audits[k.Name]; ok {
				kr.SpillStores = r.STL
				kr.SpillLoads = r.LDL
			} else if fn != nil {
				if r, ok := audits[fn.Name]; ok {
					kr.SpillStores = r.STL
					kr.SpillLoads = r.LDL
				}
			}
			if fn != nil {
				aligned, err := cudasass.AlignedAccesses(fn, k.Kernel)
				if err != nil {
					kr.AlignedError = err.Error()
				} else {
					kr.AlignedAccesses = aligned
				}
			}
		}
		cr.Kernels = append(cr.Kernels, kr)
	}
	return cr
}

type archSpec struct {
	raw          string
	sm           int
	archSpecific bool
	ptx          bool
}

func parseArchSpec(s string) (archSpec, bool) {
	spec := archSpec{raw: s}
	base := s
	if b, ok := strings.CutSuffix(base, "+PTX"); ok {
		spec.ptx = true
		base = b
	} else if b, ok := strings.CutSuffix(base, "+ptx"); ok {
		spec.ptx = true
		base = b
	}
	if b, ok := strings.CutSuffix(base, "a"); ok {
		spec.archSpecific = true
		base = b
	}
	majStr, minStr, ok := strings.Cut(base, ".")
	if !ok {
		return archSpec{}, false
	}
	maj, err1 := strconv.Atoi(majStr)
	min, err2 := strconv.Atoi(minStr)
	if err1 != nil || err2 != nil {
		return archSpec{}, false
	}
	spec.sm = maj*10 + min
	return spec, true
}

func formatSM(sm int, archSpecific bool) string {
	if archSpecific {
		return fmt.Sprintf("sm_%da", sm)
	}
	return fmt.Sprintf("sm_%d", sm)
}

func compareArchs(declared []string, imgs []kernelhub.Image) (cubins, ptxs, missing, extra []string) {
	type smKey struct {
		sm           int
		archSpecific bool
	}
	cubinSMs := make(map[int]bool)
	cubinExact := make(map[smKey]bool)
	ptxSMs := make(map[int]bool)
	for _, im := range imgs {
		if im.PTX {
			ptxs = append(ptxs, fmt.Sprintf("compute_%d", im.SM))
			ptxSMs[im.SM] = true
			continue
		}
		cubins = append(cubins, formatSM(im.SM, im.ArchSpecific))
		cubinSMs[im.SM] = true
		cubinExact[smKey{im.SM, im.ArchSpecific}] = true
	}

	declaredSMs := make(map[int]bool)
	for _, s := range declared {
		spec, ok := parseArchSpec(s)
		if !ok {
			missing = append(missing, s)
			continue
		}
		declaredSMs[spec.sm] = true
		hasCubin := cubinSMs[spec.sm]
		if spec.archSpecific {
			hasCubin = cubinExact[smKey{spec.sm, true}]
		}
		if !hasCubin {
			missing = append(missing, s)
		}
	}
	for _, im := range imgs {
		if im.PTX {
			continue
		}
		if !declaredSMs[im.SM] {
			extra = append(extra, formatSM(im.SM, im.ArchSpecific))
		}
	}
	return cubins, ptxs, missing, extra
}

func printText(w io.Writer, rep Report) {
	fmt.Fprintf(w, "repo: %s v%d (%s) trusted_publisher=%v\n", rep.Repo, rep.Version, rep.Commit, rep.TrustedPublisher)
	for _, vr := range rep.Variants {
		fmt.Fprintf(w, "\nvariant: %s", vr.Name)
		if vr.Backend != "" {
			fmt.Fprintf(w, " backend=%s", vr.Backend)
		}
		fmt.Fprintf(w, " trusted=%v digest=%v", vr.TrustedOK, vr.DigestOK)
		if vr.Note != "" {
			fmt.Fprintf(w, " (%s)", vr.Note)
		}
		fmt.Fprintln(w)
		if vr.Error != "" {
			fmt.Fprintf(w, "  FAIL: %s\n", vr.Error)
			continue
		}
		if vr.Backend != "cuda" {
			continue
		}
		fmt.Fprintf(w, "  archs: declared=%v fatbin_cubins=%v", vr.DeclaredArchs, vr.FatbinCubins)
		if len(vr.FatbinPTX) > 0 {
			fmt.Fprintf(w, " fatbin_ptx=%v", vr.FatbinPTX)
		}
		fmt.Fprintf(w, " match=%v\n", vr.ArchsMatch)
		if len(vr.MissingArchs) > 0 {
			fmt.Fprintf(w, "  missing cubins for declared archs: %v\n", vr.MissingArchs)
		}
		if len(vr.ExtraArchs) > 0 {
			fmt.Fprintf(w, "  extra cubins not in metadata.backend.archs: %v\n", vr.ExtraArchs)
		}
		for _, cr := range vr.Cubins {
			if cr.Compressed {
				fmt.Fprintf(w, "  %s: compressed (skipped)\n", cr.Arch)
				continue
			}
			if cr.Error != "" {
				fmt.Fprintf(w, "  %s: FAIL: %s\n", cr.Arch, cr.Error)
				continue
			}
			if cr.DisasmError != "" {
				fmt.Fprintf(w, "  %s: disasm error: %s\n", cr.Arch, cr.DisasmError)
			}
			if len(cr.Kernels) == 0 {
				continue
			}
			tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
			fmt.Fprintf(tw, "  %s\tkernel\tregs\tshared\tspills(stl/ldl)\taligned_accesses\n", cr.Arch)
			for _, kr := range cr.Kernels {
				name := kr.Demangled
				if name == "" {
					name = kr.Name
				}
				spills := "-"
				if kr.SpillStores >= 0 {
					spills = fmt.Sprintf("%d/%d", kr.SpillStores, kr.SpillLoads)
				}
				aligned := fmt.Sprintf("%d", len(kr.AlignedAccesses))
				if kr.AlignedError != "" {
					aligned = "err: " + kr.AlignedError
				}
				fmt.Fprintf(tw, "  %s\t%s\t%d\t%d\t%s\t%s\n", cr.Arch, name, kr.Registers, kr.SharedBytes, spills, aligned)
				for _, a := range kr.AlignedAccesses {
					fmt.Fprintf(tw, "  \t  %s\t\t\t\t\n", a.String())
				}
			}
			tw.Flush()
		}
	}
}
