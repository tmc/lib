package budget

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	isaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	tile_tcgen05 "github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// The shape matrix compiles each attention family whose kernel text
// depends on the model's shape at every shape of the matrix the family
// accepts: the head dims real models use, GQA groups, and the dtypes the
// family has. A family declares its supported shapes through its API: a
// shape it refuses returns an error there and is not compiled. A shape it
// accepts is a unit, shapes/FAMILY/CELL, which must neither spill nor use
// a stack frame: shape units take no exceptions. Shapes that emit the
// same text share one unit.
//
// Families that take the head dim at run time (serve.cu's
// ServeAttention4 and ServeAttention8, cudaattn's decode and paged
// templates) compile to the same code at every shape; their own units
// cover them.

// shapeHeadDims are the head dims of the matrix: Llama 3.2 1B (64),
// Phi and Qwen (80, 96), Llama 3 8B and most models (128), DeepSeek's
// qk_nope+rope (192), Gemma (256) and a long-head model (512).
var shapeHeadDims = []int{64, 80, 96, 128, 192, 256, 512}

// shapeGroups are the GQA groups of the matrix: query heads per KV head.
var shapeGroups = []int{1, 4, 8, 16}

// shapeKVHeads is the KV heads of a non-MLA cell; a cell of group g has
// shapeKVHeads*g query heads.
const shapeKVHeads = 8

// MLA cells are DeepSeek's: a 512-wide latent KV with a 64-wide shared
// rope key, so a query-key dot product is 576 wide and the value 512.
const (
	shapeMLALatent = 512
	shapeMLARope   = 64
)

// A shapeCell is one point of the matrix. For an MLA cell, headDim is
// the key width, latent+rope, and group the query heads sharing the
// latent.
type shapeCell struct {
	headDim int
	group   int
	dtype   string // "bf16", "fp8" or "nvfp4": the KV cache's element
	mla     bool
}

func (c shapeCell) String() string {
	if c.mla {
		return fmt.Sprintf("mla%d-%d-h%d-%s", c.headDim, c.headDim-shapeMLARope, c.group, c.dtype)
	}
	return fmt.Sprintf("hd%d-g%d-%s", c.headDim, c.group, c.dtype)
}

// A shapeFamily is an attention emitter whose text depends on the shape.
type shapeFamily struct {
	name   string   // unit name element
	what   string   // the type and how the tree builds it
	archs  []string // targets the family compiles for
	flags  []string
	dtypes []string // the KV dtypes the family has
	mla    bool     // the family is MLA: it takes MLA cells only

	// build returns the translation unit for c and its kernel rows, or
	// the error with which the family's API refuses c.
	build func(c shapeCell) (string, []kernel, error)
}

// shapeLauncher is the launcher of a shape unit's kernel rows: the
// family's API, at a shape no shipped configuration may build.
const shapeLauncher = "none: shape matrix; shipped configurations of the family have their own units"

// shapeRow returns a kernel row for entry, launched by block threads
// with smem bytes of dynamic shared memory, which the family declares.
func shapeRow(entry string, block, smem int) kernel {
	return kernel{entry: entry, block: block, smem: smem, declared: smem, launcher: shapeLauncher}
}

// shapeEntries are the entry functions of each family's units of a
// dtype, "family/dtype", as ptxas names them.
var shapeEntries = map[string][]string{
	"sm120-paged/bf16":        {"_Z10shape_sdpaPKtPKhS2_S2_S2_PKiPfi", "_Z18shape_sdpa_combinePKfPf"},
	"sm120-paged/nvfp4":       {"_Z10shape_sdpaPKtPKhS2_S2_S2_PKiPfi"},
	"prefill/bf16":            {"_Z14shape_pf_flashPKtS0_S0_PKiiiPt"},
	"decode/bf16":             {"_Z11shape_dattnPKtS0_S0_PKiiS2_iPtPh"},
	"paged/bf16":              {"_Z10shape_attnPKtPKhS2_PKiiS4_PKfS6_PtPh"},
	"paged/fp8":               {"_Z10shape_attnPKhS0_S0_PKiiS2_PKfS4_PtPh"},
	"mla/bf16":                {"_Z9shape_mlaPKtS0_S0_S0_PKiS2_Pt"},
	"mla/fp8":                 {"_Z9shape_mlaPKtS0_PKhS2_PKiS4_PKfS6_Pt"},
	"tcgen05-paged/bf16":      {"_Z19shape_tcgen05_pagedPKfS0_S0_PKiPf"},
	"tcgen05-paged/fp8":       {"_Z19shape_tcgen05_pagedPKfS0_S0_PKiPf"},
	"tcgen05-paged/nvfp4":     {"_Z19shape_tcgen05_pagedPKfS0_S0_PKiPf"},
	"tcgen05-mla/bf16":        {"_Z17shape_tcgen05_mlaPKfS0_S0_S0_PKiPf"},
	"tcgen05-tmem-flash/bf16": {"_Z16shape_tmem_flashPKfS0_S0_Pf"},
}

func shapeFamilies() []shapeFamily {
	return []shapeFamily{
		{
			name:   "sm120-paged",
			what:   "cudalower.SM120PagedAttention: llama-infer's e-graph decode attention on GB10, q bf16; bf16 KV split 6 ways as llama1b-sdpa-gb10, nvfp4 KV unsplit",
			archs:  []string{sm121a},
			flags:  cxx20,
			dtypes: []string{"bf16", "nvfp4"},
			build: func(c shapeCell) (string, []kernel, error) {
				a := cudalower.SM120PagedAttention{
					Name: "shape_sdpa", NumQHeads: shapeKVHeads * c.group, NumKVHeads: shapeKVHeads, HeadDim: c.headDim,
					PageSize: 16, MaxPages: 2048 / 16, SeqLen: 2048, Target: sm121a, KVFormat: cudalower.WeightBF16, Splits: 6, Q: cudalower.BF16,
				}
				if c.dtype == "nvfp4" {
					a.KVFormat, a.Splits = cudalower.WeightNVFP4, 0
				}
				src, err := a.Source()
				if err != nil {
					return "", nil, err
				}
				var rows []kernel
				for _, e := range shapeEntries["sm120-paged/"+c.dtype] {
					block := a.Block()[0]
					if strings.Contains(e, "combine") {
						_, b := a.CombineGrid(1)
						block = b[0]
					}
					rows = append(rows, shapeRow(e, block, 0))
				}
				return src, rows, nil
			},
		},
		{
			name:   "prefill",
			what:   "cudalower.PrefillAttention: llama-infer's e-graph prefill flash attention, as llama1b-prefill-flash",
			archs:  []string{sm90a, sm121a},
			flags:  cxx20,
			dtypes: []string{"bf16"},
			build: func(c shapeCell) (string, []kernel, error) {
				a := cudalower.PrefillAttention{
					Name: "shape_pf_flash", NumHeads: shapeKVHeads * c.group, KVHeads: shapeKVHeads, HeadDim: c.headDim,
					PageSize: 16, MaxPages: (2048 + 15) / 16,
				}
				src, err := prelude(a.CUDA)()
				if err != nil {
					return "", nil, err
				}
				_, block := a.Grid(1)
				var rows []kernel
				for _, e := range shapeEntries["prefill/"+c.dtype] {
					rows = append(rows, shapeRow(e, block[0]*block[1]*block[2], 0))
				}
				return src, rows, nil
			},
		},
		{
			name:   "decode",
			what:   "cudalower.DecodeAttention: split-KV decode attention (dattnbench)",
			archs:  []string{sm90a, sm121a},
			flags:  cxx20,
			dtypes: []string{"bf16"},
			build: func(c shapeCell) (string, []kernel, error) {
				a := cudalower.DecodeAttention{
					Name: "shape_dattn", NumHeads: shapeKVHeads * c.group, KVHeads: shapeKVHeads, HeadDim: c.headDim, PageSize: 16,
				}
				src, err := a.Source()
				if err != nil {
					return "", nil, err
				}
				_, block := a.Grid(1, 1)
				var rows []kernel
				for _, e := range shapeEntries["decode/"+c.dtype] {
					rows = append(rows, shapeRow(e, block[0], 0))
				}
				return src, rows, nil
			},
		},
		{
			name:   "paged",
			what:   "cudalower.PagedAttention: model.CompileLayer's paged attention over an fp8 KV cache; bf16 is bf16 q, fp8 is e4m3 q",
			archs:  []string{sm90a},
			flags:  cxx20,
			dtypes: []string{"bf16", "fp8"},
			build: func(c shapeCell) (string, []kernel, error) {
				if c.headDim != cudalower.HeadDim {
					return "", nil, fmt.Errorf("paged attention: head dim %d; the type has no head dim, its kernels are for cudalower.HeadDim (%d)", c.headDim, cudalower.HeadDim)
				}
				a := cudalower.PagedAttention{Name: "shape_attn", Hq: shapeKVHeads * c.group, Hkv: shapeKVHeads, QLen: 1, Page: 16, Q: cudalower.BF16, Out: cudalower.BF16}
				if c.dtype == "fp8" {
					a.Q = cudalower.E4M3
				}
				src, err := a.Source()
				if err != nil {
					return "", nil, err
				}
				_, block := a.Grid(1, 2048)
				var rows []kernel
				for _, e := range shapeEntries["paged/"+c.dtype] {
					rows = append(rows, shapeRow(e, block[0]*block[1]*block[2], 0))
				}
				return src, rows, nil
			},
		},
		{
			name:   "mla",
			what:   "cudalower.MLAPagedAttention: MLA decode over a paged latent cache; fp8 is an e4m3 latent cache",
			archs:  []string{sm90a, sm121a},
			flags:  cxx20,
			dtypes: []string{"bf16", "fp8"},
			mla:    true,
			build: func(c shapeCell) (string, []kernel, error) {
				a := cudalower.MLAPagedAttention{
					Name: "shape_mla", NumHeads: c.group, LatentDim: c.headDim - shapeMLARope, RopeDim: shapeMLARope,
					PageSize: 16, MaxPages: 2048 / 16, KVFP8: c.dtype == "fp8",
				}
				src, err := a.Source()
				if err != nil {
					return "", nil, err
				}
				_, block := a.Grid(1)
				var rows []kernel
				for _, e := range shapeEntries["mla/"+c.dtype] {
					rows = append(rows, shapeRow(e, block[0], a.SharedBytes()))
				}
				return src, rows, nil
			},
		},
		{
			name:   "tcgen05-paged",
			what:   "tcgen05.TCGen05PagedAttention: model.CompileProductionModel's sm_100 paged attention, as tcgen05/paged_attention_sm100",
			archs:  []string{sm100a},
			flags:  tcgen05Flags,
			dtypes: []string{"bf16", "fp8", "nvfp4"},
			build: func(c shapeCell) (string, []kernel, error) {
				f := map[string]tile_tcgen05.WeightFormat{"bf16": tile_tcgen05.WeightBF16, "fp8": tile_tcgen05.WeightE4M3, "nvfp4": tile_tcgen05.WeightNVFP4}[c.dtype]
				a := tile_tcgen05.TCGen05PagedAttention{
					Name: "shape_tcgen05_paged", NumQHeads: shapeKVHeads * c.group, NumKVHeads: shapeKVHeads, HeadDim: c.headDim,
					PageSize: 16, SeqLen: tcgen05SeqLen, Target: sm100a, CTAGroup: 1, KVFormat: f,
				}
				if err := a.Check(); err != nil {
					return "", nil, err
				}
				src := a.Source()
				var rows []kernel
				for _, e := range shapeEntries["tcgen05-paged/"+c.dtype] {
					rows = append(rows, shapeRow(e, tcgen05Threads(a.Block()), a.SharedBytes()))
				}
				return src, rows, nil
			},
		},
		{
			name:   "tcgen05-mla",
			what:   "tcgen05.TCGen05MLAPagedAttention: model.CompileProductionModel's sm_100 MLA attention, as tcgen05/mla_paged_attention_sm100",
			archs:  []string{sm100a},
			flags:  tcgen05Flags,
			dtypes: []string{"bf16"},
			mla:    true,
			build: func(c shapeCell) (string, []kernel, error) {
				a := tile_tcgen05.TCGen05MLAPagedAttention{
					Name: "shape_tcgen05_mla", NumHeads: c.group, KVLoRARank: c.headDim - shapeMLARope, RoPEDim: shapeMLARope,
					PageSize: 16, SeqLen: tcgen05SeqLen, Target: sm100a, CTAGroup: 1, PingPong: true,
				}
				if err := a.Check(); err != nil {
					return "", nil, err
				}
				src := a.Source()
				var rows []kernel
				for _, e := range shapeEntries["tcgen05-mla/"+c.dtype] {
					rows = append(rows, shapeRow(e, tcgen05Threads(a.Block()), 0))
				}
				return src, rows, nil
			},
		},
		{
			name:   "tcgen05-tmem-flash",
			what:   "tcgen05.TCGen05TMEMFlashAttention: the sm_100 suite's single-tile flash attention, as tcgen05/tmem_flash_attention",
			archs:  []string{sm100a},
			flags:  tcgen05Flags,
			dtypes: []string{"bf16"},
			build: func(c shapeCell) (string, []kernel, error) {
				a := tile_tcgen05.TCGen05TMEMFlashAttention{Name: "shape_tmem_flash", D: c.headDim}
				src, err := tcgen05WithLauncher(a.CUDA, a.Launcher)()
				if err != nil {
					return "", nil, err
				}
				var rows []kernel
				for _, e := range shapeEntries["tcgen05-tmem-flash/"+c.dtype] {
					rows = append(rows, shapeRow(e, tcgen05GridThreads(a.Grid()), a.SharedBytes()))
				}
				return src, rows, nil
			},
		},
	}
}

// shapeCells returns the matrix cells of f.
func shapeCells(f shapeFamily) []shapeCell {
	var cells []shapeCell
	for _, dt := range f.dtypes {
		if f.mla {
			for _, g := range shapeGroups {
				cells = append(cells, shapeCell{headDim: shapeMLALatent + shapeMLARope, group: g, dtype: dt, mla: true})
			}
			continue
		}
		for _, hd := range shapeHeadDims {
			for _, g := range shapeGroups {
				cells = append(cells, shapeCell{headDim: hd, group: g, dtype: dt})
			}
		}
	}
	return cells
}

// A shapeResult is what a family does with one cell: refuse it, or
// compile it as unit.
type shapeResult struct {
	family  shapeFamily
	cell    shapeCell
	refused error
	panic   any    // a panic in build, which the test refuses
	unit    string // the unit compiling the cell's text
}

// shapeMatrix returns every cell of every family, and the units of the
// cells the families accept.
var shapeMatrix = sync.OnceValues(func() ([]shapeResult, []unit) {
	var results []shapeResult
	var units []unit
	for _, f := range shapeFamilies() {
		byText := make(map[[32]byte]string)
		for _, c := range shapeCells(f) {
			r := shapeResult{family: f, cell: c}
			src, rows, err := buildShape(f, c, &r.panic)
			switch {
			case r.panic != nil:
			case err != nil:
				r.refused = err
			default:
				sum := sha256.Sum256([]byte(src))
				if name, ok := byText[sum]; ok {
					r.unit = name
					break
				}
				r.unit = "shapes/" + f.name + "/" + c.String()
				byText[sum] = r.unit
				units = append(units, unit{name: r.unit, archs: f.archs, flags: f.flags, source: text(src), kernels: rows})
			}
			results = append(results, r)
		}
	}
	return results, units
})

// buildShape calls f.build, recording a panic in p.
func buildShape(f shapeFamily, c shapeCell, p *any) (src string, rows []kernel, err error) {
	defer func() {
		if x := recover(); x != nil {
			*p = x
		}
	}()
	return f.build(c)
}

// shapeUnits returns the shape matrix's units.
func shapeUnits() []unit {
	_, units := shapeMatrix()
	return units
}

// TestShapeMatrix checks that each family refuses the shapes it does not
// support with an error, never a panic, that no shape unit records an
// exception or a finding, and logs the matrix: each cell's unit, with its
// registers on each target, or the family's refusal.
func TestShapeMatrix(t *testing.T) {
	results, units := shapeMatrix()
	_, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatalf("%v; %s", err, rerecord)
	}
	for _, u := range units {
		if len(u.exceptions) > 0 || len(u.findings) > 0 || u.refusal != "" {
			t.Errorf("%s: a shape unit may not record exceptions, findings or refusals; refuse the shape at the family's API", u.name)
		}
	}
	var b strings.Builder
	fmt.Fprintf(&b, "shape matrix: %d units\n", len(units))
	for _, r := range results {
		fmt.Fprintf(&b, "%-20s %-22s ", r.family.name, r.cell)
		switch {
		case r.panic != nil:
			t.Errorf("%s %s: the family panics: %v; refuse the shape with an error", r.family.name, r.cell, r.panic)
			fmt.Fprintf(&b, "PANIC %v\n", r.panic)
		case r.refused != nil:
			fmt.Fprintf(&b, "refused: %v\n", r.refused)
		default:
			var cols []string
			for _, arch := range r.family.archs {
				rec := recs[r.unit+"@"+arch]
				if err := shapeHeadroom(rec); err != nil {
					t.Errorf("%s %s@%s: %v", r.family.name, r.unit, arch, err)
				}
				cols = append(cols, arch+" "+shapeSummary(rec))
			}
			fmt.Fprintf(&b, "%s: %s\n", r.unit, strings.Join(cols, "; "))
		}
	}
	t.Log(b.String())
}

// shapeRegisterCeiling is the register count an accepted shape's entry
// must stay below. ptxas caps a thread at 255 registers and spills past
// them, so an entry at 250 or more is a small edit from spilling; refuse
// the shape or relieve the kernel instead.
const shapeRegisterCeiling = 250

// shapeHeadroom returns an error if r is missing, or if an entry function
// in r has a stack frame, spills, or uses shapeRegisterCeiling registers
// or more.
func shapeHeadroom(r *record) error {
	if r == nil {
		return fmt.Errorf("not in the census; %s", rerecord)
	}
	if r.Error != "" {
		return fmt.Errorf("the compiler refused it: %s", firstLine(r.Error))
	}
	rep, err := isaptx.ParsePTXASInfo(strings.NewReader(strings.Join(r.PTXAS, "\n") + "\n"))
	if err != nil {
		return err
	}
	var errs []error
	for _, f := range rep.Functions() {
		switch {
		case !f.Entry:
		case f.StackFrame > 0 || f.Spills():
			errs = append(errs, fmt.Errorf("%s: %d bytes stack frame, %d bytes spill stores, %d bytes spill loads", baseName(f.Name), f.StackFrame, f.SpillStores, f.SpillLoads))
		case f.Registers >= shapeRegisterCeiling:
			errs = append(errs, fmt.Errorf("%s: %d registers, at or above the ceiling of %d", baseName(f.Name), f.Registers, shapeRegisterCeiling))
		}
	}
	return errors.Join(errs...)
}

// TestShapeHeadroomMutants checks that shapeHeadroom refuses an entry
// planted at the register ceiling, one that spills, and one with a stack
// frame, in an otherwise clean record from the census.
func TestShapeHeadroomMutants(t *testing.T) {
	_, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatalf("%v; %s", err, rerecord)
	}
	clean := recs["shapes/decode/hd128-g8-bf16@sm_90a"]
	if err := shapeHeadroom(clean); err != nil {
		t.Fatalf("clean record: %v", err)
	}
	mutants := []struct {
		name     string
		old, new string // a regexp in a ptxas line, and its replacement
		want     string
	}{
		{"ceiling", `Used \d+ registers`, "Used 250 registers", "250 registers"},
		{"spill", `\b0 bytes spill stores`, "4 bytes spill stores", "4 bytes spill stores"},
		{"stack", `\b0 bytes stack frame`, "8 bytes stack frame", "8 bytes stack frame"},
	}
	for _, m := range mutants {
		t.Run(m.name, func(t *testing.T) {
			re := regexp.MustCompile(m.old)
			r := *clean
			r.PTXAS = slices.Clone(clean.PTXAS)
			planted := false
			for i, line := range r.PTXAS {
				if re.MatchString(line) {
					r.PTXAS[i] = re.ReplaceAllString(line, m.new)
					planted = true
					break
				}
			}
			if !planted {
				t.Fatalf("no ptxas line matches %s", m.old)
			}
			if err := shapeHeadroom(&r); err == nil || !strings.Contains(err.Error(), m.want) {
				t.Errorf("shapeHeadroom = %v, want an error containing %q", err, m.want)
			}
		})
	}
}

// shapeSummary returns the registers, stack frame and spills of each
// entry function in r, or what is missing.
func shapeSummary(r *record) string {
	if r == nil {
		return "not recorded"
	}
	if r.Error != "" {
		return "compiler refused: " + firstLine(r.Error)
	}
	rep, err := isaptx.ParsePTXASInfo(strings.NewReader(strings.Join(r.PTXAS, "\n") + "\n"))
	if err != nil {
		return err.Error()
	}
	var fs []string
	for _, f := range rep.Functions() {
		if !f.Entry {
			continue
		}
		s := fmt.Sprintf("%s %d regs", baseName(f.Name), f.Registers)
		if f.StackFrame > 0 || f.Spills() {
			s += fmt.Sprintf(" SPILL frame %d stores %d loads %d", f.StackFrame, f.SpillStores, f.SpillLoads)
		}
		fs = append(fs, s)
	}
	slices.Sort(fs)
	return strings.Join(fs, ", ")
}

func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	return line
}

// TestServePrefillTiles checks llama-infer's table of tiled prefill
// attention kernels, servePrefillTiles in serve_shape.go, against the
// census: each kernel the table names is an entry of every build of
// serve.cu, and compiles on every target without a spill or a stack
// frame and below shapeRegisterCeiling registers. The kernels take the group
// at run time, so one record per head dim covers every group the table
// tiles.
func TestServePrefillTiles(t *testing.T) {
	tiles, err := servePrefillTiles()
	if err != nil {
		t.Fatal(err)
	}
	if len(tiles) == 0 {
		t.Fatal("servePrefillTiles names no kernels")
	}
	_, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatalf("%v; %s", err, rerecord)
	}
	rows := make(map[string]bool)
	for _, k := range exServeKernels() {
		rows[k.entry] = true
	}
	for _, hd := range slices.Sorted(maps.Keys(tiles)) {
		name := tiles[hd]
		if !slices.Contains(shapeHeadDims, hd) {
			t.Errorf("head dim %d (%s) is not in the shape matrix", hd, name)
		}
		if !rows[name] {
			t.Errorf("head dim %d: %s is not an entry of exServeKernels", hd, name)
		}
		for _, key := range serveUnitKeys() {
			r := recs[key]
			if r == nil {
				t.Fatalf("%s not in the census; %s", key, rerecord)
			}
			rep, err := isaptx.ParsePTXASInfo(strings.NewReader(strings.Join(r.PTXAS, "\n") + "\n"))
			if err != nil {
				t.Fatal(err)
			}
			_, arch, _ := strings.Cut(key, "@")
			f := rep.Lookup(name, arch)
			switch {
			case f == nil:
				t.Errorf("%s: no entry %s; %s", key, name, rerecord)
			case f.StackFrame > 0 || f.Spills():
				t.Errorf("%s: %s, head dim %d: %d bytes stack frame, %d bytes spill stores, %d bytes spill loads", key, name, hd, f.StackFrame, f.SpillStores, f.SpillLoads)
			case f.Registers >= shapeRegisterCeiling:
				t.Errorf("%s: %s, head dim %d: %d registers, at or above the ceiling of %d", key, name, hd, f.Registers, shapeRegisterCeiling)
			default:
				t.Logf("%s head dim %d: %d registers, %d bytes static smem, no spills", key, hd, f.Registers, f.SharedMem)
			}
		}
	}
}

// serveUnitKeys returns the census keys of every build of serve.cu the
// inventory compiles, on each target.
func serveUnitKeys() []string {
	var keys []string
	for _, u := range units() {
		if !strings.HasPrefix(u.name, "ex-llama-infer/serve") {
			continue
		}
		src, err := u.source()
		if err != nil || !strings.Contains(src, "ServePrefillAttention(") {
			continue
		}
		for _, arch := range u.archs {
			keys = append(keys, u.name+"@"+arch)
		}
	}
	return keys
}

// servePrefillTiles returns the head dims and kernel names of the map
// literal servePrefillTiles in llama-infer's serve_shape.go.
func servePrefillTiles() (map[int]string, error) {
	path := filepath.Join(root, exLlama, "serve_shape.go")
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
	if err != nil {
		return nil, err
	}
	var lit *ast.CompositeLit
	ast.Inspect(f, func(n ast.Node) bool {
		if v, ok := n.(*ast.ValueSpec); ok && len(v.Names) == 1 && v.Names[0].Name == "servePrefillTiles" && len(v.Values) == 1 {
			lit, _ = v.Values[0].(*ast.CompositeLit)
		}
		return lit == nil
	})
	if lit == nil {
		return nil, fmt.Errorf("%s: no map literal servePrefillTiles", path)
	}
	m := make(map[int]string)
	for _, e := range lit.Elts {
		kv, ok := e.(*ast.KeyValueExpr)
		if !ok {
			return nil, fmt.Errorf("%s: servePrefillTiles element is not key: value", path)
		}
		k, ok1 := kv.Key.(*ast.BasicLit)
		v, ok2 := kv.Value.(*ast.CompositeLit)
		if !ok1 || !ok2 || len(v.Elts) == 0 {
			return nil, fmt.Errorf("%s: servePrefillTiles element is not an int key and a struct literal", path)
		}
		name, ok := v.Elts[0].(*ast.BasicLit)
		if !ok || name.Kind != token.STRING {
			return nil, fmt.Errorf("%s: servePrefillTiles[%s] does not start with the kernel's name", path, k.Value)
		}
		hd, err := strconv.Atoi(k.Value)
		if err != nil {
			return nil, err
		}
		if m[hd], err = strconv.Unquote(name.Value); err != nil {
			return nil, err
		}
	}
	return m, nil
}
