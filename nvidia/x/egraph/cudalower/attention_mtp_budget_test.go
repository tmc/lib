package cudalower

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacompilecheck"
)

var (
	recordMTPCensus = flag.String("record-mtp-census", "", "compile the MTP attention budget TUs with nvcc into testdata/mtp_census.json, recording `image` as where they ran")
	mtpSASSDir      = flag.String("mtp-sass-dir", "", "with -record-mtp-census, write each kernel's SASS to `dir`")
)

// mtpCensus is the census of the MTP attention TUs, recorded by
// testdata/mtp_census_gen.sh in the pinned CUDA image.
const mtpCensus = "testdata/mtp_census.json"

// An mtpBudget is the resource budget of one MTP attention kernel on one
// target: registers and static shared memory (the kernel's smask) as
// ptxas reports them, no stack or spills, and the dynamic shared memory
// its launcher requests, from [mtpTU].
type mtpBudget struct {
	name      string // config in mtpBudgetConfigs
	arch      string
	registers int
	sharedMem int

	// refused, if set, is the violation Check must report: the kernel
	// does not meet its budget, and the test holds that refusal until
	// the kernel is fixed.
	refused string
}

// mtpBudgetConfigs are the MTPPagedAttention configurations that code in
// the tree builds: specdecode's flight buckets (32/8 heads, HeadDim 128,
// FP8 KV and WGMMA from two draft tokens on), layer_sm100's (Swizzle
// always; WGMMA only with FP8 KV), and the HeadDim 256 warp kernel whose
// 96 KiB is the largest the warp path asks for, under sm_121a's 99 KiB.
var mtpBudgetConfigs = map[string]MTPPagedAttention{
	"flight_q1": {Name: "mtp_flight_q1", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 64,
		QTokensPerSeq: 1, Swizzle: true},
	"flight_q4_wgmma": {Name: "mtp_flight_q4", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 64,
		QTokensPerSeq: 4, KVFP8: true, Swizzle: true, WGMMA: true},
	"flight_q16_wgmma": {Name: "mtp_flight_q16", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 64,
		QTokensPerSeq: 16, KVFP8: true, Swizzle: true, WGMMA: true},
	"layer_bf16_gate_q4": {Name: "mtp_layer_q4", NumHeads: 32, KVHeads: 8, HeadDim: 128, PageSize: 16, MaxPages: 256,
		QTokensPerSeq: 4, Gate: true, Swizzle: true},
	"warp_fp8_d256_rows64": {Name: "mtp_d256_rows64", NumHeads: 8, KVHeads: 1, HeadDim: 256, PageSize: 16, MaxPages: 8,
		QTokensPerSeq: 8, KVFP8: true, Swizzle: true},
}

// mtpBudgets are the recorded budgets, with CUDA 13.5. The WGMMA
// kernels are sm_90a only, and they spill: at 255 registers ptxas puts a
// 7824-byte stack frame and 8760 bytes of spill stores under them, the
// same before the layout fix, so Check refuses them.
var mtpBudgets = []mtpBudget{
	{name: "flight_q1", arch: "sm_90a", registers: 40, sharedMem: 16},
	{name: "flight_q1", arch: "sm_100a", registers: 48, sharedMem: 16},
	{name: "flight_q1", arch: "sm_121a", registers: 48, sharedMem: 16},
	{name: "flight_q4_wgmma", arch: "sm_90a", registers: 255, sharedMem: 32, refused: "8760 bytes spill stores, budget 0"},
	{name: "flight_q16_wgmma", arch: "sm_90a", registers: 255, sharedMem: 128, refused: "8760 bytes spill stores, budget 0"},
	{name: "layer_bf16_gate_q4", arch: "sm_90a", registers: 64, sharedMem: 32},
	{name: "layer_bf16_gate_q4", arch: "sm_100a", registers: 64, sharedMem: 32},
	{name: "layer_bf16_gate_q4", arch: "sm_121a", registers: 64, sharedMem: 32},
	{name: "warp_fp8_d256_rows64", arch: "sm_90a", registers: 232, sharedMem: 64},
	{name: "warp_fp8_d256_rows64", arch: "sm_121a", registers: 206, sharedMem: 64},
}

var mtpLauncherSmem = regexp.MustCompile(`constexpr int smem = (\d+);`)

// mtpTU returns the translation unit of config name for arch, and the
// dynamic shared memory its launcher requests, which must equal
// SharedBytes.
func mtpTU(t *testing.T, name, arch string) (*cudacompilecheck.TU, int) {
	t.Helper()
	a, ok := mtpBudgetConfigs[name]
	if !ok {
		t.Fatalf("no MTP config %q", name)
	}
	src, err := a.Source()
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	m := mtpLauncherSmem.FindStringSubmatch(src)
	if m == nil {
		t.Fatalf("%s: launcher requests no dynamic shared memory", name)
	}
	dyn, _ := strconv.Atoi(m[1])
	if dyn != a.SharedBytes() {
		t.Fatalf("%s: launcher requests %d bytes, SharedBytes %d", name, dyn, a.SharedBytes())
	}
	return &cudacompilecheck.TU{
		Source: []byte(src),
		Arch:   arch,
		Flags:  []string{"-std=c++20", "-O3"},
	}, dyn
}

// mtpCensusFile is testdata/mtp_census.json, recorded by
// testdata/mtp_census_gen.sh in the pinned CUDA image: for each kernel of
// mtpBudgets, only what TestMTPAttentionBudgets checks. The SASS is kept
// as a digest, so that a toolkit or emitter change shows in the census
// diff by name; the recorder can write the text to a local directory.
type mtpCensusFile struct {
	Toolkit string      `json:"toolkit"` // nvcc's release line
	Image   string      `json:"image"`   // the image it ran in
	Kernels []mtpRecord `json:"kernels"`
}

// An mtpRecord is one kernel of the census.
type mtpRecord struct {
	Config string   `json:"config"` // key of mtpBudgetConfigs
	Arch   string   `json:"arch"`
	Flags  []string `json:"flags"`
	Source string   `json:"source_sha256"` // of the compiled text

	// DynamicSharedMem is the dynamic shared memory the launcher requests.
	DynamicSharedMem int `json:"dynamic_shared_mem"`

	// PTXAS is ptxas -v's report: its lines from the first "ptxas" line
	// on, without the front end's diagnostics before it or the
	// compile-time lines. It carries the registers, stack frame, spills
	// and static shared memory of each function, and the target.
	PTXAS []string `json:"ptxas"`

	SASS string `json:"sass_sha256"` // of nvdisasm -c output
}

// readMTPCensus reads the census, keyed by config and arch.
func readMTPCensus(t *testing.T) (*mtpCensusFile, map[string]*mtpRecord) {
	t.Helper()
	data, err := os.ReadFile(mtpCensus)
	if err != nil {
		t.Fatalf("%v; record with sh x/egraph/cudalower/testdata/mtp_census_gen.sh from nvidia/", err)
	}
	var c mtpCensusFile
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		t.Fatalf("%s: %v", mtpCensus, err)
	}
	recs := make(map[string]*mtpRecord)
	for i := range c.Kernels {
		r := &c.Kernels[i]
		k := r.Config + "/" + r.Arch
		if recs[k] != nil {
			t.Fatalf("%s: %s recorded twice", mtpCensus, k)
		}
		recs[k] = r
	}
	return &c, recs
}

// mtpResult returns the recorded result of tu, compiled for config name.
// A kernel whose emitted source changed since the census was recorded
// fails by name, not with a skip.
func mtpResult(t *testing.T, c *mtpCensusFile, recs map[string]*mtpRecord, name string, tu *cudacompilecheck.TU, dyn int) *cudacompilecheck.Result {
	t.Helper()
	const rerecord = "re-record with sh x/egraph/cudalower/testdata/mtp_census_gen.sh from nvidia/"
	r := recs[name+"/"+tu.Arch]
	if r == nil {
		t.Fatalf("%s/%s: not in %s; %s", name, tu.Arch, mtpCensus, rerecord)
	}
	if src := sha256Hex(tu.Source); r.Source != src {
		t.Fatalf("%s/%s: emitted source sha256 %s, census %s; %s", name, tu.Arch, src, r.Source, rerecord)
	}
	if !slices.Equal(r.Flags, tu.Flags) {
		t.Fatalf("%s/%s: flags %q, census %q; %s", name, tu.Arch, tu.Flags, r.Flags, rerecord)
	}
	if r.DynamicSharedMem != dyn {
		t.Fatalf("%s/%s: launcher requests %d bytes, census %d; %s", name, tu.Arch, dyn, r.DynamicSharedMem, rerecord)
	}
	return &cudacompilecheck.Result{
		Toolkit: c.Toolkit,
		Arch:    r.Arch,
		Flags:   r.Flags,
		Source:  r.Source,
		PTXAS:   []byte(strings.Join(r.PTXAS, "\n") + "\n"),
		Cached:  true,
	}
}

// ptxasReport returns the lines of nvcc's output that are ptxas's
// report, as mtpRecord.PTXAS holds them.
func ptxasReport(out []byte) []string {
	var lines []string
	for line := range strings.Lines(string(out)) {
		line = strings.TrimRight(line, "\n")
		if lines == nil && !strings.HasPrefix(line, "ptxas") {
			continue
		}
		if strings.HasPrefix(line, "ptxas info    : Compile time = ") {
			continue
		}
		lines = append(lines, line)
	}
	return lines
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// mtpEntry returns the mangled name of config a's kernel among the
// entry functions ptxas reported.
func mtpEntry(t *testing.T, a MTPPagedAttention, rep *cudacompilecheck.Report) string {
	t.Helper()
	prefix := fmt.Sprintf("_Z%d%s", len(a.Name), a.Name)
	var names []string
	for _, f := range rep.PTXAS.Functions() {
		if f.Entry && strings.HasPrefix(f.Name, prefix) {
			names = append(names, f.Name)
		}
	}
	if len(names) != 1 {
		t.Fatalf("%s: entry functions %q, want one %s...", a.Name, names, prefix)
	}
	return names[0]
}

// TestMTPAttentionBudgets checks each MTP attention kernel the tree
// builds against its budget with [cudacompilecheck.CheckTU], replaying
// the recorded census: its registers, no stack or spills, its static
// shared memory, and its static plus dynamic shared memory against the
// target's limits.
func TestMTPAttentionBudgets(t *testing.T) {
	c, recs := readMTPCensus(t)
	if len(recs) != len(mtpBudgets) {
		t.Errorf("%s records %d kernels, mtpBudgets %d; re-record with sh x/egraph/cudalower/testdata/mtp_census_gen.sh from nvidia/", mtpCensus, len(recs), len(mtpBudgets))
	}
	for _, b := range mtpBudgets {
		t.Run(b.name+"/"+b.arch, func(t *testing.T) {
			a := mtpBudgetConfigs[b.name]
			tu, dyn := mtpTU(t, b.name, b.arch)
			res := mtpResult(t, c, recs, b.name, tu, dyn)
			rep, _ := cudacompilecheck.Check(tu, res)
			if rep == nil {
				t.Fatal("Check returned no report")
			}
			entry := mtpEntry(t, a, rep)
			budget := cudacompilecheck.Budget{
				Registers:        b.registers,
				SharedMem:        b.sharedMem,
				DynamicSharedMem: dyn,
			}
			tu.Budgets = map[string]cudacompilecheck.Budget{entry: budget}
			_, err := cudacompilecheck.Check(tu, res)
			switch {
			case b.refused == "" && err != nil:
				t.Fatal(err)
			case b.refused != "" && (err == nil || !strings.Contains(err.Error(), b.refused)):
				t.Fatalf("Check = %v, want the refusal %q", err, b.refused)
			case b.refused != "":
				t.Logf("refused: %v", err)
			}

			// Controls: the same kernel must be refused one register
			// fewer, one byte less static shared memory, and dynamic
			// shared memory one byte past the target's opt-in limit, so
			// the budgets read this kernel's numbers.
			_, optin, err := cudacompilecheck.SharedLimits(b.arch)
			if err != nil {
				t.Fatal(err)
			}
			controls := []struct {
				name string
				b    cudacompilecheck.Budget
				want string
			}{
				{"registers", cudacompilecheck.Budget{Registers: b.registers - 1, SharedMem: budget.SharedMem, DynamicSharedMem: dyn}, "registers, budget"},
				{"static smem", cudacompilecheck.Budget{Registers: b.registers, SharedMem: budget.SharedMem - 1, DynamicSharedMem: dyn}, "bytes smem, budget"},
				{"opt-in", cudacompilecheck.Budget{Registers: b.registers, SharedMem: budget.SharedMem, DynamicSharedMem: optin - budget.SharedMem + 1}, "opt-in limit per block of " + b.arch},
			}
			for _, c := range controls {
				tu.Budgets = map[string]cudacompilecheck.Budget{entry: c.b}
				_, err := cudacompilecheck.Check(tu, res)
				if err == nil || !strings.Contains(err.Error(), c.want) {
					t.Errorf("control %s: Check = %v, want an error containing %q", c.name, err, c.want)
				}
			}
		})
	}
}

// TestRecordMTPCensus compiles the MTP attention budget TUs with a real
// nvcc into testdata/mtp_census.json, and with -mtp-sass-dir writes
// their SASS there. testdata/mtp_census_gen.sh runs it in the pinned
// CUDA image.
func TestRecordMTPCensus(t *testing.T) {
	if *recordMTPCensus == "" {
		t.Skip("-record-mtp-census not set")
	}
	c := mtpCensusFile{Image: *recordMTPCensus}
	tc := &cudacompilecheck.Toolchain{}
	for _, b := range mtpBudgets {
		tu, dyn := mtpTU(t, b.name, b.arch)
		res, err := tc.Compile(context.Background(), tu)
		if err != nil {
			t.Fatalf("%s/%s: %v", b.name, b.arch, err)
		}
		if c.Toolkit == "" {
			c.Toolkit = res.Toolkit
		} else if c.Toolkit != res.Toolkit {
			t.Fatalf("%s/%s: toolkit %q, earlier %q", b.name, b.arch, res.Toolkit, c.Toolkit)
		}
		if src := sha256Hex(tu.Source); res.Source != src {
			t.Fatalf("%s/%s: compiled text sha256 %s, source %s", b.name, b.arch, res.Source, src)
		}
		r := mtpRecord{
			Config:           b.name,
			Arch:             b.arch,
			Flags:            tu.Flags,
			Source:           res.Source,
			DynamicSharedMem: dyn,
			PTXAS:            ptxasReport(res.PTXAS),
			SASS:             sha256Hex(res.SASS),
		}
		if len(r.PTXAS) == 0 {
			t.Fatalf("%s/%s: no ptxas report in nvcc output:\n%s", b.name, b.arch, res.PTXAS)
		}
		c.Kernels = append(c.Kernels, r)
		if *mtpSASSDir != "" {
			path := filepath.Join(*mtpSASSDir, b.name+"."+b.arch+".sass")
			if err := os.WriteFile(path, res.SASS, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		rep, _ := cudacompilecheck.Check(tu, res)
		if rep != nil {
			for _, f := range rep.PTXAS.Functions() {
				if f.Entry {
					t.Logf("%s/%s: %s: %+v", b.name, b.arch, f.Name, cudacompilecheck.BudgetOf(f))
				}
			}
		}
	}
	data, err := json.MarshalIndent(c, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mtpCensus, append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}
