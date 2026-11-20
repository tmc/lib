package budget

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	isaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
)

var (
	recordImage = flag.String("record", "", "compile the inventory with nvcc into the census, recording `image` as where it ran")
	recordUnits = flag.String("record-units", "", "with -record, compile only the units whose names match `regexp`, merging them into the census")
	censusPath  = flag.String("census", census, "read the census from `file`")
	recordOut   = flag.String("record-out", census, "with -record, write the census to `file`")
	recordJobs  = flag.Int("record-jobs", 2, "with -record, run `n` compilations at once")
	sassDir     = flag.String("sass-dir", "", "with -record, write each unit's SASS, and an NVRTC unit's cubin, to `dir`")
	ptxDir      = flag.String("ptx-dir", "", "with -record, write each unit's PTX to `dir`, as ptxast's corpus (see ptxast/testdata/gencorpus.sh)")
)

// census is the recorded compiler output for the inventory, one JSON
// record per line, written by testdata/census_gen.sh in the pinned CUDA
// image. Do not edit it by hand.
const census = "testdata/census.jsonl"

const rerecord = "re-record with sh x/compile/budget/testdata/census_gen.sh from nvidia/"

// root is the repository root, relative to this package.
const root = "../../../.."

// The shipping targets. Code that runs through NVRTC targets the device it
// finds, as nvrtcx.NativeTarget names it.
const (
	sm90a  = "sm_90a"  // H100, H200
	sm100a = "sm_100a" // B200, GB200
	sm103a = "sm_103a" // B300, GB300
	sm121a = "sm_121a" // GB10
)

// allArchs are the targets a unit ships on unless it needs features only
// some of them have.
var allArchs = []string{sm90a, sm100a, sm121a}

// A unit is one translation unit the tree compiles at run time, through
// NVRTC or an emitter, and the targets it ships on.
type unit struct {
	name  string   // census key, "pkg/what"
	archs []string // targets
	flags []string // nvcc flags equivalent to the run-time compile

	// source returns the compiled text. For a file it reads the file
	// under root; for an emitter it calls the emitter with the
	// configuration the tree builds.
	source func() (string, error)

	kernels []kernel

	// exceptions are the functions that spill or use a stack frame on a
	// target, keyed by "arch function". Each records its frame and spills
	// exactly; the test refuses any other size, larger or smaller, and an
	// exception for a function that no longer uses a frame or spills.
	exceptions map[string]exception

	// refusal, if set, is what the compiler says refusing the unit: the
	// census must record a refusal containing it. The unit is a shipped
	// configuration that does not compile, held by name until it does.
	refusal string

	// nvrtc, if set, is how the tree compiles the unit with NVRTC at
	// run time. The census compiles it the same way, through
	// nvrtcx.Compile, then runs ptxas -v on the PTX; flags must be nil,
	// since the options come from nvrtc.
	nvrtc *nvrtcProgram

	// maxText, if not zero, is the most text bytes any entry function
	// of the unit may have on any target.
	maxText int

	// cooperative reports that every block of the unit's kernels runs
	// every stage, as a cooperative megakernel's do, so each SM group
	// executes the whole per-step body; otherwise stages may own block
	// ranges. See testdata/stages.json.
	cooperative bool

	// findings are the functions the test refuses for any other reason,
	// keyed and checked as exceptions are: a static shared memory limit
	// exceeded, a launch that requests other than the kernel declares, a
	// block that does not fit. Each is a defect recorded, not fixed.
	findings map[string]string
}

// An exception is the stack frame and spills, in bytes, that ptxas gives
// a function on one target, as the census records them, and why.
type exception struct {
	frame  int // stack frame
	stores int // spill stores
	loads  int // spill loads
	why    string
}

// exceptionsOn returns e for each function on each of archs.
func exceptionsOn(archs []string, e exception, fns ...string) map[string]exception {
	m := make(map[string]exception)
	for _, arch := range archs {
		for _, fn := range fns {
			m[arch+" "+fn] = e
		}
	}
	return m
}

// mergeExceptions returns the union of ms, which must not share a key.
func mergeExceptions(ms ...map[string]exception) map[string]exception {
	m := make(map[string]exception)
	for _, x := range ms {
		for k, e := range x {
			if _, ok := m[k]; ok {
				panic("exception " + k + " listed twice")
			}
			m[k] = e
		}
	}
	return m
}

// A kernel is one entry function of a unit and how the tree launches it.
type kernel struct {
	// entry is the name as ptxas reports it: the extern "C" name, or the
	// mangled one. It matches by entryKey, so nvcc's and NVRTC's manglings
	// of a 64-bit integer parameter name the same row.
	entry string

	// block is the threads per block the launcher uses, or the largest
	// it uses; zero means the launcher takes it from its caller.
	block int

	// smem is the dynamic shared memory, in bytes, that the launcher
	// requests, and declared is what the kernel declares it needs: the
	// emitter's own size, or the size the source defines. The test
	// requires them equal. Where the inventory can, it takes both from
	// code rather than writing numbers down.
	smem     int
	declared int

	// launcher is where the launch is: path and function. For an entry
	// that nothing launches it is "none: " and why; such an entry has no
	// request, and whether it uses dynamic shared memory goes unchecked.
	launcher string
}

// A site is a file in the repository that declares kernels. Exactly one
// of units, skip and gap is set.
type site struct {
	n     int      // occurrences of __global__ in the file
	units []string // the units that compile its kernels
	skip  string   // why its kernels need no unit: "<kind>: <detail>", kind from skipKinds
	gap   string   // why its shipped kernels have no unit yet
}

// skipKinds are the reasons a site's kernels need no census unit. A kernel
// the tree compiles outside tests is shipped: it has a unit, or it is a gap.
var skipKinds = []string{
	"not a kernel",                        // the text is in a comment, string or pattern
	"test-only",                           // only tests compile it
	"not built by any non-test code path", // exported, but nothing outside tests compiles it
	"user-supplied",                       // the tool compiles what its caller gives it
	"host-only",                           // run on the CPU by an emulator, never compiled for a device
}

// units returns the inventory.
func units() []unit {
	return slices.Concat(llamaInferUnits(), cudalowerUnits(), cfg6Units(), egraphUnits(), egserveUnits(), cudaUnits(), otherUnits(), ds4Units(), mkUnits(), mkGenInventory(), exampleSmallUnits(), breakoutUnits(), qwenUnits(), cudafuseUnits(), cmdUnits(), cudareduceUnits(), mtpUnits())
}

// sites returns the kernel sites, by path under root.
func sites(t *testing.T) map[string]site {
	t.Helper()
	all := make(map[string]site)
	for _, m := range []map[string]site{llamaInferSites, cudalowerSites, egraphSites, cudaSites, otherSites, ds4Sites, mkSites, mkGenSites(), exampleSmallSites, breakoutSites, cmdSites} {
		for path, s := range m {
			if _, ok := all[path]; ok {
				t.Errorf("site %s listed twice", path)
			}
			all[path] = s
		}
	}
	return all
}

// kernelFile reports whether TestKernelSites reads a file by its name:
// Go outside tests, and CUDA or C++ sources and headers.
func kernelFile(name string) bool {
	switch filepath.Ext(name) {
	case ".go":
		return !strings.HasSuffix(name, "_test.go")
	case ".cu", ".cuh", ".h", ".hpp":
		return true
	}
	return false
}

// gapKernels is the count of __global__ in gap sites, by area (see
// areaOf). It is a ratchet: covering a gap lowers an area's count, and a
// new gap is a visible edit here. An area with no gaps has no entry.
var gapKernels = map[string]int{
	"examples/mk":     5,
	"nvidia/x/fabric": 2,
	"nvidia/x/nn":     11,
	"nvidia/x/tile":   2,
}

var globalRE = regexp.MustCompile(`\b__global__\b`)

// TestKernelSites checks that every file in the repository declaring a
// kernel, outside tests, testdata and dot directories, is listed in the
// sites with its count of __global__, and that each site is compiled by a
// unit, skipped for one of skipKinds, or a gap. A new kernel, or a new file
// of them, fails here by path. It logs the coverage: kernels compiled by a
// unit, gaps, and skipped.
func TestKernelSites(t *testing.T) {
	want := sites(t)
	byName := make(map[string]bool)
	for _, u := range units() {
		byName[u.name] = true
	}
	got, err := scanKernels(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range sortedKeys(got) {
		s, ok := want[path]
		switch {
		case !ok:
			t.Errorf("%s declares %d kernels and is not in the inventory; add a unit that compiles it, or a site that skips it with a reason", path, got[path])
		case s.n != got[path]:
			t.Errorf("%s has %d __global__, inventory %d; add the new kernels to a unit and update the site", path, got[path], s.n)
		}
	}
	type tally struct{ covered, gap, skipped int }
	areas := make(map[string]*tally)
	for _, path := range sortedKeys(want) {
		s := want[path]
		if _, ok := got[path]; !ok {
			t.Errorf("site %s declares no kernels; remove it", path)
		}
		set := 0
		for _, b := range []bool{len(s.units) > 0, s.skip != "", s.gap != ""} {
			if b {
				set++
			}
		}
		if set != 1 {
			t.Errorf("site %s: want exactly one of units, skip and gap, have %d", path, set)
		}
		a := areas[areaOf(path)]
		if a == nil {
			a = new(tally)
			areas[areaOf(path)] = a
		}
		switch {
		case len(s.units) > 0:
			a.covered += s.n
		case s.gap != "":
			a.gap += s.n
		case s.skip != "":
			a.skipped += s.n
			kind, _, _ := strings.Cut(s.skip, ":")
			if !slices.Contains(skipKinds, kind) {
				t.Errorf("site %s: skip kind %q is not one of skipKinds; a shipped kernel with no unit is a gap", path, kind)
			}
		}
		for _, u := range s.units {
			if !byName[u] {
				t.Errorf("site %s: no unit %q", path, u)
			}
		}
	}
	var sum tally
	var b strings.Builder
	fmt.Fprintf(&b, "__global__ occurrences by area: shipped = covered + gap\n%-40s %7s %7s %7s %7s\n", "area", "shipped", "covered", "gap", "skipped")
	for _, name := range sortedKeys(areas) {
		a := areas[name]
		sum.covered += a.covered
		sum.gap += a.gap
		sum.skipped += a.skipped
		if a.covered+a.gap > 0 {
			fmt.Fprintf(&b, "%-40s %7d %7d %7d %7d\n", name, a.covered+a.gap, a.covered, a.gap, a.skipped)
		}
		if want := gapKernels[name]; a.gap != want {
			t.Errorf("area %s: gap sites hold %d __global__, gapKernels has %d; cover the kernels, or update gapKernels", name, a.gap, want)
		}
	}
	for _, name := range sortedKeys(gapKernels) {
		if areas[name] == nil {
			t.Errorf("gapKernels: area %s has no sites; remove it", name)
		}
	}
	fmt.Fprintf(&b, "%-40s %7d %7d %7d %7d (areas with nothing shipped not listed)", "total", sum.covered+sum.gap, sum.covered, sum.gap, sum.skipped)
	t.Log(b.String())
}

// areaOf returns the area a site's path belongs to, for the coverage
// table: the package directory under nvidia/x, the program directory under
// examples/nvidia, and otherwise the first two path elements.
func areaOf(path string) string {
	parts := strings.Split(path, "/")
	n := 2
	switch {
	case len(parts) > 3 && parts[0] == "nvidia" && parts[1] == "x",
		len(parts) > 3 && parts[0] == "examples" && parts[1] == "nvidia":
		n = 3
	}
	return strings.Join(parts[:min(n, len(parts)-1)], "/")
}

// scanKernels returns the count of __global__ in each kernel file under
// dir, by slash path relative to dir.
func scanKernels(dir string) (map[string]int, error) {
	got := make(map[string]int)
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		name := d.Name()
		if d.IsDir() {
			if path != dir && (name == "testdata" || strings.HasPrefix(name, ".")) {
				return filepath.SkipDir
			}
			return nil
		}
		if !kernelFile(name) {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if n := len(globalRE.FindAllIndex(data, -1)); n > 0 {
			rel, err := filepath.Rel(dir, path)
			if err != nil {
				return err
			}
			got[filepath.ToSlash(rel)] = n
		}
		return nil
	})
	return got, err
}

// A record is one unit compiled for one target.
type record struct {
	Unit   string   `json:"unit"`
	Arch   string   `json:"arch"`
	Flags  []string `json:"flags"`
	Source string   `json:"source_sha256"` // of the compiled text; see unit.digest

	// NVRTC is the release of the NVRTC that compiled an NVRTC unit, as
	// nvrtcVersion reports it: "13.5".
	NVRTC string `json:"nvrtc,omitempty"`

	// PTXAS is ptxas -v's report, from its first line on, without the
	// compile-time lines: each function's registers, stack frame, spills
	// and static shared memory.
	PTXAS []string `json:"ptxas,omitempty"`

	// Smem is the dynamic shared memory each entry's launcher requests.
	Smem map[string]int `json:"dynamic_shared_mem,omitempty"`

	// Extern says, for every entry function of the PTX that ptxas
	// assembled, whether the entry uses dynamic shared memory: whether
	// it, or a function it calls, refers to an .extern .shared array
	// (see ptxDynamicShared).
	Extern map[string]bool `json:"extern_shared,omitempty"`

	// Text is the text bytes of every function in the cubin, the size of
	// its .text section (cudacompilecheck.TextBytes).
	Text map[string]int `json:"text_bytes,omitempty"`

	SASS string `json:"sass_sha256,omitempty"` // of nvdisasm -c output

	// Error is the compiler's refusal, if it refused the unit.
	Error string `json:"error,omitempty"`

	// Image is where the unit was compiled, when that is not where the
	// header says: a unit recorded with -record-units on a host with
	// the census toolkit installed (testdata/native_gen.sh), merged
	// into a census the image recorded. The toolkit must be the
	// header's either way.
	Image string `json:"image,omitempty"`
}

// A header is the first line of the census.
type header struct {
	Toolkit string `json:"toolkit"` // nvcc's release line
	Image   string `json:"image"`   // where it ran
}

func (r *record) key() string { return r.Unit + "@" + r.Arch }

// readCensus reads a census file, keyed by unit@arch.
func readCensus(path string) (*header, map[string]*record, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 64<<20)
	var h *header
	recs := make(map[string]*record)
	for n := 1; sc.Scan(); n++ {
		dec := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		dec.DisallowUnknownFields()
		if h == nil {
			h = new(header)
			if err := dec.Decode(h); err != nil {
				return nil, nil, fmt.Errorf("%s:%d: %w", path, n, err)
			}
			continue
		}
		r := new(record)
		if err := dec.Decode(r); err != nil {
			return nil, nil, fmt.Errorf("%s:%d: %w", path, n, err)
		}
		if recs[r.key()] != nil {
			return nil, nil, fmt.Errorf("%s:%d: %s recorded twice", path, n, r.key())
		}
		recs[r.key()] = r
	}
	if err := sc.Err(); err != nil {
		return nil, nil, err
	}
	if h == nil {
		return nil, nil, fmt.Errorf("%s: empty", path)
	}
	return h, recs, nil
}

// TestKernelBudgets checks every unit of the inventory, on every target
// it ships on, against the census: no function may use a stack frame or
// spill unless the unit records the exception, every entry function has
// a kernel row and every row an entry, and each launch's dynamic shared
// memory equals what the kernel declares and fits the target with the
// kernel's static shared memory and its registers.
func TestKernelBudgets(t *testing.T) {
	h, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatalf("%v; %s", err, rerecord)
	}
	seen := make(map[string]bool)
	var refused []string
	var mu sync.Mutex
	for _, u := range units() {
		for _, arch := range u.archs {
			key := u.name + "@" + arch
			if seen[key] {
				t.Errorf("%s inventoried twice", key)
				continue
			}
			seen[key] = true
			t.Run(u.name+"/"+arch, func(t *testing.T) {
				r := checkUnit(t, h, recs[key], u, arch)
				mu.Lock()
				refused = append(refused, r...)
				mu.Unlock()
			})
		}
	}
	for _, key := range sortedKeys(recs) {
		if !seen[key] {
			t.Errorf("%s: in %s but not in the inventory; %s", key, census, rerecord)
		}
	}
	slices.Sort(refused)
	for _, r := range refused {
		t.Logf("refused, as the inventory expects: %s", r)
	}
}

// checkUnit checks unit u on arch against its record, and returns the
// refusals the unit's exceptions and findings expect.
func checkUnit(t testing.TB, h *header, r *record, u unit, arch string) []string {
	t.Helper()
	src, err := u.source()
	if err != nil {
		t.Fatalf("source: %v", err)
	}
	sum, err := u.digest(src)
	if err != nil {
		t.Fatalf("source: %v", err)
	}
	flags, err := u.flagsOn(arch, src)
	if err != nil {
		t.Fatalf("flags: %v", err)
	}
	if r == nil {
		t.Fatalf("not in %s; %s", census, rerecord)
	}
	wantNVRTC := ""
	if u.nvrtc != nil {
		wantNVRTC = toolkitRelease(h.Toolkit)
	}
	switch {
	case r.Source != sum:
		t.Fatalf("source sha256 %s, census %s; %s", sum, r.Source, rerecord)
	case !slices.Equal(r.Flags, flags):
		t.Fatalf("flags %q, census %q; %s", flags, r.Flags, rerecord)
	case r.NVRTC != wantNVRTC:
		t.Fatalf("census records NVRTC %q, want %q, the release of the census toolkit (%s); %s", r.NVRTC, wantNVRTC, h.Toolkit, rerecord)
	case u.refusal != "" && !strings.Contains(r.Error, u.refusal):
		t.Fatalf("census records no refusal containing %q; got %q", u.refusal, r.Error)
	case u.refusal != "":
		return []string{fmt.Sprintf("%s/%s: the compiler refuses it: %s", u.name, arch, u.refusal)}
	case r.Error != "":
		t.Fatalf("the compiler refused the unit:\n%s", r.Error)
	}
	tu := &TU{Source: []byte(src), Arch: arch, Flags: flags}
	res := &Result{
		Toolkit: h.Toolkit,
		Arch:    arch,
		Flags:   r.Flags,
		Source:  r.Source,
		PTXAS:   []byte(strings.Join(r.PTXAS, "\n") + "\n"),
		Cached:  true,
	}
	rep, _ := Check(tu, res)
	if rep == nil {
		t.Fatal("Check parsed no report")
	}

	// Kernel rows, exceptions, findings and the census's dynamic shared
	// memory are keyed by entryKey, so a row matches the function whichever
	// compiler mangled its name.
	rows := make(map[string]kernel)
	for _, k := range u.kernels {
		key := entryKey(k.entry)
		if _, ok := rows[key]; ok {
			t.Errorf("kernel %s listed twice", k.entry)
		}
		rows[key] = k
	}
	exceptions := make(map[string]exception)
	for key, e := range u.exceptions {
		a, fn, _ := strings.Cut(key, " ")
		exceptions[a+" "+entryKey(fn)] = e
	}
	findings := make(map[string]string)
	for key, why := range u.findings {
		a, fn, _ := strings.Cut(key, " ")
		findings[a+" "+entryKey(fn)] = why
	}
	smem := make(map[string]int)
	for fn, n := range r.Smem {
		smem[entryKey(fn)] = n
	}
	// problems are the refusals of each function, which an exception
	// or a finding may expect.
	problems := make(map[string][]string)
	refuse := func(fn, format string, args ...any) {
		problems[fn] = append(problems[fn], fn+": "+fmt.Sprintf(format, args...))
	}
	all, err := u.text(src)
	if err != nil {
		t.Fatalf("source: %v", err)
	}
	bounds := launchBounds(all)
	tu.Budgets = make(map[string]Budget)
	compiled := make(map[string]bool)
	frames := make(map[string]*isaptx.Function)
	for _, f := range rep.PTXAS.Functions() {
		key := entryKey(f.Name)
		if g := frames[key]; g != nil {
			t.Errorf("%s and %s: two functions with one name key %s", g.Name, f.Name, key)
		}
		frames[key] = f
		b := BudgetOf(f)
		e := exceptions[arch+" "+key]
		b.StackFrame, b.SpillStores, b.SpillLoads = e.frame, e.stores, e.loads
		tu.Budgets[f.Name] = b
		if !f.Entry {
			continue
		}
		compiled[key] = true
		k, ok := rows[key]
		if !ok {
			t.Errorf("%s: entry function with no kernel row", f.Name)
			continue
		}
		b.DynamicSharedMem = k.smem
		tu.Budgets[f.Name] = b
		if smem[key] != k.smem {
			t.Errorf("%s: launcher requests %d bytes dynamic smem, census %d; %s", f.Name, k.smem, smem[key], rerecord)
		}
		if k.launcher == "" {
			t.Errorf("%s: no launcher", f.Name)
		}
		if k.smem != k.declared {
			refuse(f.Name, "launcher (%s) requests %d bytes dynamic smem, kernel declares %d", k.launcher, k.smem, k.declared)
		}
		uses, ok := r.Extern[f.Name]
		switch {
		case !ok:
			t.Errorf("%s: census records no PTX entry for it; %s", f.Name, rerecord)
		case strings.HasPrefix(k.launcher, "none:"):
			// Nothing launches it, so nothing requests.
		case uses && (k.smem == 0 || k.declared == 0):
			refuse(f.Name, "uses dynamic shared memory (its PTX refers to an .extern .shared array), launcher (%s) requests %d bytes, kernel declares %d", k.launcher, k.smem, k.declared)
		case !uses && (k.smem != 0 || k.declared != 0):
			refuse(f.Name, "uses no dynamic shared memory (its PTX refers to no .extern .shared array), launcher (%s) requests %d bytes, kernel declares %d", k.launcher, k.smem, k.declared)
		}
		if err := fitsBlock(f.Registers, k.block); err != nil {
			refuse(f.Name, "%v", err)
		}
		if n, ok := bounds[baseName(f.Name)]; ok && k.block > n {
			refuse(f.Name, "block of %d threads, above its __launch_bounds__(%d)", k.block, n)
		}
		text, ok := r.Text[f.Name]
		switch {
		case !ok:
			t.Errorf("%s: census records no text bytes for it; %s", f.Name, rerecord)
		case u.maxText > 0 && text > u.maxText:
			refuse(f.Name, "%d text bytes, above the unit's budget of %d", text, u.maxText)
		}
	}
	var refused []string
	for _, key := range sortedKeys(u.exceptions) {
		a, fn, _ := strings.Cut(key, " ")
		if a != arch {
			continue
		}
		e := u.exceptions[key]
		f := frames[entryKey(fn)]
		switch {
		case f == nil:
			t.Errorf("exception %q: no function %s; remove the entry", key, fn)
		case f.StackFrame == 0 && f.SpillStores == 0 && f.SpillLoads == 0:
			t.Errorf("exception %q: %s neither spills nor uses a stack frame; remove the entry", key, fn)
		case f.StackFrame != e.frame || f.SpillStores != e.stores || f.SpillLoads != e.loads:
			t.Errorf("exception %q: %s uses %d bytes stack frame, %d bytes spill stores, %d bytes spill loads; the entry records %d, %d, %d",
				key, fn, f.StackFrame, f.SpillStores, f.SpillLoads, e.frame, e.stores, e.loads)
		default:
			refused = append(refused, fmt.Sprintf("%s/%s: %s: %d bytes stack frame, %d bytes spill stores, %d bytes spill loads (%s)",
				u.name, arch, fn, e.frame, e.stores, e.loads, e.why))
		}
	}
	for _, key := range sortedKeys(rows) {
		if !compiled[key] {
			t.Errorf("%s: kernel row names no compiled entry function", rows[key].entry)
		}
	}
	stages, err := censusStages()
	if err != nil {
		t.Fatal(err)
	}
	for _, msg := range checkStageRows(stages[u.name], u, arch, r.Text) {
		t.Errorf("%s", msg)
	}

	_, err = Check(tu, res)
	if err != nil {
		errs := []error{err}
		if j, ok := err.(interface{ Unwrap() []error }); ok {
			errs = j.Unwrap()
		}
		for _, e := range errs {
			fn, _, _ := strings.Cut(e.Error(), ": ")
			problems[fn] = append(problems[fn], e.Error())
		}
	}
	for _, fn := range sortedKeys(problems) {
		for _, e := range problems[fn] {
			why, ok := findings[arch+" "+entryKey(fn)]
			if !ok || stackOrSpillRE.MatchString(e) {
				t.Error(e)
				continue
			}
			refused = append(refused, fmt.Sprintf("%s/%s: %s (%s)", u.name, arch, e, why))
		}
	}
	byKey := make(map[string][]string)
	for fn, ps := range problems {
		byKey[entryKey(fn)] = append(byKey[entryKey(fn)], ps...)
	}
	for _, key := range sortedKeys(u.findings) {
		a, fn, _ := strings.Cut(key, " ")
		if a == arch && !slices.ContainsFunc(byKey[entryKey(fn)], func(e string) bool { return !stackOrSpillRE.MatchString(e) }) {
			t.Errorf("finding %q: %s is no longer refused for it; remove the entry", key, fn)
		}
	}
	return refused
}

var (
	stackOrSpillRE = regexp.MustCompile(`bytes (stack frame|spill stores|spill loads), budget 0$`)
)

// fitsBlock reports whether a block of block threads, each using regs
// registers, fits one SM's 64K-register file and the 1024-thread limit.
// Registers are allocated per warp in units of 256.
func fitsBlock(regs, block int) error {
	if block == 0 {
		return nil
	}
	if block > 1024 {
		return fmt.Errorf("block of %d threads, above 1024", block)
	}
	warps := (block + 31) / 32
	perWarp := (regs*32 + 255) / 256 * 256
	if n := warps * perWarp; n > 65536 {
		return fmt.Errorf("block of %d threads at %d registers needs %d registers, above 65536", block, regs, n)
	}
	return nil
}

// TestRecordKernelCensus compiles the inventory with a real nvcc into the
// census. testdata/census_gen.sh runs it in the pinned CUDA image, and
// testdata/native_gen.sh on a host with the same toolkit installed. A run
// with -record-units keeps the census header and marks each record it
// compiled somewhere other than the header's image with that place.
func TestRecordKernelCensus(t *testing.T) {
	if *recordImage == "" {
		t.Skip("NOT COMPUTED: census not re-recorded; pass -record to rebuild testdata/census.jsonl")
	}
	var filter *regexp.Regexp
	if *recordUnits != "" {
		filter = regexp.MustCompile(*recordUnits)
	}
	h := &header{Image: *recordImage}
	recs := make(map[string]*record)
	if filter != nil {
		if old, prev, err := readCensus(*recordOut); err == nil {
			h, recs = old, prev
		}
	}
	type job struct {
		u    unit
		arch string
	}
	var jobs []job
	keep := make(map[string]bool)
	for _, u := range units() {
		for _, arch := range u.archs {
			keep[u.name+"@"+arch] = true
			if filter == nil || filter.MatchString(u.name) {
				jobs = append(jobs, job{u, arch})
			}
		}
	}
	for key := range recs {
		if !keep[key] {
			delete(recs, key)
		}
	}

	var (
		mu       sync.Mutex
		wg       sync.WaitGroup
		toolkits = make(map[string]bool)
		sem      = make(chan struct{}, max(1, *recordJobs))
		tc       = &Toolchain{}
	)
	ctx := testdeadline.Context(t)
	for _, j := range jobs {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			r := compileUnit(ctx, tc, j.u, j.arch)
			if *recordImage != h.Image {
				r.Image = *recordImage
			}
			mu.Lock()
			defer mu.Unlock()
			if r.toolkit != "" {
				toolkits[r.toolkit] = true
			}
			recs[r.key()] = &r.record
			if r.Error != "" {
				t.Logf("%s: the compiler refused it:\n%s", r.key(), r.Error)
			}
			if *sassDir != "" && r.sass != nil {
				path := filepath.Join(*sassDir, strings.ReplaceAll(j.u.name, "/", "_")+"."+j.arch+".sass")
				if err := os.WriteFile(path, r.sass, 0o644); err != nil {
					t.Error(err)
				}
			}
			if *ptxDir != "" && r.ptx != "" {
				path := filepath.Join(*ptxDir, strings.ReplaceAll(j.u.name, "/", "_")+"."+j.arch+".ptx")
				if err := os.WriteFile(path, []byte(r.ptx), 0o644); err != nil {
					t.Error(err)
				}
			}
			if *sassDir != "" && r.cubin != nil {
				path := filepath.Join(*sassDir, strings.ReplaceAll(j.u.name, "/", "_")+"."+j.arch+".cubin")
				if err := os.WriteFile(path, r.cubin, 0o644); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
	switch len(toolkits) {
	case 0:
		if h.Toolkit == "" {
			t.Fatal("no unit compiled")
		}
	case 1:
		for tk := range toolkits {
			if h.Toolkit != "" && h.Toolkit != tk {
				t.Fatalf("toolkit %q, census %q: re-record everything", tk, h.Toolkit)
			}
			h.Toolkit = tk
		}
	default:
		t.Fatalf("toolkits %q", sortedKeys(toolkits))
	}

	var buf bytes.Buffer
	line, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	buf.Write(line)
	buf.WriteByte('\n')
	for _, key := range sortedKeys(recs) {
		line, err := json.Marshal(recs[key])
		if err != nil {
			t.Fatal(err)
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	if err := os.WriteFile(*recordOut, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("recorded %d units of %d in %s", len(jobs), len(recs), *recordOut)
}

type compiled struct {
	record
	toolkit string
	sass    []byte
	ptx     string
	cubin   []byte // an NVRTC unit's, for nvdisasm -g
}

// compileUnit compiles u for arch with tc, or with NVRTC if u says so. For
// an nvcc unit it then has nvcc generate the PTX alone, the same text the
// cubin's compile assembles, to record which entries use dynamic shared
// memory.
func compileUnit(ctx context.Context, tc *Toolchain, u unit, arch string) compiled {
	if u.nvrtc != nil {
		return compileNVRTC(ctx, u, arch)
	}
	c := compiled{record: record{Unit: u.name, Arch: arch, Flags: u.flags, Smem: smemOf(u)}}
	src, err := u.source()
	if err != nil {
		c.Error = "source: " + err.Error()
		return c
	}
	c.Source = sha256Hex([]byte(src))
	tu := &TU{Source: []byte(src), Arch: arch, Flags: u.flags}
	res, err := tc.Compile(ctx, tu)
	if err != nil {
		c.Error = refusal(err)
		return c
	}
	if res.Source != c.Source {
		c.Error = fmt.Sprintf("compiled text sha256 %s, source %s", res.Source, c.Source)
		return c
	}
	c.toolkit = res.Toolkit
	c.PTXAS = ptxasReport(res.PTXAS)
	if len(c.PTXAS) == 0 {
		c.Error = "no ptxas report in nvcc output:\n" + string(res.PTXAS)
	}
	c.SASS = sha256Hex(res.SASS)
	c.sass = res.SASS
	c.Text = res.Text
	ptx, err := nvccPTX(ctx, src, arch, u.flags)
	if err != nil {
		c.Error = refusal(err)
		return c
	}
	c.ptx = ptx
	if c.Extern, err = ptxDynamicShared(ptx); err != nil {
		c.Error = err.Error()
	}
	return c
}

// smemOf returns the dynamic shared memory each of u's launchers
// requests, as a record keeps it.
func smemOf(u unit) map[string]int {
	m := make(map[string]int)
	for _, k := range u.kernels {
		if k.smem != 0 {
			m[k.entry] = k.smem
		}
	}
	if len(m) == 0 {
		return nil
	}
	return m
}

// refusal returns the error lines of a failed compilation, without the
// temporary directory it ran in, so that the census stays the same from
// run to run.
func refusal(err error) string {
	var lines []string
	for i, line := range strings.Split(err.Error(), "\n") {
		if i == 0 || strings.Contains(line, "error") {
			lines = append(lines, tempDirRE.ReplaceAllString(strings.TrimSpace(line), ""))
		}
	}
	return strings.Join(lines, "\n")
}

var tempDirRE = regexp.MustCompile(`/tmp/cudacompilecheck\d+/`)

// ptxasReport returns the lines of nvcc's output that are ptxas's report.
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

// readFile returns a source for the file at path under root.
func readFile(path string) func() (string, error) {
	return func() (string, error) {
		data, err := os.ReadFile(filepath.Join(root, path))
		return string(data), err
	}
}

// concat returns a source joining the sources in order, as a launcher
// that compiles them as one program does.
func concat(srcs ...func() (string, error)) func() (string, error) {
	return func() (string, error) {
		var b strings.Builder
		for i, s := range srcs {
			text, err := s()
			if err != nil {
				return "", err
			}
			if i > 0 {
				b.WriteString("\n")
			}
			b.WriteString(text)
		}
		return b.String(), nil
	}
}

// text returns a source that is s.
func text(s string) func() (string, error) {
	return func() (string, error) { return s, nil }
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func sortedKeys[M ~map[string]V, V any](m M) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}
