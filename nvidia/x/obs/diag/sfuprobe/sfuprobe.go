package sfuprobe

import (
	"bufio"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
	"text/tabwriter"
)

// Unroll is the number of times a loop trip repeats the statements of all
// chains. One trip runs Unroll*chains PTX operations per thread.
const Unroll = 16

// Words is the number of 64-bit words thread 0 of each block writes: the
// %globaltimer time before and after the loop, the clock64() count before
// and after it, and the block's SM number plus one.
const Words = 5

// An Op is an operation the probe can time.
type Op struct {
	Name    string // "fma", "ex2", "tanh" or "rcp"
	PTX     string // the instruction, as inline PTX
	Opcode  string // the SASS opcode one PTX instruction is expected to become
	MinArch int    // the least compute capability, as 10*major+minor, that has it
}

// Ops lists the operations, the reference FFMA first.
var Ops = []Op{
	{"fma", "fma.rn.f32", "FFMA", 0},
	{"ex2", "ex2.approx.ftz.f32", "MUFU.EX2", 0},
	{"tanh", "tanh.approx.f32", "MUFU.TANH", 75},
	{"rcp", "rcp.approx.ftz.f32", "MUFU.RCP", 0},
}

// Lookup returns the operation named name.
func Lookup(name string) (Op, error) {
	for _, op := range Ops {
		if op.Name == name {
			return op, nil
		}
	}
	return Op{}, fmt.Errorf("unknown operation %q", name)
}

// Kernel returns the name of op's kernel in [Source].
func Kernel(op string) string { return "sfu_" + op }

const prelude = `
typedef unsigned long long u64;

static __device__ __forceinline__ u64 now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
static __device__ __forceinline__ unsigned smid() {
    unsigned r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
`

// Source returns the source of op's kernel, named [Kernel](op):
//
//	void sfu_<op>(float* sink, u64* stamps, float seed)
//
// Each thread keeps chains accumulators, seeded from seed and its thread
// index, and runs iters loop trips, each applying the operation [Unroll]
// times to every accumulator in turn, so that consecutive instructions
// are independent. The loop is not unrolled. Every thread stores the sum
// of its accumulators to sink, which must hold one float per thread of
// the grid, and thread 0 of block b writes [Words] words at
// stamps[b*Words].
func Source(op string, chains, iters int) (string, error) {
	o, err := Lookup(op)
	if err != nil {
		return "", fmt.Errorf("source: %w", err)
	}
	if chains < 1 || chains > 32 {
		return "", fmt.Errorf("source: %d chains, want 1 to 32", chains)
	}
	if iters < 1 {
		return "", fmt.Errorf("source: %d iterations, want at least 1", iters)
	}
	var w strings.Builder
	w.WriteString(prelude)
	fmt.Fprintf(&w, `
extern "C" __global__ void __launch_bounds__(1024) %s(float* sink, u64* stamps, float seed) {
    float b = 0.999f, c = seed;
`, Kernel(op))
	for i := range chains {
		fmt.Fprintf(&w, "    float a%d = seed * (float)(threadIdx.x + %d) + %d.0f;\n", i, i+1, i)
	}
	w.WriteString(`    __syncthreads();
    u64 t0 = now();
    u64 c0 = clock64();
#pragma unroll 1
    for (int i = 0; i < ` + fmt.Sprint(iters) + `; i++) {
`)
	for range Unroll {
		for i := range chains {
			if o.Name == "fma" {
				fmt.Fprintf(&w, "        asm volatile(\"%s %%0, %%0, %%1, %%2;\" : \"+f\"(a%d) : \"f\"(b), \"f\"(c));\n", o.PTX, i)
			} else {
				fmt.Fprintf(&w, "        asm volatile(\"%s %%0, %%0;\" : \"+f\"(a%d));\n", o.PTX, i)
			}
		}
	}
	w.WriteString(`    }
    __syncthreads();
    u64 c1 = clock64();
    u64 t1 = now();
    float sum = 0.0f;
`)
	for i := range chains {
		fmt.Fprintf(&w, "    sum += a%d;\n", i)
	}
	w.WriteString(`    sink[blockIdx.x * blockDim.x + threadIdx.x] = sum + b + c;
    if (threadIdx.x == 0) {
        u64* s = stamps + (u64)blockIdx.x * 5;
        s[0] = t0; s[1] = t1; s[2] = c0; s[3] = c1; s[4] = smid() + 1;
    }
}
`)
	return w.String(), nil
}

// instruction matches an instruction line of nvdisasm text, with its
// optional predicate, and captures the opcode with its modifiers.
var instruction = regexp.MustCompile(`^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?[A-Z]*P[A-Z0-9]*\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)`)

// label matches a label line of nvdisasm text.
var label = regexp.MustCompile(`^\s*(\.L_x_[0-9]+):\s*$`)

// target matches the label a branch names.
var target = regexp.MustCompile("`\\((\\.L_x_[0-9]+)\\)")

// CountOps returns the number of instructions in nvdisasm text with each
// opcode, modifiers included: "MUFU.EX2", "FFMA", "ISETP.NE.AND". Lines
// that are not instructions are ignored.
func CountOps(sass string) map[string]int {
	n := make(map[string]int)
	sc := bufio.NewScanner(strings.NewReader(sass))
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		if m := instruction.FindStringSubmatch(sc.Text()); m != nil {
			n[m[1]]++
		}
	}
	return n
}

// Count returns the instructions of mix whose opcode is opcode or is
// opcode with further modifiers: for "MUFU.EX2", "MUFU.EX2" and
// "MUFU.EX2.FTZ" but not "MUFU.EX2X".
func Count(mix map[string]int, opcode string) int {
	n := 0
	for k, v := range mix {
		if k == opcode || strings.HasPrefix(k, opcode+".") {
			n += v
		}
	}
	return n
}

// Loop returns the lines of the largest loop of kernel in nvdisasm text,
// from its label to the branch back to it. A loop is a label followed,
// later in the same function, by a branch to it; the kernel's timed loop
// is its largest one.
func Loop(sass, kernel string) (string, error) {
	lines := strings.Split(sass, "\n")
	start := -1
	for i, l := range lines {
		if strings.TrimSpace(l) == kernel+":" {
			start = i + 1
			break
		}
	}
	if start < 0 {
		return "", fmt.Errorf("loop: no function %s", kernel)
	}
	end := len(lines)
	for i := start; i < len(lines); i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), "//---") {
			end = i
			break
		}
	}
	labels := make(map[string]int)
	best, bestN := "", 0
	for i := start; i < end; i++ {
		if m := label.FindStringSubmatch(lines[i]); m != nil {
			labels[m[1]] = i
			continue
		}
		m := instruction.FindStringSubmatch(lines[i])
		if m == nil || m[1] != "BRA" && !strings.HasPrefix(m[1], "BRA.") {
			continue
		}
		t := target.FindStringSubmatch(lines[i])
		if t == nil {
			continue
		}
		at, ok := labels[t[1]]
		if !ok {
			continue // a forward branch
		}
		body := strings.Join(lines[at:i+1], "\n")
		if n := total(CountOps(body)); n > bestN {
			best, bestN = body, n
		}
	}
	if best == "" {
		return "", fmt.Errorf("loop: function %s has no loop", kernel)
	}
	return best, nil
}

func total(mix map[string]int) int {
	n := 0
	for _, v := range mix {
		n += v
	}
	return n
}

// Check returns how many instructions of op's expected opcode one trip of
// a loop with opcode mix executes, given that the trip runs ptx PTX
// operations. It returns an error if the loop has none, or if it has a
// multiple of ptx greater than one, since then the loop may have been
// unrolled by ptxas and the number of trips is not known. Any other count
// is returned: the rate is then per executed instruction, not per PTX
// operation.
func Check(op Op, mix map[string]int, ptx int) (int, error) {
	n := Count(mix, op.Opcode)
	switch {
	case n == 0:
		return 0, fmt.Errorf("check %s: loop has no %s; loop executes %s", op.Name, op.Opcode, FormatMix(mix))
	case n != ptx && n%ptx == 0:
		return 0, fmt.Errorf("check %s: loop has %d %s for %d PTX operations; trips unknown", op.Name, n, op.Opcode, ptx)
	}
	return n, nil
}

// FormatMix returns mix as "OPCODE=n" pairs, most frequent first.
func FormatMix(mix map[string]int) string {
	keys := make([]string, 0, len(mix))
	for k := range mix {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, func(a, b string) int {
		if mix[a] != mix[b] {
			return mix[b] - mix[a]
		}
		return strings.Compare(a, b)
	})
	var w strings.Builder
	for i, k := range keys {
		if i > 0 {
			w.WriteByte(' ')
		}
		fmt.Fprintf(&w, "%s=%d", k, mix[k])
	}
	return w.String()
}

// A Launch is the reduction of one launch's stamps.
type Launch struct {
	Blocks int // blocks that wrote stamps
	SMs    int // distinct SMs they ran on
	Shared int // blocks beyond the first on an SM

	// PerSMCycle is the median over SMs of the instructions the SM's
	// threads executed over the SM clocks from its first block's start to
	// its last block's end. MinSM and MaxSM bound it.
	PerSMCycle, MinSM, MaxSM float64

	// SpanNS is the %globaltimer time from the first start to the last
	// end over the device, and PerSecond the instructions over it.
	SpanNS, PerSecond float64

	// MHz is the median over SMs of SM clocks per microsecond.
	MHz float64
}

// Analyze reduces the stamps of one launch of blocks of threads threads,
// each thread executing perThread instructions, laid out as the kernels
// of [Source] write them. It returns an error if a block wrote no stamps
// or its stamps run backward.
func Analyze(stamps []uint64, threads int, perThread float64) (Launch, error) {
	if len(stamps) == 0 || len(stamps)%Words != 0 || threads < 1 {
		return Launch{}, fmt.Errorf("analyze: %d words for blocks of %d threads", len(stamps), threads)
	}
	type sm struct {
		blocks         int
		t0, t1, c0, c1 uint64
	}
	var (
		l          = Launch{Blocks: len(stamps) / Words}
		bySM       = make(map[uint64]*sm)
		first, end uint64
	)
	for b := range l.Blocks {
		s := stamps[b*Words:][:Words]
		t0, t1, c0, c1, id := s[0], s[1], s[2], s[3], s[4]
		switch {
		case id == 0:
			return Launch{}, fmt.Errorf("analyze: block %d wrote no stamps", b)
		case t1 < t0 || c1 < c0:
			return Launch{}, fmt.Errorf("analyze: block %d: stamps %d %d %d %d run backward", b, t0, t1, c0, c1)
		}
		if b == 0 || t0 < first {
			first = t0
		}
		end = max(end, t1)
		p, ok := bySM[id]
		if !ok {
			bySM[id] = &sm{1, t0, t1, c0, c1}
			continue
		}
		l.Shared++
		p.blocks++
		p.t0, p.t1, p.c0, p.c1 = min(p.t0, t0), max(p.t1, t1), min(p.c0, c0), max(p.c1, c1)
	}
	var rates, mhz []float64
	for _, p := range bySM {
		cycles := float64(p.c1 - p.c0)
		if cycles == 0 {
			return Launch{}, fmt.Errorf("analyze: an SM ran its blocks in no clocks")
		}
		rates = append(rates, float64(p.blocks*threads)*perThread/cycles)
		if ns := float64(p.t1 - p.t0); ns > 0 {
			mhz = append(mhz, cycles/ns*1000)
		}
	}
	l.SMs = len(bySM)
	l.PerSMCycle, l.MinSM, l.MaxSM = Median(rates), slices.Min(rates), slices.Max(rates)
	l.MHz = Median(mhz)
	l.SpanNS = float64(end - first)
	if l.SpanNS > 0 {
		l.PerSecond = float64(l.Blocks*threads) * perThread / l.SpanNS * 1e9
	}
	return l, nil
}

// A Result is one launch, one line of the probe's JSONL.
type Result struct {
	Probe   string         `json:"probe"`
	Arm     string         `json:"arm"` // "throughput", or "control" for the latency control
	Op      string         `json:"op"`
	Opcode  string         `json:"opcode"` // the SASS opcode the rate counts
	Sample  int            `json:"sample"`
	Chains  int            `json:"chains"`
	Iters   int            `json:"iters"`
	Threads int            `json:"threads"` // per block
	Blocks  int            `json:"blocks"`
	SMs     int            `json:"sms"`
	Shared  int            `json:"shared"`
	PTX     int            `json:"ptx_per_trip"`  // PTX operations per loop trip and thread
	SASS    int            `json:"sass_per_trip"` // Opcode instructions per loop trip and thread
	Mix     map[string]int `json:"mix"`           // every opcode of the loop

	// PerSMCycle is Opcode instructions, counted per thread (lane), per
	// SM per SM clock; PerSecond the same over the device per second.
	PerSMCycle float64 `json:"per_sm_cycle"`
	MinSM      float64 `json:"min_sm"`
	MaxSM      float64 `json:"max_sm"`
	PerSecond  float64 `json:"per_second"`
	SpanNS     float64 `json:"span_ns"`
	MHz        float64 `json:"mhz"`

	Device      string `json:"device"`
	Arch        string `json:"arch"`
	Driver      string `json:"driver"`
	Toolkit     string `json:"toolkit"`
	CubinSHA256 string `json:"cubin_sha256"`
}

// Ratio returns the median PerSMCycle of the results of op over that of
// the results of base: for op "ex2" and base "fma", MUFU.EX2 per FFMA
// issued per SM per clock on the device the results came from.
func Ratio(results []Result, op, base string) (float64, error) {
	var a, b []float64
	for _, r := range results {
		switch r.Op {
		case op:
			a = append(a, r.PerSMCycle)
		case base:
			b = append(b, r.PerSMCycle)
		}
	}
	if len(a) == 0 || len(b) == 0 {
		return 0, fmt.Errorf("ratio %s:%s: %d and %d results", op, base, len(a), len(b))
	}
	m := Median(b)
	if m == 0 {
		return 0, fmt.Errorf("ratio %s:%s: %s rate is zero", op, base, base)
	}
	return Median(a) / m, nil
}

// A Row summarizes the results of one operation and chain count.
type Row struct {
	Op, Opcode       string
	Chains, N        int
	PTX, SASS        int
	Mix              string
	Median, Min, Max float64 // PerSMCycle
	PerSecond, MHz   float64 // medians
}

// Summarize returns one row per operation and chain count, in order of
// first appearance.
func Summarize(results []Result) []Row {
	type key struct {
		op     string
		chains int
	}
	var order []key
	by := make(map[key][]Result)
	for _, r := range results {
		k := key{r.Op, r.Chains}
		if _, ok := by[k]; !ok {
			order = append(order, k)
		}
		by[k] = append(by[k], r)
	}
	var rows []Row
	for _, k := range order {
		rs := by[k]
		var rate, ps, mhz []float64
		for _, r := range rs {
			rate, ps, mhz = append(rate, r.PerSMCycle), append(ps, r.PerSecond), append(mhz, r.MHz)
		}
		r := rs[0]
		rows = append(rows, Row{
			Op: r.Op, Opcode: r.Opcode, Chains: r.Chains, N: len(rs), PTX: r.PTX, SASS: r.SASS, Mix: FormatMix(r.Mix),
			Median: Median(rate), Min: slices.Min(rate), Max: slices.Max(rate), PerSecond: Median(ps), MHz: Median(mhz),
		})
	}
	return rows
}

// Fprint writes rows as a table.
func Fprint(w io.Writer, rows []Row) error {
	tw := tabwriter.NewWriter(w, 0, 8, 2, ' ', 0)
	fmt.Fprintln(tw, "op\tchains\tn\topcode\tptx/trip\tsass/trip\tper SM per clock\tmin\tmax\tper second\tMHz\tloop mix")
	for _, r := range rows {
		fmt.Fprintf(tw, "%s\t%d\t%d\t%s\t%d\t%d\t%.2f\t%.2f\t%.2f\t%.3g\t%.0f\t%s\n",
			r.Op, r.Chains, r.N, r.Opcode, r.PTX, r.SASS, r.Median, r.Min, r.Max, r.PerSecond, r.MHz, r.Mix)
	}
	if err := tw.Flush(); err != nil {
		return fmt.Errorf("write table: %w", err)
	}
	return nil
}

// Median returns the median of v, or 0 if v is empty.
func Median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}
