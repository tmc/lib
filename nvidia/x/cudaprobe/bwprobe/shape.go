package bwprobe

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

//go:embed shape.cu
var shapeSource string

// ShapeSource returns the CUDA source of bw_shape_wide and
// bw_shape_narrow. It must be compiled with [ShapeBlocksMacro] defined to
// the blocks per SM of bw_shape_narrow. It is apart from [MixSource], so
// that the mix record keeps naming the source and binary it measured.
func ShapeSource() string { return shapeSource }

// ShapeSourceSHA256 returns the hex SHA-256 of [ShapeSource].
func ShapeSourceSHA256() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(shapeSource))) }

// Names of the kernels in [ShapeSource] and of the macro it needs. Both
// kernels take (src, group, gstride, stride, cols, passes, ctl, lead_ns,
// window_ns, out, sink).
const (
	ShapeWideKernel   = "bw_shape_wide"
	ShapeNarrowKernel = "bw_shape_narrow"
	ShapeBlocksMacro  = "BW_SHAPE_BLOCKS"
)

// Shapes of the stream launches of the shape arms, the work of their part.
const (
	ShapeMix    = "mix"    // bw_stream of [MixSource]: 1024 threads, one block per SM
	ShapeWide   = "wide"   // bw_shape_wide: 1024 threads, one block per SM
	ShapeNarrow = "narrow" // bw_shape_narrow: 256 threads, several blocks per SM
)

// Threads per block of each shape.
const (
	WideThreads   = 1024
	NarrowThreads = 256
)

// ShapeVersion is the version of the encoded [Shape]. Decoding refuses
// any other version.
const ShapeVersion = 1

// Thresholds of the shape preregistration (testdata/shape-prereg.txt),
// used by [JudgeShape].
const (
	ShapeCachedMin  = 1.5   // C0: cached over once, at least
	ShapeWindowBand = 0.05  // C1: 400 ms over 20 ms within 1 plus or minus this
	ShapeOnceMax    = 1.10  // C1: 20 ms over once, at most
	ShapeAnchorBand = 0.025 // A: mix alone over gb10-mix.json within 1 plus or minus this
	ShapeAABand     = 0.025 // AA: narrow A/A median within 1 plus or minus this
	ShapeOrderMax   = 0.02  // O: medians of a ratio over even and odd processes, at most this apart

	// Bands of a ratio's median: [ShapeAccountsLo, ShapeAccountsHi] reads
	// "accounts" (the ratio that would explain the pricing gap),
	// [ShapeNullLo, ShapeNullHi] reads "refutes" (no shape effect).
	ShapeAccountsLo = 0.905
	ShapeAccountsHi = 0.955
	ShapeNullLo     = 0.975
	ShapeNullHi     = 1.025
)

// Ratios of the shape record, as "numerator/denominator" of shapes.
const (
	RatioNarrowMix  = ShapeNarrow + "/" + ShapeMix // the reported quantity
	RatioNarrowWide = ShapeNarrow + "/" + ShapeWide
	RatioWideMix    = ShapeWide + "/" + ShapeMix
)

// ShapeSizes are the sizes of the shape arms.
type ShapeSizes struct {
	StrideBytes  uint64 // bytes between a lane's loads
	Group        uint64 // wide and narrow: blocks side by side in each region
	NarrowBlocks int    // blocks per SM of narrow launches
	CachedCols   uint64 // columns of each region of a block's slice in cached arms
	ShortNS      uint64
	LongNS       uint64
	OnceNS       uint64 // window of once arms, longer than any single pass
}

// ShapeName returns the name of a shape arm: its role, its window, its
// shape and its SMs, as in "alone/20ms/narrow/8".
func ShapeName(role string, windowNS uint64, shape string, sms int) string {
	w := "once"
	if role != OwnedOnce {
		w = strconv.FormatUint(windowNS/1_000_000, 10) + "ms"
	}
	return role + "/" + w + "/" + shape + "/" + strconv.Itoa(sms)
}

// ShapeGeometry returns, for a shape arm, the blocks that sit side by side
// in each region and the bytes from one such run of blocks to the next:
// a block's slice starts at (b/group)*gstride + (b%group)*cols*512.
func ShapeGeometry(a Arm) (group, gstride uint64) {
	if a.Parts[0].Work == ShapeMix {
		return 1, StreamBlockBytes(a.SliceChunks, a.StrideBytes)
	}
	return a.Group, StreamLoads * a.StrideBytes
}

// ShapePlan returns the arms of the shape run on a device of units units
// of unit SMs, each on the first 1 to all units:
//
//   - at each count, bw_stream (mix) and the wide and narrow shapes alone
//     over the short window, side by side in the order, and on the first
//     and last count an A/A arm of the narrow shape right after them;
//   - the wide and narrow shapes over the long window, then once;
//   - the wide and narrow shapes cached on the first 1 and 2 units.
//
// bw_stream reads slices of full regions, as in the mix run; the wide and
// narrow shapes read slices of regions shared by z.Group blocks.
func ShapePlan(unit, units int, z ShapeSizes) ([]Arm, error) {
	if unit < 1 || units < 2 || z.StrideBytes == 0 || z.StrideBytes%StreamColBytes != 0 || z.Group == 0 ||
		z.StrideBytes%(z.Group*StreamColBytes) != 0 || z.NarrowBlocks < 1 || z.CachedCols == 0 ||
		z.ShortNS == 0 || z.LongNS <= z.ShortNS || z.OnceNS == 0 {
		return nil, fmt.Errorf("shape plan: %d units of %d SMs, sizes %+v", units, unit, z)
	}
	if cached := uint64(2*unit*z.NarrowBlocks) * z.CachedCols * StreamColBytes; cached > z.StrideBytes {
		return nil, fmt.Errorf("shape plan: cached regions of %d columns on %d blocks overflow the stride of %d bytes", z.CachedCols, 2*unit*z.NarrowBlocks, z.StrideBytes)
	}
	mixCols, cols := z.StrideBytes/StreamColBytes, z.StrideBytes/(z.Group*StreamColBytes)
	var arms []Arm
	add := func(role string, window uint64, shape string, k int, slice, passes uint64) *Arm {
		blocks, group := 1, z.Group
		switch shape {
		case ShapeNarrow:
			blocks = z.NarrowBlocks
		case ShapeMix:
			group = 1
		}
		if role == OwnedCached {
			group = uint64(k * unit * blocks)
		}
		arms = append(arms, Arm{
			Name: ShapeName(role, window, shape, k*unit), Kind: KindAlone,
			Parts:    []Part{{Work: shape, Restrict: ByGreen, SMs: k * unit, Units: k}},
			WindowNS: window, SliceChunks: slice, Passes: passes, StrideBytes: z.StrideBytes,
			Group: group, BlocksPerSM: blocks,
		})
		return &arms[len(arms)-1]
	}
	for k := 1; k <= units; k++ {
		add(OwnedAlone, z.ShortNS, ShapeMix, k, mixCols, 0)
		add(OwnedAlone, z.ShortNS, ShapeWide, k, cols, 0)
		add(OwnedAlone, z.ShortNS, ShapeNarrow, k, cols, 0)
		if k == 1 || k == units {
			add(OwnedAA, z.ShortNS, ShapeNarrow, k, cols, 0).Kind = KindAA
		}
	}
	for k := 1; k <= units; k++ {
		add(OwnedAlone, z.LongNS, ShapeWide, k, cols, 0)
		add(OwnedAlone, z.LongNS, ShapeNarrow, k, cols, 0)
	}
	for k := 1; k <= units; k++ {
		add(OwnedOnce, z.OnceNS, ShapeWide, k, cols, 1)
		add(OwnedOnce, z.OnceNS, ShapeNarrow, k, cols, 1)
	}
	for k := 1; k <= 2; k++ {
		add(OwnedCached, z.ShortNS, ShapeWide, k, z.CachedCols, 0)
		add(OwnedCached, z.ShortNS, ShapeNarrow, k, z.CachedCols, 0)
	}
	return arms, nil
}

// ShapeExtent returns the bytes of the buffer arm a reads, from its start.
func ShapeExtent(a Arm) uint64 {
	group, gstride := ShapeGeometry(a)
	blocks := uint64(a.Parts[0].SMs * a.BlocksPerSM)
	runs := (blocks + group - 1) / group
	return (runs-1)*gstride + (min(blocks, group)-1)*a.SliceChunks*StreamColBytes +
		(StreamLoads-1)*a.StrideBytes + a.SliceChunks*StreamColBytes
}

// A Shape is the record of the shape arms on one device.
type Shape struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"` // WindowNS is the short window
	Green      Green      `json:"green"`

	// Preregistered is the SHA-256 of the note, committed before the run,
	// that says what each arm predicts; PreregisteredAt names it.
	Preregistered   string `json:"preregistered_sha256"`
	PreregisteredAt string `json:"preregistered_at"`

	Method string `json:"method"`

	// TwoStage is what the driver reports for the memory step the narrow
	// shape matches, loaded from the PTX TwoStage names.
	TwoStage TwoStageStep `json:"two_stage_step"`
	Shapes   []ShapeSpec  `json:"shapes"`

	// Matched and NotMatched say which properties of the memory step the
	// narrow shape reproduces.
	Matched    []string `json:"matched"`
	NotMatched []string `json:"not_matched"`

	Rows   []ShapeRow   `json:"rows"`
	AA     []AA         `json:"aa"`     // one per A/A arm, against the alone arm of the same launch
	Ratios []ShapeRatio `json:"ratios"` // per SM count, per process, over the short window
	Order  []ShapeOrder `json:"order"`  // per ratio, over even and over odd processes

	// Verdicts are [JudgeShape] of the record against the mix record
	// PriorSHA256 names.
	PriorSHA256 string    `json:"prior_mix_sha256"`
	Verdicts    []Verdict `json:"verdicts"`

	Host        HostState `json:"host"`
	NotMeasured []string  `json:"not_measured"`
	Deviations  []string  `json:"deviations"` // empty if there are none

	// Provenance names shape.cu and its CUBIN; MixSourceSHA256 and
	// MixCubinSHA256 name mix.cu and its CUBIN, and FillSourceSHA256
	// owned.cu, whose bw_owned_fill writes the buffer.
	Provenance       Provenance `json:"provenance"`
	MixSourceSHA256  string     `json:"mix_source_sha256"`
	MixCubinSHA256   string     `json:"mix_cubin_sha256"`
	FillSourceSHA256 string     `json:"fill_source_sha256"`
}

// A TwoStageStep is what the driver reports for a memory step of the
// two-stage experiment, loaded from its PTX.
type TwoStageStep struct {
	PTXSHA256  string `json:"ptx_sha256"`
	Source     string `json:"source"` // where the PTX was taken from
	Threads    int    `json:"threads"`
	GridBlocks int    `json:"grid_blocks"` // blocks of one step, whatever its pool
	Registers  int    `json:"registers"`   // CU_FUNC_ATTRIBUTE_NUM_REGS
	LocalBytes int    `json:"local_bytes"` // CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES

	// BlocksPerSM is cuOccupancyMaxActiveBlocksPerMultiprocessor at
	// Threads: the step's blocks resident on an SM at once.
	BlocksPerSM     int `json:"blocks_per_sm"`
	MaxThreadsPerSM int `json:"max_threads_per_sm"`
	MaxBlocksPerSM  int `json:"max_blocks_per_sm"`
	RegistersPerSM  int `json:"registers_per_sm"`
}

// A ShapeSpec describes one shape of the stream launches.
type ShapeSpec struct {
	Shape       string `json:"shape"`
	Kernel      string `json:"kernel"`
	Threads     int    `json:"threads"`
	BlocksPerSM int    `json:"blocks_per_sm"` // blocks launched per SM of the pool
	Registers   int    `json:"registers"`
	LocalBytes  int    `json:"local_bytes"`
	// Occupancy is cuOccupancyMaxActiveBlocksPerMultiprocessor at
	// Threads, at least BlocksPerSM.
	Occupancy int `json:"occupancy"`
	// LoopLoads is the global loads in the innermost loop of the kernel
	// in the run's CUBIN, or -1 if it was not read.
	LoopLoads int `json:"loop_loads"`

	Group            int64  `json:"group"` // blocks side by side in each region
	SliceBytes       int64  `json:"slice_bytes"`
	CachedSliceBytes int64  `json:"cached_slice_bytes"` // 0 if no cached arm
	StrideBytes      int64  `json:"stride_bytes"`
	RateUnit         string `json:"rate_unit"`
	Method           string `json:"method"`
}

// A ShapeRow is one shape arm.
type ShapeRow struct {
	Arm      string `json:"arm"`
	Role     string `json:"role"`
	Shape    string `json:"shape"`
	SMs      int    `json:"sms"`
	WindowNS int64  `json:"window_ns"`
	Rate     Spread `json:"rate"`
	N        int    `json:"n"`
	Discards int    `json:"discards"`
	SMsSeen  []int  `json:"sms_seen"`
	// BlocksPerSM is the least and the most blocks that ran on any SM of
	// a counted run.
	BlocksPerSM [2]int `json:"blocks_per_sm"`
}

// A ShapeRatio is one shape's short-window rate over another's at one SM
// count, taken within each process.
type ShapeRatio struct {
	Of    string `json:"of"` // as [RatioNarrowMix]
	SMs   int    `json:"sms"`
	N     int    `json:"n"`
	Ratio Spread `json:"ratio"`
}

// A ShapeOrder is a ratio over every SM count, split by the parity of the
// process: even processes run the arms forward first, odd ones backward
// first, so the two halves put the shapes in opposite order.
type ShapeOrder struct {
	Of   string `json:"of"`
	N    int    `json:"n"` // ratios in each half
	Even Spread `json:"even"`
	Odd  Spread `json:"odd"`
}

// HostState is what the driver listed of the host's compute processes
// and its utilization, at the start and the end of the run.
type HostState struct {
	Before       string `json:"before"` // base names of the files beside the raw samples
	After        string `json:"after"`
	BeforeSHA256 string `json:"before_sha256"`
	AfterSHA256  string `json:"after_sha256"`
	// OtherCompute says whether either listing named a compute process.
	OtherCompute bool `json:"other_compute_present"`
}

// ReduceShape turns the samples of shape arms into rows, A/A controls,
// ratios over the shortest window of the alone arms, and the order split. A value is a median over processes of each
// process's mean over its counted samples.
func ReduceShape(samples []Sample) ([]ShapeRow, []AA, []ShapeRatio, []ShapeOrder) {
	pp, arms, names := byArm(samples)
	windows := make(map[string]uint64)
	blocks := make(map[string][2]int)
	for _, s := range samples {
		if _, ok := windows[s.Arm]; !ok {
			windows[s.Arm] = s.WindowNS
		}
		if s.Discard != "" || len(s.Parts) == 0 || len(s.Parts[0].BlocksPerSM) == 0 {
			continue
		}
		lo, hi := slices.Min(s.Parts[0].BlocksPerSM), slices.Max(s.Parts[0].BlocksPerSM)
		if b, ok := blocks[s.Arm]; ok {
			lo, hi = min(lo, b[0]), max(hi, b[1])
		}
		blocks[s.Arm] = [2]int{lo, hi}
	}
	var rows []ShapeRow
	var aa []AA
	for _, name := range names {
		p := pp[name]
		if len(p.rates) == 0 {
			continue
		}
		part := arms[name].Parts[0]
		var v []float64
		for _, r := range p.rates {
			v = append(v, r[0])
		}
		role := strings.Split(name, "/")[0]
		rows = append(rows, ShapeRow{Arm: name, Role: role, Shape: part.Work, SMs: part.SMs, WindowNS: int64(windows[name]),
			Rate: spread(v), N: len(p.rates), Discards: p.discards, SMsSeen: p.sms[0], BlocksPerSM: blocks[name]})
		if role != OwnedAA {
			continue
		}
		of := ShapeName(OwnedAlone, windows[name], part.Work, part.SMs)
		if r, ok := shapeRatio(pp, name, of); ok {
			aa = append(aa, AA{Arm: name, Of: of, N: r.N, Ratio: r.Ratio})
		}
	}
	short := int64(math.MaxInt64)
	for _, row := range rows {
		if row.Role == OwnedAlone {
			short = min(short, row.WindowNS)
		}
	}
	var ratios []ShapeRatio
	var order []ShapeOrder
	for _, of := range []string{RatioNarrowMix, RatioNarrowWide, RatioWideMix} {
		num, den, _ := strings.Cut(of, "/")
		var even, odd []float64
		for _, row := range rows {
			if row.Role != OwnedAlone || row.Shape != num || row.WindowNS != short {
				continue
			}
			a, b := row.Arm, ShapeName(OwnedAlone, uint64(row.WindowNS), den, row.SMs)
			r, ok := shapeRatio(pp, a, b)
			if !ok {
				continue
			}
			r.Of, r.SMs = of, row.SMs
			ratios = append(ratios, r)
			for proc, x := range pp[a].rates {
				if d, ok := pp[b].rates[proc]; ok && d[0] > 0 {
					if proc%2 == 0 {
						even = append(even, x[0]/d[0])
					} else {
						odd = append(odd, x[0]/d[0])
					}
				}
			}
		}
		if len(even) > 0 && len(odd) > 0 {
			order = append(order, ShapeOrder{Of: of, N: min(len(even), len(odd)), Even: spread(even), Odd: spread(odd)})
		}
	}
	return rows, aa, ratios, order
}

// shapeRatio returns arm a's rate over arm b's, per process.
func shapeRatio(pp map[string]*perProcess, a, b string) (ShapeRatio, bool) {
	pa, pb := pp[a], pp[b]
	if pa == nil || pb == nil {
		return ShapeRatio{}, false
	}
	var v []float64
	for proc, x := range pa.rates {
		if d, ok := pb.rates[proc]; ok && d[0] > 0 {
			v = append(v, x[0]/d[0])
		}
	}
	if len(v) == 0 {
		return ShapeRatio{}, false
	}
	return ShapeRatio{N: len(v), Ratio: spread(v)}, true
}

func (s Shape) row(arm string) (ShapeRow, bool) {
	for _, r := range s.Rows {
		if r.Arm == arm {
			return r, true
		}
	}
	return ShapeRow{}, false
}

func (s Shape) spec(shape string) (ShapeSpec, bool) {
	for _, x := range s.Shapes {
		if x.Shape == shape {
			return x, true
		}
	}
	return ShapeSpec{}, false
}

// counts returns the SM counts of the short-window alone arms of a shape.
func (s Shape) counts(shape string) []int {
	var out []int
	for _, r := range s.Rows {
		if r.Role == OwnedAlone && r.Shape == shape && r.WindowNS == s.Conditions.WindowNS {
			out = append(out, r.SMs)
		}
	}
	return out
}

// ShapeBand returns the reading of a ratio's median: "accounts",
// "refutes", "partial" (between the two), "beyond" (under accounts) or
// "faster" (over refutes).
func ShapeBand(median float64) string {
	switch {
	case median < ShapeAccountsLo:
		return "beyond"
	case median <= ShapeAccountsHi:
		return "accounts"
	case median < ShapeNullLo:
		return "partial"
	case median <= ShapeNullHi:
		return "refutes"
	}
	return "faster"
}

// JudgeShape applies the rules of testdata/shape-prereg.txt to s, with
// prior the mix record the anchors are compared with. It reads only the
// medians and the kernel and placement facts the record holds.
func JudgeShape(s Shape, prior Mix) []Verdict {
	var out []Verdict
	put := func(rule, arm string, v float64, ok bool, yes, no string) bool {
		x := no
		if ok {
			x = yes
		}
		out = append(out, Verdict{Rule: rule, Arm: arm, Value: v, Verdict: x})
		return ok
	}
	med := func(arm string) float64 {
		r, ok := s.row(arm)
		if !ok {
			return math.NaN()
		}
		return r.Rate.Median
	}
	short, long := uint64(s.Conditions.WindowNS), uint64(0)
	for _, r := range s.Rows {
		if r.Role == OwnedAlone && uint64(r.WindowNS) != short {
			long = uint64(r.WindowNS)
		}
	}
	unit, all := s.Green.Unit, s.Device.SMs
	full := func(arm string) bool { r, ok := s.row(arm); return ok && r.N == s.Conditions.Processes }

	// A: the mix anchors agree with the mix record; else the session is
	// disqualified.
	anchors := true
	for _, k := range []int{unit, all} {
		arm := ShapeName(OwnedAlone, short, ShapeMix, k)
		var was float64
		for _, r := range prior.Rows {
			if r.Arm == MixName(OwnedAlone, short, Part{Work: WorkStream, SMs: k}) {
				was = r.Parts[0].Rate.Median
			}
		}
		v := med(arm) / was
		anchors = put("A", arm, v, math.Abs(v-1) <= ShapeAnchorBand, "holds", "fails") && anchors
	}

	// K, C0, C1: each shape's kernel, its instrument and each count.
	fact := map[string]bool{}
	for _, k := range s.counts(ShapeMix) {
		arm := ShapeName(OwnedAlone, short, ShapeMix, k)
		fact[arm] = put("fact", arm, med(arm), anchors && full(arm), "fact", "no fact")
	}
	for _, shape := range []string{ShapeWide, ShapeNarrow} {
		x, _ := s.spec(shape)
		kernel := put("K "+shape, x.Kernel, float64(x.LocalBytes), x.LocalBytes == 0 && x.LoopLoads == StreamLoads && x.Occupancy >= x.BlocksPerSM, "holds", "fails")
		c0 := true
		for _, k := range []int{unit, 2 * unit} {
			arm := ShapeName(OwnedCached, short, shape, k)
			v := med(arm) / med(ShapeName(OwnedOnce, 0, shape, k))
			c0 = put("C0 "+shape, arm, v, v >= ShapeCachedMin, "holds", "fails") && c0
		}
		for _, k := range s.counts(shape) {
			a := ShapeName(OwnedAlone, short, shape, k)
			w := med(ShapeName(OwnedAlone, long, shape, k)) / med(a)
			o := med(a) / med(ShapeName(OwnedOnce, 0, shape, k))
			okw := put("C1 window", a, w, math.Abs(w-1) <= ShapeWindowBand, "holds", "fails")
			oko := put("C1 once", a, o, o <= ShapeOnceMax, "holds", "fails")
			fact[a] = put("fact", a, med(a), anchors && kernel && c0 && okw && oko && full(a), "fact", "no fact")
		}
	}

	// AA and O: the narrow shape repeats, and the order of the shapes
	// does not move the ratio.
	aaOK := len(s.AA) > 0
	for _, a := range s.AA {
		aaOK = put("AA", a.Arm, a.Ratio.Median, math.Abs(a.Ratio.Median-1) <= ShapeAABand, "holds", "fails") && aaOK
	}
	order := map[string]bool{}
	for _, o := range s.Order {
		v := math.Abs(o.Even.Median - o.Odd.Median)
		order[o.Of] = put("O", o.Of, v, v <= ShapeOrderMax, "holds", "fails")
	}

	// R: each ratio at each count, read against the bands; H: the
	// hypothesis, from the reported ratio alone.
	var bands []string
	for _, r := range s.Ratios {
		num, den, _ := strings.Cut(r.Of, "/")
		valid := aaOK && order[r.Of] && fact[ShapeName(OwnedAlone, short, num, r.SMs)] && fact[ShapeName(OwnedAlone, short, den, r.SMs)]
		band := "no verdict"
		if valid {
			band = ShapeBand(r.Ratio.Median)
		}
		put("R "+r.Of, strconv.Itoa(r.SMs), r.Ratio.Median, true, band, "")
		if r.Of == RatioNarrowMix {
			bands = append(bands, band)
		}
	}
	n := func(band string) int {
		c := 0
		for _, b := range bands {
			if b == band {
				c++
			}
		}
		return c
	}
	h := "unresolved"
	switch {
	case !anchors:
		h = "disqualified"
	case len(bands) > 1 && n("accounts") >= len(bands)-1:
		h = "supported"
	case len(bands) > 1 && n("refutes") >= len(bands)-1:
		h = "refuted"
	}
	put("H", RatioNarrowMix, float64(n("accounts")), true, h, "")
	return out
}

// Validate reports whether s is a complete, self-consistent shape record
// of this version. Beyond the shape of the record it checks the premise of
// the design: every block's slice is at least four times the L2 size,
// cached slices together fit in half of it, the narrow shape launches as
// many blocks per SM as the two-stage step has resident, and every
// counted run held exactly that many blocks on each SM.
func (s Shape) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: shape: "+format, args...)
	}
	if s.Version != ShapeVersion {
		return fail("version %d, want %d", s.Version, ShapeVersion)
	}
	r := Record{Version: RecordVersion, Scope: s.Scope, Device: s.Device, Conditions: s.Conditions, Green: s.Green}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(s.Preregistered) || s.PreregisteredAt == "" || strings.ContainsAny(s.PreregisteredAt, `\`) || strings.HasPrefix(s.PreregisteredAt, "/") {
		return fail("preregistration %q at %q: want its SHA-256 and a repository path", s.Preregistered, s.PreregisteredAt)
	}
	if s.Method == "" {
		return fail("no method")
	}
	ts := s.TwoStage
	if !hexSHA256.MatchString(ts.PTXSHA256) || ts.Source == "" || ts.Threads != NarrowThreads || ts.GridBlocks <= 0 ||
		ts.Registers <= 0 || ts.LocalBytes < 0 || ts.BlocksPerSM < 1 || ts.MaxThreadsPerSM < ts.Threads*ts.BlocksPerSM ||
		ts.MaxBlocksPerSM < ts.BlocksPerSM || ts.RegistersPerSM < ts.Registers*ts.Threads*ts.BlocksPerSM {
		return fail("two-stage step %+v incomplete or inconsistent", ts)
	}
	l2 := int64(s.Device.L2Bytes)
	specs := make(map[string]ShapeSpec)
	for _, x := range s.Shapes {
		threads, blocks := WideThreads, 1
		if x.Shape == ShapeNarrow {
			threads, blocks = NarrowThreads, ts.BlocksPerSM
		}
		known := x.Shape == ShapeMix || x.Shape == ShapeWide || x.Shape == ShapeNarrow
		if _, ok := specs[x.Shape]; ok || !known || x.Kernel == "" || x.Method == "" || x.RateUnit != ReadBytesPerSecond ||
			x.Threads != threads || x.BlocksPerSM != blocks || x.Registers <= 0 || x.LocalBytes < 0 || x.LoopLoads < -1 || x.Group < 1 {
			return fail("shape %+v unknown, repeated or incomplete", x)
		}
		if x.SliceBytes < 4*l2 || x.SliceBytes%ChunkBytes != 0 || x.StrideBytes <= 0 || x.CachedSliceBytes < 0 {
			return fail("shape %s: slice of %d bytes: a block's pass must touch at least four times the L2 size of %d", x.Shape, x.SliceBytes, l2)
		}
		specs[x.Shape] = x
	}
	if len(specs) != 3 {
		return fail("%d shapes, want mix, wide and narrow", len(specs))
	}
	if len(s.Matched) == 0 || s.NotMatched == nil || slices.Contains(s.Matched, "") || slices.Contains(s.NotMatched, "") {
		return fail("matched and not matched must be lists of statements")
	}
	if len(s.Rows) == 0 {
		return fail("no rows")
	}
	unit := s.Green.Unit
	roles := make(map[string]bool)
	seen := make(map[string]bool)
	for _, row := range s.Rows {
		if seen[row.Arm] {
			return fail("row %q repeated", row.Arm)
		}
		seen[row.Arm] = true
		roles[row.Role] = true
		x, ok := specs[row.Shape]
		switch {
		case !ok:
			return fail("%s: shape %q", row.Arm, row.Shape)
		case row.Role != OwnedAlone && row.Role != OwnedOnce && row.Role != OwnedCached && row.Role != OwnedAA:
			return fail("%s: role %q", row.Arm, row.Role)
		case row.Shape == ShapeMix && (row.Role != OwnedAlone || row.WindowNS != s.Conditions.WindowNS):
			return fail("%s: mix runs only alone over the short window", row.Arm)
		case row.Role == OwnedCached && x.CachedSliceBytes == 0:
			return fail("%s: cached arm of a shape without a cached slice", row.Arm)
		}
		if row.WindowNS <= 0 || row.Arm != ShapeName(row.Role, uint64(row.WindowNS), row.Shape, row.SMs) {
			return fail("%s: name does not match role %s, window %d, shape %s and %d SMs", row.Arm, row.Role, row.WindowNS, row.Shape, row.SMs)
		}
		if row.N <= 0 || row.N > s.Conditions.Processes || row.Discards < 0 || row.SMs <= 0 || row.SMs%unit != 0 || row.SMs > s.Device.SMs || !row.Rate.valid() {
			return fail("%s: n %d, discards %d, %d SMs, rate %+v", row.Arm, row.N, row.Discards, row.SMs, row.Rate)
		}
		if err := checkSMs(row.SMsSeen, row.SMs, s.Device.SMs); err != nil {
			return fail("%s: %v", row.Arm, err)
		}
		if row.BlocksPerSM != [2]int{x.BlocksPerSM, x.BlocksPerSM} {
			return fail("%s: %d to %d blocks on an SM, want %d", row.Arm, row.BlocksPerSM[0], row.BlocksPerSM[1], x.BlocksPerSM)
		}
		if row.Role == OwnedCached && x.CachedSliceBytes*int64(row.SMs*x.BlocksPerSM) > l2/2 {
			return fail("%s: cached slices of %d bytes on %d blocks do not fit in half the L2 of %d", row.Arm, x.CachedSliceBytes, row.SMs*x.BlocksPerSM, l2)
		}
	}
	for _, role := range []string{OwnedAlone, OwnedOnce, OwnedCached, OwnedAA} {
		if !roles[role] {
			return fail("no %s arm", role)
		}
	}
	if len(s.AA) == 0 {
		return fail("no A/A control")
	}
	for _, a := range s.AA {
		if !seen[a.Arm] || !seen[a.Of] || a.Arm == a.Of || a.N <= 0 || !a.Ratio.valid() {
			return fail("A/A control %+v", a)
		}
	}
	ratios := make(map[string]bool)
	for _, r := range s.Ratios {
		key := r.Of + "/" + strconv.Itoa(r.SMs)
		known := r.Of == RatioNarrowMix || r.Of == RatioNarrowWide || r.Of == RatioWideMix
		if !known || ratios[key] || r.N <= 0 || r.N > s.Conditions.Processes || !r.Ratio.valid() || r.SMs <= 0 || r.SMs%unit != 0 {
			return fail("ratio %+v unknown, repeated or incomplete", r)
		}
		ratios[key] = true
	}
	if !ratios[RatioNarrowMix+"/"+strconv.Itoa(s.Device.SMs)] {
		return fail("no %s ratio on every SM", RatioNarrowMix)
	}
	for _, o := range s.Order {
		if o.N <= 0 || !o.Even.valid() || !o.Odd.valid() {
			return fail("order %+v", o)
		}
	}
	if !hexSHA256.MatchString(s.PriorSHA256) || len(s.Verdicts) == 0 {
		return fail("verdicts against prior %q: %d", s.PriorSHA256, len(s.Verdicts))
	}
	h := s.Host
	for _, name := range []string{h.Before, h.After} {
		if name == "" || strings.ContainsAny(name, `/\`) {
			return fail("host state file %q: want a base name", name)
		}
	}
	if !hexSHA256.MatchString(h.BeforeSHA256) || !hexSHA256.MatchString(h.AfterSHA256) {
		return fail("host state digests %q, %q", h.BeforeSHA256, h.AfterSHA256)
	}
	if h.OtherCompute != (s.Conditions.OtherComputeProcesses != 0) {
		return fail("other compute present %v, but %d other compute processes", h.OtherCompute, s.Conditions.OtherComputeProcesses)
	}
	if s.NotMeasured == nil || s.Deviations == nil || slices.Contains(s.Deviations, "") {
		return fail("not measured and deviations must be lists of statements, empty if there are none")
	}
	if err := s.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	for _, d := range []string{s.MixSourceSHA256, s.MixCubinSHA256, s.FillSourceSHA256} {
		if !hexSHA256.MatchString(d) {
			return fail("mix source, mix CUBIN or fill source digest %q", d)
		}
	}
	return nil
}

// Encode returns s as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (s Shape) Encode() ([]byte, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(s, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("bwprobe: encode shape: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeShape decodes and validates one shape record, refusing unknown
// fields as [DecodeRecord] does.
func DecodeShape(data []byte) (Shape, error) {
	var s Shape
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return Shape{}, fmt.Errorf("bwprobe: decode shape: %w", err)
	}
	if dec.More() {
		return Shape{}, errors.New("bwprobe: decode shape: data after the record")
	}
	if err := s.Validate(); err != nil {
		return Shape{}, err
	}
	return s, nil
}
