package nativecontrol_test

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"reflect"
	"slices"
	"testing"
)

// argsRecord is one kernel argument record. The first part of a launch
// carries the layout; every part carries its byte offset into the image.
type argsRecord struct {
	Kind         string       `json:"kind"`
	Correlation  uint32       `json:"correlation"`
	Domain       string       `json:"domain"`
	CBID         uint32       `json:"cbid"`
	Path         string       `json:"path"`
	Size         uint64       `json:"size"`
	FullSize     uint64       `json:"full_size"`
	Params       *[]argsParam `json:"params"`
	ParamsBeyond bool         `json:"params_beyond"`
	Absent       string       `json:"absent"`
	LayoutAbsent string       `json:"layout_absent"`

	// A runtime launch recorded through its nested driver launch.
	RuntimeCBID       uint32  `json:"runtime_cbid"`
	RuntimeAbsent     string  `json:"runtime_absent"`
	NestedCorrelation *uint32 `json:"nested_correlation"`
	NestedAbsent      string  `json:"nested_absent"`
	NestedResult      *int    `json:"nested_result"`

	// The capture state of the launch's stream, when it is capturing or
	// could not be asked.
	Capture       string `json:"capture"`
	CaptureResult *int   `json:"capture_result"`

	Part   uint32 `json:"part"`
	Offset uint64 `json:"offset"`
	Hex    string `json:"hex"`
	Last   bool   `json:"last"`
}

// argsParam is one parameter of a layout. Size is the driver's; Absent says
// the parameter's bytes are not in the image, and why.
type argsParam struct {
	Index  uint32  `json:"index"`
	Offset *uint64 `json:"offset"`
	Size   *uint64 `json:"size"`
	Absent string  `json:"absent"`
}

// argsTotals is the finalized record's args object.
type argsTotals struct {
	Launches       uint64            `json:"launches"`
	Recorded       uint64            `json:"recorded"`
	Params         uint64            `json:"params"`
	Extra          uint64            `json:"extra"`
	Nested         uint64            `json:"nested"`
	NestedCaptured uint64            `json:"nested_captured"`
	NestedAbsent   uint64            `json:"nested_absent"`
	Bytes          uint64            `json:"bytes"`
	Truncated      uint64            `json:"truncated"`
	CaptureBound   uint64            `json:"capture_bound"`
	Records        uint64            `json:"records"`
	Uncached       uint64            `json:"uncached"`
	Absent         map[string]uint64 `json:"absent"`

	// The args queue: its slots, the most ever in use, and what the
	// queue_full launches would have carried and how many of them have no
	// record.
	Queue             uint64 `json:"queue"`
	QueueHighWater    uint64 `json:"queue_high_water"`
	QueueFullBytes    uint64 `json:"queue_full_bytes"`
	QueueFullUnlisted uint64 `json:"queue_full_unlisted"`

	// Graph is the account of graph node snapshots, absent (null) when
	// they were not collected.
	Graph *graphArgsTotals `json:"graph"`
}

// launchArgs is one launch's record parts put back together.
type launchArgs struct {
	head  argsRecord
	image []byte
	parts int
}

// assembleArgs joins each launch's parts, failing on a part out of order, a
// gap in the image, a missing last part, or an image of the wrong length.
func assembleArgs(t *testing.T, records []argsRecord) map[uint32]*launchArgs {
	t.Helper()
	out := map[uint32]*launchArgs{}
	open := map[uint32]bool{}
	for _, r := range records {
		if r.Kind != "args" {
			t.Fatalf("args record of kind %q", r.Kind)
		}
		l := out[r.Correlation]
		if r.Part == 0 {
			if l != nil {
				t.Fatalf("correlation %d has two first parts", r.Correlation)
			}
			l = &launchArgs{head: r}
			out[r.Correlation] = l
		} else if l == nil || !open[r.Correlation] || uint32(l.parts) != r.Part {
			t.Fatalf("correlation %d: part %d out of order", r.Correlation, r.Part)
		}
		if r.Offset != uint64(len(l.image)) {
			t.Fatalf("correlation %d part %d starts at %d, image holds %d", r.Correlation, r.Part, r.Offset, len(l.image))
		}
		b, err := hex.DecodeString(r.Hex)
		if err != nil {
			t.Fatalf("correlation %d part %d: %v", r.Correlation, r.Part, err)
		}
		l.image = append(l.image, b...)
		l.parts++
		open[r.Correlation] = !r.Last
	}
	for c, l := range out {
		if open[c] {
			t.Errorf("correlation %d has no last part", c)
		}
		if uint64(len(l.image)) != l.head.Size {
			t.Errorf("correlation %d: image of %d bytes, record says %d", c, len(l.image), l.head.Size)
		}
	}
	return out
}

// param returns parameter i's bytes from a launch's image by its layout.
func (l *launchArgs) param(t *testing.T, i int) []byte {
	t.Helper()
	if l.head.Params == nil || i >= len(*l.head.Params) {
		t.Fatalf("correlation %d has no parameter %d", l.head.Correlation, i)
	}
	p := (*l.head.Params)[i]
	if p.Absent != "" || p.Offset == nil || p.Size == nil {
		t.Fatalf("correlation %d parameter %d is absent (%s)", l.head.Correlation, i, p.Absent)
	}
	end := *p.Offset + *p.Size
	if end > uint64(len(l.image)) {
		t.Fatalf("correlation %d parameter %d ends at %d, past the %d-byte image", l.head.Correlation, i, end, len(l.image))
	}
	return l.image[*p.Offset:end]
}

// knownImage is the device-side layout of the six arguments the args
// scenario passes: M, N, K, alpha, big and ptr.
func knownImage(pointer uint64) []byte {
	b := make([]byte, 32)
	binary.LittleEndian.PutUint32(b[0:], 1024)
	binary.LittleEndian.PutUint32(b[4:], 2048)
	binary.LittleEndian.PutUint32(b[8:], 4097)
	binary.LittleEndian.PutUint32(b[12:], math.Float32bits(1.5))
	binary.LittleEndian.PutUint64(b[16:], 0x123456789)
	binary.LittleEndian.PutUint64(b[24:], pointer)
	return b
}

// TestArgsCapture launches kernels with known scalars down both argument
// paths and every launch call that takes them, and checks that each launch's
// bytes decode, by the layout the driver gave, to exactly the values passed,
// with the path recorded. A pointer argument must come out as its own value,
// never as the bytes it points at. Launches whose sizes cannot be learned
// must come out absent with their reason, bounded launches cut and counted,
// and every count in the finalized record must match the journal.
//
// A runtime launch may name a CUkernel rather than a host stub, as nvcc 13
// compiles <<<>>>: it must decode through the kernel's own layout, and a
// driver launch of the same CUkernel after it must too. A layout one domain
// could not learn must not answer for the other.
func TestArgsCapture(t *testing.T) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1"}, "args")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Fired != 44 || result.Offered != 21 {
		t.Fatalf("stub delivered %d callbacks and %d kernels, want 44 and 21", result.Fired, result.Offered)
	}
	// Six parameters and the refusal past them, for each of three handles,
	// plus three calls for the wide kernel, two for the one whose second size
	// is unbelievable, one each for the refused and the parameterless ones:
	// one layout per handle and domain, however often it launches. Then
	// seven each for the CUkernel in both domains and the misused stub's
	// runtime launch, and one for the driver's refusal of that stub.
	if result.ParamInfoCalls != 50 {
		t.Errorf("param info calls = %d, want 50: one layout per handle and domain", result.ParamInfoCalls)
	}
	c := only(t, captures)
	if got := capabilityString(t, c, "arg_capture"); got != "collected" {
		t.Errorf("capability arg_capture = %q, want collected", got)
	}
	launches := assembleArgs(t, c.args)
	want := knownImage(result.Pointer)
	if bytes.Contains(c.argsHex(), []byte(hex.EncodeToString(bytes.Repeat([]byte{0xee}, 8)))) {
		t.Error("journal holds the bytes the pointer argument points at")
	}

	exact := []struct {
		correlation uint32
		domain      string
		cbid        uint32
		path        string
	}{
		{301, "driver", 307, "params"},
		{302, "driver", 307, "extra"},
		{303, "driver", 652, "params"},
		{304, "driver", 652, "extra"},
		{305, "driver", 477, "params"},
		{306, "runtime", 211, "params"},
		{307, "runtime", 430, "params"},
		{308, "runtime", 269, "params"},
		{317, "runtime", 211, "params"},
		{318, "driver", 307, "params"},
		{320, "runtime", 211, "params"},
	}
	for _, tt := range exact {
		l := launches[tt.correlation]
		if l == nil {
			t.Errorf("correlation %d: no args record", tt.correlation)
			continue
		}
		h := l.head
		if h.Domain != tt.domain || h.CBID != tt.cbid || h.Path != tt.path {
			t.Errorf("correlation %d: %s cbid %d path %q, want %s cbid %d path %q", tt.correlation, h.Domain, h.CBID, h.Path, tt.domain, tt.cbid, tt.path)
		}
		if !bytes.Equal(l.image, want) {
			t.Errorf("correlation %d: image\n%x\nwant\n%x", tt.correlation, l.image, want)
			continue
		}
		if h.Size != 32 || h.FullSize != 32 || h.Absent != "" || h.LayoutAbsent != "" {
			t.Errorf("correlation %d: size %d full %d absent %q/%q, want 32 32 and none", tt.correlation, h.Size, h.FullSize, h.Absent, h.LayoutAbsent)
		}
		le := binary.LittleEndian
		if m, n, k := int32(le.Uint32(l.param(t, 0))), int32(le.Uint32(l.param(t, 1))), int32(le.Uint32(l.param(t, 2))); m != 1024 || n != 2048 || k != 4097 {
			t.Errorf("correlation %d: M, N, K = %d, %d, %d, want 1024, 2048, 4097", tt.correlation, m, n, k)
		}
		if f := math.Float32frombits(le.Uint32(l.param(t, 3))); f != 1.5 {
			t.Errorf("correlation %d: alpha = %v, want 1.5", tt.correlation, f)
		}
		if v := int64(le.Uint64(l.param(t, 4))); v != 0x123456789 {
			t.Errorf("correlation %d: big = %#x, want 0x123456789", tt.correlation, v)
		}
		if p := le.Uint64(l.param(t, 5)); p != result.Pointer {
			t.Errorf("correlation %d: pointer = %#x, want its own value %#x", tt.correlation, p, result.Pointer)
		}
	}

	// The runtime's own driver launch inside 306 is the same launch.
	n306 := 0
	for _, r := range c.args {
		if r.Correlation == 306 && r.Part == 0 {
			n306++
		}
	}
	if n306 != 1 {
		t.Errorf("correlation 306 has %d records, want 1: the nested driver launch is the runtime's", n306)
	}

	absent := []struct {
		correlation uint32
		path        string
		reason      string
	}{
		{309, "params", "unresolved"},
		{310, "params", "param_info_error"},
		{314, "extra", "extra_malformed"},
		{319, "params", "param_info_error"},
		{321, "params", "unclassified"},
	}
	for _, tt := range absent {
		l := launches[tt.correlation]
		if l == nil {
			t.Errorf("correlation %d: no args record", tt.correlation)
			continue
		}
		h := l.head
		if h.Path != tt.path || h.Absent != tt.reason || h.Params != nil || h.Size != 0 || len(l.image) != 0 {
			t.Errorf("correlation %d: path %q absent %q params %v size %d, want %q, absent %q, no layout and no bytes", tt.correlation, h.Path, h.Absent, h.Params, h.Size, tt.path, tt.reason)
		}
	}

	if l := launches[311]; l == nil {
		t.Error("correlation 311: no args record")
	} else {
		ps := *l.head.Params
		if ps[3].Absent != "null_param" {
			t.Errorf("correlation 311: parameter 3 absent %q, want null_param", ps[3].Absent)
		}
		for _, i := range []int{0, 1, 2, 4, 5} {
			if got, w := l.param(t, i), want[*ps[i].Offset:*ps[i].Offset+*ps[i].Size]; !bytes.Equal(got, w) {
				t.Errorf("correlation 311: parameter %d = %x, want %x", i, got, w)
			}
		}
	}
	if l := launches[312]; l == nil {
		t.Error("correlation 312: no args record")
	} else {
		ps := *l.head.Params
		if l.head.Size != 4 || l.head.FullSize != 8200 || ps[1].Absent != "launch_bound" || !bytes.Equal(l.image, want[:4]) {
			t.Errorf("correlation 312: size %d full %d parameter 1 absent %q image %x, want 4, 8200, launch_bound, %x", l.head.Size, l.head.FullSize, ps[1].Absent, l.image, want[:4])
		}
	}
	if l := launches[313]; l == nil {
		t.Error("correlation 313: no args record")
	} else {
		full := make([]byte, 6000)
		for i := range full {
			full[i] = byte(i * 7)
		}
		if l.head.Path != "extra" || l.head.Size != 4096 || l.head.FullSize != 6000 || !bytes.Equal(l.image, full[:4096]) || l.parts < 2 {
			t.Errorf("correlation 313: path %q size %d full %d in %d parts, image prefix ok %v; want extra, 4096 of 6000 in several parts", l.head.Path, l.head.Size, l.head.FullSize, l.parts, bytes.Equal(l.image, full[:4096]))
		}
	}
	if l := launches[315]; l == nil || l.head.Params == nil || len(*l.head.Params) != 0 || l.head.Size != 0 {
		t.Errorf("correlation 315: want an empty layout and no bytes, got %+v", l)
	}

	// A size the driver reported but the agent cannot believe is unknown:
	// the parameter has no offset or size, never a size of 0, and the image
	// stops before it.
	if l := launches[316]; l == nil {
		t.Error("correlation 316: no args record")
	} else {
		ps := *l.head.Params
		if len(ps) != 2 || ps[1].Absent != "param_info_error" || ps[1].Size != nil || ps[1].Offset != nil {
			t.Errorf("correlation 316: layout %+v, want parameter 1 absent as param_info_error with no offset or size", ps)
		} else if !bytes.Equal(l.image, want[:4]) || l.head.FullSize != 4 {
			t.Errorf("correlation 316: image %x of full size %d, want %x of 4", l.image, l.head.FullSize, want[:4])
		}
	}

	fin := c.finalized
	if fin == nil || fin.Args == nil {
		t.Fatal("finalized record carries no args")
	}
	wantTotals := argsTotals{
		Launches: 21, Recorded: 21, Params: 17, Extra: 4, Nested: 1,
		Bytes: 12*32 + 4 + 4096 + 4, Truncated: 2, Records: uint64(len(c.args)),
		Absent: map[string]uint64{
			"no_param_info": 0, "unresolved": 1, "param_info_error": 3, "null_param": 1,
			"launch_bound": 1, "param_limit": 0, "no_args": 0, "extra_malformed": 1,
			"unclassified": 1, "queue_full": 0,
		},
		Queue: 2048,
		Graph: idleGraphs(),
	}
	// How full the queue got depends on when the drain ran; it holds at
	// least one record and never more than were written.
	if hw := fin.Args.QueueHighWater; hw < 1 || hw > uint64(len(c.args)) {
		t.Errorf("queue_high_water %d, want 1 to %d", hw, len(c.args))
	}
	wantTotals.QueueHighWater = fin.Args.QueueHighWater
	if !reflect.DeepEqual(*fin.Args, wantTotals) {
		t.Errorf("finalized args = %+v, want %+v", *fin.Args, wantTotals)
	}
	if k := fin.ByKind["args"]; k.Offered != uint64(len(c.args)) || k.Retained != k.Offered || k.Dropped != 0 {
		t.Errorf("by_kind args = %+v, want %d offered and retained", k, len(c.args))
	}
	var paths [2]uint64
	for _, l := range launches {
		paths[slices.Index([]string{"params", "extra"}, l.head.Path)]++
	}
	if paths != [2]uint64{fin.Args.Params, fin.Args.Extra} {
		t.Errorf("journal holds %v launches by path, finalized says params %d extra %d", paths, fin.Args.Params, fin.Args.Extra)
	}
}

// TestArgsOff runs the same launches with argument capture off. The journal
// must hold no argument record and no argument byte, the producer must not
// have asked the driver for a single layout, and the capability record must
// say capture was off.
func TestArgsOff(t *testing.T) {
	for _, env := range [][]string{nil, {"CUDAPROF_ARGS=0"}, {"CUDAPROF_ARGS="}} {
		result, status, captures := runEnv(t, env, "args")
		if status.ExitStatus() != 0 {
			t.Fatalf("%v: harness exited %v", env, status)
		}
		c := only(t, captures)
		if n := c.counts[kindArgs]; n != 0 || c.argBytes != 0 {
			t.Errorf("%v: journal holds %d args records, %d bytes; want none", env, n, c.argBytes)
		}
		if result.ParamInfoCalls != 0 {
			t.Errorf("%v: producer asked for %d parameter layouts with capture off", env, result.ParamInfoCalls)
		}
		if got := capabilityString(t, c, "arg_capture"); got != "off" {
			t.Errorf("%v: capability arg_capture = %q, want off", env, got)
		}
		if c.finalized == nil || c.finalized.Args != nil {
			t.Errorf("%v: finalized args = %+v, want null", env, c.finalized)
		}
		// The bytes themselves, wherever a record might carry them.
		raw, err := os.ReadFile(c.path)
		if err != nil {
			t.Fatal(err)
		}
		if image := hex.EncodeToString(knownImage(result.Pointer)[:16]); bytes.Contains(raw, []byte(image)) {
			t.Errorf("%v: journal holds the argument image %s", env, image)
		}
	}
}

// TestArgsNoParamInfo runs against a driver without cuFuncGetParamInfo. No
// size can be learned, so kernelParams launches carry no bytes and say why,
// while extra launches still carry their buffer, with the layout marked
// absent. Nothing is recorded as a zero-length parameter.
func TestArgsNoParamInfo(t *testing.T) {
	result, _, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_TEST_NO_PARAM_INFO=1"}, "args")
	c := only(t, captures)
	if result.ParamInfoCalls != 0 {
		t.Errorf("param info calls = %d with no cuFuncGetParamInfo", result.ParamInfoCalls)
	}
	launches := assembleArgs(t, c.args)
	want := knownImage(result.Pointer)
	for corr := uint32(301); corr <= 321; corr++ {
		l := launches[corr]
		if l == nil {
			t.Errorf("correlation %d: no args record", corr)
			continue
		}
		h := l.head
		if h.Params != nil {
			t.Errorf("correlation %d: a layout with no way to learn one", corr)
		}
		switch {
		case corr == 314:
			if h.Absent != "extra_malformed" {
				t.Errorf("correlation 314: absent %q, want extra_malformed", h.Absent)
			}
		case h.Path == "extra":
			if h.LayoutAbsent != "no_param_info" || len(l.image) == 0 {
				t.Errorf("correlation %d: layout_absent %q, %d bytes; want no_param_info and the buffer", corr, h.LayoutAbsent, len(l.image))
			}
			if corr != 313 && !bytes.Equal(l.image, want) {
				t.Errorf("correlation %d: image %x, want %x", corr, l.image, want)
			}
		default:
			if h.Absent != "no_param_info" || len(l.image) != 0 {
				t.Errorf("correlation %d: absent %q, %d bytes; want no_param_info and no bytes", corr, h.Absent, len(l.image))
			}
		}
	}
	if got := c.finalized.Args.Absent["no_param_info"]; got != 20 {
		t.Errorf("absent no_param_info = %d, want 20: every launch but the malformed one", got)
	}
}

// TestArgsCaptureBound sets the capture's argument budget below what the
// launches need. A launch past it gets no record and is counted, so recorded
// and capture_bound still account for every launch.
func TestArgsCaptureBound(t *testing.T) {
	_, _, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_ARGS_TOTAL_BYTES=40"}, "args")
	c := only(t, captures)
	launches := assembleArgs(t, c.args)
	var got []uint32
	for corr := range launches {
		got = append(got, corr)
	}
	slices.Sort(got)
	// 301 takes 32 of the 40 bytes, 312 and 316 four each; the rest need
	// none.
	if want := []uint32{301, 309, 310, 312, 314, 315, 316, 319, 321}; !slices.Equal(got, want) {
		t.Errorf("recorded launches %v, want %v", got, want)
	}
	a := c.finalized.Args
	if a.Recorded != uint64(len(launches)) || a.CaptureBound != 12 || a.Recorded+a.CaptureBound != a.Launches || a.Bytes != 40 {
		t.Errorf("recorded %d capture_bound %d launches %d bytes %d, want %d, 12, their sum, 40", a.Recorded, a.CaptureBound, a.Launches, a.Bytes, len(launches))
	}
}

// argsHex is every args record's hex, joined, for searching.
func (c capture) argsHex() []byte {
	var b bytes.Buffer
	for _, r := range c.args {
		b.WriteString(r.Hex)
	}
	return b.Bytes()
}

// capabilityString is one string field of the capability record.
func capabilityString(t *testing.T, c capture, field string) string {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(c.capabilityJSON, &m); err != nil {
		t.Fatalf("capability: %v", err)
	}
	s, _ := m[field].(string)
	return s
}
