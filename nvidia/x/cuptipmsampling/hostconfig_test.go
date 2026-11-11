package cuptipmsampling

import (
	"errors"
	"math"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
)

// fakeHost is a host profiler whose calls record what they were given.
type fakeHost struct {
	t        *testing.T
	version  uint32
	fail     string // stage that fails
	passes   uint
	size     uint
	initSize uint
	avail    uintptr
	chip     string
	metrics  []string
	closes   int
	closeErr error
}

var errNative = errors.New("native failure")

func (f *fakeHost) api() hostAPI {
	return hostAPI{
		version: func() (uint32, error) {
			if f.fail == "version" {
				return 0, errNative
			}
			return f.version, nil
		},
		initialize: func(p *cupti.ProfilerHostInitializeParams) error {
			f.initSize = p.StructSize
			if p.ProfilerType != cupti.ProfilerTypePmSampling {
				f.t.Errorf("profiler type %d, want PM sampling", p.ProfilerType)
			}
			f.avail = p.PCounterAvailabilityImage
			chip, err := cString(p.PChipName, maxChipNameScan)
			if err != nil {
				f.t.Errorf("chip: %v", err)
			}
			f.chip = chip
			if f.fail == "no object" {
				return nil
			}
			p.PHostObject = 7
			if f.fail == "initialize" {
				return errNative
			}
			return nil
		},
		deinitialize: func(p *cupti.ProfilerHostDeinitializeParams) error {
			if p.StructSize != 24 || p.PHostObject != 7 {
				f.t.Errorf("deinitialize size=%d host=%d", p.StructSize, p.PHostObject)
			}
			f.closes++
			return f.closeErr
		},
		add: func(p *cupti.ProfilerHostConfigAddMetricsParams) error {
			if p.StructSize != 40 || p.PHostObject != 7 {
				f.t.Errorf("add size=%d host=%d", p.StructSize, p.PHostObject)
			}
			table := unsafe.Slice((*uintptr)(*(*unsafe.Pointer)(unsafe.Pointer(&p.PpMetricNames))), p.NumMetrics)
			f.metrics = nil
			for _, ptr := range table {
				name, err := cString(ptr, maxNameBytes+1)
				if err != nil {
					f.t.Errorf("metric: %v", err)
				}
				f.metrics = append(f.metrics, name)
			}
			if f.fail == "add" {
				return errNative
			}
			return nil
		},
		size: func(p *cupti.ProfilerHostGetConfigImageSizeParams) error {
			if p.StructSize != 32 || p.PHostObject != 7 {
				f.t.Errorf("size size=%d host=%d", p.StructSize, p.PHostObject)
			}
			p.ConfigImageSize = f.size
			if f.fail == "size" {
				return errNative
			}
			return nil
		},
		config: func(p *cupti.ProfilerHostGetConfigImageParams) error {
			if p.StructSize != 40 || p.PHostObject != 7 || p.ConfigImageSize != f.size || p.PConfigImage == 0 {
				f.t.Errorf("config params %+v", *p)
			}
			image := unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&p.PConfigImage))), p.ConfigImageSize)
			for i := range image {
				image[i] = byte(i + 1)
			}
			if f.fail == "config" {
				return errNative
			}
			return nil
		},
		passes: func(p *cupti.ProfilerHostGetNumOfPassesParams) error {
			if p.StructSize != 40 || p.ConfigImageSize != f.size || p.PConfigImage == 0 {
				f.t.Errorf("passes params %+v", *p)
			}
			p.NumOfPasses = f.passes
			if f.fail == "passes" {
				return errNative
			}
			return nil
		},
		evaluate: func(p *cupti.ProfilerHostEvaluateToGpuValuesParams) error {
			if p.StructSize != 72 || p.PHostObject != 7 || p.NumMetrics != uint(len(f.metrics)) {
				f.t.Errorf("evaluate params %+v", *p)
			}
			if f.fail == "evaluate" {
				return errNative
			}
			// Write every value except the last, which stays unwritten.
			values := unsafe.Slice((*float64)(*(*unsafe.Pointer)(unsafe.Pointer(&p.PMetricValues))), p.NumMetrics)
			for i := range values[:len(values)-1] {
				values[i] = float64(p.RangeIndex*10 + uint(i))
			}
			return nil
		},
	}
}

func newFakeHost(t *testing.T) *fakeHost {
	return &fakeHost{t: t, version: 130400, passes: 1, size: 16}
}

func TestNewHostConfigInputs(t *testing.T) {
	tooMany := make([]string, maxMetrics+1)
	for i := range tooMany {
		tooMany[i] = "m" + strings.Repeat("x", i)
	}
	tests := []struct {
		name    string
		chip    string
		metrics []string
	}{
		{"empty chip", "", []string{"a"}},
		{"chip with NUL", "GB\x0020B", []string{"a"}},
		{"long chip", strings.Repeat("c", maxNameBytes+1), []string{"a"}},
		{"no metrics", "GB20B", nil},
		{"too many metrics", "GB20B", tooMany},
		{"empty metric", "GB20B", []string{"a", ""}},
		{"metric with NUL", "GB20B", []string{"a\x00b"}},
		{"long metric", "GB20B", []string{strings.Repeat("m", maxNameBytes+1)}},
		{"duplicate metric", "GB20B", []string{"a", "b", "a"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFakeHost(t)
			api := f.api()
			api.version = func() (uint32, error) { t.Error("invalid input reached CUPTI"); return 130400, nil }
			h, err := newHostConfig(tt.chip, nil, tt.metrics, api)
			if err == nil || h != nil {
				t.Fatalf("h=%v err=%v", h, err)
			}
		})
	}
}

func TestNewHostConfigVersion(t *testing.T) {
	tests := []struct {
		version  uint32
		initSize uint // 0: refused
	}{
		{24, 48},
		{28, 48},
		{130001, 48},
		{130101, 48},
		{130200, 56},
		{130202, 56},
		{130301, 56},
		{130400, 56},
		{130401, 56},
		{130500, 56},
		{0, 0},
		{27, 0},
		{130100, 0},
		{130600, 0},
		{140000, 0},
	}
	for _, tt := range tests {
		f := newFakeHost(t)
		f.version = tt.version
		h, err := newHostConfig("GB20B", nil, []string{"a"}, f.api())
		if tt.initSize == 0 {
			if h != nil || !errors.Is(err, errors.ErrUnsupported) || f.initSize != 0 {
				t.Errorf("%d: h=%v err=%v initialized=%v", tt.version, h, err, f.initSize != 0)
			}
			continue
		}
		if err != nil {
			t.Errorf("%d: %v", tt.version, err)
			continue
		}
		if f.initSize != tt.initSize {
			t.Errorf("%d: initialize struct size %d, want %d", tt.version, f.initSize, tt.initSize)
		}
		if err := h.Close(); err != nil {
			t.Error(err)
		}
	}
	f := newFakeHost(t)
	f.fail = "version"
	if _, err := newHostConfig("GB20B", nil, []string{"a"}, f.api()); !errors.Is(err, errNative) {
		t.Errorf("version failure: %v", err)
	}
}

func TestNewHostConfig(t *testing.T) {
	f := newFakeHost(t)
	avail := []byte{9, 9, 9}
	metrics := []string{"dram__bytes.sum", "lts__t_sector_hit_rate.pct"}
	h, err := newHostConfig("GB20B", avail, metrics, f.api())
	if err != nil {
		t.Fatal(err)
	}
	if f.chip != "GB20B" || f.avail == 0 || strings.Join(f.metrics, ",") != strings.Join(metrics, ",") {
		t.Fatalf("native inputs chip=%q avail=%#x metrics=%q", f.chip, f.avail, f.metrics)
	}
	if f.avail == uintptr(unsafe.Pointer(&avail[0])) {
		t.Error("availability aliases caller storage")
	}
	img := h.ConfigImage()
	if len(img) != 16 || img[0] != 1 || img[15] != 16 {
		t.Fatalf("config image %v", img)
	}
	img[0] = 42
	if h.ConfigImage()[0] != 1 {
		t.Error("ConfigImage aliases internal storage")
	}
	m := h.Metrics()
	m[0] = "x"
	if h.Metrics()[0] != metrics[0] {
		t.Error("Metrics aliases internal storage")
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	if f.closes != 1 || h.ConfigImage() != nil {
		t.Fatalf("closes=%d image=%v", f.closes, h.ConfigImage())
	}
	if err := h.Close(); err != nil || f.closes != 1 {
		t.Fatalf("second close: %v closes=%d", err, f.closes)
	}

	f = newFakeHost(t)
	h, err = newHostConfig("GB20B", nil, metrics, f.api())
	if err != nil {
		t.Fatal(err)
	}
	if f.avail != 0 {
		t.Error("nil availability passed as nonzero pointer")
	}
	h.Close()
}

func TestNewHostConfigFailures(t *testing.T) {
	tests := []struct {
		stage  string
		size   uint
		passes uint
		closes int
	}{
		{stage: "initialize", closes: 1},
		{stage: "no object", closes: 0},
		{stage: "add", closes: 1},
		{stage: "size", closes: 1},
		{stage: "zero size", size: 0, closes: 1},
		{stage: "oversize", size: maxConfigBytes + 1, closes: 1},
		{stage: "config", closes: 1},
		{stage: "passes", closes: 1},
		{stage: "two passes", passes: 2, closes: 1},
	}
	for _, tt := range tests {
		t.Run(tt.stage, func(t *testing.T) {
			f := newFakeHost(t)
			f.fail = tt.stage
			switch tt.stage {
			case "zero size", "oversize":
				f.size = tt.size
			case "two passes":
				f.passes = tt.passes
			}
			h, err := newHostConfig("GB20B", nil, []string{"a"}, f.api())
			if err == nil || h != nil {
				t.Fatalf("h=%v err=%v", h, err)
			}
			if f.closes != tt.closes {
				t.Fatalf("deinitializations=%d, want %d", f.closes, tt.closes)
			}
		})
	}
}

func TestHostConfigCleanupRetry(t *testing.T) {
	f := newFakeHost(t)
	f.fail = "add"
	cleanup := errors.New("deinitialize failed")
	f.closeErr = cleanup
	h, err := newHostConfig("GB20B", nil, []string{"a"}, f.api())
	if h == nil || !errors.Is(err, errNative) || !errors.Is(err, cleanup) {
		t.Fatalf("h=%v err=%v", h, err)
	}
	if !errors.Is(h.Close(), cleanup) || h.host != 7 || h.pointers == nil {
		t.Fatalf("failed close lost native state: host=%d", h.host)
	}
	f.closeErr = nil
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	if f.closes != 3 || h.host != 0 {
		t.Fatalf("closes=%d host=%d", f.closes, h.host)
	}
	if _, err := h.Evaluate([]byte{1}, 0); err == nil {
		t.Fatal("closed host evaluated")
	}
}

func TestHostConfigEvaluate(t *testing.T) {
	f := newFakeHost(t)
	h, err := newHostConfig("GB20B", nil, []string{"a", "b", "c"}, f.api())
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	image := []byte{1, 2, 3, 4}
	values, err := h.Evaluate(image, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 3 || values[0] != 30 || values[1] != 31 || !math.IsNaN(values[2]) {
		t.Fatalf("values %v, want [30 31 NaN]", values)
	}
	if _, err := h.Evaluate(nil, 0); err == nil {
		t.Fatal("empty image evaluated")
	}
	f.fail = "evaluate"
	if _, err := h.Evaluate(image, 0); !errors.Is(err, errNative) {
		t.Fatalf("native error lost: %v", err)
	}
}

func TestCString(t *testing.T) {
	tests := []struct {
		in    []byte
		limit int
		want  string
		ok    bool
	}{
		{[]byte("GB20B\x00"), 256, "GB20B", true},
		{[]byte("\x00"), 256, "", false},
		{[]byte("abcd\x00"), 4, "", false},
		{[]byte("abcd\x00"), 5, "abcd", true},
	}
	for _, tt := range tests {
		got, err := cString(uintptr(unsafe.Pointer(&tt.in[0])), tt.limit)
		if got != tt.want || (err == nil) != tt.ok {
			t.Errorf("cString(%q, %d) = %q, %v", tt.in, tt.limit, got, err)
		}
	}
	if _, err := cString(0, 1); err == nil {
		t.Error("null pointer accepted")
	}
}
