package cuptix

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
)

// Input bounds for [NewHostConfig].
const (
	maxNameBytes    = 256
	maxMetrics      = 64
	maxConfigBytes  = 16 << 20
	maxChipNameScan = 256
)

type pmHostAPI struct {
	version      func() (uint32, error)
	initialize   func(*cupti.ProfilerHostInitializeParams) error
	deinitialize func(*cupti.ProfilerHostDeinitializeParams) error
	add          func(*cupti.ProfilerHostConfigAddMetricsParams) error
	size         func(*cupti.ProfilerHostGetConfigImageSizeParams) error
	config       func(*cupti.ProfilerHostGetConfigImageParams) error
	passes       func(*cupti.ProfilerHostGetNumOfPassesParams) error
	evaluate     func(*cupti.ProfilerHostEvaluateToGpuValuesParams) error
}

func nativeHostAPI() pmHostAPI {
	return pmHostAPI{
		version:      cupti.GetVersion,
		initialize:   cupti.ProfilerHostInitialize,
		deinitialize: cupti.ProfilerHostDeinitialize,
		add:          cupti.ProfilerHostConfigAddMetrics,
		size:         cupti.ProfilerHostGetConfigImageSize,
		config:       cupti.ProfilerHostGetConfigImage,
		passes:       cupti.ProfilerHostGetNumOfPasses,
		evaluate:     cupti.ProfilerHostEvaluateToGpuValues,
	}
}

// HostConfig owns a CUPTI host profiler object of the PM sampling type: it
// schedules metrics into a configuration image for [Config.ConfigImage] and
// evaluates decoded counter data images into metric values. A Range Profiler
// plan is not a substitute; the profiler type selects native scheduling and
// evaluation. Do not copy a HostConfig. Close must succeed before its pinned
// storage is released.
type HostConfig struct {
	api      pmHostAPI
	mu       sync.Mutex
	host     uintptr
	pin      runtime.Pinner
	chip     []byte
	avail    []byte
	names    [][]byte
	pointers []uintptr
	metrics  []string
	config   []byte
}

// NewHostConfig schedules metrics for chip, a name such as one returned by
// [ChipName]. availability is an optional image from [CounterAvailability]
// that lets CUPTI reject counters the device cannot collect. The metrics must
// be distinct, at most 64, and fit in one pass, as PM sampling requires.
//
// NewHostConfig needs no device or context. It refuses CUPTI versions this
// package has not qualified with an error wrapping [errors.ErrUnsupported].
// A nonnil HostConfig accompanying an error retains a native object whose
// release failed; call Close to retry.
func NewHostConfig(chip string, availability []byte, metrics []string) (*HostConfig, error) {
	return newHostConfig(chip, availability, metrics, nativeHostAPI())
}

func newHostConfig(chip string, availability []byte, metrics []string, api pmHostAPI) (h *HostConfig, err error) {
	if err := checkName("chip", chip); err != nil {
		return nil, err
	}
	if len(metrics) == 0 || len(metrics) > maxMetrics {
		return nil, fmt.Errorf("cuptipmsampling: %d metrics, want 1 to %d", len(metrics), maxMetrics)
	}
	seen := make(map[string]bool, len(metrics))
	for _, m := range metrics {
		if err := checkName("metric", m); err != nil {
			return nil, err
		}
		if seen[m] {
			return nil, fmt.Errorf("cuptipmsampling: duplicate metric %q", m)
		}
		seen[m] = true
	}
	v, err := api.version()
	if err != nil {
		return nil, fmt.Errorf("cuptipmsampling: get version: %w", err)
	}
	size := hostInitializeStructSize(v)
	if size == 0 || unsafe.Sizeof(uintptr(0)) != 8 {
		return nil, fmt.Errorf("cuptipmsampling: host configuration for CUPTI %d: %w", v, errors.ErrUnsupported)
	}

	h = &HostConfig{api: api, chip: append([]byte(chip), 0), metrics: append([]string(nil), metrics...)}
	defer func() {
		if err != nil {
			if cerr := h.Close(); cerr != nil {
				err = errors.Join(err, cerr)
				return
			}
			h = nil
		}
	}()
	h.pin.Pin(&h.chip[0])
	init := cupti.ProfilerHostInitializeParams{StructSize: size, ProfilerType: cupti.ProfilerTypePmSampling, PChipName: uintptr(unsafe.Pointer(&h.chip[0]))}
	if len(availability) > 0 {
		h.avail = append([]byte(nil), availability...)
		h.pin.Pin(&h.avail[0])
		init.PCounterAvailabilityImage = uintptr(unsafe.Pointer(&h.avail[0]))
	}
	err = api.initialize(&init)
	h.host = init.PHostObject
	if err != nil {
		return h, fmt.Errorf("cuptipmsampling: initialize host: %w", err)
	}
	if h.host == 0 {
		return h, errors.New("cuptipmsampling: initialize host returned no object")
	}

	// The name table stays pinned for the host object's lifetime, so no
	// assumption about native retention after AddMetrics is needed.
	h.names = make([][]byte, len(metrics))
	h.pointers = make([]uintptr, len(metrics))
	for i, m := range metrics {
		h.names[i] = append([]byte(m), 0)
		h.pin.Pin(&h.names[i][0])
		h.pointers[i] = uintptr(unsafe.Pointer(&h.names[i][0]))
	}
	h.pin.Pin(&h.pointers[0])
	add := cupti.ProfilerHostConfigAddMetricsParams{PHostObject: h.host, PpMetricNames: uintptr(unsafe.Pointer(&h.pointers[0])), NumMetrics: uint(len(h.pointers))}
	add.StructSize = uint(unsafe.Offsetof(add.NumMetrics) + unsafe.Sizeof(add.NumMetrics))
	if err := api.add(&add); err != nil {
		return h, fmt.Errorf("cuptipmsampling: add metrics: %w", err)
	}
	sz := cupti.ProfilerHostGetConfigImageSizeParams{PHostObject: h.host}
	sz.StructSize = uint(unsafe.Offsetof(sz.ConfigImageSize) + unsafe.Sizeof(sz.ConfigImageSize))
	if err := api.size(&sz); err != nil {
		return h, fmt.Errorf("cuptipmsampling: configuration size: %w", err)
	}
	if sz.ConfigImageSize == 0 || sz.ConfigImageSize > maxConfigBytes {
		return h, fmt.Errorf("cuptipmsampling: configuration size %d out of range", sz.ConfigImageSize)
	}
	h.config = make([]byte, sz.ConfigImageSize)
	h.pin.Pin(&h.config[0])
	get := cupti.ProfilerHostGetConfigImageParams{PHostObject: h.host, ConfigImageSize: sz.ConfigImageSize, PConfigImage: uintptr(unsafe.Pointer(&h.config[0]))}
	get.StructSize = uint(unsafe.Offsetof(get.PConfigImage) + unsafe.Sizeof(get.PConfigImage))
	if err := api.config(&get); err != nil {
		return h, fmt.Errorf("cuptipmsampling: configuration image: %w", err)
	}
	passes := cupti.ProfilerHostGetNumOfPassesParams{ConfigImageSize: sz.ConfigImageSize, PConfigImage: get.PConfigImage}
	passes.StructSize = uint(unsafe.Offsetof(passes.NumOfPasses) + unsafe.Sizeof(passes.NumOfPasses))
	if err := api.passes(&passes); err != nil {
		return h, fmt.Errorf("cuptipmsampling: passes: %w", err)
	}
	if passes.NumOfPasses != 1 {
		return h, fmt.Errorf("cuptipmsampling: metrics need %d passes, PM sampling allows 1", passes.NumOfPasses)
	}
	return h, nil
}

func checkName(kind, s string) error {
	if s == "" || len(s) > maxNameBytes || strings.IndexByte(s, 0) >= 0 {
		return fmt.Errorf("cuptipmsampling: invalid %s name %q", kind, s)
	}
	return nil
}

// ConfigImage returns a copy of the configuration image, or nil after Close.
func (h *HostConfig) ConfigImage() []byte {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.host == 0 {
		return nil
	}
	return append([]byte(nil), h.config...)
}

// Metrics returns the metric names in the order Evaluate reports them.
func (h *HostConfig) Metrics() []string {
	return append([]string(nil), h.metrics...)
}

// Evaluate returns the metrics of sample sampleIndex in counterData, in
// [HostConfig.Metrics] order. counterData must be a counter data image decoded
// by a [Session] configured with this HostConfig's image; it is read in place,
// not parsed or copied. A value CUPTI does not produce is NaN.
func (h *HostConfig) Evaluate(counterData []byte, sampleIndex uint) ([]float64, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.host == 0 {
		return nil, errors.New("cuptipmsampling: host configuration is closed")
	}
	if len(counterData) == 0 {
		return nil, errors.New("cuptipmsampling: empty counter data image")
	}
	values := make([]float64, len(h.pointers))
	for i := range values {
		values[i] = math.NaN()
	}
	var pin runtime.Pinner
	pin.Pin(&counterData[0])
	pin.Pin(&values[0])
	defer pin.Unpin()
	p := cupti.ProfilerHostEvaluateToGpuValuesParams{
		PHostObject:          h.host,
		PCounterDataImage:    uintptr(unsafe.Pointer(&counterData[0])),
		CounterDataImageSize: uint(len(counterData)),
		RangeIndex:           sampleIndex,
		PpMetricNames:        uintptr(unsafe.Pointer(&h.pointers[0])),
		NumMetrics:           uint(len(values)),
		PMetricValues:        uintptr(unsafe.Pointer(&values[0])),
	}
	p.StructSize = uint(unsafe.Offsetof(p.PMetricValues) + unsafe.Sizeof(p.PMetricValues))
	if err := h.api.evaluate(&p); err != nil {
		return nil, fmt.Errorf("cuptipmsampling: evaluate sample %d: %w", sampleIndex, err)
	}
	return values, nil
}

// Close releases the native host object and unpins its storage. A failed
// Close retains both; call it again to retry.
func (h *HostConfig) Close() error {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.host != 0 {
		p := cupti.ProfilerHostDeinitializeParams{PHostObject: h.host}
		p.StructSize = uint(unsafe.Offsetof(p.PHostObject) + unsafe.Sizeof(p.PHostObject))
		if err := h.api.deinitialize(&p); err != nil {
			return fmt.Errorf("cuptipmsampling: close host: %w", err)
		}
		h.host = 0
	}
	h.pin.Unpin()
	h.names, h.pointers, h.config = nil, nil, nil
	return nil
}

// ChipName returns the chip name, such as "GB20B", of the CUDA device at
// deviceIndex. It needs a current CUDA context.
func ChipName(deviceIndex uint32) (string, error) {
	if err := pmInitProfiler(); err != nil {
		return "", err
	}
	p := cupti.DeviceGetChipNameParams{DeviceIndex: uint(deviceIndex)}
	p.StructSize = uint(unsafe.Offsetof(p.PChipName) + unsafe.Sizeof(p.PChipName))
	if err := cupti.DeviceGetChipName(&p); err != nil {
		return "", fmt.Errorf("cuptipmsampling: get chip name for device %d: %w", deviceIndex, err)
	}
	name, err := cString(p.PChipName, maxChipNameScan)
	if err != nil {
		return "", fmt.Errorf("cuptipmsampling: chip name for device %d: %w", deviceIndex, err)
	}
	return name, nil
}

// cString copies the NUL-terminated native string at p, reading at most
// limit bytes. CUPTI owns p's storage.
func cString(p uintptr, limit int) (string, error) {
	if p == 0 {
		return "", errors.New("null string")
	}
	base := *(*unsafe.Pointer)(unsafe.Pointer(&p))
	for i := 0; i < limit; i++ {
		if *(*byte)(unsafe.Add(base, i)) == 0 {
			if i == 0 {
				return "", errors.New("empty string")
			}
			return string(unsafe.Slice((*byte)(base), i)), nil
		}
	}
	return "", fmt.Errorf("string exceeds %d bytes", limit)
}
