package cuptix

import (
	"errors"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cuptiowner"
)

// fakeDevice simulates a PM sampler: records queue in the hardware buffer
// and decode moves them into a counter data image of fixed capacity. Record
// seq covers CUPTI time [seq*500, seq*500+500).
type fakeDevice struct {
	t         *testing.T
	capacity  uint
	pending   uint // records in the hardware buffer
	next      uint // seq of the next record to decode
	image     []uint
	inits     int
	overflow  bool
	stopOther bool
	cfg       cupti.PmSamplingSetConfigParams
	maxSample uint32
	running   bool
}

func (d *fakeDevice) sessionAPI() pmSessionAPI {
	api := pmMockSessionAPI()
	api.config = func(p *cupti.PmSamplingSetConfigParams) error { d.cfg = *p; return nil }
	api.size = func(p *cupti.PmSamplingGetCounterDataSizeParams) error {
		d.maxSample = p.MaxSamples
		d.capacity = uint(p.MaxSamples)
		p.CounterDataSize = 64
		return nil
	}
	api.image = func(p *cupti.PmSamplingCounterDataImageInitializeParams) error {
		if p.CounterDataSize != 64 || p.PCounterData == 0 {
			d.t.Errorf("image init %+v", *p)
		}
		d.inits++
		d.image = d.image[:0]
		return nil
	}
	api.start = func(*cupti.PmSamplingStartParams) error { d.running = true; return nil }
	api.stop = func(*cupti.PmSamplingStopParams) error { d.running = false; return nil }
	api.decode = func(p *cupti.PmSamplingDecodeDataParams) error {
		if p.CounterDataImageSize != 64 {
			d.t.Errorf("decode image size %d", p.CounterDataImageSize)
		}
		for d.pending > 0 && uint(len(d.image)) < d.capacity {
			d.image = append(d.image, d.next)
			d.next++
			d.pending--
		}
		switch {
		case d.stopOther:
			p.DecodeStopReason = cupti.PmSamplingDecodeStopReasonOther
		case d.pending > 0:
			p.DecodeStopReason = cupti.PmSamplingDecodeStopReasonCounterDataFull
		case d.running:
			// GB10 reports Other, not EndOfRecords, for a decode
			// that empties the buffer while sampling runs.
			p.DecodeStopReason = cupti.PmSamplingDecodeStopReasonOther
		default:
			p.DecodeStopReason = cupti.PmSamplingDecodeStopReasonEndOfRecords
		}
		if d.overflow {
			p.Overflow = 1
		}
		return nil
	}
	api.info = func(p *cupti.PmSamplingGetCounterDataInfoParams) error {
		n := uint(len(d.image))
		p.NumTotalSamples, p.NumPopulatedSamples, p.NumCompletedSamples = d.capacity, n, n
		return nil
	}
	api.sampleInfo = func(p *cupti.PmSamplingCounterDataGetSampleInfoParams) error {
		if p.SampleIndex >= uint(len(d.image)) {
			d.t.Errorf("sample %d beyond image of %d", p.SampleIndex, len(d.image))
			return errNative
		}
		seq := uint64(d.image[p.SampleIndex])
		p.StartTimestamp, p.EndTimestamp = seq*500, seq*500+500
		return nil
	}
	return api
}

// collectorFakes returns a collector API whose host evaluates sample i of the
// fake image to [seq, 2*seq], where seq is the record decoded into slot i.
func collectorFakes(t *testing.T) (collectorAPI, *fakeHost, *fakeDevice) {
	f := newFakeHost(t)
	d := &fakeDevice{t: t}
	host := f.api()
	host.evaluate = func(p *cupti.ProfilerHostEvaluateToGpuValuesParams) error {
		if p.NumMetrics != 2 || p.CounterDataImageSize != 64 {
			t.Errorf("evaluate %+v", *p)
		}
		seq := float64(d.image[p.RangeIndex])
		values := unsafe.Slice((*float64)(*(*unsafe.Pointer)(unsafe.Pointer(&p.PMetricValues))), p.NumMetrics)
		values[0], values[1] = seq, 2*seq
		return nil
	}
	api := collectorAPI{
		now:          func() (uint64, error) { return 0, nil },
		chip:         func(uint32) (string, error) { return "GB20B", nil },
		availability: func(uint32) ([]byte, error) { return []byte{1}, nil },
		host:         host,
		session:      d.sessionAPI(),
	}
	return api, f, d
}

func checkSamples(t *testing.T, got []PMSample, n int) {
	t.Helper()
	if len(got) != n {
		t.Fatalf("%d samples, want %d", len(got), n)
	}
	for i, s := range got {
		k := uint64(i)
		if s.Index != uint(i) || s.StartTimestamp != k*500 || s.EndTimestamp != k*500+500 || s.DurationNs != 500 ||
			s.Values["a"] != float64(i) || s.Values["b"] != float64(2*i) || len(s.Values) != 2 {
			t.Fatalf("sample %d = %+v", i, s)
		}
	}
}

func leaseFree(dev uint32) bool {
	l, err := cuptiowner.AcquireDevice(dev)
	if err != nil {
		return false
	}
	l.Release()
	return true
}

func TestCollector(t *testing.T) {
	const dev = 73101
	api, f, d := collectorFakes(t)
	c, err := newCollector(CollectorConfig{DeviceIndex: dev, Metrics: []string{"a", "b"}, Interval: 500 * time.Microsecond, ImageSamples: 16}, api)
	if err != nil {
		t.Fatal(err)
	}
	if d.cfg.SamplingInterval != 500000 || d.cfg.TriggerMode != cupti.PmSamplingTriggerModeGpuTimeInterval ||
		d.cfg.HwBufferAppendMode != cupti.PmSamplingHardwareBufferAppendModeKeepOldest || d.cfg.HardwareBufferSize != 64<<20 || d.maxSample != 16 {
		t.Fatalf("session config %+v max samples %d", d.cfg, d.maxSample)
	}
	if leaseFree(dev) {
		t.Fatal("collector does not hold the device lease")
	}
	if err := c.Start(); err != nil || !d.running {
		t.Fatalf("start: %v running=%v", err, d.running)
	}
	d.pending = 3
	if err := c.Drain(); err != nil {
		t.Fatal(err)
	}
	d.pending = 9
	samples, err := c.Stop()
	if err != nil {
		t.Fatal(err)
	}
	if d.running || d.inits != 1 {
		t.Fatalf("running=%v image inits=%d, want 1", d.running, d.inits)
	}
	checkSamples(t, samples, 12)
	d.pending = 1
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	samples, err = c.Stop()
	if err != nil {
		t.Fatal(err)
	}
	checkSamples(t, samples, 13)
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	if !leaseFree(dev) || f.closes != 1 {
		t.Fatalf("close released lease=%v host closes=%d", leaseFree(dev), f.closes)
	}
	if c.Start() == nil || c.Drain() == nil {
		t.Fatal("closed collector reused")
	}
	if _, err := c.Stop(); err == nil {
		t.Fatal("closed collector stopped")
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCollectorDecodeFaults(t *testing.T) {
	tests := []struct {
		name  string
		setup func(*fakeDevice, *collectorAPI)
		check func(*testing.T, []PMSample, error)
	}{
		{
			name:  "overflow",
			setup: func(d *fakeDevice, _ *collectorAPI) { d.pending, d.overflow = 2, true },
			check: func(t *testing.T, s []PMSample, err error) {
				if !errors.Is(err, ErrOverflow) {
					t.Fatalf("err=%v", err)
				}
				checkSamples(t, s, 2)
			},
		},
		{
			name:  "image full",
			setup: func(d *fakeDevice, _ *collectorAPI) { d.pending = 6 },
			check: func(t *testing.T, s []PMSample, err error) {
				if !errors.Is(err, ErrImageFull) {
					t.Fatalf("err=%v", err)
				}
				checkSamples(t, s, 4)
			},
		},
		{
			// The first sample after Start covers time before it.
			name: "samples before start",
			setup: func(d *fakeDevice, api *collectorAPI) {
				d.pending = 3
				api.now = func() (uint64, error) { return 500, nil }
			},
			check: func(t *testing.T, s []PMSample, err error) {
				if err != nil || len(s) != 2 || s[0].Index != 0 || s[0].StartTimestamp != 500 || s[1].Index != 1 || s[1].StartTimestamp != 1000 {
					t.Fatalf("samples=%+v err=%v", s, err)
				}
			},
		},
		{
			// Only the first sample after Start may begin before it.
			name: "lost timestamps",
			setup: func(d *fakeDevice, api *collectorAPI) {
				d.pending = 3
				api.now = func() (uint64, error) { return 1, nil }
				sampleInfo := api.session.sampleInfo
				api.session.sampleInfo = func(p *cupti.PmSamplingCounterDataGetSampleInfoParams) error {
					err := sampleInfo(p)
					if p.SampleIndex == 2 {
						p.StartTimestamp, p.EndTimestamp = 0, 0
					}
					return err
				}
			},
			check: func(t *testing.T, s []PMSample, err error) {
				if err == nil || !strings.Contains(err.Error(), "before Start") || s != nil {
					t.Fatalf("samples=%v err=%v", s, err)
				}
			},
		},
		{
			name:  "stop reason other",
			setup: func(d *fakeDevice, _ *collectorAPI) { d.pending, d.stopOther = 1, true },
			check: func(t *testing.T, s []PMSample, err error) {
				if err == nil || s != nil {
					t.Fatalf("samples=%v err=%v", s, err)
				}
			},
		},
		{
			name: "decode error",
			setup: func(d *fakeDevice, api *collectorAPI) {
				api.session.decode = func(*cupti.PmSamplingDecodeDataParams) error { return errNative }
			},
			check: func(t *testing.T, s []PMSample, err error) {
				if !errors.Is(err, errNative) || s != nil {
					t.Fatalf("samples=%v err=%v", s, err)
				}
			},
		},
		{
			name: "evaluate error",
			setup: func(d *fakeDevice, api *collectorAPI) {
				d.pending = 1
				api.host.evaluate = func(*cupti.ProfilerHostEvaluateToGpuValuesParams) error { return errNative }
			},
			check: func(t *testing.T, s []PMSample, err error) {
				if !errors.Is(err, errNative) || s != nil {
					t.Fatalf("samples=%v err=%v", s, err)
				}
			},
		},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			api, _, d := collectorFakes(t)
			tt.setup(d, &api)
			c, err := newCollector(CollectorConfig{DeviceIndex: 73110 + uint32(i), Metrics: []string{"a", "b"}, Interval: time.Millisecond, ImageSamples: 4}, api)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if err := c.Start(); err != nil {
				t.Fatal(err)
			}
			s, err := c.Stop()
			tt.check(t, s, err)
		})
	}
}

func TestNewCollectorFailures(t *testing.T) {
	tests := []struct {
		name   string
		cfg    func(*CollectorConfig)
		setup  func(*collectorAPI)
		closes int // host deinitializations
	}{
		{name: "zero interval", cfg: func(c *CollectorConfig) { c.Interval = 0 }},
		{name: "negative interval", cfg: func(c *CollectorConfig) { c.Interval = -time.Second }},
		{name: "chip", setup: func(a *collectorAPI) { a.chip = func(uint32) (string, error) { return "", errNative } }},
		{name: "availability", setup: func(a *collectorAPI) { a.availability = func(uint32) ([]byte, error) { return nil, errNative } }},
		{name: "duplicate metric", cfg: func(c *CollectorConfig) { c.Metrics = []string{"a", "a"} }},
		{name: "session config", setup: func(a *collectorAPI) {
			a.session.config = func(*cupti.PmSamplingSetConfigParams) error { return errNative }
		}, closes: 1},
		{name: "counter image budget", cfg: func(c *CollectorConfig) { c.MaxCounterDataBytes = 63 }, closes: 1},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dev := 73120 + uint32(i)
			api, f, _ := collectorFakes(t)
			if tt.setup != nil {
				tt.setup(&api)
			}
			cfg := CollectorConfig{DeviceIndex: dev, Metrics: []string{"a", "b"}, Interval: time.Millisecond}
			if tt.cfg != nil {
				tt.cfg(&cfg)
			}
			c, err := newCollector(cfg, api)
			if err == nil || c != nil {
				t.Fatalf("c=%v err=%v", c, err)
			}
			if f.closes != tt.closes || !leaseFree(dev) {
				t.Fatalf("host closes=%d, want %d; lease free=%v", f.closes, tt.closes, leaseFree(dev))
			}
		})
	}
}

func TestCollectorCleanupRetry(t *testing.T) {
	const dev = 73140
	api, f, _ := collectorFakes(t)
	disableErr := errors.New("disable failed")
	disableFails := true
	api.session.config = func(*cupti.PmSamplingSetConfigParams) error { return errNative }
	api.session.disable = func(*cupti.PmSamplingDisableParams) error {
		if disableFails {
			return disableErr
		}
		return nil
	}
	f.closeErr = errors.New("deinitialize failed")
	c, err := newCollector(CollectorConfig{DeviceIndex: dev, Metrics: []string{"a", "b"}, Interval: time.Millisecond}, api)
	if c == nil || !errors.Is(err, errNative) || !errors.Is(err, disableErr) {
		t.Fatalf("c=%v err=%v", c, err)
	}
	if leaseFree(dev) || c.Start() == nil {
		t.Fatal("failed construction released the lease or admitted Start")
	}
	disableFails = false
	if err := c.Close(); !errors.Is(err, f.closeErr) {
		t.Fatalf("host close failure lost: %v", err)
	}
	if !leaseFree(dev) {
		t.Fatal("session close did not release the lease")
	}
	f.closeErr = nil
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	if f.closes != 2 {
		t.Fatalf("host closes=%d, want 2", f.closes)
	}
}
