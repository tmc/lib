package cuptipmsampling

import (
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
)

// ErrOverflow reports that the hardware buffer filled between drains and
// records were lost. Samples collected before the loss remain valid.
var ErrOverflow = errors.New("cuptipmsampling: hardware buffer overflow")

// CollectorConfig configures a [Collector]. Zero fields take the defaults
// noted on each.
type CollectorConfig struct {
	// DeviceIndex is the 0-based CUDA device ordinal.
	DeviceIndex uint32

	// Metrics names the metrics to sample; see [NewHostConfig].
	Metrics []string

	// Interval is the sampling period, measured in GPU time. It must be
	// positive.
	Interval time.Duration

	// HardwareBufferSize is the device buffer in bytes that holds records
	// between drains (default 64 MiB).
	HardwareBufferSize uint

	// ImageSamples is the capacity of the counter data image that each
	// drain decodes into (default 4096). A full image is evaluated and
	// reused, so it bounds memory, not the run length.
	ImageSamples uint32

	// MaxCounterDataBytes bounds the counter data image (default 64 MiB).
	MaxCounterDataBytes uint
}

type collectorAPI struct {
	chip         func(uint32) (string, error)
	availability func(uint32) ([]byte, error)
	host         hostAPI
	session      sessionAPI
}

// Collector samples device-wide PM metrics at a fixed GPU-time interval and
// evaluates them into [Sample] values whose timestamps share the clock of
// [Timestamp]. Samples are device aggregates, not per-kernel measurements.
//
// The hardware buffer must hold every record produced between drains. Stop
// drains once; a long run calls Drain periodically, from any goroutine, while
// sampling continues. Records lost to a full buffer are reported as
// [ErrOverflow].
type Collector struct {
	mu        sync.Mutex
	host      *HostConfig
	sess      *Session
	metrics   []string
	evaluated uint // samples of the current image already evaluated
	samples   []Sample
	overflow  bool
	closed    bool
}

// NewCollector configures PM sampling of cfg.Metrics on cfg.DeviceIndex. It
// needs a current CUDA context and holds the package's device lease, which
// excludes range and SASS collectors on the device, until Close succeeds. A
// nonnil Collector accompanying an error retains native objects whose release
// failed; call Close to retry.
func NewCollector(cfg CollectorConfig) (*Collector, error) {
	return newCollector(cfg, collectorAPI{chip: ChipName, availability: CounterAvailability, host: nativeHostAPI(), session: nativeSessionAPI()})
}

func newCollector(cfg CollectorConfig, api collectorAPI) (*Collector, error) {
	if cfg.Interval <= 0 {
		return nil, errors.New("cuptipmsampling: sampling interval must be positive")
	}
	if cfg.HardwareBufferSize == 0 {
		cfg.HardwareBufferSize = 64 << 20
	}
	if cfg.ImageSamples == 0 {
		cfg.ImageSamples = 4096
	}
	if cfg.MaxCounterDataBytes == 0 {
		cfg.MaxCounterDataBytes = 64 << 20
	}
	chip, err := api.chip(cfg.DeviceIndex)
	if err != nil {
		return nil, err
	}
	avail, err := api.availability(cfg.DeviceIndex)
	if err != nil {
		return nil, err
	}
	host, err := newHostConfig(chip, avail, cfg.Metrics, api.host)
	if err != nil {
		if host != nil {
			return &Collector{host: host}, err
		}
		return nil, err
	}
	sess, err := newSession(Config{
		DeviceIndex:         cfg.DeviceIndex,
		ConfigImage:         host.config,
		HardwareBufferSize:  cfg.HardwareBufferSize,
		SamplingInterval:    uint64(cfg.Interval.Nanoseconds()),
		TriggerMode:         TriggerModeTimeInterval,
		AppendMode:          AppendModeKeepOldest,
		MaxSamples:          cfg.ImageSamples,
		MaxCounterDataBytes: cfg.MaxCounterDataBytes,
		MetricNames:         host.Metrics(),
	}, api.session)
	if err != nil {
		c := &Collector{host: host, sess: sess}
		if cerr := c.Close(); cerr != nil {
			return c, errors.Join(err, cerr)
		}
		return nil, err
	}
	return &Collector{host: host, sess: sess, metrics: host.Metrics()}, nil
}

// Start begins sampling. Samples accumulate across Start and Stop pairs.
func (c *Collector) Start() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.sess == nil {
		return errors.New("cuptipmsampling: collector is closed")
	}
	return c.sess.Start()
}

// Drain decodes the records in the hardware buffer and evaluates every
// completed sample. It may run while sampling continues.
func (c *Collector) Drain() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.sess == nil {
		return errors.New("cuptipmsampling: collector is closed")
	}
	return c.drainLocked()
}

func (c *Collector) drainLocked() error {
	for {
		r, err := c.sess.Decode()
		if err != nil {
			return err
		}
		c.overflow = c.overflow || r.Overflow
		if err := c.evaluateLocked(r.Info.NumCompletedSamples); err != nil {
			return err
		}
		switch r.StopReason {
		case DecodeStopReasonEndOfRecords:
			return nil
		case DecodeStopReasonCounterDataFull:
			if r.Info.NumCompletedSamples == 0 {
				return errors.New("cuptipmsampling: counter data image full with no completed sample")
			}
			if err := c.sess.resetCounterData(); err != nil {
				return err
			}
			c.evaluated = 0
		default:
			return fmt.Errorf("cuptipmsampling: decode stopped: %v", r.StopReason)
		}
	}
}

func (c *Collector) evaluateLocked(completed uint) error {
	for ; c.evaluated < completed; c.evaluated++ {
		info, values, err := c.sess.sample(c.evaluated, c.host)
		if err != nil {
			return err
		}
		s := Sample{
			Index:          uint(len(c.samples)),
			StartTimestamp: info.StartTimestamp,
			EndTimestamp:   info.EndTimestamp,
			Values:         make(map[string]float64, len(values)),
		}
		if s.EndTimestamp >= s.StartTimestamp {
			s.DurationNs = s.EndTimestamp - s.StartTimestamp
		}
		for i, v := range values {
			s.Values[c.metrics[i]] = v
		}
		c.samples = append(c.samples, s)
	}
	return nil
}

// Stop ends sampling, drains the hardware buffer, and returns every sample
// collected since NewCollector, in time order. If records were lost, it
// returns the samples with an error wrapping [ErrOverflow].
func (c *Collector) Stop() ([]Sample, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.sess == nil {
		return nil, errors.New("cuptipmsampling: collector is closed")
	}
	if err := c.sess.Stop(); err != nil {
		return nil, err
	}
	if err := c.drainLocked(); err != nil {
		return nil, err
	}
	samples := append([]Sample(nil), c.samples...)
	if c.overflow {
		return samples, fmt.Errorf("%w: records were dropped while it was full", ErrOverflow)
	}
	return samples, nil
}

// Close stops sampling and releases the session, its device lease, and the
// host configuration. A failed Close retains what it could not release; call
// it again to retry.
func (c *Collector) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	if err := c.sess.Close(); err != nil {
		return err
	}
	return c.host.Close()
}

// Timestamp returns the current CUPTI timestamp in nanoseconds, the clock of
// [Sample] StartTimestamp and EndTimestamp. Stamp host-side events with it to
// align them with samples.
func Timestamp() (uint64, error) {
	t, err := cupti.GetTimestamp()
	if err != nil {
		return 0, fmt.Errorf("cuptipmsampling: get timestamp: %w", err)
	}
	return t, nil
}
