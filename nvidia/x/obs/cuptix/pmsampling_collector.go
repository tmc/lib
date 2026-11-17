package cuptix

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

// ErrImageFull reports that the counter data image filled. The collector
// does not reinitialize a full image: on GB10 (driver 580) the samples
// decoded into a reinitialized image have no timestamps, or are lost.
var ErrImageFull = errors.New("cuptipmsampling: counter data image full")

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

	// ImageSamples is the capacity of the counter data image (default
	// 4096). It must hold every sample from the first Start to the last
	// Stop; see [ErrImageFull]. Its size per sample depends on the
	// metrics: on GB10, 1.3 KB to 7 KB for three.
	ImageSamples uint32

	// MaxCounterDataBytes bounds the counter data image (default 64 MiB).
	MaxCounterDataBytes uint
}

type collectorAPI struct {
	now          func() (uint64, error)
	chip         func(uint32) (string, error)
	availability func(uint32) ([]byte, error)
	host         pmHostAPI
	session      pmSessionAPI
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
	sess      *PMSamplingSession
	metrics   []string
	evaluated uint // samples of the image already evaluated
	samples   []PMSample
	overflow  bool
	running   bool   // between a successful Start and Stop
	started   uint64 // CUPTI time of the last Start
	early     bool   // a sample since the last Start began before it
	now       func() (uint64, error)
	closed    bool
}

// NewCollector configures PM sampling of cfg.Metrics on cfg.DeviceIndex. It
// needs a current CUDA context and holds the package's device lease, which
// excludes range and SASS collectors on the device, until Close succeeds. A
// nonnil Collector accompanying an error retains native objects whose release
// failed; call Close to retry.
func NewCollector(cfg CollectorConfig) (*Collector, error) {
	return newCollector(cfg, collectorAPI{now: Timestamp, chip: ChipName, availability: PMSamplingCounterAvailability, host: nativeHostAPI(), session: nativeSessionAPI()})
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
	sess, err := newPMSession(PMSamplingConfig{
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
	return &Collector{host: host, sess: sess, metrics: host.Metrics(), now: api.now}, nil
}

// Start begins sampling. Samples accumulate across Start and Stop pairs.
func (c *Collector) Start() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.sess == nil {
		return errors.New("cuptipmsampling: collector is closed")
	}
	t, err := c.now()
	if err != nil {
		return err
	}
	if err := c.sess.Start(); err != nil {
		return err
	}
	c.started, c.running, c.early = t, true, false
	return nil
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
		case DecodeStopReasonOther:
			// While sampling runs, a decode that empties the hardware
			// buffer reports Other, not EndOfRecords (GB10, driver 580).
			// After Stop it is an error.
			if c.running {
				return nil
			}
			return fmt.Errorf("cuptipmsampling: decode stopped: %v", r.StopReason)
		case DecodeStopReasonCounterDataFull:
			return fmt.Errorf("%w after %d samples", ErrImageFull, r.Info.NumCompletedSamples)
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
		if info.StartTimestamp < c.started {
			// The first sample after Start covers time before it
			// (on GB10 it starts minutes or hours earlier). A
			// second one has lost its timestamps.
			if c.early {
				return fmt.Errorf("cuptipmsampling: sample %d spans [%d, %d], before Start at %d", c.evaluated, info.StartTimestamp, info.EndTimestamp, c.started)
			}
			c.early = true
			continue
		}
		s := PMSample{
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
// returns the samples with an error wrapping [ErrOverflow] or
// [ErrImageFull].
func (c *Collector) Stop() ([]PMSample, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.sess == nil {
		return nil, errors.New("cuptipmsampling: collector is closed")
	}
	if err := c.sess.Stop(); err != nil {
		return nil, err
	}
	c.running = false
	if err := c.drainLocked(); err != nil {
		if errors.Is(err, ErrImageFull) {
			return append([]PMSample(nil), c.samples...), err
		}
		return nil, err
	}
	samples := append([]PMSample(nil), c.samples...)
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
