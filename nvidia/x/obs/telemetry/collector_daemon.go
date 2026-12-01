package telemetry

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

// CollectorIntervals sets polling periods. Zero uses 10s, 30s, and 250ms
// for fast, medium, and draining the XID event sets, respectively.
type CollectorIntervals struct {
	Fast, Medium, Event time.Duration
}

// GPUCollection is one polling tier's observations for a device.
type GPUCollection struct {
	DeviceUUID         string
	Tier               string
	Readings           []Reading
	Capabilities       CapabilitySet
	GPM                []nvml.GpmMetric
	Processes          []GPUProcess
	ProcessUtilization []nvml.ProcessUtilizationInfoV1
	Err                error
}

// XIDSource drains an event set and closes it after polling has stopped.
type XIDSource interface {
	Poll(context.Context, int) ([]HealthObservation, error)
	Close() error
}

// CollectedXID carries the raw XID event and its catalog lookup. NVML event
// sets do not supply the interrupt and error-status registers for decoding.
type CollectedXID struct {
	Observation   HealthObservation
	Applicability Applicability
	Err           error
}

// CollectorDaemon serializes metric polling and drains XID events separately.
type CollectorDaemon struct {
	devices   []*extendedDevice
	clock     Clock
	intervals CollectorIntervals
	used      bool
	mu        sync.Mutex
}

// NewCollectorDaemon prepares an extended collector for the sampler's GPUs.
// The daemon owns its event sets and GPM buffers for one Run.
func (s *NVMLSampler) NewCollectorDaemon(intervals CollectorIntervals) (*CollectorDaemon, error) {
	if err := intervals.defaults(); err != nil {
		return nil, err
	}
	d := &CollectorDaemon{clock: s.clock, intervals: intervals}
	for i, device := range s.devices {
		state := newExtendedDevice(device, s.metadata[i])
		state.xidProbe = func() (XIDSource, error) { return NewNVMLXIDReader(device, s.clock) }
		d.devices = append(d.devices, state)
	}
	return d, nil
}

func (i *CollectorIntervals) defaults() error {
	if i.Fast < 0 || i.Medium < 0 || i.Event < 0 {
		return fmt.Errorf("collector intervals must be positive")
	}
	if i.Fast == 0 {
		i.Fast = 10 * time.Second
	}
	if i.Medium == 0 {
		i.Medium = 30 * time.Second
	}
	if i.Event == 0 {
		i.Event = 250 * time.Millisecond
	}
	return nil
}

// Run sends fresh batches until ctx is canceled. It does not close caller-owned
// channels. A nil XID channel disables event collection.
func (d *CollectorDaemon) Run(ctx context.Context, batches chan<- GPUCollection, events chan<- CollectedXID) (err error) {
	if batches == nil {
		return fmt.Errorf("collector requires a batch channel")
	}
	d.mu.Lock()
	if d.used {
		d.mu.Unlock()
		return fmt.Errorf("collector already started")
	}
	d.used = true
	d.mu.Unlock()
	ctx, cancel := context.WithCancel(ctx)
	var workers sync.WaitGroup
	eventErrors := make([]error, len(d.devices))
	defer func() {
		cancel()
		workers.Wait()
		for i, device := range d.devices {
			err = errors.Join(err, eventErrors[i])
			if device.gpm != nil {
				err = errors.Join(err, device.gpm.close())
			}
		}
	}()
	if events != nil {
		for i, device := range d.devices {
			if device.xidProbe == nil || ctx.Err() != nil {
				continue
			}
			source, e := device.xidProbe()
			device.caps.record("xid", e)
			if e != nil {
				continue
			}
			workers.Go(func() {
				eventErrors[i] = pollXIDs(ctx, source, device.meta, d.intervals.Event, events)
			})
		}
	}
	fast := time.NewTicker(d.intervals.Fast)
	defer fast.Stop()
	medium := time.NewTicker(d.intervals.Medium)
	defer medium.Stop()
	if !d.poll(ctx, batches, true) || !d.poll(ctx, batches, false) {
		return nil
	}
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-fast.C:
			if !d.poll(ctx, batches, true) {
				return nil
			}
		case <-medium.C:
			if !d.poll(ctx, batches, false) {
				return nil
			}
		}
	}
}

func (d *CollectorDaemon) poll(ctx context.Context, dst chan<- GPUCollection, fast bool) bool {
	if ctx.Err() != nil {
		return false
	}
	for _, device := range d.devices {
		if ctx.Err() != nil {
			return false
		}
		batch := GPUCollection{DeviceUUID: device.meta.UUID, Tier: "medium"}
		start := d.clock.NowMonotonic()
		if fast {
			batch.Tier = "fast"
			device.sampleFast(&batch, time.Now())
		} else {
			device.sampleMedium(&batch)
		}
		end := d.clock.NowMonotonic()
		wall := d.clock.NowUnix()
		for i := range batch.Readings {
			r := &batch.Readings[i]
			r.DeviceUUID, r.TimestampMonotonic, r.TimestampUnix = batch.DeviceUUID, end, wall
			r.HasQueryBounds, r.QueryStartNanos, r.QueryEndNanos = true, start, end
		}
		batch.Capabilities = make(CapabilitySet, len(device.caps))
		for k, v := range device.caps {
			batch.Capabilities[k] = v
		}
		select {
		case dst <- batch:
		case <-ctx.Done():
			return false
		}
	}
	return true
}

func pollXIDs(ctx context.Context, source XIDSource, meta DeviceMetadata, period time.Duration, dst chan<- CollectedXID) (err error) {
	defer func() { err = errors.Join(err, source.Close()) }()
	tick := time.NewTicker(period)
	defer tick.Stop()
	for ctx.Err() == nil {
		events, err := source.Poll(ctx, 32)
		for _, event := range events {
			_, applicable := LookupProduct(event.Reading.IntValue, xidProduct(meta.Model))
			select {
			case dst <- CollectedXID{Observation: event, Applicability: applicable}:
			case <-ctx.Done():
				return nil
			}
		}
		if err != nil && ctx.Err() == nil {
			select {
			case dst <- CollectedXID{Err: fmt.Errorf("read XID events for %s: %w", meta.UUID, err)}:
			case <-ctx.Done():
				return nil
			}
			if nvmlUnsupported(err) {
				return nil
			}
		}
		select {
		case <-tick.C:
		case <-ctx.Done():
			return nil
		}
	}
	return nil
}

// Product columns are exact model families, not GPU architecture aliases.
func xidProduct(model string) Architecture {
	for word := range strings.FieldsSeq(model) {
		product, _, _ := strings.Cut(word, "-")
		switch Architecture(product) {
		case A100, H100, B100, GB200:
			return Architecture(product)
		}
	}
	return ""
}
