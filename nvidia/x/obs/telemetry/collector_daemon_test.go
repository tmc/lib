package telemetry

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

type xidMock struct {
	once   bool
	closed atomic.Bool
}

func (x *xidMock) Poll(context.Context, int) ([]HealthObservation, error) {
	if x.once {
		return nil, nil
	}
	x.once = true
	return []HealthObservation{{Reading: Reading{IntValue: 13}}}, nil
}

func (x *xidMock) Close() error {
	x.closed.Store(true)
	return nil
}

func TestCollectorDaemon(t *testing.T) {
	for _, full := range []bool{true, false} {
		name := "GB10-like"
		if full {
			name = "GB300-like"
		}
		t.Run(name, func(t *testing.T) {
			xid := new(xidMock)
			gpmProbes, fieldCalls, utilizationCalls := 0, 0, 0
			d := &extendedDevice{meta: DeviceMetadata{UUID: "GPU-test", Model: name}, caps: make(CapabilitySet)}
			d.xidProbe = func() (XIDSource, error) { return xid, nil }
			d.fieldDevice = fieldMock(func(values []nvml.FieldValue) error {
				fieldCalls++
				for i := range values {
					if !full {
						values[i].NvmlReturn = nvml.ErrNotSupported
						continue
					}
					values[i].NvmlReturn = nvml.Success
					values[i].ValueType = nvml.ValueTypeUnsignedInt
					values[i].Value.Data[0] = 1
				}
				return nil
			})
			d.topology.add(nvml.FieldDevNvlinkLinkCount, 0, "nvlink_links_total", "count")
			d.topology.add(nvml.FieldDevC2CLinkCount, 0, "c2c_link_count", "count")
			d.linkQueries = func(count uint64) {
				addCounter(&d.medium, "link_test", "count", func() (uint64, error) { return count, nil })
			}
			d.gpmProbe = func() (*gpmSampler, error) {
				gpmProbes++
				if !full {
					return nil, nvml.ErrNotSupported
				}
				g := &gpmSampler{
					capture: func(nvml.GpmSample) error { return nil },
					measure: func(p *nvml.GpmMetricsGetParams) error {
						p.Metrics[0].NvmlReturn, p.Metrics[0].Value = nvml.Success, 33
						return nil
					},
				}
				g.add(nvml.GpmMetricSmUtil)
				return g, nil
			}
			d.utilization = func() (nvml.Utilization, error) {
				utilizationCalls++
				return nvml.Utilization{Gpu: 12, Memory: 23}, nil
			}
			probes := 0
			addCounter(&d.medium, "bar1", UnitBytes, func() (uint64, error) {
				probes++
				if !full {
					return 0, nvml.ErrNotSupported
				}
				return 0, nil
			})
			daemon := &CollectorDaemon{devices: []*extendedDevice{d}, clock: RealClock{},
				intervals: CollectorIntervals{Fast: 125 * time.Millisecond, Medium: 100 * time.Millisecond, Event: time.Millisecond}}
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			batches := make(chan GPUCollection, 8)
			events := make(chan CollectedXID, 1)
			done := make(chan error, 1)
			go func() { done <- daemon.Run(ctx, batches, events) }()
			got := map[string]int{}
			gpmAccepted := !full
			for got["fast"] < 2 || got["medium"] < 2 || !gpmAccepted {
				select {
				case batch := <-batches:
					got[batch.Tier]++
					if batch.DeviceUUID != "GPU-test" {
						t.Fatalf("wrong device: %s", batch.DeviceUUID)
					}
					if batch.Tier == "fast" && !full {
						if len(batch.Readings) != 2 || batch.Readings[0].Backend != "nvml_utilization_rates_fallback" || batch.Readings[0].Value != 12 {
							t.Fatalf("wrong fallback readings: %+v", batch.Readings)
						}
					}
					if batch.Tier == "fast" && full && len(batch.GPM) != 0 {
						gpmAccepted = true
						if len(batch.GPM) != 1 || batch.GPM[0].Value != 33 {
							t.Fatalf("wrong GPM rows: %v", batch.GPM)
						}
					}
					if batch.Tier == "medium" && !full && batch.Capabilities["bar1"] != ReasonUnsupported {
						t.Fatalf("wrong BAR1 capability: %v", batch.Capabilities)
					}
				case <-ctx.Done():
					t.Fatalf("timed out collecting batches: %v", got)
				}
			}
			select {
			case e := <-events:
				if e.Observation.Reading.IntValue != 13 || e.Applicability != UncoveredProduct {
					t.Fatalf("wrong XID: %+v", e)
				}
			case <-ctx.Done():
				t.Fatal("no XID delivered")
			}
			cancel()
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			if !xid.closed.Load() || gpmProbes != 1 {
				t.Fatalf("XID closed=%v GPM probes=%d", xid.closed.Load(), gpmProbes)
			}
			if !full && (probes != 1 || fieldCalls != 1 || utilizationCalls < 2) {
				t.Fatalf("BAR1/fields/fallback calls: %d/%d/%d", probes, fieldCalls, utilizationCalls)
			}
			if full && (probes < 2 || fieldCalls < 3 || utilizationCalls != 0) {
				t.Fatalf("BAR1/fields/fallback calls: %d/%d/%d", probes, fieldCalls, utilizationCalls)
			}
		})
	}
}

func TestProcessSamplerCursor(t *testing.T) {
	var got []uint64
	p := processSampler{utilization: func(cursor uint64) ([]nvml.ProcessUtilizationInfoV1, error) {
		got = append(got, cursor)
		return []nvml.ProcessUtilizationInfoV1{{Pid: 1, TimeStamp: 10}, {Pid: 2, TimeStamp: 10}, {Pid: 3, TimeStamp: 8}}, nil
	}}
	caps := make(CapabilitySet)
	var out GPUCollection
	p.sample(&out, caps)
	p.sample(&out, caps)
	if len(out.ProcessUtilization) != 3 || got[0] != 0 || got[1] != 10 {
		t.Fatalf("samples=%v cursors=%v", out.ProcessUtilization, got)
	}
}
