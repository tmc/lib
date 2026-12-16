package telemetry

import (
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

type gpmSampler struct {
	params   nvml.GpmMetricsGetParams
	capture  func(nvml.GpmSample) error
	measure  func(*nvml.GpmMetricsGetParams) error
	previous time.Time
}

func newGPMSampler(d nvml.Device, migID *uint32) (*gpmSampler, error) {
	g := &gpmSampler{
		capture: func(s nvml.GpmSample) error { return s.Get(d) },
		measure: nvml.GpmMetricsGet,
	}
	if migID != nil {
		id := *migID
		g.capture = func(s nvml.GpmSample) error { return d.GpmMigSampleGet(id, s) }
	}
	var err error
	g.params.Sample1, err = nvml.NewGpmSample()
	if err != nil {
		return nil, err
	}
	g.params.Sample2, err = nvml.NewGpmSample()
	if err != nil {
		return nil, errors.Join(err, g.close())
	}
	g.params.Version = nvml.GpmMetricsGetVersion
	for _, id := range []nvml.GpmMetricId{
		nvml.GpmMetricGraphicsUtil, nvml.GpmMetricSmUtil, nvml.GpmMetricSmOccupancy,
		nvml.GpmMetricDramBwUtil, nvml.GpmMetricAnyTensorUtil, nvml.GpmMetricHmmaTensorUtil,
		nvml.GpmMetricImmaTensorUtil, nvml.GpmMetricDmmaTensorUtil, nvml.GpmMetricDfmaTensorUtil,
		nvml.GpmMetricFP16Util, nvml.GpmMetricFP32Util, nvml.GpmMetricFP64Util,
		nvml.GpmMetricIntegerUtil, nvml.GpmMetricPcieTxPerSec, nvml.GpmMetricPcieRxPerSec,
		nvml.GpmMetricNvlinkTotalRxPerSec, nvml.GpmMetricNvlinkTotalTxPerSec,
	} {
		g.add(id)
	}
	for _, span := range [][2]nvml.GpmMetricId{
		{nvml.GpmMetricNvlinkL0RxPerSec, nvml.GpmMetricNvlinkL17TxPerSec},
		{nvml.GpmMetricNvlinkL18RxPerSec, nvml.GpmMetricNvlinkL35TxPerSec},
		{nvml.GpmMetricNvlinkL36RxPerSec, nvml.GpmMetricNvlinkL71TxPerSec},
		{nvml.GpmMetricNvlinkL0Rx, nvml.GpmMetricNvlinkL71Tx},
	} {
		for id := span[0]; id <= span[1]; id++ {
			g.add(id)
		}
	}
	return g, nil
}

func (g *gpmSampler) add(id nvml.GpmMetricId) {
	g.params.Metrics[g.params.NumMetrics].MetricId = uint32(id)
	g.params.NumMetrics++
}

// sample returns a borrowed view valid until the next sample.
func (g *gpmSampler) sample(now time.Time) ([]nvml.GpmMetric, error) {
	if g.previous.IsZero() {
		if err := g.capture(g.params.Sample1); err != nil {
			return nil, err
		}
		g.previous = now
		return nil, nil
	}
	if now.Sub(g.previous) <= 100*time.Millisecond || g.params.NumMetrics == 0 {
		return nil, nil
	}
	if err := g.capture(g.params.Sample2); err != nil {
		return nil, err
	}
	// A failed call can leave partial results. Reset every slot even
	// when the previous sample was never consumed.
	count := g.params.NumMetrics
	for i := range count {
		g.params.Metrics[i] = nvml.GpmMetric{MetricId: g.params.Metrics[i].MetricId, NvmlReturn: nvml.ErrUnknown}
	}
	err := g.measure(&g.params)
	if g.params.NumMetrics != count && err == nil {
		err = fmt.Errorf("gpm returned %d metrics for %d requested", g.params.NumMetrics, count)
	}
	g.params.NumMetrics = count
	if err != nil {
		return nil, err
	}
	g.params.Sample1, g.params.Sample2 = g.params.Sample2, g.params.Sample1
	g.previous = now
	return g.params.Metrics[:g.params.NumMetrics], nil
}

// discardUnsupported compacts the request after the caller copies the result.
func (g *gpmSampler) discardUnsupported() {
	n := 0
	for _, metric := range g.params.Metrics[:g.params.NumMetrics] {
		if metric.NvmlReturn == nvml.ErrNotSupported || metric.NvmlReturn == nvml.ErrFunctionNotFound {
			continue
		}
		g.params.Metrics[n] = nvml.GpmMetric{MetricId: metric.MetricId}
		n++
	}
	g.params.NumMetrics = uint32(n)
}

func (g *gpmSampler) close() error {
	return errors.Join(g.params.Sample1.Close(), g.params.Sample2.Close())
}
