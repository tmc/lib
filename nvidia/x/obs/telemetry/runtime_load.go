package telemetry

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
)

// runtimeLoadMetrics lists serving KV-cache utilization ratio gauges in
// ModelExpress priority order.
var runtimeLoadMetrics = []string{
	"vllm:kv_cache_usage_perc",
	"vllm:gpu_cache_usage_perc",
	"sglang:token_usage",
	"sglang:cache_usage",
	"dynamo_component_gpu_cache_usage_percent",
}

// RuntimeLoadFromExposition parses a Prometheus text 0.0.4 snapshot via
// [ReadExposition] and returns the maximum ratio gauge value clamped to [0, 1]
// for the highest-priority serving load metric present:
//  1. vllm:kv_cache_usage_perc
//  2. vllm:gpu_cache_usage_perc
//  3. sglang:token_usage
//  4. sglang:cache_usage
//  5. dynamo_component_gpu_cache_usage_percent
//
// Returns (0, false, nil) when none of the known gauges are present so callers
// never confuse an absent reading with a measured 0.0 idle worker.
func RuntimeLoadFromExposition(ctx context.Context, r io.Reader, limits WorkloadLimits) (load float64, ok bool, err error) {
	if ctx == nil {
		return 0, false, errors.New("nil workload context")
	}
	if err := ctx.Err(); err != nil {
		return 0, false, err
	}
	if r == nil {
		return 0, false, errors.New("nil workload reader")
	}
	l, err := workloadLimits(limits)
	if err != nil {
		return 0, false, err
	}
	samples, err := ReadExposition(ctx, r, ExpositionOptions{
		Format:        PrometheusText004,
		MaxBytes:      l.MaxBytes,
		MaxSamples:    l.MaxMetrics,
		MaxLabelBytes: l.MaxStringBytes,
		MaxLineBytes:  int(min(l.MaxBytes, 1<<20)),
	})
	if err != nil {
		return 0, false, fmt.Errorf("read runtime load exposition: %w", err)
	}

	bestByName := make(map[string]float64, len(runtimeLoadMetrics))
	seenByName := make(map[string]bool, len(runtimeLoadMetrics))
	for _, s := range samples {
		if !isRuntimeLoadMetric(s.Name) {
			continue
		}
		v, err := strconv.ParseFloat(s.RawValue, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		if !seenByName[s.Name] || v > bestByName[s.Name] {
			bestByName[s.Name] = v
			seenByName[s.Name] = true
		}
	}

	for _, name := range runtimeLoadMetrics {
		if seenByName[name] {
			v := bestByName[name]
			if v < 0 {
				v = 0
			} else if v > 1 {
				v = 1
			}
			return v, true, nil
		}
	}
	return 0, false, nil
}

func isRuntimeLoadMetric(name string) bool {
	for _, m := range runtimeLoadMetrics {
		if name == m {
			return true
		}
	}
	return false
}
