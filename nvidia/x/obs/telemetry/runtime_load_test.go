package telemetry

import (
	"context"
	"strings"
	"testing"
)

func TestRuntimeLoadFromExposition(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name     string
		body     string
		wantLoad float64
		wantOK   bool
	}{
		{
			name: "vllm_v017_kv_cache_usage_perc_wins_over_older_and_dynamo",
			body: strings.Join([]string{
				`# TYPE vllm:kv_cache_usage_perc gauge`,
				`vllm:kv_cache_usage_perc{engine="0"} 0.35`,
				`vllm:kv_cache_usage_perc{engine="1"} 0.72`,
				`# TYPE vllm:gpu_cache_usage_perc gauge`,
				`vllm:gpu_cache_usage_perc 0.10`,
				`# TYPE dynamo_component_gpu_cache_usage_percent gauge`,
				`dynamo_component_gpu_cache_usage_percent 0.05`,
			}, "\n") + "\n",
			wantLoad: 0.72,
			wantOK:   true,
		},
		{
			name:     "vllm_v085_gpu_cache_usage_perc",
			body:     "# TYPE vllm:gpu_cache_usage_perc gauge\nvllm:gpu_cache_usage_perc{model=\"llama\"} 0.44\n",
			wantLoad: 0.44,
			wantOK:   true,
		},
		{
			name:     "sglang_cache_usage",
			body:     "# TYPE sglang:cache_usage gauge\nsglang:cache_usage{tp=\"0\"} 0.61\n",
			wantLoad: 0.61,
			wantOK:   true,
		},
		{
			name:     "sglang_token_usage_beats_cache_usage",
			body:     "# TYPE sglang:token_usage gauge\nsglang:token_usage 0.80\n# TYPE sglang:cache_usage gauge\nsglang:cache_usage 0.20\n",
			wantLoad: 0.80,
			wantOK:   true,
		},
		{
			name:     "dynamo_fallback_and_clamping",
			body:     "# TYPE dynamo_component_gpu_cache_usage_percent gauge\ndynamo_component_gpu_cache_usage_percent 1.4\n",
			wantLoad: 1.0,
			wantOK:   true,
		},
		{
			name:     "absent_gauges_return_false_not_zero_idle",
			body:     "# TYPE up gauge\nup 1\n",
			wantLoad: 0,
			wantOK:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok, err := RuntimeLoadFromExposition(ctx, strings.NewReader(tc.body), WorkloadLimits{})
			if err != nil {
				t.Fatalf("RuntimeLoadFromExposition: %v", err)
			}
			if ok != tc.wantOK {
				t.Fatalf("RuntimeLoadFromExposition ok = %v, want %v (load=%v)", ok, tc.wantOK, got)
			}
			if ok && got != tc.wantLoad {
				t.Fatalf("RuntimeLoadFromExposition load = %v, want %v", got, tc.wantLoad)
			}
		})
	}
}
