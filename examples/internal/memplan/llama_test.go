package memplan

import "testing"

// The models and settings of the tests. The settings are llama-infer's
// defaults at main ae512c8e1.
var (
	llama1B = Model{Hidden: 2048, Intermediate: 8192, Layers: 16, Heads: 32, KVHeads: 8, HeadDim: 64, Vocab: 128256, TiedEmbeddings: true}
	llama8B = Model{Hidden: 4096, Intermediate: 14336, Layers: 32, Heads: 32, KVHeads: 8, HeadDim: 128, Vocab: 128256}
)

func defaultSettings() Settings {
	return Settings{
		Slots: 64, MaxSeqLen: 2048, Rows: 512, OutputRows: 128,
		SplitBlocks: 512, IOArrays: 6, WorkspaceBytes: 32 << 20,
		SampleRowBytes: 32, SampleScratchWords: 1088,
		PrefixPoolBlocks: 256, PrefixBlockTokens: 16,
		PagedSequences: 8, PagedStepRows: 32,
	}
}

func components(t *testing.T, m Model, s Settings) map[string]uint64 {
	t.Helper()
	cs, err := Llama(m, s)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]uint64{}
	for _, c := range cs {
		if _, dup := got[c.Name]; dup {
			t.Fatalf("component %q twice", c.Name)
		}
		got[c.Name] = c.Bytes(0)
	}
	return got
}

// TestLlamaComponents checks every component against bytes computed
// separately from the allocation sites by testdata/expect.py.
func TestLlamaComponents(t *testing.T) {
	s8 := defaultSettings()
	s8.Slots, s8.MaxSeqLen = 16, 8192
	copied := defaultSettings()
	copied.CopyProjections, copied.MainKV = true, true
	copied8 := s8
	copied8.CopyProjections, copied8.MainKV = true, true
	fp8 := defaultSettings()
	fp8.Weights = FP8
	quant := defaultSettings()
	quant.QuantizeFP8 = true
	paged := defaultSettings()
	paged.EngineKV = PagedKV
	fp8KV := defaultSettings()
	fp8KV.EngineKV = FP8KV
	graphs := defaultSettings()
	graphs.WarmGraphs, graphs.GraphBytes = 40, 1<<20
	graphs.LibraryBytes = 3 << 20
	traced := defaultSettings()
	traced.IKETRing, traced.IKETBufferBytes, traced.IKETGEMMTicks = 2, 1<<20, true
	traced.TraceRing, traced.TraceBufferBytes = 2, 1<<20
	rank0, rank1 := s8, s8
	rank0.TensorParallel, rank1.TensorParallel, rank1.Rank = 2, 2, 1

	const ws, sampler = 32 << 20, 561152
	const (
		w1B, scratch1B, kv1B, act1B, pool1B = 2471628800, 656396, 4294967296, 122839168, 134348800
		w8B, scratch8B, kv8B, act8B, pool8B = 16060522496, 775180, 17179869184, 169500928, 537001984
	)
	rank1Want := map[string]uint64{
		"weights": 9081200640, "serve kv": 8589934592, "serve activations": 124412160, "serve weights": 4563402752,
		"tp partial": 8388608, "workspace": ws, "sampler": sampler, "prefix pool": 268566528, "graphs": 0, "libraries": 0,
	}
	rank0Want := map[string]uint64{"engine scratchpad": scratch8B}
	for k, v := range rank1Want {
		rank0Want[k] = v
	}
	tests := []struct {
		name string
		m    Model
		s    Settings
		want map[string]uint64
	}{
		{"1B bf16", llama1B, defaultSettings(), map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "serve kv": kv1B, "serve activations": act1B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"1B bf16 copied projections and main kv", llama1B, copied, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "engine kv": 134217728,
			"serve kv": kv1B, "serve activations": act1B, "serve weights": 1275068416,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"8B bf16", llama8B, s8, map[string]uint64{
			"weights": w8B, "engine scratchpad": scratch8B, "serve kv": kv8B, "serve activations": act8B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool8B, "graphs": 0, "libraries": 0,
		}},
		{"8B bf16 copied projections and main kv", llama8B, copied8, map[string]uint64{
			"weights": w8B, "engine scratchpad": scratch8B, "engine kv": 2147483648,
			"serve kv": kv8B, "serve activations": act8B, "serve weights": 9126805504,
			"workspace": ws, "sampler": sampler, "prefix pool": pool8B, "graphs": 0, "libraries": 0,
		}},
		{"1B fp8 checkpoint", llama1B, fp8, map[string]uint64{
			"weights": 1796793360, "engine scratchpad": scratch1B, "serve kv": kv1B, "serve activations": act1B + 6295552,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"1B bf16 quantized at start", llama1B, quant, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "serve kv": kv1B, "serve activations": act1B + 6295552,
			"serve weights": 1237767184,
			"workspace":     ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"1B paged engine kv", llama1B, paged, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "engine kv": 1208762500, "serve kv": kv1B, "serve activations": act1B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"1B fp8 engine kv", llama1B, fp8KV, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "engine kv": 41944064, "serve kv": kv1B, "serve activations": act1B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0,
		}},
		{"1B graphs and libraries", llama1B, graphs, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "serve kv": kv1B, "serve activations": act1B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 40 << 20, "libraries": 3 << 20,
		}},
		{"1B traced", llama1B, traced, map[string]uint64{
			"weights": w1B, "engine scratchpad": scratch1B, "serve kv": kv1B, "serve activations": act1B,
			"workspace": ws, "sampler": sampler, "prefix pool": pool1B, "graphs": 0, "libraries": 0, "tracing": 5243928,
		}},
		{"8B tp rank 0", llama8B, rank0, rank0Want},
		{"8B tp rank 1", llama8B, rank1, rank1Want},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := components(t, tt.m, tt.s)
			for name, want := range tt.want {
				if got[name] != want {
					t.Errorf("%s = %d, want %d", name, got[name], want)
				}
			}
			for name := range got {
				if _, ok := tt.want[name]; !ok {
					t.Errorf("unexpected component %s (%d bytes)", name, got[name])
				}
			}
		})
	}
}

// TestLlamaTotal checks whole plans against an L4. Before the serving step
// read its projections in place, the 8B bf16 engine weights and the step's
// copies alone exceeded it; now 2 slots of 2048 fit.
func TestLlamaTotal(t *testing.T) {
	l4 := Device{Name: "NVIDIA L4", TotalBytes: 23034134528, MarginBytes: 1 << 30}
	s8 := defaultSettings()
	s8.Slots, s8.MaxSeqLen = 16, 8192
	small8 := defaultSettings()
	small8.Slots = 2
	copied8 := small8
	copied8.CopyProjections, copied8.MainKV = true, true
	for _, tt := range []struct {
		name string
		m    Model
		s    Settings
		want uint64
		fits bool
	}{
		{"1B", llama1B, defaultSettings(), 7058556044, true},
		{"8B 16x8192", llama8B, s8, 33981785356, false},
		{"8B 2x2048", llama8B, small8, 17338660108, true},
		{"8B 2x2048 copied projections and main kv", llama8B, copied8, 27002336524, false},
	} {
		cs, err := Llama(tt.m, tt.s)
		if err != nil {
			t.Fatal(err)
		}
		p := New(l4, cs...)
		if got := p.Bound(); got != tt.want {
			t.Errorf("%s bound = %d, want %d", tt.name, got, tt.want)
		}
		if err := p.Check(); (err == nil) != tt.fits {
			t.Errorf("%s check = %v, want fits=%v", tt.name, err, tt.fits)
		}
	}
}

func TestLlamaInvalid(t *testing.T) {
	for _, tt := range []struct {
		name string
		m    func(*Model)
		s    func(*Settings)
	}{
		{"zero layers", func(m *Model) { m.Layers = 0 }, nil},
		{"negative vocab", func(m *Model) { m.Vocab = -1 }, nil},
		{"heads not a multiple of kv heads", func(m *Model) { m.Heads = 30 }, nil},
		{"zero slots", nil, func(s *Settings) { s.Slots = 0 }},
		{"zero rows", nil, func(s *Settings) { s.Rows = 0 }},
		{"negative warm graphs", nil, func(s *Settings) { s.WarmGraphs = -1 }},
		{"paged without sequences", nil, func(s *Settings) { s.EngineKV, s.PagedSequences = PagedKV, 0 }},
		{"fp8 quantized twice", nil, func(s *Settings) { s.Weights, s.QuantizeFP8 = FP8, true }},
		{"rank without tp", nil, func(s *Settings) { s.Rank = 1 }},
		{"rank 2", nil, func(s *Settings) { s.TensorParallel, s.Rank = 2, 2 }},
		{"tp 4", nil, func(s *Settings) { s.TensorParallel = 4 }},
		{"tp fp8", nil, func(s *Settings) { s.TensorParallel, s.Weights = 2, FP8 }},
		{"odd kv heads under tp", func(m *Model) { m.Heads, m.KVHeads = 30, 3 }, func(s *Settings) { s.TensorParallel = 2 }},
		{"negative trace ring", nil, func(s *Settings) { s.TraceRing = -1 }},
	} {
		m, s := llama1B, defaultSettings()
		if tt.m != nil {
			tt.m(&m)
		}
		if tt.s != nil {
			tt.s(&s)
		}
		if _, err := Llama(m, s); err == nil {
			t.Errorf("%s: Llama succeeded", tt.name)
		}
	}
}
