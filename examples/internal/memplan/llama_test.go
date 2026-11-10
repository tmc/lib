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

	const ws, sampler = 32 << 20, 561152
	tests := []struct {
		name string
		m    Model
		s    Settings
		want map[string]uint64
	}{
		{"1B bf16", llama1B, defaultSettings(), map[string]uint64{
			"weights": 2471628800, "engine scratchpad": 656396, "engine kv": 134217728,
			"serve kv": 4294967296, "serve activations": 122839168, "serve weights": 1275068416,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 0, "libraries": 0,
		}},
		{"8B bf16", llama8B, s8, map[string]uint64{
			"weights": 16060522496, "engine scratchpad": 775180, "engine kv": 2147483648,
			"serve kv": 17179869184, "serve activations": 169500928, "serve weights": 9126805504,
			"workspace": ws, "sampler": sampler, "prefix pool": 537001984, "graphs": 0, "libraries": 0,
		}},
		{"1B fp8 checkpoint", llama1B, fp8, map[string]uint64{
			"weights": 1796793360, "engine scratchpad": 656396, "engine kv": 134217728,
			"serve kv": 4294967296, "serve activations": 122839168 + 6295552,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 0, "libraries": 0,
		}},
		{"1B bf16 quantized at start", llama1B, quant, map[string]uint64{
			"weights": 2471628800, "engine scratchpad": 656396, "engine kv": 134217728,
			"serve kv": 4294967296, "serve activations": 122839168 + 6295552, "serve weights": 1317458960,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 0, "libraries": 0,
		}},
		{"1B paged engine kv", llama1B, paged, map[string]uint64{
			"weights": 2471628800, "engine scratchpad": 656396, "engine kv": 1208762500,
			"serve kv": 4294967296, "serve activations": 122839168, "serve weights": 1275068416,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 0, "libraries": 0,
		}},
		{"1B fp8 engine kv", llama1B, fp8KV, map[string]uint64{
			"weights": 2471628800, "engine scratchpad": 656396, "engine kv": 41944064,
			"serve kv": 4294967296, "serve activations": 122839168, "serve weights": 1275068416,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 0, "libraries": 0,
		}},
		{"1B graphs and libraries", llama1B, graphs, map[string]uint64{
			"weights": 2471628800, "engine scratchpad": 656396, "engine kv": 134217728,
			"serve kv": 4294967296, "serve activations": 122839168, "serve weights": 1275068416,
			"workspace": ws, "sampler": sampler, "prefix pool": 134348800, "graphs": 40 << 20, "libraries": 3 << 20,
		}},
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

// TestLlamaTotal checks the whole 1B and 8B plans, and that the 8B bf16
// plan does not fit an L4: its serving step's weight copies alone are
// 8.5 GiB.
func TestLlamaTotal(t *testing.T) {
	l4 := Device{Name: "NVIDIA L4", TotalBytes: 23034134528, MarginBytes: 1 << 30}
	s8 := defaultSettings()
	s8.Slots, s8.MaxSeqLen = 16, 8192
	for _, tt := range []struct {
		name string
		m    Model
		s    Settings
		want uint64
		fits bool
	}{
		{"1B", llama1B, defaultSettings(), 8467842188, true},
		{"8B", llama8B, s8, 45256074508, false},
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
