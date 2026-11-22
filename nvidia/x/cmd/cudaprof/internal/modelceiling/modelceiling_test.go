package modelceiling

import (
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// testRecord is a constructed bandwidth record, not a measurement: one
// full-device sweep point whose median is gbps.
func testRecord(gbps float64) diag.BandwidthRecord {
	return diag.BandwidthRecord{
		Version:      diag.BandwidthRecordVersion,
		Host:         "host-a",
		Device:       "NVIDIA GB10",
		Architecture: "sm_121",
		Residency:    diag.DeviceResident,
		Driver:       13000,
		Commit:       "0123456789abcdef0123456789abcdef01234567",
		Date:         time.Date(2026, 11, 10, 12, 0, 0, 0, time.UTC),
		Method:       "constructed test record",
		TotalSMs:     48,
		BufferBytes:  4 << 30,
		GBps:         gbps,
		Sweep: []diag.BandwidthPoint{
			{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: gbps, MedianGBps: gbps, MaxGBps: gbps},
		},
	}
}

const testShape = `{
  "version": 1,
  "name": "constructed-moe",
  "residency": "device",
  "groups": [
    {"name": "attention", "kind": "dense",   "op": "gemm",    "match": "^blocks\\.attn\\.", "visits": 2},
    {"name": "experts",   "kind": "experts", "op": "moe",     "match": "^blocks\\.experts\\.", "experts": 4, "top_k": 2, "visits": 2},
    {"name": "head",      "kind": "head",    "op": "lm_head", "match": "^lm_head\\."}
  ],
  "kv": {"op": "attention_decode", "bytes_per_position": 64}
}`

// testTensors is the constructed checkpoint: 3350 bytes in 7 tensors.
var testTensors = []Tensor{
	{"blocks.attn.w", 1000},
	{"blocks.experts.0", 500},
	{"blocks.experts.1", 500},
	{"blocks.experts.2", 500},
	{"blocks.experts.3", 500},
	{"lm_head.w", 300},
	{"unmatched.w", 50},
}

func mustShape(t *testing.T, data string) *Shape {
	t.Helper()
	s, err := DecodeShape([]byte(data))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func mustBind(t *testing.T, shape string, tensors []Tensor) *Bound {
	t.Helper()
	b, err := mustShape(t, shape).Bind(tensors)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// near reports whether got is within a relative 1e-12 of want.
func near(got, want float64) bool {
	return math.Abs(got-want) <= 1e-12*math.Abs(want)
}

func TestExpectedUnion(t *testing.T) {
	for _, tt := range []struct {
		n, k, rows int
		want       float64
	}{
		{4, 2, 1, 2},
		{4, 2, 2, 3},
		{4, 2, 4, 3.75},
		{8, 8, 5, 8},
		{64, 1, 1, 1},
	} {
		got, err := ExpectedUnion(tt.n, tt.k, tt.rows)
		if err != nil || math.Abs(got-tt.want) > 1e-9 {
			t.Errorf("ExpectedUnion(%d, %d, %d) = %v, %v, want %v", tt.n, tt.k, tt.rows, got, err, tt.want)
		}
	}
	for _, tt := range []struct{ n, k, rows int }{
		{4, 0, 1}, {4, 5, 1}, {4, 2, 0}, {0, 0, 1},
	} {
		if got, err := ExpectedUnion(tt.n, tt.k, tt.rows); err == nil {
			t.Errorf("ExpectedUnion(%d, %d, %d) = %v, want an error", tt.n, tt.k, tt.rows, got)
		}
	}
	for n := 1; n <= 12; n++ {
		for k := 1; k <= n; k++ {
			prev := 0.0
			for rows := 1; rows <= 20; rows++ {
				u, err := ExpectedUnion(n, k, rows)
				if err != nil {
					t.Fatalf("ExpectedUnion(%d, %d, %d): %v", n, k, rows, err)
				}
				const eps = 1e-9
				if u < prev-eps || u > float64(min(n, k*rows))+eps || u < float64(k)-eps {
					t.Errorf("ExpectedUnion(%d, %d, %d) = %v, after %v: want non-decreasing in [%d, %d]", n, k, rows, u, prev, k, min(n, k*rows))
				}
				prev = u
			}
		}
	}
}

func TestDecodeShape(t *testing.T) {
	if s := mustShape(t, testShape); len(s.Groups) != 3 || s.Groups[2].Visits != 1 || s.KV.BytesPerPosition != 64 {
		t.Errorf("valid shape decoded as %+v", s)
	}
	group := func(g string) string {
		return `{"version": 1, "name": "m", "groups": [` + g + `]}`
	}
	for _, tt := range []struct {
		name, shape, want string
	}{
		{"unknown field", `{"version": 1, "name": "m", "layers": 4, "groups": []}`, "unknown field"},
		{"version", `{"version": 2, "name": "m", "groups": []}`, "version 2"},
		{"no groups", `{"version": 1, "name": "m", "groups": []}`, "no groups"},
		{"bad regexp", group(`{"name": "a", "kind": "dense", "op": "gemm", "match": "("}`), "match"},
		{"duplicate name", group(`{"name": "a", "kind": "dense", "op": "gemm", "match": "a"}, {"name": "a", "kind": "head", "op": "gemm", "match": "b"}`), `duplicate group name "a"`},
		{"top_k above experts", group(`{"name": "a", "kind": "experts", "op": "moe", "match": "a", "experts": 4, "top_k": 5}`), "top_k 5 of 4 experts"},
		{"top_k zero", group(`{"name": "a", "kind": "experts", "op": "moe", "match": "a", "experts": 4}`), "top_k 0 of 4 experts"},
		{"unknown kind", group(`{"name": "a", "kind": "sparse", "op": "gemm", "match": "a"}`), `unknown kind "sparse"`},
		{"empty op", group(`{"name": "a", "kind": "dense", "match": "a"}`), "no op"},
		{"negative visits", group(`{"name": "a", "kind": "dense", "op": "gemm", "match": "a", "visits": -1}`), "visits -1"},
		{"experts on dense", group(`{"name": "a", "kind": "dense", "op": "gemm", "match": "a", "experts": 4, "top_k": 2}`), "experts and top_k"},
		{"residency", `{"version": 1, "name": "m", "residency": "pinned", "groups": []}`, `residency "pinned"`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := DecodeShape([]byte(tt.shape))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("DecodeShape = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestBind(t *testing.T) {
	b := mustBind(t, testShape, testTensors)
	if b.Tensors != 7 || b.Bytes != 3350 || b.MatchedBytes != 3300 || b.UnreadBytes != 50 || b.UnreadTensors != 1 {
		t.Errorf("bound = %d tensors, %d bytes, %d matched, %d unread in %d, want 7, 3350, 3300, 50 in 1", b.Tensors, b.Bytes, b.MatchedBytes, b.UnreadBytes, b.UnreadTensors)
	}
	if b.MatchedBytes+b.UnreadBytes != b.Bytes {
		t.Errorf("matched %d + unread %d != total %d", b.MatchedBytes, b.UnreadBytes, b.Bytes)
	}
	want := []GroupSize{
		{"attention", KindDense, "gemm", 1, 1000},
		{"experts", KindExperts, "moe", 4, 2000},
		{"head", KindHead, "lm_head", 1, 300},
	}
	if !slices.Equal(b.Groups, want) {
		t.Errorf("groups = %+v, want %+v", b.Groups, want)
	}

	// Both groups match every tensor; the first one takes them all, so
	// the second matches nothing.
	const both = `{"version": 1, "name": "m", "groups": [
		{"name": "first", "kind": "dense", "op": "gemm", "match": "^blocks\\."},
		{"name": "second", "kind": "dense", "op": "gemm", "match": "^blocks\\.attn\\."},
		{"name": "rest", "kind": "dense", "op": "gemm", "match": "."}]}`
	first, err := mustShape(t, both).Bind(testTensors)
	if err == nil || !strings.Contains(err.Error(), `group "second" matches no tensor`) {
		t.Errorf("Bind with a shadowed group = %+v, %v, want an error naming group second", first, err)
	}
	const overlap = `{"version": 1, "name": "m", "groups": [
		{"name": "first", "kind": "dense", "op": "gemm", "match": "^blocks\\.attn\\."},
		{"name": "second", "kind": "dense", "op": "gemm", "match": "^blocks\\."}]}`
	b = mustBind(t, overlap, testTensors)
	if b.Groups[0].Bytes != 1000 || b.Groups[1].Bytes != 2000 || b.UnreadBytes != 350 || b.UnreadTensors != 2 {
		t.Errorf("first match wins: groups %+v, unread %d in %d, want 1000 and 2000, unread 350 in 2", b.Groups, b.UnreadBytes, b.UnreadTensors)
	}

	if _, err := mustShape(t, testShape).Bind(nil); err == nil || !strings.Contains(err.Error(), "no tensors") {
		t.Errorf("Bind(nil) = %v, want an error about no tensors", err)
	}
	// A router matched by the experts pattern leaves bytes that do not
	// divide among the experts.
	router := append(slices.Clone(testTensors), Tensor{"blocks.experts.router", 6})
	_, err = mustShape(t, testShape).Bind(router)
	if err == nil || !strings.Contains(err.Error(), `experts group "experts"`) || !strings.Contains(err.Error(), "router") {
		t.Errorf("Bind with a router in the experts group = %v, want an error naming the group and a router", err)
	}
}

func TestTensors(t *testing.T) {
	dir := t.TempDir()
	var st []safetensors.Tensor
	for _, tn := range testTensors {
		st = append(st, safetensors.Tensor{Name: tn.Name, Dtype: safetensors.U8, Shape: []int{int(tn.Bytes)}, Data: make([]byte, tn.Bytes)})
	}
	// Written out of name order: Tensors sorts.
	slices.Reverse(st)
	file := filepath.Join(dir, "model.safetensors")
	if err := safetensors.WriteFile(file, st, nil); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{file, dir} {
		got, err := Tensors(path)
		if err != nil {
			t.Fatalf("Tensors(%s): %v", path, err)
		}
		if !slices.Equal(got, testTensors) {
			t.Errorf("Tensors(%s) = %v, want %v", path, got, testTensors)
		}
	}
	if _, err := Tensors(filepath.Join(dir, "absent")); err == nil || !strings.Contains(err.Error(), "modelceiling: read checkpoint") {
		t.Errorf("Tensors of a missing path = %v, want a read checkpoint error", err)
	}
}

func TestCompute(t *testing.T) {
	rec := testRecord(200)
	bound := mustBind(t, testShape, testTensors)
	measured := []MeasuredUnion{{Version: 1, Source: "constructed", Group: "experts", Rows: 2, Distinct: 2.5}}

	for _, tt := range []struct {
		name           string
		batch, context int
		unions         []MeasuredUnion
		union          string
		kinds          KindBytes
		step           uint64
		floor          float64
		perToken       float64
		tokensPerSec   float64
	}{
		{"batch 1", 1, 0, nil, UnionExpected, KindBytes{2000, 2000, 300, 0}, 4300, 21.5, 4300, 1e9 / 21.5},
		{"batch 2", 2, 0, nil, UnionExpected, KindBytes{2000, 3000, 300, 0}, 5300, 26.5, 2650, 2e9 / 26.5},
		{"batch 2 context 10", 2, 10, nil, UnionExpected, KindBytes{2000, 3000, 300, 1280}, 6580, 32.9, 3290, 2e9 / 32.9},
		{"batch 2 measured", 2, 0, measured, UnionMeasured, KindBytes{2000, 2500, 300, 0}, 4800, 24, 2400, 2e9 / 24},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := Compute(bound, rec, Options{Batches: []int{tt.batch}, Contexts: []int{tt.context}, Unions: tt.unions})
			if err != nil {
				t.Fatal(err)
			}
			row := rep.Rows[len(rep.Rows)-1]
			if tt.union == UnionMeasured {
				if len(rep.Rows) != 2 || rep.Rows[0].Union != UnionExpected || rep.Rows[0].StepBytes != 5300 {
					t.Fatalf("rows = %+v, want an expected row of 5300 step bytes before the measured one", rep.Rows)
				}
			} else if len(rep.Rows) != 1 {
				t.Fatalf("%d rows, want 1", len(rep.Rows))
			}
			if got, ok := rep.Row(tt.batch, tt.context); !ok || got.Union != tt.union {
				t.Errorf("Row(%d, %d) = %q row, %v, want the %s one", tt.batch, tt.context, got.Union, ok, tt.union)
			}
			if row.Batch != tt.batch || row.Context != tt.context || row.Union != tt.union {
				t.Errorf("row is batch %d, context %d, union %q", row.Batch, row.Context, row.Union)
			}
			if row.Kinds != tt.kinds {
				t.Errorf("kinds = %+v, want %+v", row.Kinds, tt.kinds)
			}
			if row.StepBytes != tt.step {
				t.Errorf("step bytes = %d, want %d", row.StepBytes, tt.step)
			}
			if row.FloorNs != tt.floor {
				t.Errorf("floor = %v ns, want %v", row.FloorNs, tt.floor)
			}
			if row.BytesPerToken != tt.perToken {
				t.Errorf("bytes per token = %v, want %v", row.BytesPerToken, tt.perToken)
			}
			if !near(row.TokensPerSec, tt.tokensPerSec) {
				t.Errorf("tokens per second = %v, want %v", row.TokensPerSec, tt.tokensPerSec)
			}
			if row.Speculative != nil {
				t.Errorf("speculative = %+v, want nil", row.Speculative)
			}
		})
	}

	t.Run("report", func(t *testing.T) {
		rep, err := Compute(bound, rec, Options{Batches: []int{2, 1}, Contexts: []int{10, 0}})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Model != "constructed-moe" || rep.Tensors != 7 || rep.Bytes != 3350 || rep.MatchedBytes != 3300 || rep.UnreadBytes != 50 || rep.UnreadTensors != 1 {
			t.Errorf("report header = %+v", rep)
		}
		var order [][2]int
		for _, row := range rep.Rows {
			order = append(order, [2]int{row.Batch, row.Context})
		}
		if want := [][2]int{{1, 0}, {1, 10}, {2, 0}, {2, 10}}; !slices.Equal(order, want) {
			t.Errorf("rows in order %v, want %v", order, want)
		}
		// At context 10 the KV history is read by its own op.
		want := []OpBytes{{"attention_decode", 1280}, {"gemm", 2000}, {"lm_head", 300}, {"moe", 3000}}
		if got := rep.Rows[3].Ops; !slices.Equal(got, want) {
			t.Errorf("ops at batch 2, context 10 = %v, want %v", got, want)
		}
	})

	t.Run("visits", func(t *testing.T) {
		b := mustBind(t, strings.Replace(testShape, `"^blocks\\.attn\\.", "visits": 2`, `"^blocks\\.attn\\.", "visits": 4`, 1), testTensors)
		rep, err := Compute(b, rec, Options{Batches: []int{1}, Contexts: []int{0}})
		if err != nil {
			t.Fatal(err)
		}
		if got := rep.Rows[0].Kinds.Dense; got != 4000 {
			t.Errorf("dense bytes with 4 visits = %d, want 4000", got)
		}
	})

	t.Run("every expert", func(t *testing.T) {
		const shape = `{"version": 1, "name": "all", "groups": [
			{"name": "experts", "kind": "experts", "op": "moe", "match": "^e\\.", "experts": 8, "top_k": 8}]}`
		var tensors []Tensor
		for _, name := range []string{"e.0", "e.1", "e.2", "e.3", "e.4", "e.5", "e.6", "e.7"} {
			tensors = append(tensors, Tensor{name, 1000})
		}
		rep, err := Compute(mustBind(t, shape, tensors), rec, Options{Batches: []int{5}, Contexts: []int{0}})
		if err != nil {
			t.Fatal(err)
		}
		if got := rep.Rows[0].Kinds.Experts; got != 8000 {
			t.Errorf("experts bytes with top_k = experts = %d, want 8000", got)
		}
	})

	union := func(group string, rows int, distinct float64) MeasuredUnion {
		return MeasuredUnion{Version: 1, Source: "constructed", Group: group, Rows: rows, Distinct: distinct}
	}
	hostShape := strings.Replace(testShape, `"residency": "device"`, `"residency": "host_page_table"`, 1)
	noKV := strings.Replace(testShape, `,
  "kv": {"op": "attention_decode", "bytes_per_position": 64}`, "", 1)
	bad := testRecord(200)
	bad.GBps = 300 // not the sweep's best
	for _, tt := range []struct {
		name  string
		bound *Bound
		rec   diag.BandwidthRecord
		opts  Options
		want  string
	}{
		{"distinct below top_k", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("experts", 2, 1.5)}}, "outside [2, 4]"},
		{"distinct above experts", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("experts", 2, 4.5)}}, "outside [2, 4]"},
		{"distinct above top_k rows", bound, rec, Options{Batches: []int{1}, Contexts: []int{0}, Unions: []MeasuredUnion{union("experts", 1, 3)}}, "outside [2, 2]"},
		{"two unions", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("experts", 2, 2.5), union("experts", 2, 3)}}, "two measurements"},
		{"union for dense group", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("attention", 2, 2.5)}}, `"attention" is not an experts group`},
		{"union for unknown group", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("mlp", 2, 2.5)}}, `"mlp" is not an experts group`},
		{"unused union", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("experts", 3, 2.5)}}, "used by no requested row"},
		{"union without source", bound, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{{Version: 1, Group: "experts", Rows: 2, Distinct: 2.5}}}, "no source"},
		{"residency", mustBind(t, hostShape, testTensors), rec, Options{Batches: []int{1}, Contexts: []int{0}}, "host_page_table"},
		{"invalid record", bound, bad, Options{Batches: []int{1}, Contexts: []int{0}}, "not the best full-device median"},
		{"no batch", bound, rec, Options{Contexts: []int{0}}, "no batch"},
		{"no context", bound, rec, Options{Batches: []int{1}}, "no context"},
		{"batch zero", bound, rec, Options{Batches: []int{0}, Contexts: []int{0}}, "batch 0"},
		{"negative context", bound, rec, Options{Batches: []int{1}, Contexts: []int{-1}}, "context -1"},
		{"batch twice", bound, rec, Options{Batches: []int{2, 2}, Contexts: []int{0}}, "batch 2 given twice"},
		{"context without kv", mustBind(t, noKV, testTensors), rec, Options{Batches: []int{1}, Contexts: []int{10}}, "has no kv"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := Compute(tt.bound, tt.rec, tt.opts)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Compute = %+v, %v, want an error containing %q", rep, err, tt.want)
			}
		})
	}

	t.Run("partly measured", func(t *testing.T) {
		const shape = `{"version": 1, "name": "two", "groups": [
			{"name": "a", "kind": "experts", "op": "moe", "match": "^a\\.", "experts": 2, "top_k": 1},
			{"name": "b", "kind": "experts", "op": "moe", "match": "^b\\.", "experts": 2, "top_k": 1}]}`
		b := mustBind(t, shape, []Tensor{{"a.0", 100}, {"a.1", 100}, {"b.0", 100}, {"b.1", 100}})
		_, err := Compute(b, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("a", 2, 1.5)}})
		if err == nil || !strings.Contains(err.Error(), `group "b" is not`) {
			t.Errorf("Compute with one of two groups measured = %v, want an error naming group b", err)
		}
		rep, err := Compute(b, rec, Options{Batches: []int{2}, Contexts: []int{0}, Unions: []MeasuredUnion{union("a", 2, 1.5), union("b", 2, 2)}})
		if err != nil {
			t.Fatal(err)
		}
		// a: 200 × 1.5/2 = 150; b: 200 × 2/2 = 200.
		if len(rep.Rows) != 2 || rep.Rows[1].Union != UnionMeasured || rep.Rows[1].StepBytes != 350 {
			t.Errorf("rows = %+v, want a measured row of 350 step bytes", rep.Rows)
		}
	})
}

func TestComputeSpeculative(t *testing.T) {
	rec := testRecord(200)
	bound := mustBind(t, testShape, testTensors)
	for _, tt := range []struct {
		name         string
		in           SpeculativeInput
		emitted      float64
		draftBytes   uint64
		floor        float64
		perToken     float64
		tokensPerSec float64
	}{
		{"bonus included, free draft model", SpeculativeInput{Drafts: 4, Accepted: 2, AcceptedIncludesBonus: true, DraftBytesPerToken: 0}, 2, 0, 43.05, 4305, 2e9 / 43.05},
		{"bonus excluded, draft model 500", SpeculativeInput{Drafts: 4, Accepted: 2, AcceptedIncludesBonus: false, DraftBytesPerToken: 500}, 3, 2000, 53.05, 10610.0 / 3, 3e9 / 53.05},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := tt.in
			rep, err := Compute(bound, rec, Options{Batches: []int{1}, Contexts: []int{10}, Speculative: &in})
			if err != nil {
				t.Fatal(err)
			}
			if len(rep.Rows) != 1 {
				t.Fatalf("%d rows, want 1", len(rep.Rows))
			}
			row := rep.Rows[0]
			if row.Kinds.Dense != 2000 || row.Kinds.Experts != 3750 || row.Kinds.Head != 300 || row.Kinds.KV != 2560 || row.StepBytes != 8610 {
				t.Errorf("kinds = %+v, step bytes %d, want dense 2000, experts 3750, head 300, kv 2560, step 8610", row.Kinds, row.StepBytes)
			}
			sp := row.Speculative
			if sp == nil {
				t.Fatal("row has no speculative inputs")
			}
			if sp.Drafts != tt.in.Drafts || sp.Accepted != tt.in.Accepted || sp.AcceptedIncludesBonus != tt.in.AcceptedIncludesBonus || sp.DraftBytesPerToken != tt.in.DraftBytesPerToken {
				t.Errorf("inputs came back as %+v, want %+v", *sp, tt.in)
			}
			if sp.Emitted != tt.emitted {
				t.Errorf("emitted = %v, want %v", sp.Emitted, tt.emitted)
			}
			if sp.DraftBytes != tt.draftBytes {
				t.Errorf("draft bytes = %d, want %d", sp.DraftBytes, tt.draftBytes)
			}
			if row.FloorNs != tt.floor {
				t.Errorf("floor = %v ns, want %v", row.FloorNs, tt.floor)
			}
			if !near(row.BytesPerToken, tt.perToken) {
				t.Errorf("bytes per token = %v, want %v", row.BytesPerToken, tt.perToken)
			}
			if !near(row.TokensPerSec, tt.tokensPerSec) {
				t.Errorf("tokens per second = %v, want %v", row.TokensPerSec, tt.tokensPerSec)
			}
		})
	}

	for _, tt := range []struct {
		name    string
		in      SpeculativeInput
		batches []int
		want    string
	}{
		{"bonus included, accepted above drafts+1", SpeculativeInput{Drafts: 4, Accepted: 6, AcceptedIncludesBonus: true}, []int{1}, "outside (0, 5]"},
		{"bonus included, accepted zero", SpeculativeInput{Drafts: 4, Accepted: 0, AcceptedIncludesBonus: true}, []int{1}, "outside (0, 5]"},
		{"bonus excluded, accepted above drafts", SpeculativeInput{Drafts: 4, Accepted: 5}, []int{1}, "outside [0, 4]"},
		{"accepted not a number", SpeculativeInput{Drafts: 4, Accepted: math.NaN()}, []int{1}, "outside [0, 4]"},
		{"no drafts", SpeculativeInput{Drafts: 0, Accepted: 1}, []int{1}, "0 drafts"},
		{"two batch sizes", SpeculativeInput{Drafts: 4, Accepted: 2}, []int{1, 2}, "2 batch sizes"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := tt.in
			rep, err := Compute(bound, rec, Options{Batches: tt.batches, Contexts: []int{10}, Speculative: &in})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Compute = %+v, %v, want an error containing %q", rep, err, tt.want)
			}
		})
	}

	// Nothing accepted still emits the target's own token.
	rep, err := Compute(bound, rec, Options{Batches: []int{1}, Contexts: []int{10}, Speculative: &SpeculativeInput{Drafts: 4, Accepted: 0}})
	if err != nil {
		t.Fatal(err)
	}
	if got := rep.Rows[0].Speculative.Emitted; got != 1 {
		t.Errorf("emitted with nothing accepted = %v, want 1", got)
	}
}

func TestDecodeReport(t *testing.T) {
	bound := mustBind(t, testShape, testTensors)
	rep, err := Compute(bound, testRecord(200), Options{Batches: []int{1, 2}, Contexts: []int{0, 10}})
	if err != nil {
		t.Fatal(err)
	}
	encode := func(mutate func(*Report)) []byte {
		r := *rep
		r.Rows = slices.Clone(rep.Rows)
		if mutate != nil {
			mutate(&r)
		}
		data, err := r.Encode()
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	got, err := DecodeReport(encode(nil))
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Rows) != 4 || got.Rows[3].StepBytes != 6580 || got.Record.GBps != 200 {
		t.Errorf("decoded report = %+v", got)
	}
	for _, tt := range []struct {
		name   string
		data   []byte
		want   string
		mutate func(*Report)
	}{
		{name: "version", mutate: func(r *Report) { r.Version = 2 }, want: "version 2"},
		{name: "record", mutate: func(r *Report) { r.Record.GBps = 300 }, want: "not the best full-device median"},
		{name: "step bytes not the ops", mutate: func(r *Report) { r.Rows[0].StepBytes++ }, want: "not the sum of its ops"},
		{name: "step bytes not the kinds", mutate: func(r *Report) { r.Rows[0].Kinds.KV = 1 }, want: "not the sum of its kinds"},
		{name: "union", mutate: func(r *Report) { r.Rows[0].Union = "guessed" }, want: `union "guessed"`},
		{name: "unknown field", data: []byte(`{"version": 1, "ceiling": 1}`), want: "unknown field"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			data := tt.data
			if data == nil {
				data = encode(tt.mutate)
			}
			if _, err := DecodeReport(data); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("DecodeReport = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestDecodeMeasuredUnion(t *testing.T) {
	u, err := DecodeMeasuredUnion([]byte(`{"version": 1, "source": "constructed", "group": "experts", "rows": 2, "distinct": 2.5}`))
	if err != nil || u != (MeasuredUnion{1, "constructed", "experts", 2, 2.5}) {
		t.Errorf("DecodeMeasuredUnion = %+v, %v", u, err)
	}
	for _, tt := range []struct{ name, data, want string }{
		{"version", `{"version": 2, "source": "s", "group": "g", "rows": 2, "distinct": 2}`, "version 2"},
		{"no source", `{"version": 1, "group": "g", "rows": 2, "distinct": 2}`, "no source"},
		{"no group", `{"version": 1, "source": "s", "rows": 2, "distinct": 2}`, "no group"},
		{"no rows", `{"version": 1, "source": "s", "group": "g", "distinct": 2}`, "rows 0"},
		{"unknown field", `{"version": 1, "source": "s", "group": "g", "rows": 2, "distinct": 2, "groups": {}}`, "unknown field"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := DecodeMeasuredUnion([]byte(tt.data)); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("DecodeMeasuredUnion = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestRates(t *testing.T) {
	row := Row{
		Batch:     1,
		Union:     UnionExpected,
		Ops:       []OpBytes{{"gemm", 1000}, {"moe", 900}, {"embed", 100}},
		Kinds:     KindBytes{Dense: 2000},
		StepBytes: 2000,
	}
	nanos := map[string]float64{"gemm": 10, "embed": 4}
	for _, tt := range []struct {
		gbps float64
		want []OpRate
	}{
		{200, []OpRate{
			{Op: "embed", Bytes: 100, Nanos: 4, GBps: 25, Percent: 12.5},
			{Op: "gemm", Bytes: 1000, Nanos: 10, GBps: 100, Percent: 50},
		}},
		{100, []OpRate{
			{Op: "embed", Bytes: 100, Nanos: 4, GBps: 25, Percent: 25},
			{Op: "gemm", Bytes: 1000, Nanos: 10, GBps: 100, Percent: 100},
		}},
	} {
		rep := &Report{Version: 1, Model: "constructed", Record: testRecord(tt.gbps), Rows: []Row{row}}
		rates, missing, err := rep.Rates(row, nanos)
		if err != nil {
			t.Fatal(err)
		}
		if len(rates) != len(tt.want) {
			t.Fatalf("record %v: rates = %+v, want %+v", tt.gbps, rates, tt.want)
		}
		sum := uint64(0)
		for i, got := range rates {
			want := tt.want[i]
			if got.Op != want.Op || got.Bytes != want.Bytes || got.Nanos != want.Nanos || !near(got.GBps, want.GBps) || !near(got.Percent, want.Percent) {
				t.Errorf("record %v: rate %d = %+v, want %+v", tt.gbps, i, got, want)
			}
			sum += got.Bytes
		}
		if !slices.Equal(missing, []OpBytes{{"moe", 900}}) {
			t.Errorf("record %v: missing = %v, want [{moe 900}]", tt.gbps, missing)
		}
		for _, m := range missing {
			sum += m.Bytes
		}
		if sum != row.StepBytes {
			t.Errorf("record %v: rate and missing bytes sum to %d, want the step's %d", tt.gbps, sum, row.StepBytes)
		}
	}

	// An op with no device time has no rate.
	rep := &Report{Version: 1, Record: testRecord(200)}
	rates, missing, err := rep.Rates(row, map[string]float64{"gemm": 0, "moe": 9, "embed": 4})
	if err != nil {
		t.Fatal(err)
	}
	if len(rates) != 2 || !slices.Equal(missing, []OpBytes{{"gemm", 1000}}) {
		t.Errorf("rates = %+v, missing = %v, want gemm missing", rates, missing)
	}
	rep.Record.GBps = 300
	if _, _, err := rep.Rates(row, nanos); err == nil {
		t.Error("Rates under an invalid record succeeded")
	}
}
