package launchcensus

import (
	"reflect"
	"testing"
)

var (
	serveCU   = ModuleIDOf([]byte("serve.cu cubin"))
	generated = ModuleIDOf([]byte("egraph attention cubin"))
	cublasLt  = ModuleIDOf([]byte("cublasLt sm_89 cubin"))
	stranger  = ModuleIDOf([]byte("unregistered cubin"))
)

func testRegistry(t *testing.T) *Registry {
	t.Helper()
	var r Registry
	for _, m := range []struct {
		id   ModuleID
		o    Origin
		name string
	}{
		{serveCU, Handwritten, "serve.cu"},
		{generated, Generated, "egraph.attention"},
		{cublasLt, Library, "cublasLt"},
	} {
		if err := r.Register(m.id, m.o, m.name); err != nil {
			t.Fatal(err)
		}
	}
	return &r
}

func TestCensus(t *testing.T) {
	r := testRegistry(t)
	tests := []struct {
		name        string
		launches    []Launch
		wantTotal   int
		wantBy      map[Origin]int
		wantHand    []Entry
		wantUnknown []Entry
	}{
		{
			name: "all generated but library",
			launches: []Launch{
				{"ServeAttention", generated, 16},
				{"ServeRMSNorm", generated, 33},
				{"sm89_xmma_gemm", cublasLt, 64},
			},
			wantTotal: 113,
			wantBy:    map[Origin]int{Generated: 49, Library: 64},
		},
		{
			// The positive control: one hand-written kernel put back
			// into one bucket is reported, with its count, though a
			// generated kernel of the same name also ran.
			name: "one handwritten kernel back",
			launches: []Launch{
				{"ServeAttention", generated, 15},
				{"ServeAttention", serveCU, 1},
				{"ServeRMSNorm", generated, 33},
				{"sm89_xmma_gemm", cublasLt, 64},
			},
			wantTotal: 113,
			wantBy:    map[Origin]int{Generated: 48, Handwritten: 1, Library: 64},
			wantHand:  []Entry{{Kernel: "ServeAttention", Module: "serve.cu", Origin: Handwritten, Count: 1}},
		},
		{
			name: "unregistered module stays unknown",
			launches: []Launch{
				{"ServeRMSNorm", generated, 33},
				{"sm89_xmma_gemm", stranger, 7},
			},
			wantTotal:   40,
			wantBy:      map[Origin]int{Generated: 33, Unknown: 7},
			wantUnknown: []Entry{{Kernel: "sm89_xmma_gemm", Count: 7}},
		},
		{
			name: "repeated records sum",
			launches: []Launch{
				{"ServeEmbed", serveCU, 2},
				{"ServeEmbed", serveCU, 3},
				{"ServeArgmax", serveCU, 0},
			},
			wantTotal: 5,
			wantBy:    map[Origin]int{Handwritten: 5},
			wantHand:  []Entry{{Kernel: "ServeEmbed", Module: "serve.cu", Origin: Handwritten, Count: 5}},
		},
		{
			name:   "empty",
			wantBy: map[Origin]int{},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep, err := r.Census(tt.launches)
			if err != nil {
				t.Fatal(err)
			}
			if rep.Total != tt.wantTotal {
				t.Errorf("Total = %d, want %d", rep.Total, tt.wantTotal)
			}
			if !reflect.DeepEqual(rep.ByOrigin, tt.wantBy) {
				t.Errorf("ByOrigin = %v, want %v", rep.ByOrigin, tt.wantBy)
			}
			sum := 0
			for _, n := range rep.ByOrigin {
				sum += n
			}
			if sum != rep.Total {
				t.Errorf("origins sum to %d, Total %d", sum, rep.Total)
			}
			if got := rep.Of(Handwritten); !reflect.DeepEqual(got, tt.wantHand) {
				t.Errorf("Of(Handwritten) = %+v, want %+v", got, tt.wantHand)
			}
			if got := rep.Of(Unknown); !reflect.DeepEqual(got, tt.wantUnknown) {
				t.Errorf("Of(Unknown) = %+v, want %+v", got, tt.wantUnknown)
			}
		})
	}
}

func TestCensusNegativeCount(t *testing.T) {
	r := testRegistry(t)
	if _, err := r.Census([]Launch{{"ServeEmbed", serveCU, -1}}); err == nil {
		t.Fatal("Census accepted a negative launch count")
	}
}

func TestShare(t *testing.T) {
	r := testRegistry(t)
	rep, err := r.Census([]Launch{{"ServeEmbed", serveCU, 1}, {"gemm", cublasLt, 3}})
	if err != nil {
		t.Fatal(err)
	}
	if got := rep.Share(Library); got != 0.75 {
		t.Errorf("Share(Library) = %v, want 0.75", got)
	}
	if got := (Report{}).Share(Library); got != 0 {
		t.Errorf("empty Share(Library) = %v, want 0", got)
	}
}

func TestRegister(t *testing.T) {
	tests := []struct {
		name    string
		id      ModuleID
		o       Origin
		wantErr bool
	}{
		{"same origin again", serveCU, Handwritten, false},
		{"other origin", serveCU, Generated, true},
		{"unknown origin", stranger, Unknown, true},
		{"new module", stranger, Library, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := testRegistry(t)
			before := r.Origin(tt.id)
			err := r.Register(tt.id, tt.o, "m")
			if (err != nil) != tt.wantErr {
				t.Fatalf("Register = %v, want error %v", err, tt.wantErr)
			}
			want := tt.o
			if err != nil {
				want = before
			}
			if got := r.Origin(tt.id); got != want {
				t.Fatalf("Origin after Register = %s, want %s", got, want)
			}
		})
	}
}
