package cublaslt

import (
	"errors"
	"strings"
	"testing"
	"time"

	rawcublaslt "github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func TestNewMatmulPlanValidation(t *testing.T) {
	tests := []struct {
		name       string
		h          rawcublaslt.Handle
		desc       rawcublaslt.MatmulDesc
		a, b, c, d rawcublaslt.MatrixLayout
		wantErr    string
	}{
		{name: "nil handle", h: 0, desc: 1, a: 1, b: 1, c: 1, d: 1, wantErr: "nil handle"},
		{name: "nil desc", h: 1, desc: 0, a: 1, b: 1, c: 1, d: 1, wantErr: "nil matmul descriptor"},
		{name: "nil layout A", h: 1, desc: 1, a: 0, b: 1, c: 1, d: 1, wantErr: "nil matrix layout"},
		{name: "nil layout B", h: 1, desc: 1, a: 1, b: 0, c: 1, d: 1, wantErr: "nil matrix layout"},
		{name: "nil layout C", h: 1, desc: 1, a: 1, b: 1, c: 0, d: 1, wantErr: "nil matrix layout"},
		{name: "nil layout D", h: 1, desc: 1, a: 1, b: 1, c: 1, d: 0, wantErr: "nil matrix layout"},
		{name: "valid", h: 1, desc: 2, a: 3, b: 4, c: 5, d: 6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := NewMatmulPlan(tt.h, tt.desc, tt.a, tt.b, tt.c, tt.d)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("NewMatmulPlan error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewMatmulPlan unexpected error: %v", err)
			}
			var algo rawcublaslt.MatmulAlgo
			algo.Data[0] = 42
			p.SelectAlgo(algo, 4096)
			gotAlgo, gotWS := p.Algo()
			if gotAlgo != algo || gotWS != 4096 {
				t.Errorf("Algo() = (%v, %d), want (%v, 4096)", gotAlgo, gotWS, algo)
			}
		})
	}
}

func TestMatmulPlanValidation(t *testing.T) {
	var nilPlan *MatmulPlan
	nilPlan.SetScalars(rawcublaslt.Float32Scalar(1), rawcublaslt.Float32Scalar(0))
	nilPlan.SetWorkspaceSize(1024)
	nilPlan.SetReductionSchemeMask(rawcublaslt.ReductionSchemeNone)
	nilPlan.SelectAlgo(rawcublaslt.MatmulAlgo{}, 0)
	if _, ws := nilPlan.Algo(); ws != 0 {
		t.Errorf("nilPlan.Algo() ws = %d, want 0", ws)
	}
	if cands := nilPlan.Candidates(); cands != nil {
		t.Errorf("nilPlan.Candidates() = %v, want nil", cands)
	}
	if _, err := nilPlan.HeuristicCandidates(16, 1024); err == nil || !strings.Contains(err.Error(), "nil matmul plan") {
		t.Errorf("nilPlan.HeuristicCandidates error = %v, want nil matmul plan", err)
	}
	if _, err := nilPlan.Tune(nil, 256, 256, 256, 256, 0, 16, 2, 5); err == nil || !strings.Contains(err.Error(), "nil matmul plan") {
		t.Errorf("nilPlan.Tune error = %v, want nil matmul plan", err)
	}
	if err := nilPlan.Run(nil, 256, 256, 256, 256, 0); err == nil || !strings.Contains(err.Error(), "nil matmul plan") {
		t.Errorf("nilPlan.Run error = %v, want nil matmul plan", err)
	}

	p, err := NewMatmulPlan(1, 2, 3, 4, 5, 6)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.HeuristicCandidates(0, 1024); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Errorf("HeuristicCandidates(0) error = %v, want out of range", err)
	}
	if _, err := p.Tune(nil, 256, 256, 256, 256, 0, 16, 2, 5); err == nil || !strings.Contains(err.Error(), "nil stream") {
		t.Errorf("Tune(nil stream) error = %v, want nil stream", err)
	}
	if err := p.Run(nil, 0, 256, 256, 256, 0); err == nil || !strings.Contains(err.Error(), "nil device pointer") {
		t.Errorf("Run(nil A) error = %v, want nil device pointer", err)
	}
	if err := p.Run(nil, 256, 256, 256, 256, 128); err == nil || !strings.Contains(err.Error(), "not 256-byte aligned") {
		t.Errorf("Run(unaligned workspace) error = %v, want not 256-byte aligned", err)
	}
	p.SelectAlgo(rawcublaslt.MatmulAlgo{}, 4096)
	if err := p.Run(nil, 256, 256, 256, 256, 0); err == nil || !strings.Contains(err.Error(), "requires 4096 bytes of workspace") {
		t.Errorf("Run(missing workspace) error = %v, want requires 4096 bytes", err)
	}
}

func TestFilterHeuristicCandidates(t *testing.T) {
	var a0, a1, a2, a3 rawcublaslt.MatmulAlgo
	a0.Data[0] = 10
	a1.Data[0] = 20
	a2.Data[0] = 30
	a3.Data[0] = 40
	raw := []rawcublaslt.MatmulHeuristicResult{
		{Algo: a0, WorkspaceSize: 1024, State: rawcublaslt.Success},
		{Algo: a1, WorkspaceSize: 8192, State: rawcublaslt.Success},
		{Algo: a2, WorkspaceSize: 512, State: 15},
		{Algo: a3, WorkspaceSize: 2048, State: rawcublaslt.Success},
	}
	got := filterHeuristicCandidates(raw, 2048)
	if len(got) != 2 {
		t.Fatalf("len(filterHeuristicCandidates) = %d, want 2", len(got))
	}
	if got[0].Algo != a0 || got[1].Algo != a3 {
		t.Errorf("filtered = [%v, %v], want [%v, %v]", got[0].Algo, got[1].Algo, a0, a3)
	}
}

func TestTuneCandidates(t *testing.T) {
	makeCand := func(id uint64, ws uint) rawcublaslt.MatmulHeuristicResult {
		var r rawcublaslt.MatmulHeuristicResult
		r.Algo.Data[0] = id
		r.WorkspaceSize = ws
		r.State = rawcublaslt.Success
		return r
	}
	cands := []rawcublaslt.MatmulHeuristicResult{
		makeCand(1, 0),
		makeCand(2, 1024),
		makeCand(3, 2048),
		makeCand(4, 4096),
	}
	durations := map[uint64]time.Duration{
		1: 500 * time.Microsecond,
		2: 350 * time.Microsecond,
		3: 200 * time.Microsecond,
		4: 200 * time.Microsecond,
	}

	const warmup, reps = 2, 5
	launches := map[uint64]int{}
	var current uint64
	idx, dur, err := tuneCandidates(
		cands,
		warmup,
		reps,
		func(c rawcublaslt.MatmulHeuristicResult) error {
			current = c.Algo.Data[0]
			launches[current]++
			return nil
		},
		func(runReps func() error) (time.Duration, error) {
			if err := runReps(); err != nil {
				return 0, err
			}
			return durations[current] * reps, nil
		},
	)
	if err != nil {
		t.Fatalf("tuneCandidates unexpected error: %v", err)
	}
	if idx != 2 {
		t.Errorf("bestIdx = %d, want 2 (first candidate with minimum duration)", idx)
	}
	if dur != 200*time.Microsecond {
		t.Errorf("bestDur = %v, want 200us", dur)
	}
	for _, c := range cands {
		id := c.Algo.Data[0]
		if launches[id] != warmup+reps {
			t.Errorf("candidate %d launches = %d, want %d", id, launches[id], warmup+reps)
		}
	}

	t.Run("skips failing candidate", func(t *testing.T) {
		idx, dur, err := tuneCandidates(
			cands,
			1,
			2,
			func(c rawcublaslt.MatmulHeuristicResult) error {
				current = c.Algo.Data[0]
				if current == 3 {
					return errors.New("unsupported kernel")
				}
				return nil
			},
			func(runReps func() error) (time.Duration, error) {
				if err := runReps(); err != nil {
					return 0, err
				}
				return durations[current] * 2, nil
			},
		)
		if err != nil {
			t.Fatalf("tuneCandidates unexpected error: %v", err)
		}
		if idx != 3 || dur != 200*time.Microsecond {
			t.Errorf("got idx=%d dur=%v, want idx=3 dur=200us", idx, dur)
		}
	})

	t.Run("all fail returns error", func(t *testing.T) {
		_, _, err := tuneCandidates(
			cands,
			1,
			2,
			func(rawcublaslt.MatmulHeuristicResult) error { return errors.New("launch failed") },
			func(runReps func() error) (time.Duration, error) { return 0, runReps() },
		)
		if err == nil || !strings.Contains(err.Error(), "launch failed") {
			t.Errorf("expected launch failed error, got %v", err)
		}
	})
}

func TestMatmulPlanNativeTune(t *testing.T) {
	dev := cudatest.Require(t)
	const m, n, k = 128, 256, 256
	err := dev.WithContext(func() error {
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatalf("NewStream: %v", err)
		}
		defer stream.Close()

		h, err := rawcublaslt.Create()
		if err != nil {
			t.Fatalf("Create: %v", err)
		}
		defer h.Close()

		desc, err := rawcublaslt.NewMatmulDesc(rawcublaslt.Compute32F, rawcublaslt.R32F)
		if err != nil {
			t.Fatalf("NewMatmulDesc: %v", err)
		}
		defer desc.Close()

		layout := func(typ rawcublaslt.DataType, rows, cols int) rawcublaslt.MatrixLayout {
			l, err := rawcublaslt.NewMatrixLayout(typ, uint64(rows), uint64(cols), int64(rows))
			if err != nil {
				t.Fatalf("NewMatrixLayout: %v", err)
			}
			t.Cleanup(func() { _ = l.Close() })
			return l
		}
		la := layout(rawcublaslt.R16BF, m, k)
		lb := layout(rawcublaslt.R16BF, k, n)
		ld := layout(rawcublaslt.R32F, m, n)

		aBuf, err := cuda.Alloc[uint16](dev, m*k)
		if err != nil {
			t.Fatalf("Alloc A: %v", err)
		}
		defer aBuf.Close()
		bBuf, err := cuda.Alloc[uint16](dev, k*n)
		if err != nil {
			t.Fatalf("Alloc B: %v", err)
		}
		defer bBuf.Close()
		dBuf, err := cuda.Alloc[float32](dev, m*n)
		if err != nil {
			t.Fatalf("Alloc D: %v", err)
		}
		defer dBuf.Close()
		wsBuf, err := cuda.Alloc[byte](dev, 32<<20)
		if err != nil {
			t.Fatalf("Alloc WS: %v", err)
		}
		defer wsBuf.Close()

		plan, err := NewMatmulPlan(h, desc, la, lb, ld, ld)
		if err != nil {
			t.Fatalf("NewMatmulPlan: %v", err)
		}
		plan.SetWorkspaceSize(32 << 20)
		cands, err := plan.HeuristicCandidates(16, 32<<20)
		if err != nil {
			t.Fatalf("HeuristicCandidates: %v", err)
		}
		if len(cands) == 0 {
			t.Fatal("HeuristicCandidates returned 0 candidates")
		}
		dur, err := plan.Tune(stream, aBuf.Ptr(), bBuf.Ptr(), dBuf.Ptr(), dBuf.Ptr(), wsBuf.Ptr(), 16, 2, 5)
		if err != nil {
			t.Fatalf("Tune: %v", err)
		}
		if dur <= 0 {
			t.Errorf("Tune duration = %v, want > 0", dur)
		}
		if err := plan.Run(stream, aBuf.Ptr(), bBuf.Ptr(), dBuf.Ptr(), dBuf.Ptr(), wsBuf.Ptr()); err != nil {
			t.Fatalf("Run: %v", err)
		}
		return stream.Synchronize(t.Context())
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = driver.DevicePtr(0)
	_ = (*cuda.Stream)(nil)
}
