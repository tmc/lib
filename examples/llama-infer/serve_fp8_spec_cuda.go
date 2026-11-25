//go:build linux && !tpu

package main

import (
	"errors"
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/cublaslt"
	cublasltx "github.com/tmc/lib/nvidia/x/cuda/cublaslt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

type fp8SpecProjPin struct {
	name        string
	pinned      bool
	preservedM1 bool
	changed     int
	cfg         cublasltx.AlgoConfig
}

type fp8SpecPinReport struct {
	widths   []int
	projects []fp8SpecProjPin
	changed  int
}

func (r fp8SpecPinReport) summary() string {
	pinned, preserved := 0, 0
	var parts []string
	for _, p := range r.projects {
		if p.pinned {
			pinned++
			if p.preservedM1 {
				preserved++
			}
			parts = append(parts, fmt.Sprintf("%s=id:%d/tile:%d/stg:%d(m1=%v,chg=%d)",
				p.name, p.cfg.ID, p.cfg.Tile, p.cfg.Stages, p.preservedM1, p.changed))
		} else {
			parts = append(parts, fmt.Sprintf("%s=unpinned", p.name))
		}
	}
	return fmt.Sprintf("pinned %d/%d projections (m1_preserved=%d/%d, changed=%d) widths=%v [%s]",
		pinned, len(r.projects), preserved, len(r.projects), r.changed, r.widths, strings.Join(parts, " "))
}

// pinFP8SpecPlans aligns cuBLASLt FP8 GEMM algorithms across M=1 and all
// speculative verification widths up to maxVerifyRows so M=1 target-only
// decoding and M=K+1 verification execute the exact same kernel and reduction
// order. When any plan changes, captured CUDA graphs are invalidated and
// re-warmed.
func pinFP8SpecPlans(s *serveStep, maxVerifyRows int) (fp8SpecPinReport, error) {
	if s == nil || !s.fp8 || s.lt == 0 {
		return fp8SpecPinReport{}, nil
	}
	if maxVerifyRows <= 0 || maxVerifyRows > serveVerifyRows {
		maxVerifyRows = serveVerifyRows
	}
	widths := mega.PadWidths(maxVerifyRows)
	report := fp8SpecPinReport{widths: widths}

	keyOf := func(algo cublaslt.MatmulAlgo) (fp8AlgoKey, bool) {
		c, err := cublasltx.AlgoConfigOf(&algo)
		if err != nil {
			return fp8AlgoKey{}, false
		}
		return fp8AlgoKey{
			ID:              c.ID,
			Tile:            int32(c.Tile),
			Stages:          int32(c.Stages),
			CustomOption:    c.CustomOption,
			SplitK:          c.SplitK,
			ReductionScheme: int32(c.ReductionScheme),
		}, true
	}

	families := []struct {
		name  string
		plans map[int]*servePlan
	}{
		{"qkv", s.qkvP},
		{"o", s.oP},
		{"gate_up", s.guP},
		{"down", s.downP},
		{"head", s.headP},
	}

	err := s.dev.WithContext(func() error {
		for _, fam := range families {
			if fam.plans == nil || fam.plans[1] == nil {
				continue
			}
			var active []int
			var candLists [][]cublaslt.MatmulAlgo
			for _, m := range widths {
				pm := fam.plans[m]
				if pm == nil {
					continue
				}
				active = append(active, m)
				list := make([]cublaslt.MatmulAlgo, 0, len(pm.candidates))
				for _, r := range pm.candidates {
					list = append(list, r.Algo)
				}
				candLists = append(candLists, list)
			}
			if len(active) <= 1 {
				continue
			}
			p1 := fam.plans[1]
			chosen, ws, preservedM1, ok := selectCommonFP8SpecAlgo(
				active,
				p1.algo,
				candLists,
				keyOf,
				func(m int, algo cublaslt.MatmulAlgo) (uint, bool) {
					pm := fam.plans[m]
					a := algo
					res, cerr := s.lt.MatmulAlgoCheck(pm.desc, pm.w, pm.x, pm.d, pm.d, &a)
					if cerr != nil || res.State != cublaslt.Success || res.WorkspaceSize > serveWorkspaceBytes {
						return 0, false
					}
					return res.WorkspaceSize, true
				},
			)
			proj := fp8SpecProjPin{name: fam.name, pinned: ok, preservedM1: preservedM1}
			if ok {
				proj.cfg, _ = cublasltx.AlgoConfigOf(&chosen)
				for _, m := range active {
					pm := fam.plans[m]
					if pm.algo != chosen || pm.workspace != ws[m] {
						pm.algo = chosen
						pm.workspace = ws[m]
						proj.changed++
						report.changed++
					}
				}
			}
			report.projects = append(report.projects, proj)
		}

		if report.changed == 0 {
			return nil
		}
		var closeErr error
		for sh, g := range s.graphs {
			closeErr = errors.Join(closeErr, g.Close())
			delete(s.graphs, sh)
		}
		if closeErr != nil {
			return fmt.Errorf("invalidate graphs after fp8 algo pin: %w", closeErr)
		}
		if !s.eager {
			for _, sh := range fp8DecodeWarmShapes() {
				if _, gerr := s.graph(sh); gerr != nil {
					return fmt.Errorf("re-warm fp8 graph %+v: %w", sh, gerr)
				}
			}
		}
		return nil
	})
	return report, err
}

// configureFP8SpecExact applies the configured FP8 speculative exactness policy
// to step. It is safe to call on non-FP8 steps (no-op).
func configureFP8SpecExact(s *serveStep) {
	if s == nil || !s.fp8 {
		return
	}
	mode := fp8SpecExactModeFromEnv()
	switch mode {
	case fp8SpecExactOff:
		log.Printf("fp8 spec exact: mode=off (using cuBLASLt per-width heuristic; fast, not bit-exact)")
	case fp8SpecExactSerial:
		log.Printf("fp8 spec exact: mode=serial (verifying FP8 rows at M=1 with early stop; bit-exact)")
	case fp8SpecExactAlgo:
		report, err := pinFP8SpecPlans(s, serveVerifyRows)
		if err != nil {
			log.Printf("fp8 spec exact: mode=algo pin warning: %v", err)
			return
		}
		log.Printf("fp8 spec exact: mode=algo %s", report.summary())
	}
}
