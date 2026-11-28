//go:build !darwin && !tpu

package qwen35

import "github.com/tmc/lib/nvidia/x/cuda"

type moeScratch struct {
	router, shared, weights        cuda.Slice[float32]
	experts                        cuda.Slice[int32]
	sortedRoutes                   cuda.Slice[int32]
	tileExpert, tileStart, tileLen cuda.Slice[int32]
	tileCount                      cuda.Slice[int32]
	gate, up, down                 cuda.Slice[float32]
}

func (e *Engine) allocMoEScratch(rows int) error {
	s := &e.moe
	c := e.cfg
	routes := rows * c.ExpertsPerToken
	for _, buf := range []struct {
		dst *cuda.Slice[float32]
		len int
	}{
		{&s.router, rows * c.NumExperts},
		{&s.shared, rows},
		{&s.weights, routes},
		{&s.gate, routes * c.ExpertIntermediateSize},
		{&s.up, routes * c.ExpertIntermediateSize},
		{&s.down, routes * c.HiddenSize},
	} {
		sl, err := cuda.Alloc[float32](e.dev, buf.len)
		if err != nil {
			return err
		}
		*buf.dst = sl
	}
	for _, buf := range []struct {
		dst *cuda.Slice[int32]
		len int
	}{
		{&s.experts, routes},
		{&s.sortedRoutes, routes},
		{&s.tileExpert, routes},
		{&s.tileStart, routes},
		{&s.tileLen, routes},
		{&s.tileCount, 1},
	} {
		sl, err := cuda.Alloc[int32](e.dev, buf.len)
		if err != nil {
			return err
		}
		*buf.dst = sl
	}
	return nil
}

func (s *moeScratch) close() {
	_ = s.router.Close()
	_ = s.shared.Close()
	_ = s.weights.Close()
	_ = s.experts.Close()
	_ = s.sortedRoutes.Close()
	_ = s.tileExpert.Close()
	_ = s.tileStart.Close()
	_ = s.tileLen.Close()
	_ = s.tileCount.Close()
	_ = s.gate.Close()
	_ = s.up.Close()
	_ = s.down.Close()
}

// combineMoE adds routed expert outputs to the gated shared expert output.
func (e *Engine) combineMoE(w *gpuMoEWeights, normed, sharedOut cuda.Slice[float32], rows int, prefill bool) error {
	s := &e.moe
	c := e.cfg
	if prefill {
		if err := e.prefillLinear(&w.router, normed, s.router, rows, false); err != nil {
			return err
		}
		if err := e.prefillLinear(&w.sharedGate, normed, s.shared, rows, true); err != nil {
			return err
		}
	} else {
		if err := e.launchLinear(&w.router, normed, s.router, rows, false); err != nil {
			return err
		}
		if err := e.launchLinear(&w.sharedGate, normed, s.shared, rows, true); err != nil {
			return err
		}
	}
	top := c.ExpertsPerToken
	router, threads := e.k.moeRoute, uint32(256)
	if c.isQwen3Next() {
		router, threads = e.k.nextRoute, 512
	}
	if err := router.Grid(uint32(rows), 1, 1).Block(threads, 1, 1).On(e.stream).Launch(
		s.router.Ptr(), s.experts.Ptr(), s.weights.Ptr(), int32(c.NumExperts), int32(top),
	); err != nil {
		return err
	}
	routes := rows * top
	if c.isQwen3Next() {
		if err := e.k.nextMoEGroup.Grid(1, 1, 1).Block(512, 1, 1).On(e.stream).Launch(
			s.experts.Ptr(), s.sortedRoutes.Ptr(),
			s.tileExpert.Ptr(), s.tileStart.Ptr(), s.tileLen.Ptr(), s.tileCount.Ptr(),
			int32(routes),
		); err != nil {
			return err
		}
		maxTiles := min(routes, c.NumExperts+routes/4)
		if err := e.k.nextMoEGateUpFP8.Grid(uint32((c.ExpertIntermediateSize+3)/4), uint32(maxTiles), 1).Block(128, 1, 1).On(e.stream).Launch(
			w.gate.data.Ptr(), w.gate.scales.Ptr(), w.up.data.Ptr(), w.up.scales.Ptr(),
			s.tileExpert.Ptr(), s.tileStart.Ptr(), s.tileLen.Ptr(), s.tileCount.Ptr(),
			s.sortedRoutes.Ptr(), normed.Ptr(), s.gate.Ptr(),
			int32(c.ExpertIntermediateSize), int32(c.HiddenSize), int32(top),
		); err != nil {
			return err
		}
		if err := e.k.nextMoEDownFP8.Grid(uint32((c.HiddenSize+7)/8), uint32(maxTiles), 1).Block(128, 1, 1).On(e.stream).Launch(
			w.down.data.Ptr(), w.down.scales.Ptr(),
			s.tileExpert.Ptr(), s.tileStart.Ptr(), s.tileLen.Ptr(), s.tileCount.Ptr(),
			s.sortedRoutes.Ptr(), s.gate.Ptr(), s.down.Ptr(),
			int32(c.HiddenSize), int32(c.ExpertIntermediateSize),
		); err != nil {
			return err
		}
	} else {
		project := func(p *gpuExpertProjection, in, out cuda.Slice[float32], r, col int, routed int32) error {
			return e.k.moeNVFP4.Grid(uint32((r+3)/4), uint32(routes), 1).Block(128, 1, 1).On(e.stream).Launch(
				p.data.Ptr(), p.scales.Ptr(), p.global.Ptr(), s.experts.Ptr(),
				in.Ptr(), out.Ptr(), int32(r), int32(col), int32(top), routed,
			)
		}
		if err := project(&w.gate, normed, s.gate, c.ExpertIntermediateSize, c.HiddenSize, 0); err != nil {
			return err
		}
		if err := project(&w.up, normed, s.up, c.ExpertIntermediateSize, c.HiddenSize, 0); err != nil {
			return err
		}
		n := routes * c.ExpertIntermediateSize
		if err := e.launchSwiGLU(s.gate, s.up, n); err != nil {
			return err
		}
		if err := project(&w.down, s.gate, s.down, c.HiddenSize, c.ExpertIntermediateSize, 1); err != nil {
			return err
		}
	}
	return e.k.moeCombine.Grid(uint32((rows*c.HiddenSize+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		s.down.Ptr(), s.weights.Ptr(), s.shared.Ptr(), sharedOut.Ptr(),
		int32(c.HiddenSize), int32(top), int32(rows),
	)
}
