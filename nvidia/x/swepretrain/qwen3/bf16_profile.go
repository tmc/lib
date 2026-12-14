package qwen3

import (
	"context"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// StepProfile records per-phase device durations (in milliseconds) for a
// training step when profiling is enabled via [BF16Trainer.SetProfile](true).
// Buckets match the 8-phase breakdown in PROTOCOL.md / speedrun profiling.
type StepProfile struct {
	WallMS     float64 `json:"wall_ms"`
	EmbedMS    float64 `json:"embed_ms"`
	AttnFwdMS  float64 `json:"attn_fwd_ms"`
	AttnBwdMS  float64 `json:"attn_bwd_ms"`
	ProjGEMMMS float64 `json:"proj_gemm_ms"`
	ElemMS     float64 `json:"elem_ms"`
	LMHeadCEMS float64 `json:"lm_head_ce_ms"`
	OptMS      float64 `json:"opt_ms"`
	HostGapsMS float64 `json:"host_gaps_ms"`
}

// SumDeviceMS returns the sum of the 7 device phase buckets.
func (p StepProfile) SumDeviceMS() float64 {
	return p.EmbedMS + p.AttnFwdMS + p.AttnBwdMS + p.ProjGEMMMS + p.ElemMS + p.LMHeadCEMS + p.OptMS
}

type profBucket uint8

const (
	bucketEmbed profBucket = iota
	bucketAttnFwd
	bucketAttnBwd
	bucketProjGEMM
	bucketElem
	bucketLMHeadCE
	bucketOpt
)

type profSpan struct {
	start  *cuda.Event
	end    *cuda.Event
	bucket profBucket
}

type profRecorder struct {
	dev   *cuda.Device
	spans []profSpan
	n     int
}

func newProfRecorder(dev *cuda.Device) *profRecorder {
	return &profRecorder{dev: dev}
}

func (r *profRecorder) close() {
	for i := range r.spans {
		if r.spans[i].start != nil {
			_ = r.spans[i].start.Close()
		}
		if r.spans[i].end != nil {
			_ = r.spans[i].end.Close()
		}
	}
	r.spans = nil
	r.n = 0
}

func (r *profRecorder) begin(stream *cuda.Stream, b profBucket) {
	if r == nil {
		return
	}
	if r.n >= len(r.spans) {
		s, err1 := r.dev.NewEvent()
		e, err2 := r.dev.NewEvent()
		if err1 != nil || err2 != nil {
			if s != nil {
				_ = s.Close()
			}
			if e != nil {
				_ = e.Close()
			}
			return
		}
		r.spans = append(r.spans, profSpan{start: s, end: e})
	}
	r.spans[r.n].bucket = b
	_ = r.spans[r.n].start.Record(stream)
}

func (r *profRecorder) end(stream *cuda.Stream) {
	if r == nil || r.n >= len(r.spans) {
		return
	}
	_ = r.spans[r.n].end.Record(stream)
	r.n++
}

func (r *profRecorder) flush(stream *cuda.Stream, prof *StepProfile) {
	if r == nil || r.n == 0 {
		return
	}
	_ = stream.Synchronize(context.Background())
	for i := 0; i < r.n; i++ {
		d, err := r.spans[i].end.ElapsedSince(r.spans[i].start)
		if err != nil {
			continue
		}
		ms := float64(d.Nanoseconds()) / 1e6
		switch r.spans[i].bucket {
		case bucketEmbed:
			prof.EmbedMS += ms
		case bucketAttnFwd:
			prof.AttnFwdMS += ms
		case bucketAttnBwd:
			prof.AttnBwdMS += ms
		case bucketProjGEMM:
			prof.ProjGEMMMS += ms
		case bucketElem:
			prof.ElemMS += ms
		case bucketLMHeadCE:
			prof.LMHeadCEMS += ms
		case bucketOpt:
			prof.OptMS += ms
		}
	}
	r.n = 0
}
