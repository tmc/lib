// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package score

import (
	"math"
	"time"
)

// Model is the minimal interface required to evaluate a model with [Evaluate].
type Model interface {
	Tokenize(text string) ([]int32, error)
	Detokenize(ids []int32) (string, error)
	Context() int
	BOS() (id int32, ok bool)
	Logits(ids []int32) (logits []float32, vocab int, err error)
}

// OffsetTokenizer is an optional interface implemented by models that can
// provide exact character [Span] offsets for each token directly. If a [Model]
// does not implement OffsetTokenizer, [Evaluate] falls back to [DecodeOffsets].
type OffsetTokenizer interface {
	TokenOffsets(text string) ([]Span, error)
}

// BitsScorer is an optional interface implemented by models that compute
// per-token cross-entropy bits directly (for example on GPU in chunks) without
// returning a full [T, V] float32 logits slice to the host.
//
// Given input token IDs x, WindowBits returns bits[k] =
// (logsumexp(logits[posStart+k]) - logits[posStart+k, targets[k]]) / ln(2)
// for k in [0, len(targets)), failing if any logit is non-finite.
type BitsScorer interface {
	WindowBits(x []int32, posStart int, targets []int32) ([]float64, error)
}

// CausalChecker is an optional interface implemented by models that compute
// max_{0 <= t < prefixLen, 0 <= v < V} |logits(x2)[t,v] - logits(x1)[t,v]|
// directly (for example on GPU in chunks).
type CausalChecker interface {
	MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error)
}

// Session is one chat-rendered evaluation session from sessions.jsonl(.gz).
type Session struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

// Options configures [Evaluate]. Zero values use the SWE-PreTrain defaults.
type Options struct {
	Limit      int             // if > 0, score only the first Limit sessions
	MaxWindow  int             // if > 0, caps sliding window length (default 65536)
	SkipCausal bool            // if true, skip the causality check
	CausalNPos int             // perturbations per window length (default 4)
	CausalTol  float64         // max allowed logit diff (default 1e-3)
	CausalSeed uint64          // RNG seed for causal check (default 0)
	CopyCache  CopyCacheConfig // optional strictly causal suffix copy-cache TTA blend
	OnSession  func(done, total int, s SessionScore)
}

// SessionScore holds per-session totals matching swe_pretrain.score.
type SessionScore struct {
	ID            string  `json:"id"`
	Bits          float64 `json:"bits"`
	Bytes         int     `json:"bytes"`
	BitsToolArgs  float64 `json:"bits_tool_args"`
	BytesToolArgs int     `json:"bytes_tool_args"`
	BitsToolCall  float64 `json:"bits_tool_call"`
	BytesToolCall int     `json:"bytes_tool_call"`
	BitsReply     float64 `json:"bits_reply"`
	BytesReply    int     `json:"bytes_reply"`
	BitsAll       float64 `json:"bits_all"`
	BytesAll      int     `json:"bytes_all"`
	Tokens        int     `json:"tokens"`
	ScoredTokens  int     `json:"scored_tokens"`
	ModelTokens   int     `json:"model_tokens"`
}

// Result holds the aggregated SWE-PreTrain scoring output, using the same JSON
// field names as swe_pretrain.score.aggregate.
type Result struct {
	BPB               float64        `json:"bpb"`
	Bits              float64        `json:"bits"`
	Bytes             int            `json:"bytes"`
	BPBToolArgs       float64        `json:"bpb_tool_args"`
	BitsToolArgs      float64        `json:"bits_tool_args"`
	BytesToolArgs     int            `json:"bytes_tool_args"`
	BPBToolCall       float64        `json:"bpb_tool_call"`
	BitsToolCall      float64        `json:"bits_tool_call"`
	BytesToolCall     int            `json:"bytes_tool_call"`
	BPBReply          float64        `json:"bpb_reply"`
	BitsReply         float64        `json:"bits_reply"`
	BytesReply        int            `json:"bytes_reply"`
	BPBAll            float64        `json:"bpb_all"`
	BitsAll           float64        `json:"bits_all"`
	BytesAll          int            `json:"bytes_all"`
	ModelTokens       int            `json:"model_tokens"`
	OffsetFailures    int            `json:"offset_failures"`
	OffsetsCheck      bool           `json:"offsets_check"`
	Tokens            int            `json:"tokens"`
	ScoredTokens      int            `json:"scored_tokens"`
	Sessions          int            `json:"sessions"`
	RoundtripCheck    bool           `json:"roundtrip_check"`
	RoundtripFailures int            `json:"roundtrip_failures"`
	CausalCheck       bool           `json:"causal_check"`
	Causal            *CausalResult  `json:"causal,omitempty"`
	CopyCacheEnabled  bool           `json:"copy_cache_enabled,omitempty"`
	BaseBPB           float64        `json:"base_bpb,omitempty"`
	BaseBPBToolArgs   float64        `json:"base_bpb_tool_args,omitempty"`
	BaseBPBAll        float64        `json:"base_bpb_all,omitempty"`
	Seconds           float64        `json:"seconds"`
	PerSession        []SessionScore `json:"per_session,omitempty"`
}

// Evaluate scores sessions with m and returns the aggregated SWE-PreTrain
// metrics and integrity checks (roundtrip, token offsets, causality).
func Evaluate(m Model, sessions []Session, opts Options) (*Result, error) {
	t0 := time.Now()
	if opts.Limit > 0 && opts.Limit < len(sessions) {
		sessions = sessions[:opts.Limit]
	}
	ot, hasOffsets := m.(OffsetTokenizer)

	res := &Result{
		PerSession: make([]SessionScore, 0, len(sessions)),
	}
	var longestIDs []int32
	var baseBitsTotal, baseBitsArgsTotal, baseBitsAllTotal float64

	for idx, s := range sessions {
		ids, err := m.Tokenize(s.Text)
		if err != nil {
			return nil, err
		}
		rt, err := m.Detokenize(ids)
		if err != nil {
			return nil, err
		}
		if rt != s.Text {
			res.RoundtripFailures++
		}
		if longestIDs == nil || len(ids) > len(longestIDs) {
			longestIDs = ids
		}

		baseBits, ccBits, err := tokenBitsWithCopyCache(m, ids, opts.MaxWindow, opts.CopyCache)
		if err != nil {
			return nil, err
		}
		bits := baseBits
		if opts.CopyCache.Enabled {
			bits = ccBits
		}

		spans := AssistantSpans(s.Text)
		var off []Span
		if hasOffsets {
			off, err = ot.TokenOffsets(s.Text)
			if err != nil {
				return nil, err
			}
		} else {
			off, err = DecodeOffsets(m.Detokenize, ids, s.Text)
			if err != nil {
				return nil, err
			}
		}

		failed := off == nil || len(off) != len(ids)
		var mo, mt, ma []bool
		var mb, tb, ab int
		if failed {
			res.OffsetFailures++
			mo = make([]bool, len(ids))
			mt = mo
			ma = mo
		} else {
			mo = ModelOutputMask(off, spans)
			tcs := ToolCallSpans(s.Text, spans)
			if len(tcs) > 0 {
				mtRaw := ModelOutputMask(off, tcs)
				mt = andMask(mo, mtRaw)
			} else {
				mt = make([]bool, len(ids))
			}
			ags := ToolArgsSpans(s.Text, tcs)
			if len(ags) > 0 {
				maRaw := ModelOutputMask(off, ags)
				ma = andMask(mt, maRaw)
			} else {
				ma = make([]bool, len(ids))
			}
			mb = SpanBytes(s.Text, spans)
			tb = SpanBytes(s.Text, tcs)
			ab = SpanBytes(s.Text, ags)
		}

		var sBitsAll, sBits, sBitsTool, sBitsArgs float64
		sScored, sModelToks := 0, 0
		for i, b := range bits {
			if math.IsNaN(b) {
				continue
			}
			sScored++
			sBitsAll += b
			if mo[i] {
				sModelToks++
				sBits += b
			}
			if mt[i] {
				sBitsTool += b
			}
			if ma[i] {
				sBitsArgs += b
			}
			if opts.CopyCache.Enabled && !math.IsNaN(baseBits[i]) {
				baseBitsAllTotal += baseBits[i]
				if mo[i] {
					baseBitsTotal += baseBits[i]
				}
				if ma[i] {
					baseBitsArgsTotal += baseBits[i]
				}
			}
		}

		nb := len(s.Text)
		res.Sessions++
		res.BitsAll += sBitsAll
		res.BytesAll += nb
		res.Bits += sBits
		res.Bytes += mb
		res.BitsToolCall += sBitsTool
		res.BytesToolCall += tb
		res.BitsToolArgs += sBitsArgs
		res.BytesToolArgs += ab
		res.Tokens += len(ids)
		res.ScoredTokens += sScored
		res.ModelTokens += sModelToks

		ss := SessionScore{
			ID:            s.ID,
			Bits:          sBits,
			Bytes:         mb,
			BitsToolArgs:  sBitsArgs,
			BytesToolArgs: ab,
			BitsToolCall:  sBitsTool,
			BytesToolCall: tb,
			BitsReply:     sBits - sBitsTool,
			BytesReply:    mb - tb,
			BitsAll:       sBitsAll,
			BytesAll:      nb,
			Tokens:        len(ids),
			ScoredTokens:  sScored,
			ModelTokens:   sModelToks,
		}
		res.PerSession = append(res.PerSession, ss)
		if opts.OnSession != nil {
			opts.OnSession(idx+1, len(sessions), ss)
		}
	}

	if !opts.SkipCausal && len(longestIDs) > 0 {
		causalModel := m
		if opts.CopyCache.Enabled {
			causalModel = NewCopyCacheModel(m, opts.CopyCache)
		}
		cr, err := CausalCheck(causalModel, longestIDs, opts.CausalNPos, opts.CausalTol, opts.CausalSeed, opts.MaxWindow)
		if err != nil {
			return nil, err
		}
		res.Causal = cr
		res.CausalCheck = cr.OK
	}

	res.BPB = ratioOrNaN(res.Bits, res.Bytes)
	res.BPBToolArgs = ratioOrNaN(res.BitsToolArgs, res.BytesToolArgs)
	res.BPBToolCall = ratioOrNaN(res.BitsToolCall, res.BytesToolCall)
	res.BitsReply = res.Bits - res.BitsToolCall
	res.BytesReply = res.Bytes - res.BytesToolCall
	res.BPBReply = ratioOrNaN(res.BitsReply, res.BytesReply)
	res.BPBAll = ratioOrNaN(res.BitsAll, res.BytesAll)
	if opts.CopyCache.Enabled {
		res.CopyCacheEnabled = true
		res.BaseBPB = ratioOrNaN(baseBitsTotal, res.Bytes)
		res.BaseBPBToolArgs = ratioOrNaN(baseBitsArgsTotal, res.BytesToolArgs)
		res.BaseBPBAll = ratioOrNaN(baseBitsAllTotal, res.BytesAll)
	}
	res.OffsetsCheck = res.OffsetFailures == 0
	res.RoundtripCheck = res.RoundtripFailures == 0
	res.Seconds = time.Since(t0).Seconds()
	return res, nil
}

func andMask(a, b []bool) []bool {
	out := make([]bool, len(a))
	for i := range a {
		out[i] = a[i] && b[i]
	}
	return out
}

func ratioOrNaN(num float64, den int) float64 {
	if den <= 0 {
		return math.NaN()
	}
	return num / float64(den)
}
